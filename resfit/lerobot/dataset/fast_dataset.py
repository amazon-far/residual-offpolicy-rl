# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.

# SPDX-License-Identifier: CC-BY-NC-4.0

"""Fast TorchCodec-backed LeRobot dataset and sequential episode iterator.

Provides:
- ``preload_torchcodec_npp``: preloads NVIDIA NPP shared libraries from site-packages
  so ``torchcodec`` works on Linux without setting ``LD_LIBRARY_PATH``.
- ``FastLeRobotDataset``: drop-in replacement for ``LeRobotDataset`` for BC training
  with contiguous in-memory Parquet columns, camera/state filtering, per-worker
  TorchCodec ``VideoDecoder`` caching (disk mode), and optional uint8 RAM preloading.
- ``iter_episodes_torchcodec``: sequential episode-by-episode TorchCodec reader for
  offline RL replay buffer population with O(1 episode) peak memory.
"""

from __future__ import annotations

import ctypes
import importlib.util
import logging
import os
import sys
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from lerobot.datasets.feature_utils import check_delta_timestamps, get_delta_indices
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
from lerobot.datasets.utils import get_safe_version, is_valid_version
from lerobot.datasets.video_utils import FrameTimestampError

logger = logging.getLogger(__name__)

_NPP_PRELOADED: bool = False

_TORCH_DTYPE_MAP: dict[str, torch.dtype] = {
    "float16": torch.float16,
    "float32": torch.float32,
    "float64": torch.float64,
    "int8": torch.int8,
    "int16": torch.int16,
    "int32": torch.int32,
    "int64": torch.int64,
    "uint8": torch.uint8,
    "bool": torch.bool,
}


def preload_torchcodec_npp() -> None:
    """Preload NVIDIA NPP shared libraries so TorchCodec imports without LD_LIBRARY_PATH.

    Idempotent; safe to call multiple times (including in spawned DataLoader workers).
    """
    global _NPP_PRELOADED
    if _NPP_PRELOADED:
        return

    if sys.platform == "linux":
        npp_lib_dirs: list[Path] = []
        if importlib.util.find_spec("nvidia") is not None:
            spec = importlib.util.find_spec("nvidia.npp")
            if spec is not None and spec.submodule_search_locations:
                for loc in spec.submodule_search_locations:
                    cand = Path(loc) / "lib"
                    if cand.is_dir():
                        npp_lib_dirs.append(cand)
        if not npp_lib_dirs:
            for p in sys.path:
                if not p:
                    continue
                cand = Path(p) / "nvidia" / "npp" / "lib"
                if cand.is_dir():
                    npp_lib_dirs.append(cand)

        for lib_dir in npp_lib_dirs:
            loaded = False
            for lib_name in ("libnppc.so.12", "libnppicc.so.12"):
                lib_path = lib_dir / lib_name
                if lib_path.exists():
                    ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
                    loaded = True
            if loaded:
                break

    _NPP_PRELOADED = True


def dataloader_worker_init(_worker_id: int) -> None:
    """Picklable DataLoader worker_init_fn that preloads NVIDIA NPP for TorchCodec."""
    preload_torchcodec_npp()


def _ensure_files_downloaded(
    meta: LeRobotDatasetMetadata,
    camera_keys: list[str],
    download_videos: bool = True,
    num_episodes: int | None = None,
) -> None:
    """Download only missing Parquet data files and selected camera video files from HF Hub."""
    episodes = meta.episodes
    n_eps = meta.total_episodes if num_episodes is None else min(num_episodes, meta.total_episodes)
    required_rel_paths: set[str] = set()

    data_chunks = episodes["data/chunk_index"][:n_eps]
    data_files = episodes["data/file_index"][:n_eps]
    for c, f in set(zip(data_chunks, data_files, strict=True)):
        required_rel_paths.add(meta.data_path.format(chunk_index=c, file_index=f))

    if download_videos and camera_keys:
        for cam_key in camera_keys:
            vid_chunks = episodes[f"videos/{cam_key}/chunk_index"][:n_eps]
            vid_files = episodes[f"videos/{cam_key}/file_index"][:n_eps]
            for c, f in set(zip(vid_chunks, vid_files, strict=True)):
                required_rel_paths.add(meta.video_path.format(video_key=cam_key, chunk_index=c, file_index=f))

    missing = sorted(rel for rel in required_rel_paths if not (meta.root / rel).exists())
    if missing:
        if is_valid_version(meta.revision):
            meta.revision = get_safe_version(meta.repo_id, meta.revision)
        meta.pull_from_repo(allow_patterns=missing)


def _arrow_column_to_value(
    col: pa.ChunkedArray,
    col_name: str,
    feature_spec: dict[str, Any] | None,
) -> torch.Tensor | list[str]:
    """Convert a PyArrow ChunkedArray into a contiguous writable PyTorch tensor (or list[str])."""
    arr_combined = col.combine_chunks()
    arrow_type = arr_combined.type

    if pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type):
        return arr_combined.to_pylist()

    if pa.types.is_list(arrow_type) or pa.types.is_large_list(arrow_type) or pa.types.is_fixed_size_list(arrow_type):
        shape = [len(arr_combined)]
        cur = arr_combined
        while pa.types.is_list(cur.type) or pa.types.is_large_list(cur.type) or pa.types.is_fixed_size_list(cur.type):
            if pa.types.is_fixed_size_list(cur.type):
                dim = cur.type.list_size
            else:
                dim = len(cur[0])
            shape.append(dim)
            cur = cur.values
        np_arr = cur.to_numpy(zero_copy_only=False).reshape(shape)
        tensor = torch.from_numpy(np.array(np_arr, copy=True, order="C"))
    elif pa.types.is_primitive(arrow_type) or pa.types.is_boolean(arrow_type):
        np_arr = arr_combined.to_numpy(zero_copy_only=False)
        tensor = torch.from_numpy(np.array(np_arr, copy=True, order="C"))
    else:
        raise TypeError(f"Unsupported Parquet column type for '{col_name}': {arrow_type}")

    if feature_spec is not None:
        dtype_name = feature_spec.get("dtype")
        if dtype_name in _TORCH_DTYPE_MAP:
            target_dtype = _TORCH_DTYPE_MAP[dtype_name]
            if tensor.dtype != target_dtype:
                tensor = tensor.to(target_dtype)
        if tuple(feature_spec["shape"]) == (1,) and tensor.ndim == 2 and tensor.shape[1] == 1:
            tensor = tensor.squeeze(1)

    return tensor


def _load_parquet_columns(
    meta: LeRobotDatasetMetadata,
    columns: list[str] | None = None,
    exclude_columns: set[str] | None = None,
    num_episodes: int | None = None,
) -> dict[str, torch.Tensor | list[str]]:
    """Read Parquet data files once into contiguous PyTorch tensors."""
    if num_episodes is not None:
        episodes = meta.episodes
        n_eps = min(num_episodes, meta.total_episodes)
        seen: set[Path] = set()
        pq_paths: list[Path] = []
        for ep_idx in range(n_eps):
            p = meta.root / meta.get_data_file_path(ep_idx)
            if p not in seen:
                seen.add(p)
                pq_paths.append(p)
    else:
        pq_paths = sorted((meta.root / "data").glob("*/*.parquet"))
    if not pq_paths:
        raise FileNotFoundError(f"No Parquet files found under {meta.root / 'data'}")

    if columns is None and exclude_columns:
        schema_names = pq.read_schema(pq_paths[0]).names
        columns = [name for name in schema_names if name not in exclude_columns]

    tables = [pq.read_table(p, columns=columns) for p in pq_paths]
    table = tables[0] if len(tables) == 1 else pa.concat_tables(tables)

    result: dict[str, torch.Tensor | list[str]] = {}
    for col_name in table.column_names:
        result[col_name] = _arrow_column_to_value(
            table.column(col_name),
            col_name=col_name,
            feature_spec=meta.features.get(col_name),
        )
    return result


def _is_contiguous_unit_step(deltas: list[int]) -> bool:
    return len(deltas) > 0 and all(deltas[i + 1] - deltas[i] == 1 for i in range(len(deltas) - 1))


class FastLeRobotDataset(torch.utils.data.Dataset):
    """High-throughput TorchCodec-backed dataset matching ``LeRobotDataset`` outputs."""

    def __init__(
        self,
        repo_id: str,
        root: str | Path | None = None,
        delta_timestamps: dict[str, list[float]] | None = None,
        image_transforms: Callable | None = None,
        camera_keys: list[str] | None = None,
        include_state: bool = True,
        preload_images: bool = False,
        share_memory: bool = False,
        download_videos: bool = True,
        tolerance_s: float = 1e-4,
    ) -> None:
        super().__init__()
        preload_torchcodec_npp()

        self.repo_id = repo_id
        self.meta = LeRobotDatasetMetadata(repo_id, root=root)
        self.root = self.meta.root
        self.fps = self.meta.fps
        self.num_frames = self.meta.total_frames
        self.num_episodes = self.meta.total_episodes
        self.image_transforms = image_transforms
        self.include_state = include_state
        self.preload_images = preload_images
        self.share_memory = share_memory
        self.delta_timestamps = delta_timestamps
        self._tolerance_s = tolerance_s

        if camera_keys is None:
            self.camera_keys = list(self.meta.video_keys)
        else:
            invalid_cams = [c for c in camera_keys if c not in self.meta.video_keys]
            if invalid_cams:
                raise ValueError(
                    f"Requested camera_keys not found in dataset video_keys: {invalid_cams}. "
                    f"Available: {self.meta.video_keys}"
                )
            requested = set(camera_keys)
            # Preserve metadata camera order for deterministic transform RNG order
            self.camera_keys = [c for c in self.meta.video_keys if c in requested]

        _ensure_files_downloaded(self.meta, self.camera_keys, download_videos=download_videos)

        exclude_cols = None if include_state else {"observation.state"}
        self._columns = _load_parquet_columns(self.meta, exclude_columns=exclude_cols)

        # Episode bounds
        episodes = self.meta.episodes
        self.ep_from_idx = torch.tensor(episodes["dataset_from_index"], dtype=torch.int64)
        self.ep_to_idx = torch.tensor(episodes["dataset_to_index"], dtype=torch.int64)
        self._ep_from_list: list[int] = self.ep_from_idx.tolist()
        self._ep_to_list: list[int] = self.ep_to_idx.tolist()

        ep_idx_tensor = self._columns["episode_index"]
        assert isinstance(ep_idx_tensor, torch.Tensor)
        self._ep_idx_list: list[int] = ep_idx_tensor.tolist()

        ts_tensor = self._columns["timestamp"]
        assert isinstance(ts_tensor, torch.Tensor)
        ep_ids_np = ep_idx_tensor.numpy()
        timestamps_np = ts_tensor.numpy().astype(np.float64)

        # Task / subtask lookup tables
        self._tasks_list: list[str] | None = (
            list(self.meta.tasks.index) if self.meta.tasks is not None else None
        )
        self._subtasks_list: list[str] | None = (
            list(self.meta.subtasks.index)
            if "subtask_index" in self._columns and self.meta.subtasks is not None
            else None
        )

        # Delta timestamps / indices
        self.delta_indices: dict[str, list[int]] | None = None
        self._lowdim_deltas: dict[str, tuple[list[int], bool, int, int]] = {}
        self._video_deltas: dict[str, list[int]] = {}
        if delta_timestamps is not None:
            check_delta_timestamps(delta_timestamps, self.fps, tolerance_s=self._tolerance_s)
            self.delta_indices = get_delta_indices(delta_timestamps, self.fps)
            for key, deltas in self.delta_indices.items():
                if key in self.camera_keys:
                    self._video_deltas[key] = deltas
                elif key in self._columns:
                    self._lowdim_deltas[key] = (
                        deltas,
                        _is_contiguous_unit_step(deltas),
                        deltas[0],
                        deltas[-1],
                    )

        # Video file & frame index mapping per camera (matching stock LeRobot decoder average_fps)
        from torchcodec.decoders import VideoDecoder

        self._video_paths: dict[str, list[str]] = {}
        self._ep_video_file_id: dict[str, list[int]] = {}
        self._frame_video_idx: dict[str, list[int]] = {}
        self._frame_query_ts: dict[str, list[float]] = {}

        for cam_key in self.camera_keys:
            vid_chunks = episodes[f"videos/{cam_key}/chunk_index"]
            vid_files = episodes[f"videos/{cam_key}/file_index"]
            from_ts_np = np.asarray(episodes[f"videos/{cam_key}/from_timestamp"], dtype=np.float64)

            path_to_id: dict[str, int] = {}
            unique_paths: list[str] = []
            ep_file_ids: list[int] = []
            for c, f in zip(vid_chunks, vid_files, strict=True):
                vpath = str(self.root / self.meta.video_path.format(video_key=cam_key, chunk_index=c, file_index=f))
                fid = path_to_id.get(vpath)
                if fid is None:
                    fid = len(unique_paths)
                    path_to_id[vpath] = fid
                    unique_paths.append(vpath)
                ep_file_ids.append(fid)

            avg_fps_per_file = np.empty(len(unique_paths), dtype=np.float64)
            num_frames_per_file = np.empty(len(unique_paths), dtype=np.int64)
            for fid, vpath in enumerate(unique_paths):
                probe = VideoDecoder(vpath, seek_mode="approximate", num_ffmpeg_threads=1)
                avg_fps_per_file[fid] = float(probe.metadata.average_fps)
                num_frames_per_file[fid] = len(probe)

            self._video_paths[cam_key] = unique_paths
            self._ep_video_file_id[cam_key] = ep_file_ids
            ep_file_ids_np = np.asarray(ep_file_ids, dtype=np.int64)
            frame_file_ids_np = ep_file_ids_np[ep_ids_np]
            query_ts_np = from_ts_np[ep_ids_np] + timestamps_np
            frame_fps_np = avg_fps_per_file[frame_file_ids_np]
            raw_vid_idx_np = np.rint(query_ts_np * frame_fps_np)
            frame_limits_np = num_frames_per_file[frame_file_ids_np]
            out_of_bounds = (~np.isfinite(raw_vid_idx_np)) | (raw_vid_idx_np < 0) | (raw_vid_idx_np >= frame_limits_np)
            if bool(out_of_bounds.any()):
                bad_i = int(np.flatnonzero(out_of_bounds)[0])
                bad_fid = int(frame_file_ids_np[bad_i])
                raise FrameTimestampError(
                    f"Query timestamp {query_ts_np[bad_i]} maps to out-of-range frame index "
                    f"{raw_vid_idx_np[bad_i]} for {unique_paths[bad_fid]} (num_frames={num_frames_per_file[bad_fid]})"
                )
            frame_vid_idx_np = raw_vid_idx_np.astype(np.int32)
            self._frame_video_idx[cam_key] = frame_vid_idx_np.tolist()
            self._frame_query_ts[cam_key] = query_ts_np.tolist()

        # Lazy per-worker decoders (disk mode) & optional preloaded uint8 tensors (RAM mode)
        self._decoders: dict[str, Any] = {}
        self._decoders_pid: int = os.getpid()
        self._preloaded_videos: dict[str, list[torch.Tensor]] = {}
        if self.preload_images and self.camera_keys:
            self._preload_all_videos()

    def _preload_all_videos(self) -> None:
        from torchcodec.decoders import VideoDecoder

        t0 = time.perf_counter()
        total_bytes = 0
        max_workers = min(8, os.cpu_count() or 1)

        # Pre-allocate one contiguous uint8 tensor + float64 PTS array per unique video file
        decode_tasks: list[tuple[str, torch.Tensor, torch.Tensor, int, int]] = []
        pts_per_cam: dict[str, list[torch.Tensor]] = {}

        for cam_key in self.camera_keys:
            unique_paths = self._video_paths[cam_key]
            ep_file_ids = self._ep_video_file_id[cam_key]
            frame_vid_idx = self._frame_video_idx[cam_key]

            # Compute exact max frame needed per unique video file
            max_frame_per_file = [-1] * len(unique_paths)
            for ep_idx, fid in enumerate(ep_file_ids):
                ep_s = self._ep_from_list[ep_idx]
                ep_e = self._ep_to_list[ep_idx]
                if ep_e > ep_s:
                    fmax = max(frame_vid_idx[ep_s:ep_e])
                    if fmax > max_frame_per_file[fid]:
                        max_frame_per_file[fid] = fmax

            cam_tensors: list[torch.Tensor] = []
            cam_pts: list[torch.Tensor] = []
            for fid, vpath in enumerate(unique_paths):
                n_frames = max_frame_per_file[fid] + 1
                probe_dec = VideoDecoder(vpath, seek_mode="approximate", num_ffmpeg_threads=1)
                if n_frames <= 0:
                    cam_tensors.append(torch.empty((0, 0, 0, 0), dtype=torch.uint8))
                    cam_pts.append(torch.empty(0, dtype=torch.float64))
                    continue
                if n_frames > len(probe_dec):
                    raise FrameTimestampError(
                        f"Requested {n_frames} frames exceeds video length {len(probe_dec)} in {vpath}"
                    )
                sample_frame = probe_dec[0]
                c, h, w = sample_frame.shape
                vid_tensor = torch.empty((n_frames, c, h, w), dtype=torch.uint8)
                if self.share_memory:
                    vid_tensor.share_memory_()
                pts_tensor = torch.empty(n_frames, dtype=torch.float64)
                total_bytes += vid_tensor.numel() * vid_tensor.element_size()
                cam_tensors.append(vid_tensor)
                cam_pts.append(pts_tensor)

                # Split long videos into ~8 chunks so multiple threads decode in parallel
                chunk_size = max(1024, (n_frames + max_workers - 1) // max_workers)
                for start in range(0, n_frames, chunk_size):
                    stop = min(start + chunk_size, n_frames)
                    decode_tasks.append((vpath, vid_tensor, pts_tensor, start, stop))
            self._preloaded_videos[cam_key] = cam_tensors
            pts_per_cam[cam_key] = cam_pts

        def _decode_chunk(task: tuple[str, torch.Tensor, torch.Tensor, int, int]) -> None:
            vpath, dst, pts_dst, start, stop = task
            dec = VideoDecoder(vpath, seek_mode="approximate", num_ffmpeg_threads=1)
            fb = dec.get_frames_in_range(start, stop)
            dst[start:stop] = fb.data
            pts_dst[start:stop] = fb.pts_seconds

        if len(decode_tasks) > 1 and max_workers > 1:
            with ThreadPoolExecutor(max_workers=min(max_workers, len(decode_tasks))) as pool:
                for _ in pool.map(_decode_chunk, decode_tasks):
                    pass
        else:
            for task in decode_tasks:
                _decode_chunk(task)

        # Validate every single dataset timestamp against its decoded PTS
        for cam_key in self.camera_keys:
            ep_file_ids = self._ep_video_file_id[cam_key]
            frame_vid_idx = self._frame_video_idx[cam_key]
            query_ts_list = self._frame_query_ts[cam_key]
            cam_pts = pts_per_cam[cam_key]
            for ep_idx, fid in enumerate(ep_file_ids):
                ep_s = self._ep_from_list[ep_idx]
                ep_e = self._ep_to_list[ep_idx]
                if ep_e <= ep_s:
                    continue
                fidx_t = torch.tensor(frame_vid_idx[ep_s:ep_e], dtype=torch.long)
                qts_t = torch.tensor(query_ts_list[ep_s:ep_e], dtype=torch.float64)
                diffs = (cam_pts[fid][fidx_t] - qts_t).abs()
                invalid = ~(diffs < self._tolerance_s)
                if bool(invalid.any().item()):
                    bad_pos = int(invalid.nonzero(as_tuple=False)[0].item())
                    raise FrameTimestampError(
                        f"Preloaded timestamp mismatch in {self._video_paths[cam_key][fid]} "
                        f"(ep={ep_idx}, frame={bad_pos}): diff={diffs[bad_pos].item():.6f}s >= "
                        f"tolerance_s={self._tolerance_s}"
                    )

        elapsed = time.perf_counter() - t0
        logger.info(
            f"Preloaded {len(self.camera_keys)} camera(s) into RAM "
            f"({total_bytes / (1024**2):.1f} MiB uint8 in {elapsed:.2f}s)"
        )

    def _get_decoder(self, video_path: str) -> Any:
        pid = os.getpid()
        if self._decoders_pid != pid:
            self._decoders = {}
            self._decoders_pid = pid
        decoder = self._decoders.get(video_path)
        if decoder is None:
            preload_torchcodec_npp()
            from torchcodec.decoders import VideoDecoder

            decoder = VideoDecoder(video_path, seek_mode="approximate", num_ffmpeg_threads=1)
            self._decoders[video_path] = decoder
        return decoder

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_decoders"] = {}
        state["_decoders_pid"] = -1
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        preload_torchcodec_npp()

    @property
    def features(self) -> dict[str, dict]:
        return self.meta.features

    def __len__(self) -> int:
        return self.num_frames

    def __getitem__(self, idx: int) -> dict[str, Any]:
        idx = int(idx)
        ep_idx = self._ep_idx_list[idx]
        ep_start = self._ep_from_list[ep_idx]
        ep_end = self._ep_to_list[ep_idx]
        ep_last = ep_end - 1

        item: dict[str, Any] = {}

        # Low-dim / metadata columns
        for col_name, col_data in self._columns.items():
            delta_info = self._lowdim_deltas.get(col_name)
            if delta_info is not None:
                deltas, is_contig, first_d, last_d = delta_info
                if is_contig and idx + first_d >= ep_start and idx + last_d <= ep_last:
                    item[col_name] = col_data[idx + first_d : idx + last_d + 1]
                    item[f"{col_name}_is_pad"] = torch.zeros(len(deltas), dtype=torch.bool)
                else:
                    clamped = [max(ep_start, min(ep_last, idx + d)) for d in deltas]
                    item[col_name] = col_data[clamped]
                    item[f"{col_name}_is_pad"] = torch.tensor(
                        [(idx + d < ep_start) or (idx + d >= ep_end) for d in deltas],
                        dtype=torch.bool,
                    )
            else:
                item[col_name] = col_data[idx]

        # Video frames (with per-frame PTS tolerance validation matching stock LeRobot)
        for cam_key in self.camera_keys:
            vfile_id = self._ep_video_file_id[cam_key][ep_idx]
            frame_idx_list = self._frame_video_idx[cam_key]
            query_ts_list = self._frame_query_ts[cam_key]
            vid_deltas = self._video_deltas.get(cam_key)

            if vid_deltas is not None:
                clamped = [max(ep_start, min(ep_last, idx + d)) for d in vid_deltas]
                item[f"{cam_key}_is_pad"] = torch.tensor(
                    [(idx + d < ep_start) or (idx + d >= ep_end) for d in vid_deltas],
                    dtype=torch.bool,
                )
                vid_frames = [frame_idx_list[c] for c in clamped]
                if self.preload_images:
                    raw = self._preloaded_videos[cam_key][vfile_id][vid_frames]
                    if len(vid_frames) == 1:
                        raw = raw.squeeze(0)
                    frames = raw.float().div_(255.0)
                else:
                    vpath = self._video_paths[cam_key][vfile_id]
                    decoder = self._get_decoder(vpath)
                    fb = decoder.get_frames_at(indices=vid_frames)
                    if len(vid_frames) == 1:
                        q_ts = query_ts_list[clamped[0]]
                        pts = fb.pts_seconds[0].item()
                        if not (abs(pts - q_ts) < self._tolerance_s):
                            raise FrameTimestampError(
                                f"Timestamp mismatch in {vpath}: queried={q_ts}, loaded={pts}, "
                                f"tolerance_s={self._tolerance_s}"
                            )
                        frames = fb.data[0].contiguous().float().div_(255.0)
                    else:
                        q_ts_t = torch.tensor([query_ts_list[c] for c in clamped], dtype=fb.pts_seconds.dtype)
                        dist = torch.cdist(q_ts_t[:, None], fb.pts_seconds[:, None], p=1)
                        min_d, argmin_d = dist.min(1)
                        if not bool((min_d < self._tolerance_s).all().item()):
                            raise FrameTimestampError(
                                f"Timestamp mismatch in {vpath}: max_diff={min_d.max().item():.6f}s >= "
                                f"tolerance_s={self._tolerance_s}"
                            )
                        frames = fb.data[argmin_d].contiguous().float().div_(255.0)
            else:
                vid_frame = frame_idx_list[idx]
                if self.preload_images:
                    frames = self._preloaded_videos[cam_key][vfile_id][vid_frame].float().div_(255.0)
                else:
                    vpath = self._video_paths[cam_key][vfile_id]
                    decoder = self._get_decoder(vpath)
                    fb = decoder.get_frames_at(indices=[vid_frame])
                    q_ts = query_ts_list[idx]
                    pts = fb.pts_seconds[0].item()
                    if not (abs(pts - q_ts) < self._tolerance_s):
                        raise FrameTimestampError(
                            f"Timestamp mismatch in {vpath}: queried={q_ts}, loaded={pts}, "
                            f"tolerance_s={self._tolerance_s}"
                        )
                    frames = fb.data[0].contiguous().float().div_(255.0)

            if self.image_transforms is not None:
                frames = self.image_transforms(frames)
            item[cam_key] = frames

        # Task / subtask string fields matching LeRobotDataset
        if self._tasks_list is not None and "task_index" in item:
            item["task"] = self._tasks_list[int(item["task_index"])]
        if self._subtasks_list is not None and "subtask_index" in item:
            item["subtask"] = self._subtasks_list[int(item["subtask_index"])]

        return item


def iter_episodes_torchcodec(
    dataset_or_meta: Any,
    image_keys: list[str],
    num_episodes: int | None = None,
    extra_image_keys: list[str] | None = None,
    tolerance_s: float = 1e-4,
) -> Iterator[dict[str, Any]]:
    """Sequentially yield per-episode tensors decoded via TorchCodec.

    Peak memory is O(1 episode) while reading videos sequentially via
    ``VideoDecoder.get_frames_in_range`` and validating every frame's PTS.
    """
    preload_torchcodec_npp()
    from torchcodec.decoders import VideoDecoder

    meta: LeRobotDatasetMetadata = (
        dataset_or_meta.meta if hasattr(dataset_or_meta, "meta") else dataset_or_meta
    )
    all_cam_keys = list(dict.fromkeys([*image_keys, *(extra_image_keys or [])]))
    n_eps = meta.total_episodes if num_episodes is None else min(num_episodes, meta.total_episodes)

    _ensure_files_downloaded(meta, all_cam_keys, download_videos=True, num_episodes=n_eps)

    lowdim_cols = [
        "observation.state",
        "action",
        "next.done",
        "frame_index",
        "episode_index",
        "timestamp",
    ]
    data = _load_parquet_columns(meta, columns=lowdim_cols, num_episodes=n_eps)
    states_all = data["observation.state"]
    actions_all = data["action"]
    dones_all = data["next.done"]
    frame_idx_all = data["frame_index"]
    timestamps_all = data["timestamp"]
    assert isinstance(states_all, torch.Tensor)
    assert isinstance(actions_all, torch.Tensor)
    assert isinstance(dones_all, torch.Tensor)
    assert isinstance(frame_idx_all, torch.Tensor)
    assert isinstance(timestamps_all, torch.Tensor)

    # Cache one active (video_path, VideoDecoder, average_fps) per camera
    active_decoders: dict[str, tuple[str, Any, float]] = {}

    for ep_idx in range(n_eps):
        ep = meta.episodes[ep_idx]
        ep_from = int(ep["dataset_from_index"])
        ep_to = int(ep["dataset_to_index"])
        length = ep_to - ep_from

        ep_ts = timestamps_all[ep_from:ep_to].numpy().astype(np.float64)
        ep_dict: dict[str, Any] = {
            "episode_index": ep_idx,
            "length": length,
            "observation.state": states_all[ep_from:ep_to],
            "action": actions_all[ep_from:ep_to],
            "next.done": dones_all[ep_from:ep_to],
            "frame_index": frame_idx_all[ep_from:ep_to],
        }

        for cam_key in all_cam_keys:
            vpath = str(meta.root / meta.get_video_file_path(ep_idx, cam_key))
            cached = active_decoders.get(cam_key)
            if cached is None or cached[0] != vpath:
                decoder = VideoDecoder(vpath, seek_mode="approximate", num_ffmpeg_threads=1)
                avg_fps = float(decoder.metadata.average_fps)
                active_decoders[cam_key] = (vpath, decoder, avg_fps)
            else:
                _, decoder, avg_fps = cached

            from_ts = float(ep[f"videos/{cam_key}/from_timestamp"])
            query_ts = from_ts + ep_ts
            if length == 0:
                ep_dict[cam_key] = torch.empty((0, 0, 0, 0), dtype=torch.uint8)
                continue

            raw_indices = np.rint(query_ts * avg_fps)
            n_vid_frames = len(decoder)
            out_of_bounds = (~np.isfinite(raw_indices)) | (raw_indices < 0) | (raw_indices >= n_vid_frames)
            if bool(out_of_bounds.any()):
                bad_pos = int(np.flatnonzero(out_of_bounds)[0])
                raise FrameTimestampError(
                    f"Query timestamp {query_ts[bad_pos]} maps to out-of-range frame index "
                    f"{raw_indices[bad_pos]} for {vpath} (ep={ep_idx}, frame={bad_pos}, num_frames={n_vid_frames})"
                )
            frame_indices = raw_indices.astype(np.int64)

            start_frame = int(frame_indices[0])
            if np.array_equal(frame_indices, np.arange(start_frame, start_frame + length, dtype=np.int64)):
                fb = decoder.get_frames_in_range(start_frame, start_frame + length)
            else:
                fb = decoder.get_frames_at(indices=frame_indices.tolist())

            qts_t = torch.from_numpy(query_ts).to(dtype=fb.pts_seconds.dtype)
            diffs = (fb.pts_seconds - qts_t).abs()
            invalid = ~(diffs < tolerance_s)
            if bool(invalid.any().item()):
                bad_pos = int(invalid.nonzero(as_tuple=False)[0].item())
                raise FrameTimestampError(
                    f"Timestamp mismatch in {vpath} (ep={ep_idx}, frame={bad_pos}): "
                    f"queried={query_ts[bad_pos]}, loaded={fb.pts_seconds[bad_pos].item()}, "
                    f"tolerance_s={tolerance_s}"
                )
            ep_dict[cam_key] = fb.data.contiguous()

        yield ep_dict

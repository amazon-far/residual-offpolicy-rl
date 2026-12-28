#!/usr/bin/env bash
set -euo pipefail

# Generate the image dataset for the transport/mh dataset. Writes data/robomimic/v1.5/transport/mh/image.hdf5,
# which convert_robomimic_to_lerobot.py takes as input. Extra arguments go to robomimic, e.g. `--n 1` for a quick test.

uv run hf download robomimic/robomimic_datasets v1.5/transport/mh/low_dim_v15.hdf5 \
    --repo-type dataset \
    --local-dir data/robomimic

# robomimic pins old versions of packages that LeRobot needs newer, so it runs in its own temporary environment.
# The robosuite commit and MuJoCo version match pyproject.toml and uv.lock; newer MuJoCo versions break robosuite.
MUJOCO_GL=egl uv run --no-project --python 3.11 \
    --with "robomimic @ git+https://github.com/ARISE-Initiative/robomimic@v0.5.0" \
    --with "robosuite @ git+https://github.com/ARISE-Initiative/robosuite@77a4751233c29456a5381209e30dd0dbf39a6557" \
    --with "mujoco==3.6.0" \
    python -m robomimic.scripts.dataset_states_to_obs \
    --dataset data/robomimic/v1.5/transport/mh/low_dim_v15.hdf5 \
    --output_name image.hdf5 \
    --done_mode 2 \
    --camera_names shouldercamera0 shouldercamera1 \
    --camera_height 84 \
    --camera_width 84 \
    "$@"

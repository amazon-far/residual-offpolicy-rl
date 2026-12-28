#!/usr/bin/env bash
#SBATCH --account=iris
#SBATCH --partition=iris
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=2-00:00:00
# Train a BC base policy with one of the launch scripts, and copy its best checkpoint to <output dir>/best:
#
#   sbatch --output=<dir>/%x-%j.out slurm/train_bc.sh <commit> <launch script> <output dir>
#
# The commit must be pushed. Code, environment, dataset and checkpoints stay on the node's local disk ($LOCAL), because
# the shared filesystem is slow for everyone when jobs train from it.
set -euo pipefail

main() {
  local commit=$1 launch=$2 output=$3
  local LOCAL=${LOCAL:-/scr/$USER/resfit}
  local code=$LOCAL/code/$commit dataset run_dir=$LOCAL/bc/${SLURM_JOB_ID:?}
  mkdir -p "$LOCAL/code" "$run_dir" "$output"
  echo "host $(hostname), job $SLURM_JOB_ID, commit $commit, $launch, started $(date)"
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

  export PATH=/iris/u/$USER/.local/bin:$PATH
  export UV_CACHE_DIR=$LOCAL/uv-cache UV_PYTHON_INSTALL_DIR=$LOCAL/uv-python UV_PYTHON_PREFERENCE=only-managed UV_FROZEN=1
  export HF_HOME=$LOCAL/huggingface HF_TOKEN_PATH=/iris/u/$USER/.cache/huggingface/token
  export WANDB_BASE_URL=https://api.wandb.ai WANDB_DIR=$run_dir WANDB_CACHE_DIR=$LOCAL/wandb-cache WANDB_DATA_DIR=$run_dir
  export CACHE_DIR=$run_dir MUJOCO_GL=egl PYTHONUNBUFFERED=1
  (
    flock 9  # jobs on the same node set up one at a time
    if [ ! -d "$code" ]; then
      rm -rf "$code.tmp"
      git clone -q https://github.com/ankile/residual-offpolicy-rl.git "$code.tmp"
      git -C "$code.tmp" checkout -q --detach "$commit"
      git -C "$code.tmp" submodule update -q --init --depth 1
      mv "$code.tmp" "$code"
    fi
    cd "$code"
    uv sync -q
    # torchcodec needs the NPP libraries, which not every node has
    uv pip install -q --target "$LOCAL/npp" nvidia-npp-cu12
    dataset=$(grep -oP -- '--dataset \K\S+' "$launch")
    if [ ! -d "$HF_HOME/lerobot/$dataset" ] || [ -d "$HF_HOME/lerobot/${dataset}_v30" ]; then
      rm -rf "$HF_HOME/lerobot/$dataset" "$HF_HOME/lerobot/${dataset}_v30"
      uv run python -m lerobot.datasets.v30.convert_dataset_v21_to_v30 --repo-id="$dataset" --push-to-hub=false
      rm -rf "$HF_HOME/lerobot/${dataset}_old"
    fi
  ) 9> "$LOCAL/bc-setup.lock"
  export LD_LIBRARY_PATH=$LOCAL/npp/nvidia/npp/lib
  echo "setup finished $(date)"

  cd "$code"
  "./$launch"
  rsync -a "$run_dir"/bc_run_*/best "$output/"
  rm -rf "$run_dir"
  echo "finished $(date)"
}

# Read the whole script before running it, so that editing the file cannot affect running jobs.
main "$@"
exit

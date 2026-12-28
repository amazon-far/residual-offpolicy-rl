#!/usr/bin/env bash
# DEPRECATED: This script is no longer needed. Use `uv sync` from the repo root instead.
echo "WARNING: This script is deprecated. Run 'uv sync' from the repo root instead." >&2
set -euo pipefail

./resfit/lerobot/setup_lerobot.sh
./resfit/dexmg/setup_dexmg.sh

pip install wandb einops psutil

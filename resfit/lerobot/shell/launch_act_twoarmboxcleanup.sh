#!/usr/bin/env bash

# Launch ACT BC training for TwoArmBoxCleanup task from DexMimicGen
# This script uses the box cleanup dataset at ankile/dexmg-two-arm-box-cleanup

uv run python -m resfit.lerobot.scripts.train_bc_dexmg \
    --dataset ankile/dexmg-two-arm-box-cleanup \
    --policy act \
    --steps 100000 \
    --batch_size 128 \
    --wandb_project dexmg-box-clean-bc \
    --eval_env TwoArmBoxCleanup \
    --rollout_freq 5000 \
    --eval_video_key observation.images.frontview \
    --eval_render_size 224 \
    --eval_num_envs 16 \
    --eval_num_episodes 100 \
    --wandb_enable

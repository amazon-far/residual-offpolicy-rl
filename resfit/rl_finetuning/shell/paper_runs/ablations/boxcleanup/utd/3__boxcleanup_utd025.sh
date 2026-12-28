#!/usr/bin/env bash

uv run python -m resfit.rl_finetuning.scripts.train_residual_td3 \
    --config-name=residual_td3_box_clean_config \
    algo.total_timesteps=300_000 \
    algo.num_updates_per_iteration=1 \
    algo.update_every_n_steps=4 \
    agent.actor.action_scale=0.2 \
    agent.actor_lr=5e-6 \
    wandb.project=dexmg-box-clean-ablations \
    wandb.name=utd025 \
    wandb.notes=paper_runs/ablations/boxcleanup/3__boxcleanup_utd025 \
    wandb.group=utd025 \
    debug=false

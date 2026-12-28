#!/usr/bin/env bash

uv run python -m resfit.rl_finetuning.scripts.train_residual_td3 \
    --config-name=residual_td3_box_clean_config \
    algo.total_timesteps=300_000 \
    agent.actor.use_layer_norm=false \
    agent.critic.use_layer_norm=false \
    agent.actor.action_scale=0.2 \
    agent.actor_lr=5e-6 \
    wandb.project=dexmg-box-clean-ablations \
    wandb.name=nolayernorm-2 \
    wandb.notes=paper_runs/ablations/boxcleanup/6a_box_cleanup_nolayernorm_2 \
    wandb.group=nolayernorm \
    seed=2 \
    debug=false

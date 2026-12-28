#!/usr/bin/env bash

uv run python -m resfit.rl_finetuning.scripts.train_residual_td3 \
    --config-name=residual_td3_box_clean_config \
    algo.total_timesteps=300_000 \
    agent.actor.action_scale=0.2 \
    agent.actor_lr=5e-6 \
    agent.critic_target_tau=0.01 \
    wandb.project=dexmg-box-clean-ablations \
    wandb.name=baseline \
    wandb.notes=paper_runs/ablations/boxcleanup/1a_box_cleanup_baseline \
    wandb.group=baseline \
    debug=false

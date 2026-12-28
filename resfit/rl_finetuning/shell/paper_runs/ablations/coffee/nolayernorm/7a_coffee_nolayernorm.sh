#!/usr/bin/env bash

uv run python -m resfit.rl_finetuning.scripts.train_residual_td3 \
    --config-name=residual_td3_coffee_config \
    algo.prefetch_batches=4 \
    algo.n_step=5 \
    algo.gamma=0.995 \
    algo.learning_starts=10_000 \
    algo.critic_warmup_steps=10_000 \
    algo.num_updates_per_iteration=4 \
    algo.stddev_max=0.025 \
    algo.stddev_min=0.025 \
    algo.buffer_size=300_000 \
    agent.actor.use_layer_norm=false \
    agent.critic.use_layer_norm=false \
    agent.actor.action_scale=0.2 \
    agent.actor_lr=1e-6 \
    wandb.project=dexmg-coffee-ablations \
    wandb.name=nolayernorm \
    wandb.notes=paper_runs/ablations/coffee/nolayernorm/7a_coffee_nolayernorm \
    wandb.group=nolayernorm \
    debug=false

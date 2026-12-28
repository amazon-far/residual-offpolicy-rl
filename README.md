# ResFiT

This repository contains the official release of code for paper "Residual Off-Policy RL for Finetuning Behavior Cloning Policies".

Website: https://residual-offpolicy-rl.github.io/

Paper: https://arxiv.org/abs/2509.19301

## Getting Started

### Environment Setup

#### 1. Install uv (if not already installed)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

#### 2. Install dependencies and create virtual environment

```bash
git submodule update --init
uv sync
```

The submodules in `third_party/` are robosuite, DexMimicGen and MimicGen, which `uv sync` installs in editable mode.

There is no need to activate the environment: `uv run` uses it automatically. Run all commands from the repo root. The launch scripts already use `uv run`, e.g. `./resfit/lerobot/shell/launch_act_square.sh`.

**Note:** `torchcodec` uses the FFmpeg libraries on your system, which `uv` does not install. Install FFmpeg first if you don't have it (e.g. `sudo apt install ffmpeg` or `conda install -c conda-forge ffmpeg`).

**Note:** If your system has multiple CUDA toolkit versions, `torchcodec` may fail to find the right NPP libraries. Fix by setting:

```bash
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:$LD_LIBRARY_PATH
```

#### 3. Log into Hugging Face and wandb

Login to Hugging Face to access dataset and wandb for policy weights saving and loading:

```bash
uv run hf auth login
uv run wandb login
```

#### 4. Verify CUDA support

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```

#### 5. Convert the datasets

The datasets on Hugging Face are in LeRobot v2.1 format, and the LeRobot version used here only loads v3.0. Convert each dataset once before you train on it. This downloads the dataset and writes the converted copy to your local LeRobot cache:

```bash
uv run python -m lerobot.datasets.v30.convert_dataset_v21_to_v30 \
    --repo-id=ankile/dexmg-two-arm-coffee \
    --push-to-hub=false
```

## Launch training

### BC policy training

First we need to train the base BC policy. Taking TwoArmCoffee as an example:

```
uv run python -m resfit.lerobot.scripts.train_bc_dexmg \
    --dataset ankile/dexmg-two-arm-coffee \
    --policy act \
    --steps 200000 \
    --batch_size 256 \
    --wandb_project dexmg-bc \
    --eval_env TwoArmCoffee \
    --rollout_freq 5000 \
    --eval_video_key observation.images.frontview \
    --eval_render_size 224 \
    --eval_num_envs 16 \
    --eval_num_episodes 100 \
    --wandb_enable
```

When training is finished, pass the base policy to the residual RL run with `base_policy.pretrained_path=...`, or set it as `pretrained_path` in the task's config in [residual_td3.py](./resfit/rl_finetuning/config/residual_td3.py). It can be a W&B `project_name/run_id`, a Hugging Face Hub repo or a local directory. Only `Square` has a public default (`ankile/resfit-act-square`). `Can` points to a W&B run that isn't public, and the other tasks stop with an error until you set it.

### Residual RL training

Next we can train our residual RL policy:

```
uv run python -m resfit.rl_finetuning.scripts.train_residual_td3 \
    --config-name=residual_td3_coffee_config \
    base_policy.pretrained_path=dexmg-bc/YOUR_RUN_ID \
    algo.prefetch_batches=4 \
    algo.n_step=5 \
    algo.gamma=0.995 \
    algo.learning_starts=10_000 \
    algo.critic_warmup_steps=10_000 \
    algo.num_updates_per_iteration=4 \
    algo.stddev_max=0.025 \
    algo.stddev_min=0.025 \
    algo.buffer_size=300_000 \
    agent.actor.action_scale=0.2 \
    agent.actor_lr=1e-6 \
    wandb.project=dexmg-coffee \
    wandb.name=resfit \
    wandb.group=resfit \
    debug=false
```

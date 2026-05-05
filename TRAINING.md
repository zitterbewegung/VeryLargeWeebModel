# Training Walkthrough

This document describes one concrete training run from start to finish, using the repo's primary path:

`scripts/vlwm_cli.py train -> train.py -> dataset -> model -> loss -> validation -> checkpoints`

The example below uses the Tokyo PLATEAU + Gazebo config, which is the main synthetic training setup in this repository.

## The Command

Recommended:

```bash
python scripts/vlwm_cli.py train \
  --config config/finetune_tokyo.py \
  --work-dir out/tokyo_run
```

Direct equivalent:

```bash
python train.py \
  --config config/finetune_tokyo.py \
  --work-dir out/tokyo_run
```

The CLI is the safer entry point because it detects the machine, chooses a batch size, and enables AMP automatically when appropriate.

## Before You Start

You need:

- Python dependencies installed.
- A dataset at the `data_root` referenced by the config.
- Optional pretrained weights if the config points at `load_from`.

For a local `uv` setup:

```bash
uv sync --group full
```

For the CLI-managed path:

```bash
python scripts/vlwm_cli.py setup
python scripts/vlwm_cli.py download
```

## Step 1: The CLI Chooses Runtime Settings

[`scripts/vlwm_cli.py`](scripts/vlwm_cli.py) does three main things before handing off to `train.py`:

1. Detects GPU information with `nvidia-smi` when available.
2. Chooses a batch size and precision policy from the detected GPU tier.
3. Builds the `python train.py ...` command with the selected flags.

On a machine with a CUDA GPU, the CLI can add:

- `--batch-size N`
- `--amp`
- `--amp-dtype bfloat16` or `float16`

If you want to inspect what it would do without starting training:

```bash
python scripts/vlwm_cli.py train \
  --config config/finetune_tokyo.py \
  --work-dir out/tokyo_run \
  --dry-run
```

## Step 2: `train.py` Loads Config And Environment

[`train.py`](train.py) starts by:

1. Parsing CLI args through [`training/setup.py`](training/setup.py).
2. Choosing `cuda`, `mps`, or `cpu`.
3. Creating the work directory and its subdirectories:
   - `out/tokyo_run/checkpoints`
   - `out/tokyo_run/logs`
4. Loading the Python config file with `importlib`.

For this walkthrough, the config is [`config/finetune_tokyo.py`](config/finetune_tokyo.py). That file defines:

- `dataset_type = 'gazebo'`
- `data_root`
- `grid_size`
- `history_frames = 4`
- `future_frames = 6`
- optimizer defaults
- optional pretrained checkpoint paths

## Step 3: Data Validation Runs First

Unless you pass `--skip-validation`, `train.py` validates the dataset path before it builds a dataset object.

For the Tokyo config, this means:

- Confirming `data_root` exists.
- Confirming the dataset structure is usable.
- Refusing to continue if the required files are missing.

If pretrained weights are configured and `--from-scratch` is not used, the script also validates those checkpoints before loading them.

## Step 4: Dataset Construction

Because `dataset_type` is `gazebo`, `train.py` uses [`dataset/gazebo_occworld_dataset.py`](dataset/gazebo_occworld_dataset.py).

That loader:

1. Discovers session directories under `data_root`.
2. Builds sliding temporal windows of `history_frames + future_frames`.
3. Optionally filters static sequences.
4. Splits the result into train and validation subsets.
5. Returns tensors shaped like:

```text
history_occupancy: [B, T_h, X, Y, Z]
future_occupancy:  [B, T_f, X, Y, Z]
history_poses:     [B, T_h, 15]
future_poses:      [B, T_f, 15]
```

The current shared pose format is:

`position(3) + rotation_6d(6) + linear_vel(3) + angular_vel(3)`

Rotation helpers live in [`dataset/rotation_utils.py`](dataset/rotation_utils.py).

## Step 5: Model Selection

For the Tokyo config, the default path in `train.py` is the local simple model unless you explicitly select another mode.

The selection logic is:

- `--use-occworld`: try to import an external OccWorld checkout.
- `--model-type 6dof`: use [`models/occworld_6dof.py`](models/occworld_6dof.py).
- otherwise: use [`models/simple_occupancy.py`](models/simple_occupancy.py).

In a plain Tokyo run, you usually get [`models/simple_occupancy.py`](models/simple_occupancy.py).

If you train with UAVScenes or `nuscenes_6dof`, `train.py` auto-switches to 6DoF mode because those datasets require it.

## Step 6: Optional Checkpoint Loading

If the config defines `load_from`, or if you pass `--resume` / `--resume-from`, `train.py` loads weights before training.

Important behavior:

- It strips `module.` and `_orig_mod.` prefixes so checkpoints from `DataParallel` or `torch.compile` still load.
- It warns if many keys are missing or unexpected.
- If less than about half the model weights match, it prints a compatibility warning.

If you want a clean run with no pretrained weights:

```bash
python train.py \
  --config config/finetune_tokyo.py \
  --work-dir out/tokyo_run \
  --from-scratch
```

## Step 7: Optimizer, Scheduler, Loss, Logging

After the model is on device, `train.py` sets up:

- `AdamW`
- warmup + cosine LR schedule
- TensorBoard `SummaryWriter`
- optional W&B logging
- mixed precision if `--amp` is enabled

Loss selection depends on the model type:

- Simple model: [`losses/occupancy.py`](losses/occupancy.py) `OccupancyLoss`
- 6DoF model: `OccWorld6DoFLoss` from [`models/occworld_6dof.py`](models/occworld_6dof.py)

The occupancy loss is designed for extremely sparse voxel grids and combines:

- focal loss
- dice loss
- Lovasz loss
- mean-matching
- recall-oriented penalty

This is what keeps the model from collapsing to all-empty predictions.

## Step 8: The Training Loop

Each epoch runs through [`training/trainer.py`](training/trainer.py) and then [`training/validation.py`](training/validation.py).

### Training pass

For every batch:

1. Move occupancy and pose tensors to device.
2. Skip malformed or all-zero future-occupancy batches.
3. Run the forward pass.
4. Compute the loss.
5. Apply mixed precision and gradient scaling if enabled.
6. Clip gradients.
7. Step the optimizer.

The trainer also tracks debug information such as:

- occupancy rate
- prediction min / max / mean
- gradient norms
- collapse indicators

### Validation pass

After the epoch, validation computes:

- loss
- IoU
- precision
- recall
- F1
- per-timestep IoU when time is present
- pose errors when pose predictions are available

For Tokyo-style occupancy prediction, IoU is the main model-selection signal.

## Step 9: Checkpoints And Logs

At the end of each epoch:

- TensorBoard scalars are written to `out/tokyo_run/logs`
- periodic checkpoints are written to `out/tokyo_run/checkpoints/epoch_N.pth`
- the best model is written to `out/tokyo_run/checkpoints/best.pth`

The training loop also installs signal handlers. If the process receives `SIGTERM` or `SIGINT`, it tries to save:

- `out/tokyo_run/checkpoints/emergency.pth`

That behavior comes from [`training/checkpoint.py`](training/checkpoint.py).

## Step 10: What Success Looks Like

By the end of a healthy run you should have:

```text
out/tokyo_run/
├── checkpoints/
│   ├── epoch_1.pth
│   ├── epoch_2.pth
│   ├── ...
│   ├── best.pth
│   └── emergency.pth   # only if interrupted
└── logs/
    └── events.out.tfevents...
```

And the console should show:

- train loss per epoch
- validation loss
- IoU / precision / recall / F1
- pose errors when relevant
- checkpoint save messages

## Monitoring During The Run

Useful commands:

```bash
# GPU utilization
watch -n 1 nvidia-smi

# TensorBoard
tensorboard --logdir out/tokyo_run/logs --port 6006
```

If W&B is enabled and configured, `train.py` also logs metrics there. If W&B is installed but not logged in, the script may prompt for an API key unless you pass `--no-wandb`.

## Resuming The Same Run

Resume from the latest epoch checkpoint in the work dir:

```bash
python train.py \
  --config config/finetune_tokyo.py \
  --work-dir out/tokyo_run \
  --resume
```

Resume from a specific checkpoint:

```bash
python train.py \
  --config config/finetune_tokyo.py \
  --work-dir out/tokyo_run \
  --resume-from out/tokyo_run/checkpoints/epoch_10.pth
```

`train.py` restores:

- model weights
- optimizer state
- scheduler state
- the recorded best validation metrics when possible

## A Minimal Local Smoke Test

If you want to exercise the full training path without a real dataset, use the local test config:

```bash
python train.py \
  --config config/test_local.py \
  --work-dir out/test_local \
  --epochs 2 \
  --no-wandb
```

That is not a meaningful training run, but it is the fastest way to verify that the stack boots, iterates, validates, and writes checkpoints.

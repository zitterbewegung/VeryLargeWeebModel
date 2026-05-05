# AerialWorld (VeryLargeWeebModel)
https://sitch-tawny.vercel.app
Occupancy world models for urban aerial navigation. This repository trains voxel-based future occupancy predictors on simulated and real navigation data, with Tokyo PLATEAU + Gazebo as the main synthetic environment and UAVScenes / nuScenes / Mid-Air / TartanAir as supporting datasets.

**Paper:** [AerialWorld: Occupancy World Models for Urban Aerial Navigation](paper/main.tex)

## Quick Start

```bash
# Clone
git clone https://github.com/zitterbewegung/VeryLargeWeebModel.git
cd VeryLargeWeebModel

# Option A: uv (recommended)
uv sync
uv run python scripts/vlwm_cli.py setup
uv run python scripts/vlwm_cli.py download
uv run python scripts/vlwm_cli.py train

# Option B: manual
pip install -r requirements.txt
python train.py --config config/finetune_tokyo.py --work-dir out/tokyo_run
```

### uv dependency groups

```bash
# Base + dev tools
uv sync

# Full training environment
uv sync --group full

# Open3D-focused environment
uv sync --group open3d
```

## What This Repo Actually Runs

The intended entry point is [`scripts/vlwm_cli.py`](scripts/vlwm_cli.py). The CLI handles setup, downloads, sanity checks, deployment, and training command construction.

The real training orchestrator is [`train.py`](train.py). A typical run is:

`config -> dataset loader -> model -> loss -> training loop -> validation -> checkpoints`

Inside that path:

- [`config/`](config) selects dataset type, grid geometry, optimizer defaults, and data roots.
- [`dataset/`](dataset) converts each data source into a common sample format:
  `history_occupancy`, `future_occupancy`, `history_poses`, `future_poses`.
- [`models/`](models) contains the local model implementations.
- [`losses/`](losses) handles sparse occupancy supervision and anti-collapse behavior.
- [`training/`](training) contains argument parsing, checkpointing, epoch training, and validation helpers.

## Main Runtime Path

1. [`scripts/vlwm_cli.py`](scripts/vlwm_cli.py) detects the machine, chooses batch size / AMP settings, and launches [`train.py`](train.py).
2. [`train.py`](train.py) loads a Python config file and infers the dataset family.
3. The dataset loader builds temporal windows of history and future occupancy / pose tensors.
4. The model predicts future occupancy and, in 6DoF mode, future poses and optional auxiliary heads.
5. Validation computes IoU, precision, recall, F1, and pose metrics.
6. Checkpoints are written to `WORK_DIR/checkpoints`, TensorBoard logs to `WORK_DIR/logs`.

## Models

This repo currently has two local model paths plus one optional external path:

- [`models/simple_occupancy.py`](models/simple_occupancy.py)
  - Smaller local baseline.
  - Predicts future occupancy and future poses.
- [`models/occworld_6dof.py`](models/occworld_6dof.py)
  - Main local model.
  - 3D occupancy encoder + pose encoder + temporal model + occupancy decoder.
  - Supports uncertainty, relocalization, place embeddings, and action-conditioned occupancy generation.
- External OccWorld import
  - [`train.py`](train.py) can optionally import an installed OccWorld checkout via `OCCWORLD_PATH`.

The current pose representation in code is 15D:

`xyz + rotation_6d + linear_vel + angular_vel`

Shared rotation helpers live in [`dataset/rotation_utils.py`](dataset/rotation_utils.py).

## Losses And Training Behavior

Occupancy prediction is extremely sparse, so the repo does not rely on plain BCE alone.

- [`losses/occupancy.py`](losses/occupancy.py) combines focal, dice, Lovasz, mean-matching, and recall-oriented terms.
- [`models/occworld_6dof.py`](models/occworld_6dof.py) defines the multi-head 6DoF loss with additional anti-collapse regularization for poses, uncertainty, relocalization, and embeddings.
- [`training/trainer.py`](training/trainer.py) contains the actual epoch loop, mixed precision handling, gradient accumulation, debug logging, and skipped-batch logic.

## Datasets

| Dataset | Loader | Domain | Notes |
|---------|--------|--------|-------|
| Tokyo PLATEAU + Gazebo | [`dataset/gazebo_occworld_dataset.py`](dataset/gazebo_occworld_dataset.py) | Synthetic | Primary project dataset |
| UAVScenes | [`dataset/uavscenes_dataset.py`](dataset/uavscenes_dataset.py) | Real aerial | Real 6DoF UAV data |
| nuScenes | [`dataset/nuscenes_occworld_dataset.py`](dataset/nuscenes_occworld_dataset.py) | Real ground | Ground-vehicle baseline |
| nuScenes 6DoF | [`dataset/nuscenes_6dof_dataset.py`](dataset/nuscenes_6dof_dataset.py) | Augmented real ground | Ground data with aerial-style augmentation |
| Mid-Air | [`dataset/midair_dataset.py`](dataset/midair_dataset.py) | Synthetic aerial | Depth-to-occupancy |
| TartanAir | [`dataset/tartanair_dataset.py`](dataset/tartanair_dataset.py) | Synthetic aerial | Depth-to-occupancy |

All loaders try to return the same training-facing structure so `train.py` can switch datasets with minimal branching.

## Codebase Map

```text
VeryLargeWeebModel/
├── train.py                 # Main training entry point
├── scripts/vlwm_cli.py      # Recommended CLI wrapper
├── TRAINING.md              # Single training run walkthrough
├── config/                  # Dataset and training configs
├── dataset/                 # Dataset loaders and pose utilities
├── models/                  # Local model implementations
├── losses/                  # Occupancy losses
├── training/                # Setup, loop, validation, checkpoints
├── tests/                   # Regression and integration tests
├── docs/                    # Architecture and deployment notes
├── examples/                # Focused usage demos
└── paper/                   # LaTeX paper source
```

## What To Read First

1. [`TRAINING.md`](TRAINING.md) for one end-to-end training run.
2. [`scripts/vlwm_cli.py`](scripts/vlwm_cli.py) for the operational entry point.
3. [`train.py`](train.py) for the actual control flow.
4. The dataset loader you care about under [`dataset/`](dataset).
5. [`models/occworld_6dof.py`](models/occworld_6dof.py) and [`losses/occupancy.py`](losses/occupancy.py).

## Documentation

| Document | Description |
|----------|-------------|
| [TRAINING.md](TRAINING.md) | Single training run walkthrough |
| [docs/architecture_blueprint.md](docs/architecture_blueprint.md) | System architecture and design notes |
| [docs/vastai_deployment.md](docs/vastai_deployment.md) | Vast.ai deployment |
| [docs/lambda_cloud_deployment.md](docs/lambda_cloud_deployment.md) | Lambda Cloud deployment |
| [docs/optimization_and_debugging.md](docs/optimization_and_debugging.md) | Performance tuning and debugging |
| [TRAINING_LOG.md](TRAINING_LOG.md) | Development notes and bug log |
| [ATTRIBUTION.md](ATTRIBUTION.md) | Data licensing and citations |

## Repository Boundary

The former knot-search utilities are no longer part of this repo. They live as a sibling project at:

`/Users/r2q2/Projects/knot_counterexamples`

This repository now focuses on the occupancy world model and training stack.

## Tests

```bash
uv run python -m pytest tests/ -v --tb=short
```

## Citation

```bibtex
@article{aerialworld2025,
  title={AerialWorld: Occupancy World Models for Urban Aerial Navigation},
  author={Anonymous},
  journal={arXiv preprint},
  year={2025},
  url={https://github.com/zitterbewegung/VeryLargeWeebModel}
}
```

## License

MIT License. See [ATTRIBUTION.md](ATTRIBUTION.md) for data source licenses.

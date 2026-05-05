"""Training environment setup, config loading, and argument parsing."""

import os
import argparse
from pathlib import Path

import torch


def parse_args():
    parser = argparse.ArgumentParser(description='OccWorld Training for Tokyo Gazebo')

    # Config
    parser.add_argument('--config', '--py-config', type=str,
                        default='config/finetune_tokyo.py',
                        help='Path to config file')
    parser.add_argument('--work-dir', type=str, default='out/occworld_tokyo',
                        help='Directory to save outputs')

    # Training
    parser.add_argument('--resume', action='store_true',
                        help='Resume from latest checkpoint')
    parser.add_argument('--resume-from', type=str, default=None,
                        help='Resume from specific checkpoint')
    parser.add_argument('--from-scratch', action='store_true',
                        help='Train from scratch (no pretrained weights)')

    # Hardware
    parser.add_argument('--gpu-ids', type=str, default='0',
                        help='GPU IDs to use (comma-separated)')
    parser.add_argument('--cpu', action='store_true',
                        help='Force CPU mode (useful when MPS/CUDA ops are unsupported)')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')

    # Overrides
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Override batch size')
    parser.add_argument('--lr', type=float, default=None,
                        help='Override learning rate')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Override max epochs')
    parser.add_argument('--uncertainty-weight', type=float, default=None,
                        help='Override 6DoF uncertainty loss weight (e.g., 0.05)')
    parser.add_argument('--occ-threshold', type=float, default=0.3,
                        help='Occupancy prediction threshold for IoU/recall metrics (default: 0.3)')

    # Mode
    parser.add_argument('--eval-only', action='store_true',
                        help='Run evaluation only')
    parser.add_argument('--use-occworld', action='store_true',
                        help='Use OccWorld library if installed')

    # Model type
    parser.add_argument('--model-type', type=str, default='simple',
                        choices=['simple', '6dof'],
                        help='Model type: simple (occupancy only) or 6dof (full 6DoF prediction)')
    transformer_group = parser.add_mutually_exclusive_group()
    transformer_group.add_argument('--use-transformer', dest='use_transformer', action='store_true',
                                   help='Use Transformer instead of LSTM for temporal modeling (6dof only)')
    transformer_group.add_argument('--no-use-transformer', dest='use_transformer', action='store_false',
                                   help='Force LSTM temporal modeling (overrides config use_transformer)')
    parser.set_defaults(use_transformer=None)

    # Performance optimizations
    parser.add_argument('--amp', action='store_true',
                        help='Enable automatic mixed precision (FP16/BF16) - much faster on A100')
    parser.add_argument('--amp-dtype', type=str, default=None, choices=['float16', 'bfloat16'],
                        help='AMP dtype (float16 or bfloat16). Auto-detected if not set.')
    parser.add_argument('--compile', action='store_true',
                        help='Use torch.compile() for faster training (PyTorch 2.0+)')
    parser.add_argument('--num-workers', type=int, default=1,
                        help='Data loading workers (default: 1, increase for faster loading)')
    parser.add_argument('--debug-freq', type=int, default=500,
                        help='Debug print frequency (default: 500, higher = faster)')
    parser.add_argument('--save-freq', type=int, default=1,
                        help='Checkpoint save frequency in epochs (default: 1 = every epoch)')
    parser.add_argument('--grad-accum', type=int, default=1,
                        help='Gradient accumulation steps (default: 1 = no accumulation)')
    parser.add_argument('--max-keep-ckpts', type=int, default=5,
                        help='Max checkpoints to keep (default: 5, -1 = keep all)')
    parser.add_argument('--warmup-epochs', type=int, default=5,
                        help='LR warmup epochs (default: 5)')
    parser.add_argument('--strict-load', action='store_true',
                        help='Use strict=True when loading checkpoint weights (fail on any mismatch)')

    # Weights & Biases
    parser.add_argument('--wandb', action='store_true', default=True,
                        help='Enable Weights & Biases logging (default: on)')
    parser.add_argument('--no-wandb', action='store_true',
                        help='Disable Weights & Biases logging')
    parser.add_argument('--wandb-project', type=str, default='aerialworld',
                        help='W&B project name (default: aerialworld)')
    parser.add_argument('--wandb-entity', type=str, default=None,
                        help='W&B entity (team/username)')
    parser.add_argument('--wandb-run-name', type=str, default=None,
                        help='W&B run name (auto-generated if not provided)')
    parser.add_argument('--wandb-tags', type=str, nargs='+', default=[],
                        help='W&B tags for the run')

    # Data validation
    parser.add_argument('--skip-validation', action='store_true',
                        help='Skip data and model validation (use with caution)')
    parser.add_argument('--interval', type=int, default=None,
                        help='UAVScenes interval (1=full, 5=keyframes)')
    parser.add_argument('--no-auto-download', action='store_true',
                        help='Disable auto-download from S3 for missing data/models')

    return parser.parse_args()


def load_config(config_path):
    """Load configuration from Python file."""
    import importlib.util

    config_path = Path(config_path).absolute()
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    spec = importlib.util.spec_from_file_location("config", config_path)
    config = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config)

    return config


def setup_environment(args):
    """Setup training environment."""
    # Set random seeds
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # Setup GPU/MPS
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu_ids
    if args.cpu:
        device = torch.device('cpu')
    elif torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')

    # Create work directory
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / 'checkpoints').mkdir(exist_ok=True)
    (work_dir / 'logs').mkdir(exist_ok=True)

    return device, work_dir


def try_import_occworld():
    """Try to import OccWorld library."""
    try:
        # Try importing from installed OccWorld (configurable via OCCWORLD_PATH env var)
        occworld_path = os.environ.get('OCCWORLD_PATH', os.path.expanduser('~/OccWorld'))
        # Use importlib to avoid shadowing by our local 'models' package
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "occworld_models", os.path.join(occworld_path, "models", "__init__.py"))
        if spec is None or spec.loader is None:
            raise ImportError("OccWorld models package not found")
        occworld_models = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(occworld_models)
        TransVQVAE = getattr(occworld_models, 'TransVQVAE')
        print(f"Using OccWorld library from {occworld_path}")
        return True, TransVQVAE
    except (ImportError, FileNotFoundError, AttributeError, OSError):
        print("OccWorld library not found, using standalone mode")
        return False, None

#!/usr/bin/env python3
"""
OccWorld Training Script for Tokyo Gazebo Dataset

This script provides a training interface for OccWorld models using
data generated from Gazebo simulation.

It can either:
1. Use an existing OccWorld installation (if available)
2. Run standalone training with our custom dataset

Usage:
    # Fine-tune on Tokyo Gazebo data
    python train.py --config config/finetune_tokyo.py --work-dir out/occworld_tokyo

    # Train from scratch
    python train.py --config config/finetune_tokyo.py --work-dir out/occworld_tokyo --from-scratch

    # Resume training
    python train.py --config config/finetune_tokyo.py --work-dir out/occworld_tokyo --resume

Requirements:
    - PyTorch >= 1.9
    - mmcv-full
    - OccWorld dependencies (or standalone mode)
"""

import os
import sys
import signal
import contextlib
import time
from datetime import datetime
from pathlib import Path
from multiprocessing import cpu_count

# Disable OpenCV threading (must be before cv2 import)
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
os.environ['OPENCV_THREAD_COUNT'] = '0'

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

# Optional wandb integration
try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))

# Import our custom datasets
from dataset.gazebo_occworld_dataset import (
    GazeboOccWorldDataset,
    DatasetConfig,
    collate_fn,
    create_dataloader,
)

# Import 6DoF model
from models import (
    OccWorld6DoF,
    OccWorld6DoFConfig,
    OccWorld6DoFLoss,
    count_parameters,
)

# Try to import nuScenes dataset
try:
    from dataset.nuscenes_occworld_dataset import (
        NuScenesOccWorldDataset,
        NuScenesConfig,
        collate_fn as nuscenes_collate_fn,
    )
    HAS_NUSCENES = True
except ImportError:
    HAS_NUSCENES = False

# Try to import nuScenes 6DoF dataset (with geometric augmentation)
try:
    from dataset.nuscenes_6dof_dataset import (
        NuScenes6DoFDataset,
        NuScenes6DoFConfig,
        collate_fn as nuscenes_6dof_collate_fn,
    )
    HAS_NUSCENES_6DOF = True
except ImportError:
    HAS_NUSCENES_6DOF = False

# Try to import UAVScenes dataset (real aerial 6DoF data)
try:
    from dataset.uavscenes_dataset import (
        UAVScenesDataset,
        UAVScenesConfig,
        collate_fn as uavscenes_collate_fn,
    )
    HAS_UAVSCENES = True
except ImportError:
    HAS_UAVSCENES = False


# =============================================================================
# Extracted modules — canonical imports
# =============================================================================
from losses.occupancy import FocalLoss, LovaszBinaryLoss, OccupancyLoss
from models.simple_occupancy import SimpleOccupancyModel
from training.checkpoint import TrainingState, cleanup_old_checkpoints
from training.data_validation import (
    validate_data,
    validate_pretrained_models,
    _download_dataset_from_s3,
    _download_uavscenes_from_hf,
    _validate_gazebo_data,
    _validate_nuscenes_data,
    _validate_uavscenes_data,
    S3_BUCKET,
    S3_REGION,
    UAVSCENES_HF_REPO,
    PRETRAINED_MODELS,
)
from training.setup import parse_args, load_config, setup_environment, try_import_occworld
from training.trainer import train_epoch, build_6dof_targets
from training.validation import validate


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()

    print("=" * 60)
    print("OccWorld Training")
    print("=" * 60)

    # Setup
    device, work_dir = setup_environment(args)
    print(f"Device: {device}")
    print(f"Work directory: {work_dir}")

    # Load config
    print(f"Loading config: {args.config}")
    config = load_config(args.config)

    # Try to use OccWorld library
    use_occworld, OccWorldModel = try_import_occworld()

    if args.use_occworld and not use_occworld:
        print("ERROR: --use-occworld specified but OccWorld library not found")
        print("Install OccWorld: git clone https://github.com/wzzheng/OccWorld.git <path>")
        print("Then set OCCWORLD_PATH environment variable, or install to ~/OccWorld (default)")
        sys.exit(1)

    # Create dataset
    print("Creating dataset...")
    data_root = getattr(config, 'data_root', 'data/tokyo_gazebo')

    # Detect dataset type from config
    dataset_type = getattr(config, 'dataset_type', None)
    if dataset_type is None:
        # Auto-detect from config path or data_root
        if 'uavscenes' in str(args.config).lower():
            dataset_type = 'uavscenes'
        elif 'nuscenes_6dof' in str(args.config).lower():
            dataset_type = 'nuscenes_6dof'
        elif 'nuscenes' in str(args.config).lower() or 'nuscenes' in str(data_root).lower():
            dataset_type = 'nuscenes'
        else:
            dataset_type = 'gazebo'

    print(f"Dataset type: {dataset_type}")

    # Auto-detect 6DoF model for aerial/6DoF datasets
    SIXDOF_DATASETS = ['uavscenes', 'nuscenes_6dof']
    if dataset_type in SIXDOF_DATASETS and args.model_type != '6dof':
        print(f"\n[AUTO-DETECT] Dataset '{dataset_type}' requires 6DoF model.")
        print(f"              Switching from --model-type '{args.model_type}' to '6dof'")
        args.model_type = '6dof'

    # Re-validate incompatible flag combinations AFTER auto-detection mutates model_type.
    if args.use_occworld and args.model_type == '6dof':
        print("ERROR: --use-occworld and --model-type 6dof are incompatible.")
        print("  External OccWorld produces occupancy-only outputs,")
        print("  but 6DoF mode requires pose predictions (future_poses, global_pose).")
        if dataset_type in SIXDOF_DATASETS:
            print(f"  Dataset '{dataset_type}' enforces 6DoF mode, so remove --use-occworld.")
        else:
            print("  Use --model-type simple with --use-occworld, or remove --use-occworld for 6dof.")
        sys.exit(1)

    # Validate data before creating dataset
    if not args.skip_validation:
        auto_download = not args.no_auto_download
        uav_interval = args.interval or 5
        if not validate_data(data_root, dataset_type, auto_download=auto_download, interval=uav_interval):
            print("\n" + "=" * 60)
            print("DATA VALIDATION FAILED")
            print("=" * 60)
            print("Training cannot proceed without valid data.")
            print("\nTo download data manually:")
            if dataset_type == 'uavscenes':
                print("  pip install huggingface_hub")
                print("  python -c \"from huggingface_hub import snapshot_download; "
                      f"snapshot_download('{UAVSCENES_HF_REPO}', repo_type='dataset', local_dir='{data_root}')\"")
                print("  # Or via S3:")
            print(f"  aws s3 sync s3://{S3_BUCKET}/ . --region {S3_REGION}")
            print("\nOr run the download script:")
            print("  python scripts/download_pretrained.py --all")
            print("\nTo skip validation (use with caution):")
            print("  python train.py --skip-validation ...")
            print("=" * 60)
            sys.exit(1)
    else:
        print("[WARN] Skipping data validation (--skip-validation)")

    if dataset_type == 'uavscenes':
        # UAVScenes - Real aerial 6DoF data from UAV platform
        if not HAS_UAVSCENES:
            raise ImportError(
                "UAVScenes dataset requested but uavscenes_dataset.py not found.\n"
                "Install: pip install pyquaternion open3d"
            )

        ds_cfg = getattr(config, 'dataset_config', {})

        uavscenes_cfg = UAVScenesConfig(
            scenes=ds_cfg.get('scenes', ['AMtown', 'AMvalley', 'HKairport', 'HKisland']),
            interval=args.interval or ds_cfg.get('interval', 5),
            history_frames=getattr(config, 'history_frames', 4),
            future_frames=getattr(config, 'future_frames', 6),
            frame_skip=ds_cfg.get('frame_skip', 1),
            point_cloud_range=tuple(getattr(config, 'point_cloud_range', (-40, -40, -10, 40, 40, 50))),
            voxel_size=tuple(getattr(config, 'voxel_size', (0.4, 0.4, 0.5))),
            ego_frame=ds_cfg.get('ego_frame', False),
            fallback_to_lidar_center=ds_cfg.get('fallback_to_lidar_center', True),
            min_in_range_ratio=ds_cfg.get('min_in_range_ratio', 0.01),
            normalize_pose_to_first_frame=ds_cfg.get('normalize_pose_to_first_frame', True),
            pose_dim=ds_cfg.get('pose_dim', 15),
            base_frame_interval=ds_cfg.get('base_frame_interval', 0.1),
            max_linear_velocity=ds_cfg.get('max_linear_velocity', 20.0),
            max_angular_velocity=ds_cfg.get('max_angular_velocity', 6.28),
            max_points=ds_cfg.get('max_points', 100000),
            use_intensity=ds_cfg.get('use_intensity', True),
            use_semantic_labels=ds_cfg.get('use_semantic_labels', False),
            val_ratio=ds_cfg.get('val_ratio', 0.1),
            test_ratio=ds_cfg.get('test_ratio', 0.1),
            split='train',
        )
        train_dataset = UAVScenesDataset(data_root, uavscenes_cfg)

        val_uavscenes_cfg = UAVScenesConfig(
            scenes=uavscenes_cfg.scenes,
            interval=uavscenes_cfg.interval,
            history_frames=uavscenes_cfg.history_frames,
            future_frames=uavscenes_cfg.future_frames,
            frame_skip=uavscenes_cfg.frame_skip,
            point_cloud_range=uavscenes_cfg.point_cloud_range,
            voxel_size=uavscenes_cfg.voxel_size,
            ego_frame=uavscenes_cfg.ego_frame,
            fallback_to_lidar_center=uavscenes_cfg.fallback_to_lidar_center,
            min_in_range_ratio=uavscenes_cfg.min_in_range_ratio,
            normalize_pose_to_first_frame=uavscenes_cfg.normalize_pose_to_first_frame,
            pose_dim=uavscenes_cfg.pose_dim,
            base_frame_interval=uavscenes_cfg.base_frame_interval,
            max_linear_velocity=uavscenes_cfg.max_linear_velocity,
            max_angular_velocity=uavscenes_cfg.max_angular_velocity,
            max_points=uavscenes_cfg.max_points,
            use_intensity=uavscenes_cfg.use_intensity,
            use_semantic_labels=uavscenes_cfg.use_semantic_labels,
            val_ratio=uavscenes_cfg.val_ratio,
            test_ratio=uavscenes_cfg.test_ratio,
            split='val',
        )
        val_dataset = UAVScenesDataset(data_root, val_uavscenes_cfg)
        dataset_collate_fn = uavscenes_collate_fn

        print(f"UAVScenes scenes: {uavscenes_cfg.scenes}")

    elif dataset_type == 'nuscenes_6dof':
        # nuScenes with 6DoF augmentation (for aerial world model training)
        if not HAS_NUSCENES_6DOF:
            raise ImportError(
                "nuScenes 6DoF dataset requested but nuscenes_6dof_dataset.py not found.\n"
                "Install: pip install nuscenes-devkit pyquaternion"
            )

        # Get config from file or use defaults
        ds_cfg = getattr(config, 'dataset_config', {})

        nuscenes_6dof_cfg = NuScenes6DoFConfig(
            version=ds_cfg.get('version', 'v1.0-mini'),
            history_frames=getattr(config, 'history_frames', 4),
            future_frames=getattr(config, 'future_frames', 6),
            frame_skip=ds_cfg.get('frame_skip', 1),
            point_cloud_range=tuple(getattr(config, 'point_cloud_range', (-40, -40, -1, 40, 40, 5.4))),
            voxel_size=tuple(getattr(config, 'voxel_size', (0.4, 0.4, 0.4))),
            # 6DoF augmentation settings
            augment_6dof=ds_cfg.get('augment_6dof', True),
            max_pitch_deg=ds_cfg.get('max_pitch_deg', 30.0),
            max_roll_deg=ds_cfg.get('max_roll_deg', 45.0),
            max_yaw_deg=ds_cfg.get('max_yaw_deg', 180.0),
            altitude_shift_range=ds_cfg.get('altitude_shift_range', (-2.0, 10.0)),
            consistent_augmentation=ds_cfg.get('consistent_augmentation', True),
            augmentation_prob=ds_cfg.get('augmentation_prob', 0.8),
            split='train',
        )
        train_dataset = NuScenes6DoFDataset(data_root, nuscenes_6dof_cfg)

        # Validation: no augmentation for fair evaluation
        val_6dof_cfg = NuScenes6DoFConfig(
            version=nuscenes_6dof_cfg.version,
            history_frames=nuscenes_6dof_cfg.history_frames,
            future_frames=nuscenes_6dof_cfg.future_frames,
            frame_skip=nuscenes_6dof_cfg.frame_skip,
            point_cloud_range=nuscenes_6dof_cfg.point_cloud_range,
            voxel_size=nuscenes_6dof_cfg.voxel_size,
            augment_6dof=False,  # No augmentation for validation
            split='val',
        )
        val_dataset = NuScenes6DoFDataset(data_root, val_6dof_cfg)
        dataset_collate_fn = nuscenes_6dof_collate_fn

        print(f"6DoF augmentation: pitch=±{nuscenes_6dof_cfg.max_pitch_deg}°, "
              f"roll=±{nuscenes_6dof_cfg.max_roll_deg}°")

    elif dataset_type == 'nuscenes':
        if not HAS_NUSCENES:
            raise ImportError("nuScenes dataset requested but nuscenes_occworld_dataset.py not found. "
                            "Run ./scripts/setup_training_data.sh --nuscenes first.")

        # Create nuScenes dataset
        nuscenes_cfg = NuScenesConfig(
            version=getattr(config, 'dataset_config', {}).get('version', 'v1.0-mini'),
            history_frames=getattr(config, 'history_frames', 4),
            future_frames=getattr(config, 'future_frames', 6),
            point_cloud_range=tuple(getattr(config, 'point_cloud_range', (-40, -40, -1, 40, 40, 5.4))),
            voxel_size=tuple(getattr(config, 'voxel_size', (0.4, 0.4, 0.4))),
            split='train',
        )
        train_dataset = NuScenesOccWorldDataset(data_root, nuscenes_cfg)

        val_nuscenes_cfg = NuScenesConfig(
            version=nuscenes_cfg.version,
            history_frames=nuscenes_cfg.history_frames,
            future_frames=nuscenes_cfg.future_frames,
            point_cloud_range=nuscenes_cfg.point_cloud_range,
            voxel_size=nuscenes_cfg.voxel_size,
            split='val',
        )
        val_dataset = NuScenesOccWorldDataset(data_root, val_nuscenes_cfg)
        dataset_collate_fn = nuscenes_collate_fn
    else:
        # Create Gazebo dataset
        ds_config = getattr(config, 'dataset_config', {})
        dataset_cfg = DatasetConfig(
            history_frames=getattr(config, 'history_frames', 4),
            future_frames=getattr(config, 'future_frames', 6),
            frame_skip=getattr(config, 'frame_skip', 1),
            agent_type=ds_config.get('agent_type', 'both'),
            split='train',
            val_ratio=ds_config.get('val_ratio', 0.1),
            test_ratio=ds_config.get('test_ratio', 0.1),
            exclude_dummy_sessions=ds_config.get('exclude_dummy_sessions', True),
            point_cloud_range=getattr(config, 'point_cloud_range', (-40, -40, -2, 40, 40, 150)),
            voxel_size=getattr(config, 'voxel_size', (0.4, 0.4, 1.25)),
            # Training loop only uses occupancy + poses — skip images/lidar I/O
            load_images=ds_config.get('load_images', False),
            load_lidar=ds_config.get('load_lidar', False),
        )

        train_dataset = GazeboOccWorldDataset(data_root, dataset_cfg)

        # Check for empty dataset and provide diagnostic help
        if len(train_dataset) == 0:
            print("\n" + "="*70)
            print("ERROR: No training samples found!")
            print("="*70)
            print(f"\nData root: {data_root}")
            print(f"Absolute path: {os.path.abspath(data_root)}")

            if not os.path.exists(data_root):
                print(f"\n[PROBLEM] Directory does not exist: {data_root}")
                print("\n[FIX] Create the data directory and add training data:")
                print(f"  mkdir -p {data_root}")
            else:
                # Check what's in the directory
                contents = os.listdir(data_root)
                print(f"\nDirectory contents ({len(contents)} items):")
                for item in contents[:10]:
                    item_path = os.path.join(data_root, item)
                    if os.path.isdir(item_path):
                        subdirs = os.listdir(item_path) if os.path.isdir(item_path) else []
                        print(f"  {item}/ -> {subdirs[:5]}{'...' if len(subdirs) > 5 else ''}")
                    else:
                        print(f"  {item}")
                if len(contents) > 10:
                    print(f"  ... and {len(contents) - 10} more")

                print("\n[REQUIRED] Each session directory must have these subdirectories:")
                print("  session_name/")
                print("  ├── images/      (camera images)")
                print("  ├── lidar/       (point cloud .npy files)")
                print("  ├── poses/       (pose .json files)")
                print("  └── occupancy/   (occupancy .npz files)")

                print("\n[POSSIBLE FIXES]")
                print("  1. Check that data was downloaded/generated correctly")
                print("  2. Verify the data_root path in your config file")
                print("  3. If data exists but is being filtered, try adding to config:")
                print("     dataset_config = {'filter_static': False}")
                if dataset_cfg.exclude_dummy_sessions:
                    print("  4. Dummy sessions are excluded - check if all sessions have 'dummy' in name")

            print("\n" + "="*70)
            sys.exit(1)

        val_cfg = DatasetConfig(**vars(dataset_cfg))
        val_cfg.split = 'val'
        val_dataset = GazeboOccWorldDataset(data_root, val_cfg)

        # Warn if validation set is empty (not fatal, but noteworthy)
        if len(val_dataset) == 0:
            print("\nWARNING: Validation dataset is empty. Training will continue without validation.")
            print("This may happen if val_ratio is too small or all data went to training split.\n")

        dataset_collate_fn = collate_fn

    # Create dataloaders
    batch_size = args.batch_size or getattr(config, 'data', {}).get('samples_per_gpu', 1)

    # Data loading workers - use --num-workers to control (default: 4)
    num_workers = args.num_workers
    pin_memory = num_workers > 0 and torch.cuda.is_available()
    print(f"Using {num_workers} data loading workers, pin_memory={pin_memory}")

    # Limit PyTorch threads when using multiprocessing workers
    if num_workers > 0:
        torch.set_num_threads(2)
        try:
            torch.set_num_interop_threads(2)
        except RuntimeError:
            pass  # Inter-op thread pool already initialized
    else:
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass  # Inter-op thread pool already initialized

    # Validate dataset has samples before creating DataLoader
    if len(train_dataset) == 0:
        raise ValueError(
            f"Training dataset has 0 samples!\n"
            f"  Dataset type: {dataset_type}\n"
            f"  Data root: {data_root}\n"
            f"Please verify:\n"
            f"  1. Data exists at the specified path\n"
            f"  2. Data follows the expected directory structure\n"
            f"  3. LiDAR files (*.txt, *.bin, *.pcd) exist in the scene folders"
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=dataset_collate_fn,
        pin_memory=pin_memory,
        drop_last=True,
        persistent_workers=num_workers > 0,
        prefetch_factor=2 if num_workers > 0 else None,
    )

    val_has_data = len(val_dataset) > 0
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers if val_has_data else 0,
        collate_fn=dataset_collate_fn,
        pin_memory=pin_memory and val_has_data,
        persistent_workers=num_workers > 0 and val_has_data,
        prefetch_factor=2 if num_workers > 0 and val_has_data else None,
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")

    # Print dataset info banner
    print("\n" + "=" * 60)
    print("DATASET CONFIGURATION")
    print("=" * 60)
    dataset_descriptions = {
        'uavscenes': 'UAVScenes - Real aerial UAV data (LiDAR + Camera, 6DoF poses)',
        'nuscenes': 'nuScenes - Real autonomous driving data',
        'nuscenes_6dof': 'nuScenes 6DoF - Driving data with geometric augmentation',
        'gazebo': 'Tokyo PLATEAU/Gazebo - Synthetic city simulation data',
    }
    print(f"  Dataset:      {dataset_type}")
    print(f"  Description:  {dataset_descriptions.get(dataset_type, 'Custom dataset')}")
    print(f"  Data root:    {data_root}")
    print(f"  Train samples: {len(train_dataset)}")
    print(f"  Val samples:   {len(val_dataset)}")
    print(f"  Batch size:    {batch_size}")
    print(f"  Grid size:     {getattr(config, 'grid_size', 'default')}")
    if dataset_type == 'uavscenes':
        print(f"  Scenes:       {getattr(config, 'dataset_config', {}).get('scenes', 'all')}")
    print("=" * 60 + "\n")

    # Create model
    print(f"Creating model (type: {args.model_type})...")
    use_transformer_effective = False
    if use_occworld and args.use_occworld:
        # Use OccWorld model
        model_cfg = getattr(config, 'model', {})
        model = OccWorldModel(**model_cfg)
        print(f"  [MODEL] Using external OccWorld (TransVQVAE) from {os.environ.get('OCCWORLD_PATH', '~/OccWorld')}")
    elif args.model_type == '6dof':
        # Use 6DoF model — read from config if available, else use defaults
        grid_size = tuple(getattr(config, 'grid_size', [200, 200, 121]))
        model_cfg = getattr(config, 'model', {})
        use_transformer_effective = (
            args.use_transformer
            if args.use_transformer is not None
            else model_cfg.get('use_transformer', False)
        )
        model_config = OccWorld6DoFConfig(
            grid_size=grid_size,
            history_frames=getattr(config, 'history_frames', 4),
            future_frames=getattr(config, 'future_frames', 6),
            use_transformer=use_transformer_effective,
            pose_dim=model_cfg.get('pose_dim', 15),
            encoder_channels=model_cfg.get('encoder_channels', (64, 128, 256)),
            num_transformer_layers=model_cfg.get('num_transformer_layers', 4),
            num_heads=model_cfg.get('num_heads', 8),
            transformer_dim=model_cfg.get('transformer_dim', 256),
            dropout=model_cfg.get('dropout', 0.1),
            uncertainty_dim=model_cfg.get('uncertainty_dim', 6),
            place_embedding_dim=model_cfg.get('place_embedding_dim', 256),
            enable_uncertainty=model_cfg.get('enable_uncertainty', True),
            enable_relocalization=model_cfg.get('enable_relocalization', True),
            enable_place_recognition=model_cfg.get('enable_place_recognition', True),
        )
        model = OccWorld6DoF(model_config)
        print(f"  6DoF Config: grid={grid_size}, transformer={use_transformer_effective}")
    else:
        # Use simple standalone model (occupancy only)
        model = SimpleOccupancyModel(config)

    model = model.to(device)

    # Wrap in DataParallel if multiple GPUs
    if torch.cuda.is_available() and torch.cuda.device_count() > 1:
        gpu_ids = [int(g) for g in args.gpu_ids.split(',') if g.strip()]
        if len(gpu_ids) > 1:
            model = nn.DataParallel(model, device_ids=gpu_ids)
            print(f"  Using DataParallel on GPUs: {gpu_ids}")

    # Load pretrained weights or resume checkpoint
    resume_checkpoint = None
    if not args.from_scratch:
        load_from = getattr(config, 'load_from', None)
        vqvae_ckpt = getattr(config, 'vqvae_ckpt', None)

        if args.resume_from:
            load_from = args.resume_from
            resume_checkpoint = load_from
        elif args.resume:
            # Find latest checkpoint
            ckpts = sorted((work_dir / 'checkpoints').glob('epoch_*.pth'))
            if ckpts:
                load_from = str(ckpts[-1])
                resume_checkpoint = load_from
            else:
                print("\n" + "!" * 60)
                print("WARNING: --resume requested but no checkpoints found in")
                print(f"  {work_dir / 'checkpoints'}")
                print("Training will start from scratch.")
                print("!" * 60 + "\n")

        # Validate pretrained models exist (auto-download from S3 if missing)
        if (load_from or vqvae_ckpt) and not args.skip_validation:
            auto_download = not args.no_auto_download
            if not validate_pretrained_models(load_from, vqvae_ckpt, auto_download=auto_download):
                print("\n" + "=" * 60)
                print("PRETRAINED MODEL VALIDATION FAILED")
                print("=" * 60)
                print("Training cannot proceed without required pretrained models.")
                print("\nOptions:")
                print("  1. Download models: python scripts/download_pretrained.py")
                print("  2. Train from scratch: python train.py --from-scratch ...")
                print("  3. Skip validation: python train.py --skip-validation ...")
                print("=" * 60)
                sys.exit(1)

        if load_from:
            if not os.path.exists(load_from):
                print("\n" + "!" * 60)
                print(f"WARNING: load_from path does not exist: {load_from}")
                print("Training will proceed WITHOUT pretrained weights.")
                print("!" * 60 + "\n")
            else:
                print(f"Loading weights from: {load_from}")
                checkpoint = torch.load(load_from, map_location=device)
                ckpt_sd = checkpoint.get('state_dict', checkpoint)
                # Strip DataParallel/torch.compile prefixes from checkpoint keys
                cleaned_sd = {}
                for k, v in ckpt_sd.items():
                    clean_k = k.replace('module.', '', 1).replace('_orig_mod.', '')
                    cleaned_sd[clean_k] = v
                ckpt_sd = cleaned_sd
                result = model.load_state_dict(ckpt_sd, strict=args.strict_load)
                # Warn about mismatched keys so partial loads don't go unnoticed
                if result.missing_keys:
                    print(f"  [WARN] Missing keys ({len(result.missing_keys)}): "
                          f"{result.missing_keys[:5]}{'...' if len(result.missing_keys) > 5 else ''}")
                if result.unexpected_keys:
                    print(f"  [WARN] Unexpected keys ({len(result.unexpected_keys)}): "
                          f"{result.unexpected_keys[:5]}{'...' if len(result.unexpected_keys) > 5 else ''}")
                model_key_count = len(dict(model.state_dict()))
                matched = model_key_count - len(result.missing_keys)
                loaded_pct = matched / max(model_key_count, 1)
                if loaded_pct < 0.5:
                    print(f"  [WARN] Only {loaded_pct*100:.0f}% of model weights loaded "
                          f"({matched}/{model_key_count} keys)! "
                          f"Check checkpoint compatibility.")
                else:
                    print(f"  Loaded {loaded_pct*100:.0f}% of model weights "
                          f"({matched}/{model_key_count} keys)")

    # Optional: Compile model for faster training (PyTorch 2.0+)
    if args.compile:
        if hasattr(torch, 'compile'):
            print("Compiling model with torch.compile()...")
            model = torch.compile(model)
            print("  Model compiled successfully")
        else:
            print("WARNING: --compile requires PyTorch 2.0+, skipping")

    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {num_params:,}")

    # Mixed precision scaler (for --amp)
    scaler = None
    amp_dtype = None
    if args.amp:
        if torch.cuda.is_available():
            # Determine AMP dtype
            if args.amp_dtype:
                amp_dtype = torch.bfloat16 if args.amp_dtype == 'bfloat16' else torch.float16
            elif torch.cuda.is_bf16_supported():
                amp_dtype = torch.bfloat16
            else:
                amp_dtype = torch.float16
            # GradScaler is not needed for bfloat16 (it has sufficient dynamic range)
            if amp_dtype == torch.float16:
                scaler = torch.cuda.amp.GradScaler()
            print(f"Mixed precision (AMP) enabled - using {amp_dtype}")
        else:
            print("WARNING: --amp requires CUDA, skipping")

    # Optimizer
    lr = args.lr or getattr(config, 'optimizer', {}).get('lr', 1e-4)
    weight_decay = getattr(config, 'optimizer', {}).get('weight_decay', 0.01)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Learning rate scheduler with warmup
    max_epochs = args.epochs or getattr(config, 'max_epochs', 50)
    warmup_epochs = min(args.warmup_epochs, max_epochs // 2)  # Don't warmup more than half
    cosine_scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)
    if warmup_epochs > 0:
        warmup_scheduler = optim.lr_scheduler.LinearLR(
            optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs
        )
        scheduler = optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs]
        )
        print(f"  LR warmup: {warmup_epochs} epochs (0.01x → 1.0x), then cosine decay")
    else:
        scheduler = cosine_scheduler

    # Loss function - depends on model type
    if args.model_type == '6dof':
        # 6DoF loss — read weights from config if available, else use defaults
        loss_cfg = getattr(config, 'loss', {})
        uncertainty_weight = (
            args.uncertainty_weight
            if args.uncertainty_weight is not None
            else loss_cfg.get('uncertainty_weight', 0.1)
        )
        criterion = OccWorld6DoFLoss(
            occ_weight=loss_cfg.get('occ_weight', 1.0),
            pose_weight=loss_cfg.get('pose_weight', 0.5),
            uncertainty_weight=uncertainty_weight,
            reloc_weight=loss_cfg.get('reloc_weight', 0.2),
            place_weight=loss_cfg.get('place_weight', 0.1),
            focal_alpha=loss_cfg.get('focal_alpha', 0.99),
            focal_gamma=loss_cfg.get('focal_gamma', 2.0),
            dynamic_alpha=loss_cfg.get('dynamic_alpha', True),
            dice_weight=loss_cfg.get('dice_weight', 1.0),
            mean_weight=loss_cfg.get('mean_weight', 10.0),
            lovasz_weight=loss_cfg.get('lovasz_weight', 1.0),
            recall_weight=loss_cfg.get('recall_weight', loss_cfg.get('pos_weight', 2.0)),
            pose_variance_weight=loss_cfg.get('pose_variance_weight', 1.0),
            min_pose_std=loss_cfg.get('min_pose_std', 0.01),
            uncertainty_min=loss_cfg.get('uncertainty_min', 0.001),
            uncertainty_max=loss_cfg.get('uncertainty_max', 10.0),
            triplet_margin=loss_cfg.get('triplet_margin', 0.2),
            consistency_weight=loss_cfg.get('consistency_weight', 0.5),
            seconds_per_step=loss_cfg.get('seconds_per_step', 0.5),
        )
        print("  Using OccWorld6DoFLoss with anti-collapse safeguards")
        if args.uncertainty_weight is not None:
            print(f"  CLI override: uncertainty_weight={uncertainty_weight}")
    else:
        # Simple occupancy loss - Focal + Dice + Mean-matching
        # focal_alpha=0.99 for ~1% occupancy, mean_weight=10 prevents all-zero collapse
        criterion = OccupancyLoss(
            focal_alpha=0.99,
            focal_gamma=2.0,
            dice_weight=1.0,
            mean_weight=10.0,
            temporal_decay=getattr(config, 'temporal_decay', 0.0),
        )

    # TensorBoard
    writer = SummaryWriter(log_dir=str(work_dir / 'logs'))

    if args.eval_only:
        is_6dof = args.model_type == '6dof'
        val_metrics = validate(model, val_loader, criterion, device, is_6dof,
                              point_cloud_range=getattr(config, 'point_cloud_range', None),
                              voxel_size_cfg=getattr(config, 'voxel_size', None))
        print(f"Eval-only: Val Loss = {val_metrics['loss']:.6f}")
        print(f"  IoU: {val_metrics.get('iou', 0):.4f}, "
              f"Precision: {val_metrics.get('precision', 0):.4f}, "
              f"Recall: {val_metrics.get('recall', 0):.4f}")
        if 'pos_error_m' in val_metrics:
            print(f"  Position Error: {val_metrics['pos_error_m']:.3f}m, "
                  f"Orientation Error: {val_metrics.get('orient_error_deg', 0):.2f}°")
        writer.close()
        return

    # Weights & Biases
    want_wandb = args.wandb and not args.no_wandb
    use_wandb = want_wandb and HAS_WANDB
    if want_wandb and not HAS_WANDB:
        print("WARNING: wandb not installed. Run: pip install wandb")

    if use_wandb:
        # Check if wandb is logged in, prompt for API key if not
        if not wandb.api.api_key:
            print("\n" + "=" * 60)
            print("Weights & Biases Login Required")
            print("=" * 60)
            print("Get your API key from: https://wandb.ai/authorize")
            print("")
            api_key = input("Enter your W&B API key (or press Enter to skip W&B): ").strip()
            if api_key:
                wandb.login(key=api_key)
                print("W&B login successful!")
            else:
                print("Skipping W&B logging.")
                use_wandb = False

    if use_wandb:
        wandb_config = {
            # Data
            'data_root': data_root,
            'dataset_type': dataset_type,
            'batch_size': batch_size,
            'history_frames': getattr(config, 'history_frames', 4),
            'future_frames': getattr(config, 'future_frames', 6),
            'grid_size': getattr(config, 'grid_size', [200, 200, 121]),
            'point_cloud_range': getattr(config, 'point_cloud_range', None),
            'voxel_size': getattr(config, 'voxel_size', None),
            # Model
            'model_type': 'OccWorld6DoF' if args.model_type == '6dof' else (
                'TransVQVAE' if (use_occworld and args.use_occworld) else 'SimpleOccupancyModel'
            ),
            'num_params': num_params,
            'use_transformer': use_transformer_effective if args.model_type == '6dof' else False,
            # Training
            'lr': lr,
            'weight_decay': weight_decay,
            'max_epochs': max_epochs,
            'optimizer': 'AdamW',
            'scheduler': 'CosineAnnealingLR',
            # Loss
            'loss_type': 'OccWorld6DoFLoss' if args.model_type == '6dof' else 'Focal+Dice+MeanMatch',
            'focal_alpha': 0.99,
            'focal_gamma': 2.0,
            'dice_weight': 1.0,
            'mean_weight': 10.0,
            # Hardware
            'device': str(device),
            'gpu_ids': args.gpu_ids,
        }

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        model_label = '6dof' if args.model_type == '6dof' else 'simple'
        run_name = args.wandb_run_name or f"{dataset_type}_{model_label}_{timestamp}"
        auto_tags = [dataset_type, model_label, timestamp[:8]]
        wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=run_name,
            config=wandb_config,
            tags=args.wandb_tags + auto_tags,
            dir=str(work_dir),
        )
        wandb.watch(model, log='gradients', log_freq=100)
        print(f"W&B run: {wandb.run.url}")

    # Resume optimizer/scheduler state if resuming from checkpoint
    start_epoch = 0
    best_val_loss = float('inf')
    best_iou = -1.0

    if resume_checkpoint and os.path.exists(resume_checkpoint):
        checkpoint = torch.load(resume_checkpoint, map_location=device)
        if 'epoch' in checkpoint:
            start_epoch = checkpoint['epoch']
            print(f"Resuming from epoch {start_epoch}")
        if 'optimizer' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer'])
            print("  Restored optimizer state")
        if 'scheduler' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler'])
            print("  Restored scheduler state")

        # Restore best_iou/best_val_loss from best.pth (not epoch checkpoint)
        # to avoid overwriting the true best model with a worse one after resume.
        best_path = work_dir / 'checkpoints' / 'best.pth'
        if best_path.exists():
            best_ckpt = torch.load(best_path, map_location='cpu')
            best_iou = best_ckpt.get('iou', -1.0)
            best_val_loss = best_ckpt.get('val_loss', float('inf'))
            print(f"  Restored best_iou={best_iou:.4f} from best.pth")
        else:
            if 'val_loss' in checkpoint:
                best_val_loss = checkpoint['val_loss']
            if 'iou' in checkpoint:
                best_iou = checkpoint['iou']
                print(f"  Restored best_iou={best_iou:.4f} (from epoch checkpoint, best.pth not found)")

    # Register signal handlers for graceful shutdown
    TrainingState.model = model
    TrainingState.optimizer = optimizer
    TrainingState.scheduler = scheduler
    TrainingState.work_dir = work_dir
    signal.signal(signal.SIGTERM, TrainingState.save_emergency_checkpoint)
    signal.signal(signal.SIGINT, TrainingState.save_emergency_checkpoint)

    # Training loop
    print("=" * 60)
    print(f"Starting training on [{dataset_type.upper()}] for {max_epochs} epochs (from epoch {start_epoch})")
    print("=" * 60)

    is_6dof = args.model_type == '6dof'

    for epoch in range(start_epoch, max_epochs):
        # Check for graceful shutdown
        if TrainingState.should_stop:
            print("  [STOP] Graceful shutdown requested, stopping training.")
            break
        epoch_start = time.time()

        # Update training state for signal handler
        TrainingState.epoch = epoch

        # Train
        # Read grad_clip from config (default: 10)
        grad_clip_norm = getattr(config, 'optimizer_config', {}).get('grad_clip', {}).get('max_norm', 10)
        train_loss = train_epoch(model, train_loader, optimizer, criterion,
                                  device, epoch, writer, use_wandb, is_6dof, dataset_type,
                                  scaler=scaler, debug_freq=args.debug_freq,
                                  amp_dtype=amp_dtype, grad_accum_steps=args.grad_accum,
                                  grad_clip_norm=grad_clip_norm)

        # Validate
        val_metrics = validate(model, val_loader, criterion, device, is_6dof,
                              occ_threshold=args.occ_threshold,
                              point_cloud_range=getattr(config, 'point_cloud_range', None),
                              voxel_size_cfg=getattr(config, 'voxel_size', None))
        val_loss = val_metrics['loss']

        # Update scheduler (skip if training failed to avoid incorrect LR decay)
        if train_loss != float('inf') and val_loss != float('inf'):
            scheduler.step()
            current_lr = scheduler.get_last_lr()[0]
        else:
            print(f"  [WARN] Skipping scheduler step (training or validation failed this epoch)")
            current_lr = optimizer.param_groups[0]['lr']

        # Log
        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch}/{max_epochs} - "
              f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
              f"LR: {current_lr:.6f}, Time: {epoch_time:.1f}s")
        print(f"  Val Metrics: IoU={val_metrics.get('iou', 0):.4f}, "
              f"Prec={val_metrics.get('precision', 0):.4f}, "
              f"Recall={val_metrics.get('recall', 0):.4f}, "
              f"F1={val_metrics.get('f1', 0):.4f}")
        if 'pos_error_m' in val_metrics:
            print(f"  Pose: pos_err={val_metrics['pos_error_m']:.3f}m, "
                  f"orient_err={val_metrics.get('orient_error_deg', 0):.2f}°")
        # Per-timestep IoU breakdown
        per_t_ious = {k: v for k, v in val_metrics.items() if k.startswith('iou_t')}
        if per_t_ious:
            iou_strs = [f"t{k[5:]}={v:.4f}" for k, v in sorted(per_t_ious.items())]
            print(f"  Per-timestep IoU: {', '.join(iou_strs)}")
        if 'temporal_consistency' in val_metrics:
            print(f"  Temporal consistency: {val_metrics['temporal_consistency']:.4f}")

        writer.add_scalar('Train/EpochLoss', train_loss, epoch)
        writer.add_scalar('Val/Loss', val_loss, epoch)
        writer.add_scalar('Val/IoU', val_metrics.get('iou', 0), epoch)
        writer.add_scalar('Val/Precision', val_metrics.get('precision', 0), epoch)
        writer.add_scalar('Val/Recall', val_metrics.get('recall', 0), epoch)
        for k, v in val_metrics.items():
            if k.startswith('iou_t'):
                writer.add_scalar(f'Val/{k}', v, epoch)
        if 'temporal_consistency' in val_metrics:
            writer.add_scalar('Val/TemporalConsistency', val_metrics['temporal_consistency'], epoch)
        writer.add_scalar('Train/LR', current_lr, epoch)

        # Weights & Biases epoch logging
        if use_wandb:
            epoch_log = {
                'epoch': epoch,
                'epoch/train_loss': train_loss,
                'epoch/val_loss': val_loss,
                'epoch/lr': current_lr,
                'epoch/time_seconds': epoch_time,
                'epoch/val_iou': val_metrics.get('iou', 0),
                'epoch/val_precision': val_metrics.get('precision', 0),
                'epoch/val_recall': val_metrics.get('recall', 0),
                'epoch/val_f1': val_metrics.get('f1', 0),
            }
            if 'pos_error_m' in val_metrics:
                epoch_log['epoch/val_pos_error_m'] = val_metrics['pos_error_m']
                epoch_log['epoch/val_orient_error_deg'] = val_metrics.get('orient_error_deg', 0)
            # Per-timestep IoU
            for k, v in val_metrics.items():
                if k.startswith('iou_t'):
                    epoch_log[f'epoch/val_{k}'] = v
            if 'temporal_consistency' in val_metrics:
                epoch_log['epoch/val_temporal_consistency'] = val_metrics['temporal_consistency']
            wandb.log(epoch_log)

        # Save checkpoint (respecting --save-freq)
        if (epoch + 1) % args.save_freq == 0:
            ckpt_path = work_dir / 'checkpoints' / f'epoch_{epoch+1}.pth'
            # Unwrap state_dict keys from torch.compile (_orig_mod.) and DataParallel (module.)
            raw_sd = model.state_dict()
            clean_sd = {}
            for k, v in raw_sd.items():
                k = k.replace('_orig_mod.', '').replace('module.', '', 1)
                clean_sd[k] = v
            # Atomic save: write to tmp then rename to avoid corruption on crash
            tmp_path = ckpt_path.with_suffix('.pth.tmp')
            torch.save({
                'epoch': epoch + 1,
                'state_dict': clean_sd,
                'optimizer': optimizer.state_dict(),
                'scheduler': scheduler.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'iou': val_metrics.get('iou', 0),
            }, tmp_path)
            tmp_path.replace(ckpt_path)
            print(f"  Saved checkpoint: {ckpt_path}")

            # Clean up old checkpoints
            cleanup_old_checkpoints(work_dir / 'checkpoints', args.max_keep_ckpts)

        # Log checkpoint as wandb artifact (only when saved)
        if (epoch + 1) % args.save_freq == 0 and use_wandb:
            artifact = wandb.Artifact(
                f'model-checkpoint-epoch{epoch+1}',
                type='model',
                metadata={'epoch': epoch + 1, 'train_loss': train_loss, 'val_loss': val_loss}
            )
            artifact.add_file(str(ckpt_path))
            wandb.log_artifact(artifact)

        # Save best model (by IoU — better than val_loss for sparse occupancy)
        val_iou = val_metrics.get('iou', 0)
        if val_iou > best_iou:
            best_iou = val_iou
            best_val_loss = val_loss
            best_path = work_dir / 'checkpoints' / 'best.pth'
            # Unwrap state_dict keys from torch.compile/DataParallel
            raw_sd = model.state_dict()
            clean_sd = {}
            for k, v in raw_sd.items():
                k = k.replace('_orig_mod.', '').replace('module.', '', 1)
                clean_sd[k] = v
            # Atomic save: write to tmp then rename to avoid corruption on crash
            tmp_path = best_path.with_suffix('.pth.tmp')
            torch.save({
                'epoch': epoch + 1,
                'state_dict': clean_sd,
                'val_loss': val_loss,
                'iou': val_iou,
            }, tmp_path)
            tmp_path.replace(best_path)
            print(f"  New best model! IoU: {val_iou:.4f} (Val Loss: {val_loss:.4f})")

            # Log best model as wandb artifact
            if use_wandb:
                best_artifact = wandb.Artifact(
                    'model-best',
                    type='model',
                    metadata={'epoch': epoch + 1, 'val_loss': val_loss, 'iou': val_iou}
                )
                best_artifact.add_file(str(best_path))
                wandb.log_artifact(best_artifact)

    writer.close()

    # Finish wandb run
    if use_wandb:
        wandb.finish()

    print("=" * 60)
    print("Training complete!")
    print(f"Best IoU: {best_iou:.4f} (Val Loss: {best_val_loss:.4f})")
    print(f"Checkpoints saved to: {work_dir / 'checkpoints'}")
    print("=" * 60)


if __name__ == '__main__':
    main()

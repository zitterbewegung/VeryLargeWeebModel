"""Data validation and auto-download utilities for training datasets."""

from pathlib import Path

S3_BUCKET = "verylargeweebmodel"
S3_REGION = "us-west-2"
UAVSCENES_HF_REPO = "sijieaaa/UAVScenes"

# Pretrained models available on S3
PRETRAINED_MODELS = {
    "occworld_checkpoint": {
        "s3_key": "pretrained/occworld/latest.pth",
        "local_path": "pretrained/occworld/latest.pth",
        "min_size": 100_000_000,  # 100MB
        "description": "OccWorld checkpoint (~721MB)",
    },
    "vqvae_checkpoint": {
        "s3_key": "pretrained/vqvae/epoch_125.pth",
        "local_path": "pretrained/vqvae/epoch_125.pth",
        "min_size": 100_000_000,  # 100MB
        "description": "VQVAE checkpoint (~500MB)",
    },
}


def validate_data(data_root: str, dataset_type: str, auto_download: bool = True, interval: int = 1) -> bool:
    """
    Validate that required training data exists and is complete.

    Args:
        data_root: Path to data directory
        dataset_type: Type of dataset (gazebo, nuscenes, uavscenes, etc.)
        auto_download: If True, attempt to download missing data from S3
        interval: UAVScenes interval (1=full, 5=keyframes)

    Returns:
        True if data is valid, False otherwise
    """
    data_path = Path(data_root)
    issues = []
    warnings = []

    print("\n" + "=" * 60)
    print("DATA VALIDATION")
    print("=" * 60)
    print(f"Data root: {data_path.absolute()}")
    print(f"Dataset type: {dataset_type}")

    # Check if data directory exists
    if not data_path.exists():
        issues.append(f"Data directory does not exist: {data_path}")
        if auto_download:
            print(f"\n[AUTO-DOWNLOAD] Creating directory and downloading...")
            return _download_dataset_from_s3(data_root, dataset_type, interval=interval)
        return False

    # Dataset-specific validation
    if dataset_type == 'gazebo':
        valid = _validate_gazebo_data(data_path, issues, warnings)
    elif dataset_type == 'nuscenes':
        valid = _validate_nuscenes_data(data_path, issues, warnings)
    elif dataset_type == 'nuscenes_6dof':
        valid = _validate_nuscenes_data(data_path, issues, warnings)
    elif dataset_type == 'uavscenes':
        valid = _validate_uavscenes_data(data_path, issues, warnings)
    else:
        warnings.append(f"Unknown dataset type: {dataset_type}, skipping validation")
        valid = True

    # Print results
    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print(f"  [WARN] {w}")

    if issues:
        print("\nIssues found:")
        for i in issues:
            print(f"  [ERROR] {i}")

        if auto_download:
            print(f"\n[AUTO-DOWNLOAD] Attempting to download missing data...")
            if _download_dataset_from_s3(data_root, dataset_type, interval=interval):
                # Re-validate after download
                return validate_data(data_root, dataset_type, auto_download=False, interval=interval)

        print("\nTo fix manually:")
        if dataset_type == 'uavscenes':
            print("  pip install huggingface_hub")
            print(f"  python -c \"from huggingface_hub import snapshot_download; snapshot_download('{UAVSCENES_HF_REPO}', repo_type='dataset', local_dir='{data_root}')\"")
            print("  # Or via S3:")
        print(f"  aws s3 sync s3://{S3_BUCKET}/ {data_root}/ --region {S3_REGION}")
        return False

    print("\n[OK] Data validation passed!")
    print("=" * 60 + "\n")
    return True


def _validate_gazebo_data(data_path: Path, issues: list, warnings: list) -> bool:
    """Validate Gazebo/PLATEAU dataset structure."""
    sessions = [d for d in data_path.iterdir() if d.is_dir() and not d.name.startswith('.')]

    if not sessions:
        issues.append("No session directories found")
        return False

    valid_sessions = 0
    for session in sessions:
        has_occupancy = (session / 'occupancy').exists() and any((session / 'occupancy').glob('*.npz'))
        has_poses = (session / 'poses').exists() and any((session / 'poses').glob('*.json'))

        if has_occupancy and has_poses:
            valid_sessions += 1
        else:
            missing = []
            if not has_occupancy:
                missing.append('occupancy')
            if not has_poses:
                missing.append('poses')
            warnings.append(f"Session {session.name} missing {', '.join(missing)} data")

    if valid_sessions == 0:
        issues.append("No valid sessions with required occupancy + poses data")
        return False

    print(f"  Found {valid_sessions}/{len(sessions)} valid sessions")
    return True


def _validate_nuscenes_data(data_path: Path, issues: list, warnings: list) -> bool:
    """Validate nuScenes dataset structure."""
    nuscenes_dirs = ['v1.0-mini', 'v1.0-trainval', 'samples', 'sweeps']
    has_raw_data = False
    for d in nuscenes_dirs:
        if (data_path / d).exists():
            has_raw_data = True
            print(f"  Found nuScenes directory: {d}")

    pkl_files = [
        'nuscenes_infos_train_temporal_v3_scene.pkl',
        'nuscenes_infos_val_temporal_v3_scene.pkl',
    ]
    has_pkls = True
    for req_file in pkl_files:
        found = False
        for check_path in [data_path / req_file, data_path.parent / req_file]:
            if check_path.exists():
                size_mb = check_path.stat().st_size / 1024 / 1024
                if size_mb < 1:
                    warnings.append(f"{req_file} seems too small ({size_mb:.1f}MB)")
                else:
                    print(f"  Found {req_file} ({size_mb:.1f}MB)")
                found = True
                break
        if not found:
            if has_raw_data:
                warnings.append(f"Missing {req_file} (not needed for raw-data loader)")
            else:
                issues.append(f"Missing: {req_file}")
            has_pkls = False

    if not has_raw_data and not has_pkls:
        issues.append("No nuScenes data found (need raw directories or pickle files)")

    return len(issues) == 0


def _validate_uavscenes_data(data_path: Path, issues: list, warnings: list) -> bool:
    """Validate UAVScenes dataset structure."""
    scenes = ['AMtown', 'AMvalley', 'HKairport', 'HKisland']
    found_scenes = []

    search_roots = [data_path]
    for wrapper in data_path.iterdir():
        if wrapper.is_dir() and wrapper.name.startswith('interval') and 'CAM_LIDAR' in wrapper.name:
            search_roots.append(wrapper)

    for scene in scenes:
        scene_found = False
        for search_root in search_roots:
            if scene_found:
                break
            for d in sorted(search_root.iterdir()) if search_root.is_dir() else []:
                if not d.is_dir() or scene.lower() not in d.name.lower():
                    continue
                for lidar_name in ['interval5_LIDAR', 'interval1_LIDAR', 'lidar']:
                    lidar_dir = d / lidar_name
                    if lidar_dir.exists():
                        lidar_files = list(lidar_dir.glob('*.txt')) + list(lidar_dir.glob('*.pcd'))
                        if lidar_files:
                            print(f"  Found {scene} ({d.name}): {len(lidar_files)} LiDAR files")
                            if scene not in found_scenes:
                                found_scenes.append(scene)
                            scene_found = True
                            break

    if not found_scenes:
        issues.append("No UAVScenes data found. Expected interval5_CAM_LIDAR/interval5_*/interval5_LIDAR/*.txt")
        return False

    print(f"  Found {len(found_scenes)}/4 scenes: {found_scenes}")
    return True


def _download_dataset_from_s3(data_root: str, dataset_type: str, interval: int = 1) -> bool:
    """Download dataset from S3 (or HuggingFace for UAVScenes)."""
    import subprocess

    # For UAVScenes, try HuggingFace first (no credentials needed)
    if dataset_type == 'uavscenes':
        if _download_uavscenes_from_hf(data_root, interval=interval):
            return True
        print("[INFO] Falling back to S3 download...")

    s3_prefixes = {
        'gazebo': 'tokyo_gazebo',
        'nuscenes': 'nuscenes',
        'nuscenes_6dof': 'nuscenes',
        'uavscenes': 'uavscenes',
    }

    prefix = s3_prefixes.get(dataset_type, dataset_type)
    s3_uri = f"s3://{S3_BUCKET}/{prefix}/"

    print(f"Downloading from {s3_uri} to {data_root}/")

    try:
        result = subprocess.run(
            ["aws", "sts", "get-caller-identity"],
            capture_output=True,
            timeout=10
        )

        if result.returncode != 0:
            print("[ERROR] AWS CLI not configured. Run: aws configure")
            return False

        result = subprocess.run(
            ["aws", "s3", "sync", s3_uri, data_root, "--region", S3_REGION],
            timeout=7200  # 2 hour timeout
        )

        if result.returncode == 0:
            print("[OK] Download complete!")
            return True
        else:
            print("[ERROR] S3 sync failed")
            return False

    except FileNotFoundError:
        print("[ERROR] AWS CLI not installed. Install with: pip install awscli")
        return False
    except subprocess.TimeoutExpired:
        print("[ERROR] Download timed out")
        return False
    except Exception as e:
        print(f"[ERROR] Download failed: {e}")
        return False


def _download_uavscenes_from_hf(data_root: str, interval: int = 5) -> bool:
    """Download UAVScenes dataset from HuggingFace Hub and extract zips.

    Args:
        data_root: Path to data directory (files saved to data_root/ directly)
        interval: UAVScenes interval (5=keyframes available on HF, 1=not on HF).

    Returns:
        True if download succeeded, False otherwise.
    """
    import zipfile

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("[WARN] huggingface_hub not installed. Install with: pip install huggingface_hub")
        return False

    if interval not in (1, 5):
        print(f"[WARN] Unknown interval {interval}, using 5")
        interval = 5

    try:
        print(f"Downloading UAVScenes from HuggingFace ({UAVSCENES_HF_REPO})...")
        pattern = f"interval{interval}_CAM_LIDAR.zip"
        print(f"  Downloading: {pattern}")
        snapshot_download(
            repo_id=UAVSCENES_HF_REPO,
            repo_type="dataset",
            local_dir=data_root,
            allow_patterns=[pattern],
        )

        zip_path = Path(data_root) / pattern
        if zip_path.exists():
            print(f"  Extracting {pattern}...")
            with zipfile.ZipFile(zip_path, 'r') as zf:
                zf.extractall(data_root)
            print(f"  Extracted to {data_root}")
        else:
            print(f"[WARN] Expected zip not found: {zip_path}")
            return False

        label_pattern = f"interval{interval}_LIDAR_label.zip"
        print(f"  Downloading: {label_pattern}")
        try:
            snapshot_download(
                repo_id=UAVSCENES_HF_REPO,
                repo_type="dataset",
                local_dir=data_root,
                allow_patterns=[label_pattern],
            )
            label_zip = Path(data_root) / label_pattern
            if label_zip.exists():
                print(f"  Extracting {label_pattern}...")
                with zipfile.ZipFile(label_zip, 'r') as zf:
                    zf.extractall(data_root)
        except Exception:
            print(f"  [INFO] Label download optional, continuing without it")

        print("[OK] UAVScenes download complete!")
        return True
    except Exception as e:
        print(f"[WARN] HuggingFace download failed: {e}")
        return False


def validate_pretrained_models(
    load_from: str = None,
    vqvae_ckpt: str = None,
    auto_download: bool = True
) -> bool:
    """
    Validate that required pretrained models exist.

    Args:
        load_from: Path to main model checkpoint (OccWorld)
        vqvae_ckpt: Path to VQVAE checkpoint
        auto_download: If True, attempt to download missing models from S3

    Returns:
        True if all required models are valid, False otherwise
    """
    import subprocess

    print("\n" + "=" * 60)
    print("PRETRAINED MODEL VALIDATION")
    print("=" * 60)

    models_to_check = []
    if load_from:
        models_to_check.append(("OccWorld checkpoint", load_from, "occworld_checkpoint"))
    if vqvae_ckpt:
        models_to_check.append(("VQVAE checkpoint", vqvae_ckpt, "vqvae_checkpoint"))

    if not models_to_check:
        print("  No pretrained models specified (training from scratch)")
        print("=" * 60 + "\n")
        return True

    all_valid = True
    for name, path, model_key in models_to_check:
        path = Path(path)
        model_info = PRETRAINED_MODELS.get(model_key, {})
        min_size = model_info.get("min_size", 1_000_000)

        if path.exists():
            size = path.stat().st_size
            if size >= min_size:
                print(f"  [OK] {name}: {path} ({size / 1024 / 1024:.1f}MB)")
                continue
            else:
                print(f"  [WARN] {name}: {path} seems incomplete ({size} bytes)")
                path.unlink()

        print(f"  [MISSING] {name}: {path}")

        if auto_download and model_key in PRETRAINED_MODELS:
            print(f"  [AUTO-DOWNLOAD] Downloading {name} from S3...")
            s3_key = PRETRAINED_MODELS[model_key]["s3_key"]
            s3_uri = f"s3://{S3_BUCKET}/{s3_key}"

            path.parent.mkdir(parents=True, exist_ok=True)

            try:
                result = subprocess.run(
                    ["aws", "sts", "get-caller-identity"],
                    capture_output=True,
                    timeout=10
                )
                if result.returncode != 0:
                    print("    [ERROR] AWS CLI not configured. Run: aws configure")
                    all_valid = False
                    continue

                result = subprocess.run(
                    ["aws", "s3", "cp", s3_uri, str(path), "--region", S3_REGION],
                    timeout=3600  # 1 hour timeout
                )

                if result.returncode == 0 and path.exists():
                    size = path.stat().st_size
                    if size >= min_size:
                        print(f"    [OK] Downloaded {name} ({size / 1024 / 1024:.1f}MB)")
                        continue
                    else:
                        print(f"    [ERROR] Downloaded file too small ({size} bytes)")
                        path.unlink()

                print(f"    [ERROR] Failed to download {name}")
                all_valid = False

            except subprocess.TimeoutExpired:
                print(f"    [ERROR] Download timed out for {name}")
                all_valid = False
            except FileNotFoundError:
                print("    [ERROR] AWS CLI not installed. Install with: pip install awscli")
                all_valid = False
            except Exception as e:
                print(f"    [ERROR] Download failed: {e}")
                all_valid = False
        else:
            print(f"  [ERROR] {name} not found and auto-download disabled")
            all_valid = False

    if all_valid:
        print("\n[OK] All pretrained models validated!")
    else:
        print("\n[ERROR] Some pretrained models are missing!")
        print("To download manually:")
        print(f"  python scripts/download_pretrained.py --output .")

    print("=" * 60 + "\n")
    return all_valid

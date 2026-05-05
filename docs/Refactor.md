# Plan: 6D Rotation, Frame Annotations, and Pos-Vel Consistency

## Context

OccWorld was designed for ground vehicles (3DoF, nuScenes). We've adapted it for 6DoF aerial navigation but keep finding quaternion-related bugs because quaternions are **mathematically discontinuous** in SO(3) (Zhou et al., CVPR 2019). This plan implements three structural changes that eliminate entire categories of bugs by construction.

## Change 1: 6D Rotation Representation (eliminates quaternion bugs)

**Current**: pose = `[x,y,z, qw,qx,qy,qz, vx,vy,vz, wx,wy,wz]` (13D)
**New**: pose = `[x,y,z, r1x,r1y,r1z, r2x,r2y,r2z, vx,vy,vz, wx,wy,wz]` (15D)

The 6D rotation uses two columns of a rotation matrix. Gram-Schmidt orthogonalization recovers the full 3x3 matrix. This is **continuous everywhere** — no antipodal ambiguity, no normalization issues, no convention confusion.

### New utility functions in `models/occworld_6dof.py`

Add at module level (replacing `safe_quat_normalize` and `quaternion_multiply`):

```python
def rotation_6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    """Convert 6D rotation to 3x3 rotation matrix via Gram-Schmidt."""
    a1, a2 = d6[..., :3], d6[..., 3:6]
    b1 = F.normalize(a1, dim=-1)
    dot = (b1 * a2).sum(dim=-1, keepdim=True)
    b2 = F.normalize(a2 - dot * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-2)  # [..., 3, 3]

def matrix_to_rotation_6d(matrix: torch.Tensor) -> torch.Tensor:
    """Extract first two columns of rotation matrix as 6D representation."""
    return matrix[..., :2, :].transpose(-1, -2).reshape(*matrix.shape[:-2], 6)

def quaternion_to_rotation_6d(q: torch.Tensor) -> torch.Tensor:
    """Convert [w,x,y,z] quaternion to 6D rotation."""
    # Build rotation matrix from quaternion, extract 6D
    ...

def geodesic_loss(R_pred, R_target):
    """Geodesic distance on SO(3) manifold in radians."""
    R_diff = R_pred @ R_target.transpose(-1, -2)
    trace = R_diff.diagonal(dim1=-2, dim2=-1).sum(-1)
    cos_angle = ((trace - 1) / 2).clamp(-1 + 1e-7, 1 - 1e-7)
    return torch.acos(cos_angle)
```

Keep `safe_quat_normalize`, `quaternion_multiply` for **backward compat** (used in tests, relocalization head). Mark deprecated.

### Files to modify

#### `models/occworld_6dof.py` (core model)
- `OccWorld6DoFConfig.pose_dim`: default 13 → 15
- `FuturePoseRNN`:
  - `__init__`: pose_dim 13→15
  - `forward`: Replace quaternion composition with matrix multiplication
    - `pose_delta[..., 3:9]` → 6D rotation delta
    - Convert to matrix, multiply, convert back to 6D
    - Remove calls to `safe_quat_normalize` / `quaternion_multiply`
- `RelocalizationHead`: pose_dim 7 → 9 (pos[3] + rot6d[6])
- `OccWorld6DoF.__init__`: relocalization head pose_dim 7→9
- `OccWorld6DoFLoss.forward`:
  - Pose validation: >= 7 → >= 9
  - Replace quaternion loss (lines 929-940) with geodesic loss on rotation matrices
  - `pred_poses[..., 3:9]` (6D) → matrix → geodesic distance
  - Velocity: `pred_poses[..., 9:]` (was 7:)
- `pose_film` linear: `config.pose_dim * config.future_frames` → already parameterized, just works

#### `train.py`
- `SimpleOccupancyModel`:
  - `pose_dim` / `output_pose_dim`: 13 → 15
  - Replace quaternion composition (lines 972-977) with matrix multiply
  - `pose_gru`: input dim changes automatically
- `validate()`:
  - Lines 1480, 1656-1660: Replace `3:7` quaternion slicing with `3:9` 6D + geodesic
- Config defaults: `pose_dim` default stays 13 for backward compat but 6dof path uses 15

#### `dataset/transforms.py`
- `quaternion_multiply()`: Keep for backward compat, add `rotation_6d_multiply()`
- `RandomFlip3D.__call__()`:
  - Detect pose_dim (13 vs 15) to branch behavior
  - 15D path: flip rotation via matrix reflection instead of quaternion index manipulation
  - Velocity indices shift: `7:9` → `9:11`, `10:13` → `12:15`
- `RandomRotate90.__call__()`:
  - 15D path: compose rotation via matrix multiply instead of quaternion multiply
  - Velocity indices shift similarly

#### `dataset/uavscenes_dataset.py`
- `UAVScenesConfig.pose_dim`: 13 → 15
- Pose construction: quaternion [w,x,y,z] → convert to 6D rotation
  - In `_load_pose()` or wherever 13D pose is assembled
  - `_compute_velocity()`: velocity indices shift from `7:10`/`10:13` to `9:12`/`12:15`
- Add helper: `quat_wxyz_to_rotation_6d(q)` using numpy

#### `dataset/nuscenes_6dof_dataset.py`
- `NuScenes6DoFConfig.pose_dim`: 13 → 15
- `_load_ego_pose_13d()` → `_load_ego_pose_15d()`: convert quaternion to 6D
- `Transform6DoF.transform_pose()`: work with 6D rotation instead of quaternion indices

#### `dataset/nuscenes_occworld_dataset.py`
- `_load_ego_pose()`: add rotation 6D conversion
- `_estimate_velocity()`: update indices

#### `dataset/gazebo_occworld_dataset.py`
- `_load_pose()`: convert quaternion to 6D at output
- `_normalize_quaternion_wxyz()` → keep internally but output 6D

#### `dataset/midair_dataset.py`
- `MidAirConfig.pose_dim`: 13 → 15
- Pose construction (line 317-319): convert attitudes [w,x,y,z] → 6D

#### `dataset/tartanair_dataset.py`
- `TartanAirConfig.pose_dim`: 13 → 15
- `_pose_to_tensor()`: convert quat to 6D (currently does xyzw→wxyz reorder)

#### `config/*.py` (all config files)
- All `pose_dim=13` → `pose_dim=15`

#### `examples/action_conditioned_inference.py`
- Trajectory uses 13D with quaternion → update to 15D with 6D rotation

### Shared numpy utility for datasets

Add to a new utility or inline in each dataset:

```python
def quat_wxyz_to_rotation_6d_np(q: np.ndarray) -> np.ndarray:
    """Convert quaternion [w,x,y,z] to 6D rotation representation (numpy)."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    # First two columns of rotation matrix
    r1 = np.array([1 - 2*(y*y + z*z), 2*(x*y + w*z), 2*(x*z - w*y)])
    r2 = np.array([2*(x*y - w*z), 1 - 2*(x*x + z*z), 2*(y*z + w*x)])
    return np.concatenate([r1, r2])
```

Place in `dataset/rotation_utils.py` (new file, shared across all datasets).

## Change 2: Frame Annotations

Add a `frame` key to every sample dict returned by datasets, validated at transform boundaries.

### `dataset/rotation_utils.py` (same new file)
```python
VALID_FRAMES = ('world', 'ego', 'sensor')

def validate_frame(sample: dict, expected: str = None):
    frame = sample.get('frame', 'unknown')
    if expected and frame != expected:
        raise ValueError(f"Expected frame '{expected}', got '{frame}'")
```

### Dataset changes
- Each dataset's `__getitem__` adds `'frame': '<frame>'` to returned dict
  - `gazebo_occworld_dataset.py`: `'frame': 'ego'`
  - `uavscenes_dataset.py`: `'frame': 'sensor'` (or 'ego' if ego_frame=True)
  - `nuscenes_6dof_dataset.py`: `'frame': 'ego'`
  - `nuscenes_occworld_dataset.py`: `'frame': 'ego'`
  - `midair_dataset.py`: `'frame': 'world'`
  - `tartanair_dataset.py`: `'frame': 'world'`

### Transform changes
- `RandomFlip3D`, `RandomRotate90`: pass through `frame` key unchanged
- `collate_fn` variants: include frame in metadata

## Change 3: Position-Velocity Consistency Loss

### `models/occworld_6dof.py` — `OccWorld6DoFLoss`
Add after pose loss computation (around line 947):

```python
# Position-velocity consistency: predicted velocities should match position changes
if pred_poses.shape[1] >= 2:
    dt = seconds_per_step  # New constructor param, default 0.5
    pos_diff = pred_pos[:, 1:] - pred_pos[:, :-1]
    vel_mean = pred_poses[:, :-1, 9:12]  # linear velocity (shifted for 15D)
    expected_diff = vel_mean * dt
    consistency_loss = F.mse_loss(pos_diff, expected_diff)
    pose_loss = pose_loss + consistency_weight * consistency_loss
```

Add `consistency_weight: float = 0.5` and `seconds_per_step: float = 0.5` to `__init__`.

### `train.py` — `OccupancyLoss` (SimpleOccupancyModel path)
Same consistency loss, using the 13D or 15D velocity indices.

## Verification

1. Run `python -m pytest tests/ -v --tb=short` — all 514 tests must pass (many will need updates)
2. Tests to rewrite with agent swarm (user request):
   - `test_transforms.py` — quaternion_multiply tests → rotation_6d tests
   - `test_regression.py` — quaternion normalization tests → 6D rotation tests
   - `test_comprehensive.py` — quaternion identity tests → rotation matrix tests
   - `test_models.py` / `test_occworld_6dof_coverage.py` — pose_dim changes
   - New tests for frame annotations
   - New tests for pos-vel consistency loss
3. Sanity: create a small model, forward pass with 15D poses, verify loss computes without NaN

## File Change Summary

| File | Change Type |
|------|-------------|
| `dataset/rotation_utils.py` | **NEW** — shared rotation + frame utilities |
| `models/occworld_6dof.py` | Major — 6D funcs, FuturePoseRNN, loss, relocalization |
| `train.py` | Major — SimpleOccupancyModel, validate(), config defaults |
| `dataset/transforms.py` | Major — flip/rotate with 6D rotation |
| `dataset/uavscenes_dataset.py` | Medium — pose construction, velocity indices |
| `dataset/nuscenes_6dof_dataset.py` | Medium — pose construction, Transform6DoF |
| `dataset/nuscenes_occworld_dataset.py` | Medium — pose construction |
| `dataset/gazebo_occworld_dataset.py` | Medium — pose construction |
| `dataset/midair_dataset.py` | Small — pose construction |
| `dataset/tartanair_dataset.py` | Small — pose construction |
| `config/finetune_uavscenes.py` | Small — pose_dim |
| `config/finetune_6dof.py` | Small — pose_dim |
| `config/finetune_nuscenes_6dof.py` | Small — pose_dim |
| `config/test_local.py` | Small — pose_dim |
| `examples/action_conditioned_inference.py` | Small — trajectory format |
| Tests (multiple) | Rewrite via agent swarm |

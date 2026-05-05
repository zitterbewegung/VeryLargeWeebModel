# Changelog: 2026-02-08 Session

All changes made during the Feb 8 agent-swarm code review and fix session.

## Commits (chronological)

### `6ee5122` — Harden numerical stability and fix config passthrough gaps
**Files:** `train.py`, `models/occworld_6dof.py`

- **Dynamic alpha numel guard**: `FocalLoss._get_alpha()` returns default alpha when target tensor is empty, preventing division-by-zero in `target.sum() / target.numel()`
- **Recall loss clamp tightened**: `1e-7` → `1e-6` for numerical stability in `-log(x)` on low-precision GPUs
- **Cosine similarity eps**: Added `eps=1e-6` to `F.cosine_similarity()` in trajectory loss to prevent NaN when vectors are near-zero
- **Collision detection `.tolist()`**: Fixed `voxel_coords[b]` unpacking that failed when indexing returned a tensor instead of a tuple
- **Config passthrough**: `OccWorld6DoFLoss` now reads `dynamic_alpha`, `lovasz_weight`, `triplet_margin` from config file via `loss_cfg.get()`

---

### `0e9032a` — Fix checkpoint resume, collision detection, transforms, triplet loss, FiLM validation
**Files:** `train.py`, `models/occworld_6dof.py`, `dataset/transforms.py`, `config/finetune_tokyo.py`

- **best_iou checkpoint restore**: `best_iou` is now saved in epoch checkpoints and restored on `--resume`, preventing best.pth from being overwritten after resume
- **Quaternion reflection in RandomFlip3D**: X-flip negates qy, qz (indices 5, 6); Y-flip negates qx, qz (indices 4, 6). Angular velocities wy, wz / wx, wz also negated appropriately
- **Missing `dataset_type='gazebo'`** in `config/finetune_tokyo.py`: train.py needs this field to select the correct dataset loader
- **Collision detection uses config ranges**: `validate()` now receives `point_cloud_range` and `voxel_size_cfg` from config instead of hardcoding `[-40,-40,-10,40,40,50]`
- **wandb commit=False**: Batch-level metrics use `commit=False` to avoid extra wandb steps
- **Triplet loss per-sample mining**: Negative mining now uses per-sample `argmin` with validity mask instead of requiring ALL samples to have valid negatives (`.any(dim=1).all()` → per-sample filter)
- **FiLM conditioning shape**: `planned_trajectory` is padded/truncated to match `config.future_frames` when they differ

---

### `0563e71` — Fix UAVScenes velocity dt, missing-data handling, PCD robustness, and collate metadata
**Files:** `dataset/uavscenes_dataset.py`, `config/finetune_uavscenes.py`, `train.py`

**CRITICAL FIX — Velocity dt was 5x wrong:**
- `_compute_velocity()` used hardcoded `dt=0.1` but actual keyframe dt = `base_frame_interval × interval × frame_skip` = `0.1 × 5 × 1` = **0.5s**
- All computed velocities were **5x too large**, affecting pose prediction loss and uncertainty calibration
- Added `base_frame_interval: float = 0.1` to `UAVScenesConfig` dataclass
- `__getitem__` computes `frame_dt` and passes it explicitly to `_compute_velocity()`
- Removed default `dt=0.1` parameter — dt is now required

**Missing data handling:**
- `_load_pose()` returns `None` instead of zero-pose fallback (zero poses caused bogus velocity spikes between frames)
- `__getitem__` skips to next sample when pose is `None` or LiDAR loading raises an exception

**PCD robustness:**
- Binary PCD parser: when no column count (3, 4, 5, 6) evenly divides data length, truncates to nearest multiple instead of crashing on `reshape()`
- If truncated data has 0 usable points, returns empty `(0, 3)` array

**Collate function:**
- `collate_fn()` preserves `scene`, `scene_folder`, `domain_tag` as lists in the collated batch (was dropping them)

**Config cleanup:**
- Removed dead `pos_weight=10.0` from `config/finetune_uavscenes.py` (never used)
- `pose_dim` and `base_frame_interval` wired from config through `train.py` to both train and val `UAVScenesConfig`

---

### `a75eb15` — Fix __getitem__ infinite recursion, wire config fields, add 24 regression tests
**Files:** `dataset/uavscenes_dataset.py`, `train.py`, `tests/test_regression.py`, `tests/test_comprehensive.py`

**Regression fix (introduced in 0563e71):**
- The recursive `self.__getitem__((idx + 1) % len(self))` could infinite-recurse if many consecutive samples had bad data
- Refactored into `_try_load_sample()` helper + retry loop capped at `min(_MAX_GETITEM_RETRIES, len(dataset))`
- Raises `RuntimeError` with diagnostic message after exhausting retries

**Config passthrough:**
- Wired `max_linear_velocity`, `max_angular_velocity`, `max_points`, `use_intensity`, `use_semantic_labels` from config to both train and val `UAVScenesConfig`

**24 new regression tests (514 total, up from 490):**
| Test Class | Count | What it covers |
|---|---|---|
| `TestVelocityDtComputation` | 5 | dt = base × interval × skip, correct velocity scale |
| `TestGetitemRetryLoop` | 6 | Skip bad samples, RuntimeError on all-bad, no RecursionError |
| `TestGetitemLidarErrorSkip` | 1 | IOError in LiDAR loading skips to next sample |
| `TestCollateFnMetadata` | 3 | Metadata preserved as lists, absent metadata no crash |
| `TestBinaryPCDTruncation` | 2 | Non-divisible binary data truncated, empty data handled |
| `TestConfigPassthroughCompleteness` | 3 | All UAVScenesConfig fields referenced in train.py |
| `TestNormalizePoseEndToEnd` | 3 | Position zeroed, quaternions/velocities unchanged |
| `TestComputeVelocityNoDefaultDt` | 1 | dt parameter has no default (must be explicit) |

**Test fixes:**
- Updated `TestDomainTags.test_uavscenes_domain_tag` and `TestDomainTagPresence.test_all_datasets_have_domain_tag` to inspect `_try_load_sample` instead of `__getitem__` (domain_tag moved during refactor)

---

## Agent Swarm Reviews Conducted

### Round 1 (5 agents, general review)
- Found: dynamic alpha numel guard, recall loss clamp, cosine eps, collision .tolist(), config passthrough
- All pre-existing bugs, no regressions

### Round 2 (5 agents, general review)
- Found: best_iou restore, quaternion flip, dataset_type missing, collision range, wandb commit, triplet mining, FiLM shape
- All pre-existing bugs, no regressions

### Round 3 (5 agents, UAVScenes-focused)
- Found: velocity dt (critical, 3-agent consensus), missing pose fallback, PCD crash, collate metadata, config passthrough
- All pre-existing except velocity dt was technically a design error from initial implementation

### Round 4 (5 agents, UAVScenes-focused post-fix)
- Found: infinite recursion (REGRESSION from round 3 fix), missing config fields (pre-existing)
- Pose math review: all 3 findings were false positives (Shepperd's method, quaternion reflection, angular velocity — all mathematically correct)
- Recursion bug fixed, tests added

## Key Lessons

1. **Every fix needs a test** — the recursion regression was caught because we ran another review round. Tests prevent this.
2. **Recursive __getitem__ is an anti-pattern** — use iterative retry loops instead.
3. **Source-inspection tests are fragile** — tests that `inspect.getsource()` a method break when you refactor. Prefer behavioral tests.
4. **Agent math reviews need manual verification** — Agent 3 (pose math) had 3 false positives where it confused equivalent formulations for bugs.
5. **Velocity dt is a data-quality bug, not a code bug** — hardcoded `0.1` was never correct for keyframe data.

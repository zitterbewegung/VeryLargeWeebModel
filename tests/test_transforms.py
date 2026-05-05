"""Comprehensive unit tests for dataset/transforms.py.

Covers all classes, functions, and code paths:
    - RandomFlip3D: no flip, flip_x only, flip_y only, both flips, short poses,
                    non-tensor values, non-pose/non-occupancy passthrough
    - RandomRotate90: no rotation, k=1/2/3, _rotate_position_2d all branches,
                      _get_z_rotation_matrix all k values, rotation matrix
                      properties, non-tensor passthrough
    - OccupancyDropout: p=0.0, p=1.0, intermediate p, future untouched,
                        non-occupancy passthrough
    - Compose: empty list, single transform, multiple transforms
    - get_train_transforms: default params, custom params, returns Compose

Pose format (15D):
    [x, y, z, r1x, r1y, r1z, r2x, r2y, r2z, vx, vy, vz, wx, wy, wz]
    position(3) + rotation_6d(6) + linear_vel(3) + angular_vel(3)

Identity rotation in 6D: [1, 0, 0, 0, 1, 0]
"""

import sys
import os
import random
import unittest
import math

import numpy as np
import torch

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from dataset.transforms import (
    _get_z_rotation_matrix,
    _get_flip_matrix,
    RandomFlip3D,
    RandomRotate90,
    OccupancyDropout,
    Compose,
    get_train_transforms,
)
from dataset.rotation_utils import rotation_6d_to_matrix, matrix_to_rotation_6d


# =============================================================================
# Constants for 15D pose format
# =============================================================================

# Identity rotation in 6D: first two columns of I_3 flattened column-wise
IDENTITY_ROT6D = [1, 0, 0, 0, 1, 0]

# 15D identity pose: position=(0,0,0), identity rotation, zero velocities
ZERO_POSE_15D = [0, 0, 0] + IDENTITY_ROT6D + [0, 0, 0, 0, 0, 0]


# =============================================================================
# Helper: build a standard sample dict for tests
# =============================================================================

def _make_sample(T_h=2, T_f=3, grid=(4, 4, 4), pose_dim=15, seed=42):
    """Return a sample dict with deterministic random tensors."""
    g = torch.Generator().manual_seed(seed)
    return {
        'history_occupancy': torch.rand(T_h, *grid, generator=g),
        'future_occupancy': torch.rand(T_f, *grid, generator=g),
        'history_poses': torch.randn(T_h, pose_dim, generator=g),
        'future_poses': torch.randn(T_f, pose_dim, generator=g),
    }


def _make_sample_with_extras(**extra):
    """Return a standard sample dict with extra non-occupancy/non-pose keys."""
    sample = _make_sample()
    sample.update(extra)
    return sample


def _make_15d_pose(x=0, y=0, z=0, rot6d=None, vx=0, vy=0, vz=0, wx=0, wy=0, wz=0):
    """Build a single 15D pose tensor from components."""
    if rot6d is None:
        rot6d = IDENTITY_ROT6D
    return torch.tensor(
        [[x, y, z] + list(rot6d) + [vx, vy, vz, wx, wy, wz]],
        dtype=torch.float32,
    )


# =============================================================================
# RandomFlip3D tests
# =============================================================================


class TestRandomFlip3DNoFlip(unittest.TestCase):
    """Test that RandomFlip3D returns sample unchanged when no flip triggers."""

    def test_p_zero_no_flip(self):
        """With p=0, sample should never be modified."""
        flip = RandomFlip3D(p=0.0)
        sample = _make_sample()
        result = flip(sample)
        # Result should be the exact same object (early return)
        self.assertIs(result, sample)

    def test_no_flip_when_random_above_p(self):
        """When random values exceed p, no flip occurs."""
        flip = RandomFlip3D(p=0.0, axes=('x', 'y'))
        sample = _make_sample()
        for _ in range(20):
            result = flip(sample)
            self.assertIs(result, sample)


class TestRandomFlip3DFlipXOnly(unittest.TestCase):
    """Test flip_x only path (axes=('x',) with p=1.0)."""

    def test_occupancy_flipped_on_x(self):
        """Occupancy should be flipped along dim 1 (X)."""
        flip = RandomFlip3D(p=1.0, axes=('x',))
        occ = torch.zeros(1, 4, 4, 4)
        occ[0, 0, 1, 2] = 1.0

        sample = {
            'history_occupancy': occ.clone(),
            'future_occupancy': occ.clone(),
            'history_poses': torch.zeros(1, 15),
            'future_poses': torch.zeros(1, 15),
        }
        result = flip(sample)
        # After X flip: dim 1 index 0 -> index 3
        self.assertAlmostEqual(result['history_occupancy'][0, 3, 1, 2].item(), 1.0)
        self.assertAlmostEqual(result['future_occupancy'][0, 3, 1, 2].item(), 1.0)

    def test_pose_x_negated(self):
        """Flip X: negate x position, compose rotation with flip_x matrix, negate vx, wy, wz."""
        flip = RandomFlip3D(p=1.0, axes=('x',))
        # 15D: [x, y, z, r1x, r1y, r1z, r2x, r2y, r2z, vx, vy, vz, wx, wy, wz]
        pose = _make_15d_pose(x=1, y=2, z=3, vx=4, vy=5, vz=6, wx=7, wy=8, wz=9)
        sample = {
            'history_occupancy': torch.zeros(1, 4, 4, 4),
            'future_occupancy': torch.zeros(1, 4, 4, 4),
            'history_poses': pose.clone(),
            'future_poses': pose.clone(),
        }
        result = flip(sample)
        p = result['history_poses'][0]

        # Position
        self.assertAlmostEqual(p[0].item(), -1.0)   # x negated
        self.assertAlmostEqual(p[1].item(), 2.0)     # y unchanged
        self.assertAlmostEqual(p[2].item(), 3.0)     # z unchanged

        # Rotation: flip_x matrix * identity = flip_x matrix
        # flip_x = diag(-1, 1, 1), so rot6d should be [-1,0,0, 0,1,0]
        flip_mat = _get_flip_matrix(True, False)
        expected_mat = flip_mat @ torch.eye(3)  # flip_x * identity
        expected_6d = matrix_to_rotation_6d(expected_mat)
        torch.testing.assert_close(p[3:9], expected_6d, atol=1e-5, rtol=1e-5)

        # Linear velocity
        self.assertAlmostEqual(p[9].item(), -4.0)    # vx negated
        self.assertAlmostEqual(p[10].item(), 5.0)    # vy unchanged
        self.assertAlmostEqual(p[11].item(), 6.0)    # vz unchanged

        # Angular velocity
        self.assertAlmostEqual(p[12].item(), 7.0)    # wx unchanged
        self.assertAlmostEqual(p[13].item(), -8.0)   # wy negated
        self.assertAlmostEqual(p[14].item(), -9.0)   # wz negated

    def test_short_pose_no_angular_velocity(self):
        """Poses with shape[-1] <= 12 should skip angular velocity negation."""
        flip = RandomFlip3D(p=1.0, axes=('x',))
        # 12D pose: [x, y, z, r1x, r1y, r1z, r2x, r2y, r2z, vx, vy, vz]
        pose = torch.tensor([[1, 2, 3, 1, 0, 0, 0, 1, 0, 4, 5, 6]], dtype=torch.float32)
        sample = {
            'history_occupancy': torch.zeros(1, 4, 4, 4),
            'future_occupancy': torch.zeros(1, 4, 4, 4),
            'history_poses': pose.clone(),
            'future_poses': pose.clone(),
        }
        result = flip(sample)
        p = result['history_poses'][0]
        self.assertEqual(p.shape[0], 12)
        self.assertAlmostEqual(p[0].item(), -1.0)   # x negated
        self.assertAlmostEqual(p[9].item(), -4.0)   # vx negated


class TestRandomFlip3DFlipYOnly(unittest.TestCase):
    """Test flip_y only path (axes=('y',) with p=1.0)."""

    def test_occupancy_flipped_on_y(self):
        """Occupancy should be flipped along dim 2 (Y)."""
        flip = RandomFlip3D(p=1.0, axes=('y',))
        occ = torch.zeros(1, 4, 4, 4)
        occ[0, 1, 0, 2] = 1.0

        sample = {
            'history_occupancy': occ.clone(),
            'future_occupancy': occ.clone(),
            'history_poses': torch.zeros(1, 15),
            'future_poses': torch.zeros(1, 15),
        }
        result = flip(sample)
        # After Y flip: dim 2 index 0 -> index 3
        self.assertAlmostEqual(result['history_occupancy'][0, 1, 3, 2].item(), 1.0)

    def test_pose_y_negated(self):
        """Flip Y: negate y position, compose rotation with flip_y matrix, negate vy, wx, wz."""
        flip = RandomFlip3D(p=1.0, axes=('y',))
        pose = _make_15d_pose(x=1, y=2, z=3, vx=4, vy=5, vz=6, wx=7, wy=8, wz=9)
        sample = {
            'history_occupancy': torch.zeros(1, 4, 4, 4),
            'future_occupancy': torch.zeros(1, 4, 4, 4),
            'history_poses': pose.clone(),
            'future_poses': pose.clone(),
        }
        result = flip(sample)
        p = result['history_poses'][0]

        self.assertAlmostEqual(p[0].item(), 1.0)     # x unchanged
        self.assertAlmostEqual(p[1].item(), -2.0)    # y negated
        self.assertAlmostEqual(p[2].item(), 3.0)     # z unchanged

        # Rotation: flip_y matrix * identity = flip_y matrix
        flip_mat = _get_flip_matrix(False, True)
        expected_mat = flip_mat @ torch.eye(3)
        expected_6d = matrix_to_rotation_6d(expected_mat)
        torch.testing.assert_close(p[3:9], expected_6d, atol=1e-5, rtol=1e-5)

        # Linear velocity
        self.assertAlmostEqual(p[9].item(), 4.0)     # vx unchanged
        self.assertAlmostEqual(p[10].item(), -5.0)   # vy negated
        self.assertAlmostEqual(p[11].item(), 6.0)    # vz unchanged

        # Angular velocity
        self.assertAlmostEqual(p[12].item(), -7.0)   # wx negated
        self.assertAlmostEqual(p[13].item(), 8.0)    # wy unchanged
        self.assertAlmostEqual(p[14].item(), -9.0)   # wz negated

    def test_short_pose_no_angular_velocity(self):
        """Poses with shape[-1] <= 12 should skip angular velocity negation."""
        flip = RandomFlip3D(p=1.0, axes=('y',))
        # 12D pose: [x, y, z, r1x, r1y, r1z, r2x, r2y, r2z, vx, vy, vz]
        pose = torch.tensor([[1, 2, 3, 1, 0, 0, 0, 1, 0, 4, 5, 6]], dtype=torch.float32)
        sample = {
            'history_occupancy': torch.zeros(1, 4, 4, 4),
            'future_occupancy': torch.zeros(1, 4, 4, 4),
            'history_poses': pose.clone(),
            'future_poses': pose.clone(),
        }
        result = flip(sample)
        p = result['history_poses'][0]
        self.assertAlmostEqual(p[1].item(), -2.0)    # y negated
        self.assertAlmostEqual(p[10].item(), -5.0)   # vy negated


class TestRandomFlip3DBothFlips(unittest.TestCase):
    """Test both flip_x and flip_y path (axes=('x','y') with p=1.0)."""

    def test_occupancy_flipped_on_both(self):
        """Occupancy should be flipped along both X and Y dims."""
        flip = RandomFlip3D(p=1.0, axes=('x', 'y'))
        occ = torch.zeros(1, 4, 4, 4)
        occ[0, 0, 0, 0] = 1.0

        sample = {
            'history_occupancy': occ.clone(),
            'future_occupancy': occ.clone(),
            'history_poses': torch.zeros(1, 15),
            'future_poses': torch.zeros(1, 15),
        }
        result = flip(sample)
        self.assertAlmostEqual(result['history_occupancy'][0, 3, 3, 0].item(), 1.0)
        self.assertAlmostEqual(result['history_occupancy'][0, 0, 0, 0].item(), 0.0)

    def test_pose_both_flipped(self):
        """Both flips: negate x, y, compose rotation with flip_xy, negate vx, vy."""
        flip = RandomFlip3D(p=1.0, axes=('x', 'y'))
        pose = _make_15d_pose(x=1, y=2, z=3, vx=4, vy=5, vz=6, wx=7, wy=8, wz=9)
        sample = {
            'history_occupancy': torch.zeros(1, 4, 4, 4),
            'future_occupancy': torch.zeros(1, 4, 4, 4),
            'history_poses': pose.clone(),
            'future_poses': pose.clone(),
        }
        result = flip(sample)
        p = result['history_poses'][0]

        self.assertAlmostEqual(p[0].item(), -1.0)    # x negated
        self.assertAlmostEqual(p[1].item(), -2.0)    # y negated
        self.assertAlmostEqual(p[2].item(), 3.0)     # z unchanged

        # Rotation: flip_xy matrix * identity = flip_xy = diag(-1, -1, 1)
        flip_mat = _get_flip_matrix(True, True)
        expected_mat = flip_mat @ torch.eye(3)
        expected_6d = matrix_to_rotation_6d(expected_mat)
        torch.testing.assert_close(p[3:9], expected_6d, atol=1e-5, rtol=1e-5)

        # Linear velocity
        self.assertAlmostEqual(p[9].item(), -4.0)    # vx negated
        self.assertAlmostEqual(p[10].item(), -5.0)   # vy negated
        self.assertAlmostEqual(p[11].item(), 6.0)    # vz unchanged

        # Angular velocity: flip_x negates wy, wz; flip_y negates wx, wz
        # Combined: wx negated (by y), wy negated (by x), wz negated twice (unchanged)
        self.assertAlmostEqual(p[12].item(), -7.0)   # wx negated (by flip_y)
        self.assertAlmostEqual(p[13].item(), -8.0)   # wy negated (by flip_x)
        self.assertAlmostEqual(p[14].item(), 9.0)    # wz double-negated = unchanged

    def test_short_pose_both_flips(self):
        """Both flips with shape[-1] <= 12 should skip angular velocity."""
        flip = RandomFlip3D(p=1.0, axes=('x', 'y'))
        # 12D pose: [x, y, z, r1x, r1y, r1z, r2x, r2y, r2z, vx, vy, vz]
        pose = torch.tensor([[1, 2, 3, 1, 0, 0, 0, 1, 0, 4, 5, 6]], dtype=torch.float32)
        sample = {
            'history_occupancy': torch.zeros(1, 4, 4, 4),
            'future_occupancy': torch.zeros(1, 4, 4, 4),
            'history_poses': pose.clone(),
            'future_poses': pose.clone(),
        }
        result = flip(sample)
        p = result['history_poses'][0]
        self.assertAlmostEqual(p[0].item(), -1.0)
        self.assertAlmostEqual(p[1].item(), -2.0)
        self.assertAlmostEqual(p[9].item(), -4.0)
        self.assertAlmostEqual(p[10].item(), -5.0)


class TestRandomFlip3DNonTensorAndPassthrough(unittest.TestCase):
    """Test non-tensor values and extra keys in RandomFlip3D."""

    def test_non_tensor_occupancy_passed_through(self):
        """Non-tensor occupancy values should be passed through unchanged."""
        flip = RandomFlip3D(p=1.0, axes=('x',))
        sample = {
            'history_occupancy': "not_a_tensor",
            'future_occupancy': None,
            'history_poses': torch.zeros(1, 15),
            'future_poses': torch.zeros(1, 15),
        }
        result = flip(sample)
        self.assertEqual(result['history_occupancy'], "not_a_tensor")
        self.assertIsNone(result['future_occupancy'])

    def test_non_tensor_poses_passed_through(self):
        """Non-tensor pose values should be passed through unchanged."""
        flip = RandomFlip3D(p=1.0, axes=('x',))
        sample = {
            'history_occupancy': torch.zeros(1, 4, 4, 4),
            'future_occupancy': torch.zeros(1, 4, 4, 4),
            'history_poses': [1, 2, 3],
            'future_poses': None,
        }
        result = flip(sample)
        self.assertEqual(result['history_poses'], [1, 2, 3])
        self.assertIsNone(result['future_poses'])

    def test_extra_keys_passed_through(self):
        """Keys other than occupancy/poses should be passed through unchanged."""
        flip = RandomFlip3D(p=1.0, axes=('x',))
        sample = _make_sample_with_extras(
            domain_tag='sim',
            metadata={'scene': 'test'},
            agent_type=1,
        )
        result = flip(sample)
        self.assertEqual(result['domain_tag'], 'sim')
        self.assertEqual(result['metadata'], {'scene': 'test'})
        self.assertEqual(result['agent_type'], 1)

    def test_future_poses_also_transformed(self):
        """Both history_poses and future_poses should be transformed."""
        flip = RandomFlip3D(p=1.0, axes=('x',))
        pose = _make_15d_pose(x=5, vx=3)
        sample = {
            'history_occupancy': torch.zeros(1, 4, 4, 4),
            'future_occupancy': torch.zeros(1, 4, 4, 4),
            'history_poses': pose.clone(),
            'future_poses': pose.clone(),
        }
        result = flip(sample)
        self.assertAlmostEqual(result['history_poses'][0, 0].item(), -5.0)
        self.assertAlmostEqual(result['future_poses'][0, 0].item(), -5.0)


# =============================================================================
# RandomRotate90 tests
# =============================================================================


class TestRandomRotate90NoRotation(unittest.TestCase):
    """Test that RandomRotate90 returns sample unchanged when p condition fails."""

    def test_p_zero_no_rotation(self):
        """With p=0, no rotation should ever occur."""
        rot = RandomRotate90(p=0.0)
        sample = _make_sample()
        for _ in range(20):
            result = rot(sample)
            self.assertIs(result, sample)

    def test_low_p_sometimes_no_rotation(self):
        """With very low p, most calls should return sample unchanged."""
        rot = RandomRotate90(p=0.001)
        sample = _make_sample()
        unchanged_count = 0
        for _ in range(100):
            result = rot(sample)
            if result is sample:
                unchanged_count += 1
        self.assertGreater(unchanged_count, 90)


class TestRandomRotate90RotatePosition2D(unittest.TestCase):
    """Test the _rotate_position_2d helper for all k values."""

    def setUp(self):
        self.rot = RandomRotate90(p=1.0)

    def test_k1_90_degrees(self):
        """k=1 (90 CCW): (x, y) -> (-y, x)."""
        pos = torch.tensor([[3.0, 4.0]])
        result = self.rot._rotate_position_2d(pos, k=1)
        torch.testing.assert_close(result, torch.tensor([[-4.0, 3.0]]))

    def test_k2_180_degrees(self):
        """k=2 (180): (x, y) -> (-x, -y)."""
        pos = torch.tensor([[3.0, 4.0]])
        result = self.rot._rotate_position_2d(pos, k=2)
        torch.testing.assert_close(result, torch.tensor([[-3.0, -4.0]]))

    def test_k3_270_degrees(self):
        """k=3 (270 CCW): (x, y) -> (y, -x)."""
        pos = torch.tensor([[3.0, 4.0]])
        result = self.rot._rotate_position_2d(pos, k=3)
        torch.testing.assert_close(result, torch.tensor([[4.0, -3.0]]))

    def test_k0_no_rotation(self):
        """k=0 (or any other value) should return pos unchanged."""
        pos = torch.tensor([[3.0, 4.0]])
        result = self.rot._rotate_position_2d(pos, k=0)
        torch.testing.assert_close(result, pos)

    def test_k4_no_rotation(self):
        """k=4 falls to else branch, returns pos unchanged."""
        pos = torch.tensor([[3.0, 4.0]])
        result = self.rot._rotate_position_2d(pos, k=4)
        torch.testing.assert_close(result, pos)

    def test_batch_positions(self):
        """Should work correctly with batched positions."""
        pos = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]])
        result = self.rot._rotate_position_2d(pos, k=1)
        expected = torch.tensor([[0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]])
        torch.testing.assert_close(result, expected)


class TestGetZRotationMatrix(unittest.TestCase):
    """Test _get_z_rotation_matrix for all k values."""

    def test_k1_matrix(self):
        """k=1 => 90 deg rotation matrix around Z."""
        R = _get_z_rotation_matrix(1)
        expected = torch.tensor([
            [0, -1, 0],
            [1,  0, 0],
            [0,  0, 1],
        ], dtype=torch.float32)
        torch.testing.assert_close(R, expected, atol=1e-6, rtol=1e-6)

    def test_k2_matrix(self):
        """k=2 => 180 deg rotation matrix around Z."""
        R = _get_z_rotation_matrix(2)
        expected = torch.tensor([
            [-1,  0, 0],
            [ 0, -1, 0],
            [ 0,  0, 1],
        ], dtype=torch.float32)
        torch.testing.assert_close(R, expected, atol=1e-6, rtol=1e-6)

    def test_k3_matrix(self):
        """k=3 => 270 deg rotation matrix around Z."""
        R = _get_z_rotation_matrix(3)
        expected = torch.tensor([
            [ 0, 1, 0],
            [-1, 0, 0],
            [ 0, 0, 1],
        ], dtype=torch.float32)
        torch.testing.assert_close(R, expected, atol=1e-6, rtol=1e-6)

    def test_matrix_is_orthogonal(self):
        """All rotation matrices should be orthogonal (R^T R = I)."""
        for k in [1, 2, 3]:
            R = _get_z_rotation_matrix(k)
            product = R.T @ R
            torch.testing.assert_close(product, torch.eye(3), atol=1e-6, rtol=1e-6,
                                       msg=f"k={k} rotation matrix not orthogonal")

    def test_matrix_dtype(self):
        """Rotation matrix should be float32."""
        R = _get_z_rotation_matrix(1)
        self.assertEqual(R.dtype, torch.float32)


class TestRandomRotate90FullTransform(unittest.TestCase):
    """Test RandomRotate90 __call__ for various k values."""

    def _force_rotation(self, sample, k):
        """Apply RandomRotate90 with a forced k value."""
        rot = RandomRotate90(p=1.0)
        # Patch random to force specific k
        original_random = random.random
        original_randint = random.randint
        random.random = lambda: 0.0  # Always below p=1.0
        random.randint = lambda a, b: k
        try:
            result = rot(sample)
        finally:
            random.random = original_random
            random.randint = original_randint
        return result

    def test_occupancy_rotated_k1(self):
        """k=1: occupancy should be rotated 90 deg in XY plane."""
        occ = torch.zeros(1, 4, 4, 4)
        occ[0, 0, 1, 2] = 1.0
        pose = torch.tensor([ZERO_POSE_15D], dtype=torch.float32)
        sample = {
            'history_occupancy': occ.clone(),
            'future_occupancy': occ.clone(),
            'history_poses': pose.clone(),
            'future_poses': pose.clone(),
        }
        result = self._force_rotation(sample, k=1)
        rotated_occ = torch.rot90(occ, k=1, dims=[1, 2])
        torch.testing.assert_close(result['history_occupancy'], rotated_occ)

    def test_occupancy_rotated_k2(self):
        """k=2: occupancy should be rotated 180 deg."""
        occ = torch.zeros(1, 4, 4, 4)
        occ[0, 0, 0, 0] = 1.0
        pose = torch.tensor([ZERO_POSE_15D], dtype=torch.float32)
        sample = {
            'history_occupancy': occ.clone(),
            'future_occupancy': occ.clone(),
            'history_poses': pose.clone(),
            'future_poses': pose.clone(),
        }
        result = self._force_rotation(sample, k=2)
        # After 180 deg: [0,0,0,0] -> [0,3,3,0]
        self.assertAlmostEqual(result['history_occupancy'][0, 3, 3, 0].item(), 1.0)

    def test_occupancy_rotated_k3(self):
        """k=3: occupancy should be rotated 270 deg."""
        occ = torch.zeros(1, 4, 4, 4)
        occ[0, 0, 0, 0] = 1.0
        pose = torch.tensor([ZERO_POSE_15D], dtype=torch.float32)
        sample = {
            'history_occupancy': occ.clone(),
            'future_occupancy': occ.clone(),
            'history_poses': pose.clone(),
            'future_poses': pose.clone(),
        }
        result = self._force_rotation(sample, k=3)
        rotated_occ = torch.rot90(occ, k=3, dims=[1, 2])
        torch.testing.assert_close(result['history_occupancy'], rotated_occ)

    def test_position_rotated(self):
        """Position (x,y) should be rotated for each k."""
        for k in [1, 2, 3]:
            pose = _make_15d_pose(x=3.0, y=4.0, z=5.0)
            sample = {
                'history_occupancy': torch.zeros(1, 4, 4, 4),
                'future_occupancy': torch.zeros(1, 4, 4, 4),
                'history_poses': pose.clone(),
                'future_poses': pose.clone(),
            }
            result = self._force_rotation(sample, k=k)
            rot = RandomRotate90(p=1.0)
            expected_pos = rot._rotate_position_2d(pose[:, :2], k)
            torch.testing.assert_close(
                result['history_poses'][:, :2], expected_pos,
                msg=f"Position rotation failed for k={k}"
            )

    def test_velocity_rotated(self):
        """Linear velocity (vx, vy) at indices 9:11 should be rotated."""
        for k in [1, 2, 3]:
            pose = _make_15d_pose(vx=2.0, vy=3.0)
            sample = {
                'history_occupancy': torch.zeros(1, 4, 4, 4),
                'future_occupancy': torch.zeros(1, 4, 4, 4),
                'history_poses': pose.clone(),
                'future_poses': pose.clone(),
            }
            result = self._force_rotation(sample, k=k)
            rot = RandomRotate90(p=1.0)
            expected_vel = rot._rotate_position_2d(pose[:, 9:11], k)
            torch.testing.assert_close(
                result['history_poses'][:, 9:11], expected_vel,
                msg=f"Velocity rotation failed for k={k}"
            )

    def test_angular_velocity_rotated(self):
        """Angular velocity (wx, wy) at indices 12:14 should be rotated."""
        for k in [1, 2, 3]:
            pose = _make_15d_pose(wx=5.0, wy=7.0, wz=9.0)
            sample = {
                'history_occupancy': torch.zeros(1, 4, 4, 4),
                'future_occupancy': torch.zeros(1, 4, 4, 4),
                'history_poses': pose.clone(),
                'future_poses': pose.clone(),
            }
            result = self._force_rotation(sample, k=k)
            rot = RandomRotate90(p=1.0)
            expected_ang = rot._rotate_position_2d(pose[:, 12:14], k)
            torch.testing.assert_close(
                result['history_poses'][:, 12:14], expected_ang,
                msg=f"Angular velocity rotation failed for k={k}"
            )
            # wz should be unchanged
            self.assertAlmostEqual(
                result['history_poses'][0, 14].item(), 9.0,
                msg=f"wz should be unchanged for k={k}"
            )

    def test_rotation_6d_valid_after_rotate(self):
        """After rotation, 6D rotation should reconstruct a valid rotation matrix."""
        pose = torch.tensor([ZERO_POSE_15D], dtype=torch.float32)
        sample = {
            'history_occupancy': torch.zeros(1, 4, 4, 4),
            'future_occupancy': torch.zeros(1, 4, 4, 4),
            'history_poses': pose.clone(),
            'future_poses': pose.clone(),
        }
        result = self._force_rotation(sample, k=1)
        rot6d = result['history_poses'][0, 3:9]
        R = rotation_6d_to_matrix(rot6d)
        # R should be orthogonal: R^T R = I
        product = R.T @ R
        torch.testing.assert_close(product, torch.eye(3), atol=1e-5, rtol=1e-5,
                                   msg="Rotation matrix should be orthogonal after rotation")

    def test_identity_rotated_k1_gives_90_deg_6d(self):
        """Identity rotation rotated by 90 deg should give expected 6D representation.

        The pipeline does: rot_mat @ identity_mat -> matrix_to_rotation_6d -> result_6d.
        We verify the 6D output matches what matrix_to_rotation_6d produces for the
        90-degree rotation matrix.
        """
        pose = torch.tensor([ZERO_POSE_15D], dtype=torch.float32)
        sample = {
            'history_occupancy': torch.zeros(1, 4, 4, 4),
            'future_occupancy': torch.zeros(1, 4, 4, 4),
            'history_poses': pose.clone(),
            'future_poses': pose.clone(),
        }
        result = self._force_rotation(sample, k=1)
        rot6d = result['history_poses'][0, 3:9]
        # The expected 6D is matrix_to_rotation_6d applied to the 90-deg rotation matrix
        expected_6d = matrix_to_rotation_6d(_get_z_rotation_matrix(1))
        torch.testing.assert_close(rot6d, expected_6d, atol=1e-5, rtol=1e-5)

    def test_z_unchanged(self):
        """Z position should be unchanged after rotation."""
        pose = _make_15d_pose(x=1.0, y=2.0, z=99.0)
        sample = {
            'history_occupancy': torch.zeros(1, 4, 4, 4),
            'future_occupancy': torch.zeros(1, 4, 4, 4),
            'history_poses': pose.clone(),
            'future_poses': pose.clone(),
        }
        result = self._force_rotation(sample, k=1)
        self.assertAlmostEqual(result['history_poses'][0, 2].item(), 99.0)

    def test_multiple_timesteps(self):
        """Rotation should apply to each timestep independently."""
        poses = torch.tensor([
            [1.0, 0.0, 0.0] + IDENTITY_ROT6D + [0, 0, 0, 0, 0, 0],
            [0.0, 1.0, 0.0] + IDENTITY_ROT6D + [0, 0, 0, 0, 0, 0],
        ], dtype=torch.float32)
        sample = {
            'history_occupancy': torch.zeros(2, 4, 4, 4),
            'future_occupancy': torch.zeros(2, 4, 4, 4),
            'history_poses': poses.clone(),
            'future_poses': poses.clone(),
        }
        result = self._force_rotation(sample, k=1)
        # t=0: (1,0) -> (0,1) after 90 CCW
        self.assertAlmostEqual(result['history_poses'][0, 0].item(), 0.0, places=5)
        self.assertAlmostEqual(result['history_poses'][0, 1].item(), 1.0, places=5)
        # t=1: (0,1) -> (-1,0) after 90 CCW
        self.assertAlmostEqual(result['history_poses'][1, 0].item(), -1.0, places=5)
        self.assertAlmostEqual(result['history_poses'][1, 1].item(), 0.0, places=5)


class TestRandomRotate90NonTensorPassthrough(unittest.TestCase):
    """Test that non-tensor and extra keys are passed through by RandomRotate90."""

    def test_non_tensor_occupancy(self):
        """Non-tensor occupancy values should be passed through unchanged."""
        rot = RandomRotate90(p=1.0)
        # Force rotation to trigger
        original_random = random.random
        original_randint = random.randint
        random.random = lambda: 0.0
        random.randint = lambda a, b: 1
        try:
            sample = {
                'history_occupancy': "not_a_tensor",
                'future_occupancy': None,
                'history_poses': torch.zeros(1, 15),
                'future_poses': torch.zeros(1, 15),
            }
            result = rot(sample)
            self.assertEqual(result['history_occupancy'], "not_a_tensor")
            self.assertIsNone(result['future_occupancy'])
        finally:
            random.random = original_random
            random.randint = original_randint

    def test_non_tensor_poses(self):
        """Non-tensor pose values should be passed through unchanged."""
        rot = RandomRotate90(p=1.0)
        original_random = random.random
        original_randint = random.randint
        random.random = lambda: 0.0
        random.randint = lambda a, b: 1
        try:
            sample = {
                'history_occupancy': torch.zeros(1, 4, 4, 4),
                'future_occupancy': torch.zeros(1, 4, 4, 4),
                'history_poses': "string_pose",
                'future_poses': 42,
            }
            result = rot(sample)
            self.assertEqual(result['history_poses'], "string_pose")
            self.assertEqual(result['future_poses'], 42)
        finally:
            random.random = original_random
            random.randint = original_randint

    def test_extra_keys_passthrough(self):
        """Extra keys should survive rotation transform."""
        rot = RandomRotate90(p=1.0)
        original_random = random.random
        original_randint = random.randint
        random.random = lambda: 0.0
        random.randint = lambda a, b: 2
        try:
            sample = _make_sample_with_extras(domain_tag='real', scene_id=7)
            result = rot(sample)
            self.assertEqual(result['domain_tag'], 'real')
            self.assertEqual(result['scene_id'], 7)
        finally:
            random.random = original_random
            random.randint = original_randint


# =============================================================================
# OccupancyDropout tests
# =============================================================================


class TestOccupancyDropoutPZero(unittest.TestCase):
    """Test OccupancyDropout with p=0.0 (no dropout)."""

    def test_no_dropout(self):
        """p=0.0 should leave history_occupancy unchanged."""
        dropout = OccupancyDropout(p=0.0)
        occ = torch.ones(2, 4, 4, 4)
        sample = {'history_occupancy': occ.clone(), 'future_occupancy': occ.clone()}
        result = dropout(sample)
        torch.testing.assert_close(result['history_occupancy'], occ)


class TestOccupancyDropoutPOne(unittest.TestCase):
    """Test OccupancyDropout with p=1.0 (all dropped)."""

    def test_all_dropped(self):
        """p=1.0 should zero out all occupied voxels in history_occupancy."""
        dropout = OccupancyDropout(p=1.0)
        occ = torch.ones(2, 4, 4, 4)
        sample = {'history_occupancy': occ.clone(), 'future_occupancy': occ.clone()}
        result = dropout(sample)
        # All occupied voxels should be zeroed (since rand > 1.0 is always False)
        self.assertAlmostEqual(result['history_occupancy'].sum().item(), 0.0)


class TestOccupancyDropoutIntermediate(unittest.TestCase):
    """Test OccupancyDropout with intermediate p values."""

    def test_statistical_dropout(self):
        """With p=0.5, approximately half of occupied voxels should be dropped."""
        torch.manual_seed(42)
        dropout = OccupancyDropout(p=0.5)
        # All occupied
        occ = torch.ones(10, 8, 8, 8)
        sample = {'history_occupancy': occ.clone()}
        result = dropout(sample)
        total = occ.numel()
        remaining = result['history_occupancy'].sum().item()
        ratio = remaining / total
        # Should be roughly 0.5 (allow wide margin for randomness)
        self.assertGreater(ratio, 0.3)
        self.assertLess(ratio, 0.7)

    def test_only_occupied_voxels_affected(self):
        """Empty voxels (value <= 0.5) should NOT be affected by dropout."""
        torch.manual_seed(42)
        dropout = OccupancyDropout(p=0.5)
        occ = torch.zeros(2, 4, 4, 4)
        # Only set a few voxels to occupied
        occ[0, 0, 0, 0] = 1.0
        occ[0, 1, 1, 1] = 1.0
        occ[0, 2, 2, 2] = 1.0
        sample = {'history_occupancy': occ.clone()}
        result = dropout(sample)
        # All originally-empty voxels should still be zero
        empty_mask = occ <= 0.5
        self.assertAlmostEqual(result['history_occupancy'][empty_mask].sum().item(), 0.0)


class TestOccupancyDropoutFutureUntouched(unittest.TestCase):
    """Test that future_occupancy is never modified by dropout."""

    def test_future_untouched(self):
        """future_occupancy should be identical before and after dropout."""
        dropout = OccupancyDropout(p=0.9)
        future_occ = torch.ones(3, 4, 4, 4)
        sample = {
            'history_occupancy': torch.ones(2, 4, 4, 4),
            'future_occupancy': future_occ.clone(),
        }
        result = dropout(sample)
        torch.testing.assert_close(result['future_occupancy'], future_occ)


class TestOccupancyDropoutPassthrough(unittest.TestCase):
    """Test that non-occupancy keys are passed through by OccupancyDropout."""

    def test_non_occupancy_keys(self):
        """All non-history_occupancy keys should be passed through unchanged."""
        dropout = OccupancyDropout(p=0.5)
        sample = _make_sample_with_extras(
            domain_tag='sim',
            history_poses=torch.randn(2, 15),
            future_poses=torch.randn(3, 15),
        )
        original_poses = sample['history_poses'].clone()
        result = dropout(sample)
        torch.testing.assert_close(result['history_poses'], original_poses)
        self.assertEqual(result['domain_tag'], 'sim')

    def test_non_tensor_history_occupancy(self):
        """Non-tensor history_occupancy should be passed through unchanged."""
        dropout = OccupancyDropout(p=0.5)
        sample = {'history_occupancy': "not_a_tensor", 'other': 42}
        result = dropout(sample)
        self.assertEqual(result['history_occupancy'], "not_a_tensor")
        self.assertEqual(result['other'], 42)


class TestOccupancyDropoutDoesNotMutateInput(unittest.TestCase):
    """Test that OccupancyDropout does not modify the input tensor."""

    def test_input_unchanged(self):
        """Original input tensor should not be modified."""
        dropout = OccupancyDropout(p=0.9)
        occ = torch.ones(2, 4, 4, 4)
        original = occ.clone()
        sample = {'history_occupancy': occ}
        _ = dropout(sample)
        torch.testing.assert_close(occ, original)


# =============================================================================
# Compose tests
# =============================================================================


class TestComposeEmpty(unittest.TestCase):
    """Test Compose with an empty transform list."""

    def test_empty_compose(self):
        """Empty Compose should return sample unchanged."""
        compose = Compose([])
        sample = _make_sample()
        result = compose(sample)
        self.assertIs(result, sample)


class TestComposeSingle(unittest.TestCase):
    """Test Compose with a single transform."""

    def test_single_transform(self):
        """Compose with one transform should apply that transform."""
        # Use a lambda that adds a key
        transform = lambda s: {**s, 'added_key': True}
        compose = Compose([transform])
        sample = _make_sample()
        result = compose(sample)
        self.assertTrue(result['added_key'])
        self.assertIn('history_occupancy', result)


class TestComposeMultiple(unittest.TestCase):
    """Test Compose with multiple transforms applied in order."""

    def test_sequential_application(self):
        """Transforms should be applied in order."""
        call_order = []

        def t1(s):
            call_order.append(1)
            return {**s, 'step': 1}

        def t2(s):
            call_order.append(2)
            self.assertEqual(s['step'], 1)  # t1 ran first
            return {**s, 'step': 2}

        def t3(s):
            call_order.append(3)
            self.assertEqual(s['step'], 2)  # t2 ran second
            return {**s, 'step': 3}

        compose = Compose([t1, t2, t3])
        sample = _make_sample()
        result = compose(sample)
        self.assertEqual(call_order, [1, 2, 3])
        self.assertEqual(result['step'], 3)

    def test_compose_with_real_transforms(self):
        """Compose with real transforms should not raise."""
        compose = Compose([
            RandomFlip3D(p=0.0),       # no flip
            RandomRotate90(p=0.0),     # no rotation
            OccupancyDropout(p=0.0),   # no dropout
        ])
        sample = _make_sample()
        result = compose(sample)
        # No transforms should have been applied
        torch.testing.assert_close(result['history_occupancy'], sample['history_occupancy'])


# =============================================================================
# get_train_transforms tests
# =============================================================================


class TestGetTrainTransforms(unittest.TestCase):
    """Test the get_train_transforms factory function."""

    def test_returns_compose(self):
        """Should return a Compose instance."""
        transforms = get_train_transforms()
        self.assertIsInstance(transforms, Compose)

    def test_default_params(self):
        """Default parameters should produce 3 transforms."""
        transforms = get_train_transforms()
        self.assertEqual(len(transforms.transforms), 3)
        self.assertIsInstance(transforms.transforms[0], RandomFlip3D)
        self.assertIsInstance(transforms.transforms[1], RandomRotate90)
        self.assertIsInstance(transforms.transforms[2], OccupancyDropout)

    def test_custom_params(self):
        """Custom parameters should be forwarded to individual transforms."""
        transforms = get_train_transforms(flip_p=0.3, rotate_p=0.7, dropout_p=0.2)
        flip = transforms.transforms[0]
        rotate = transforms.transforms[1]
        dropout = transforms.transforms[2]
        self.assertAlmostEqual(flip.p, 0.3)
        self.assertAlmostEqual(rotate.p, 0.7)
        self.assertAlmostEqual(dropout.p, 0.2)

    def test_callable(self):
        """Returned Compose should be callable with a sample dict."""
        transforms = get_train_transforms(flip_p=0.0, rotate_p=0.0, dropout_p=0.0)
        sample = _make_sample()
        result = transforms(sample)
        self.assertIn('history_occupancy', result)
        self.assertIn('future_occupancy', result)

    def test_zero_probabilities(self):
        """All zero probabilities should leave sample unchanged."""
        transforms = get_train_transforms(flip_p=0.0, rotate_p=0.0, dropout_p=0.0)
        sample = _make_sample()
        result = transforms(sample)
        torch.testing.assert_close(result['history_occupancy'], sample['history_occupancy'])
        torch.testing.assert_close(result['future_occupancy'], sample['future_occupancy'])
        torch.testing.assert_close(result['history_poses'], sample['history_poses'])
        torch.testing.assert_close(result['future_poses'], sample['future_poses'])


# =============================================================================
# RandomFlip3D: default axes and init
# =============================================================================


class TestRandomFlip3DInit(unittest.TestCase):
    """Test RandomFlip3D initialization."""

    def test_default_p(self):
        """Default p should be 0.5."""
        flip = RandomFlip3D()
        self.assertAlmostEqual(flip.p, 0.5)

    def test_default_axes(self):
        """Default axes should be ('x', 'y')."""
        flip = RandomFlip3D()
        self.assertEqual(flip.axes, ('x', 'y'))

    def test_custom_axes(self):
        """Custom axes should be stored."""
        flip = RandomFlip3D(axes=('x',))
        self.assertEqual(flip.axes, ('x',))


# =============================================================================
# RandomRotate90: init
# =============================================================================


class TestRandomRotate90Init(unittest.TestCase):
    """Test RandomRotate90 initialization."""

    def test_default_p(self):
        """Default p should be 0.5."""
        rot = RandomRotate90()
        self.assertAlmostEqual(rot.p, 0.5)


# =============================================================================
# OccupancyDropout: init
# =============================================================================


class TestOccupancyDropoutInit(unittest.TestCase):
    """Test OccupancyDropout initialization."""

    def test_default_p(self):
        """Default p should be 0.1."""
        dropout = OccupancyDropout()
        self.assertAlmostEqual(dropout.p, 0.1)


# =============================================================================
# Edge cases: RandomRotate90 four-rotation cycle
# =============================================================================


class TestRandomRotate90FourCycleIdentity(unittest.TestCase):
    """Applying 4 consecutive 90 deg rotations should return to original."""

    def test_occupancy_four_rotations_identity(self):
        """4 x 90 deg rotation should be identity for occupancy."""
        rot = RandomRotate90(p=1.0)
        occ = torch.rand(2, 4, 4, 4)
        original = occ.clone()

        # Apply k=1 four times manually via rot90
        result = occ.clone()
        for _ in range(4):
            result = torch.rot90(result, k=1, dims=[1, 2])
        torch.testing.assert_close(result, original)

    def test_position_four_rotations_identity(self):
        """4 x 90 deg position rotation should be identity."""
        rot = RandomRotate90(p=1.0)
        pos = torch.tensor([[3.0, 4.0]])
        result = pos.clone()
        for _ in range(4):
            result = rot._rotate_position_2d(result, k=1)
        torch.testing.assert_close(result, pos)


# =============================================================================
# Edge case: RandomFlip3D involution (flip twice = identity)
# =============================================================================


class TestRandomFlip3DInvolution(unittest.TestCase):
    """Flipping twice on same axis should return to original."""

    def _make_valid_sample(self):
        """Make a sample with valid rotation 6D values (not random vectors).

        The flip transform goes rot6d -> matrix -> flip_mat @ matrix -> matrix_to_6d.
        If the input rot6d is NOT on SO(3), Gram-Schmidt projects it, losing info.
        For involution tests we need valid rotations so the roundtrip is lossless.
        """
        T_h, T_f = 2, 3
        grid = (4, 4, 4)
        g = torch.Generator().manual_seed(42)
        poses_h = torch.zeros(T_h, 15)
        poses_f = torch.zeros(T_f, 15)
        # Set identity rotation in all poses
        for poses in [poses_h, poses_f]:
            poses[:, 3:9] = torch.tensor(IDENTITY_ROT6D)
        # Random position and velocity
        poses_h[:, :3] = torch.randn(T_h, 3, generator=g)
        poses_h[:, 9:15] = torch.randn(T_h, 6, generator=g)
        poses_f[:, :3] = torch.randn(T_f, 3, generator=g)
        poses_f[:, 9:15] = torch.randn(T_f, 6, generator=g)
        return {
            'history_occupancy': torch.rand(T_h, *grid, generator=g),
            'future_occupancy': torch.rand(T_f, *grid, generator=g),
            'history_poses': poses_h,
            'future_poses': poses_f,
        }

    def test_flip_x_twice_is_identity(self):
        """Applying flip_x twice should give the original sample."""
        flip = RandomFlip3D(p=1.0, axes=('x',))
        sample = self._make_valid_sample()
        result1 = flip(sample)
        result2 = flip(result1)
        torch.testing.assert_close(result2['history_occupancy'], sample['history_occupancy'])
        torch.testing.assert_close(result2['history_poses'], sample['history_poses'], atol=1e-5, rtol=1e-5)

    def test_flip_y_twice_is_identity(self):
        """Applying flip_y twice should give the original sample."""
        flip = RandomFlip3D(p=1.0, axes=('y',))
        sample = self._make_valid_sample()
        result1 = flip(sample)
        result2 = flip(result1)
        torch.testing.assert_close(result2['history_occupancy'], sample['history_occupancy'])
        torch.testing.assert_close(result2['history_poses'], sample['history_poses'], atol=1e-5, rtol=1e-5)

    def test_both_flips_twice_is_identity(self):
        """Applying both flips twice should give the original sample."""
        flip = RandomFlip3D(p=1.0, axes=('x', 'y'))
        sample = self._make_valid_sample()
        result1 = flip(sample)
        result2 = flip(result1)
        torch.testing.assert_close(result2['history_occupancy'], sample['history_occupancy'])
        torch.testing.assert_close(result2['history_poses'], sample['history_poses'], atol=1e-5, rtol=1e-5)


# =============================================================================
# Edge case: OccupancyDropout with no occupied voxels
# =============================================================================


class TestOccupancyDropoutNoOccupied(unittest.TestCase):
    """Test dropout when all voxels are empty."""

    def test_all_empty_unchanged(self):
        """If no voxels are occupied, dropout should leave everything as zero."""
        dropout = OccupancyDropout(p=0.9)
        occ = torch.zeros(2, 4, 4, 4)
        sample = {'history_occupancy': occ.clone()}
        result = dropout(sample)
        self.assertAlmostEqual(result['history_occupancy'].sum().item(), 0.0)


# =============================================================================
# Edge case: RandomRotate90 with future_occupancy and future_poses
# =============================================================================


class TestRandomRotate90BothHistoryAndFuture(unittest.TestCase):
    """Test that both history and future tensors are rotated."""

    def _force_rotation(self, sample, k):
        rot = RandomRotate90(p=1.0)
        original_random = random.random
        original_randint = random.randint
        random.random = lambda: 0.0
        random.randint = lambda a, b: k
        try:
            result = rot(sample)
        finally:
            random.random = original_random
            random.randint = original_randint
        return result

    def test_both_history_and_future_occupancy_rotated(self):
        """Both history and future occupancy should be rotated identically."""
        occ_h = torch.zeros(1, 4, 4, 4)
        occ_f = torch.zeros(1, 4, 4, 4)
        occ_h[0, 0, 0, 0] = 1.0
        occ_f[0, 0, 0, 0] = 1.0
        pose = torch.tensor([ZERO_POSE_15D], dtype=torch.float32)
        sample = {
            'history_occupancy': occ_h,
            'future_occupancy': occ_f,
            'history_poses': pose.clone(),
            'future_poses': pose.clone(),
        }
        result = self._force_rotation(sample, k=2)
        # Both should have same rotated pattern
        torch.testing.assert_close(result['history_occupancy'], result['future_occupancy'])

    def test_both_history_and_future_poses_rotated(self):
        """Both history and future poses should be rotated identically."""
        pose = _make_15d_pose(x=5.0, y=3.0, vx=1.0, vy=2.0)
        sample = {
            'history_occupancy': torch.zeros(1, 4, 4, 4),
            'future_occupancy': torch.zeros(1, 4, 4, 4),
            'history_poses': pose.clone(),
            'future_poses': pose.clone(),
        }
        result = self._force_rotation(sample, k=1)
        # Both should have same rotated values for position and velocity
        torch.testing.assert_close(
            result['history_poses'][:, :2],
            result['future_poses'][:, :2],
        )
        torch.testing.assert_close(
            result['history_poses'][:, 9:11],
            result['future_poses'][:, 9:11],
        )


# =============================================================================
# Compose: verify transforms field
# =============================================================================


class TestComposeTransformsList(unittest.TestCase):
    """Test that Compose stores its transforms correctly."""

    def test_transforms_stored(self):
        """transforms attribute should match constructor argument."""
        t1 = RandomFlip3D(p=0.1)
        t2 = RandomRotate90(p=0.2)
        compose = Compose([t1, t2])
        self.assertEqual(len(compose.transforms), 2)
        self.assertIs(compose.transforms[0], t1)
        self.assertIs(compose.transforms[1], t2)


if __name__ == '__main__':
    unittest.main()

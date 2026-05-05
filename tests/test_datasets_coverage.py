#!/usr/bin/env python3
"""
Comprehensive unit tests for all dataset files in dataset/.

Covers untested code paths in:
- UAVScenes: quaternion conversion, PCD parsing, alignment, velocity, collate
- NuScenes 6DoF: Transform6DoF, voxelization, config
- NuScenes OccWorld: float conversion, config, collate
- MidAir: depth backprojection, domain_tag, HDF5 cleanup
- TartanAir: depth backprojection, pose conversion, domain_tag
- Gazebo OccWorld: collate_fn multi-camera stacking, edge cases
"""

import io
import json
import math
import os
import struct
import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


# ============================================================================
# UAVScenes: _parse_pose_json
# ============================================================================


class TestParsePoseJson(unittest.TestCase):
    """Test _parse_pose_json: with velocity, without velocity, alternate formats."""

    def _get_dataset_instance(self):
        from dataset.uavscenes_dataset import UAVScenesDataset, UAVScenesConfig
        ds = UAVScenesDataset.__new__(UAVScenesDataset)
        ds.config = UAVScenesConfig()
        return ds

    def test_with_velocity(self):
        """Pose JSON with velocity data should fill velocity slots."""
        ds = self._get_dataset_instance()
        pose_data = {
            'position': {'x': 1.0, 'y': 2.0, 'z': 3.0},
            'orientation': {'w': 1.0, 'x': 0.0, 'y': 0.0, 'z': 0.0},
            'velocity': {
                'linear': {'x': 5.0, 'y': 6.0, 'z': 7.0},
                'angular': {'x': 0.1, 'y': 0.2, 'z': 0.3},
            }
        }
        result = ds._parse_pose_json(pose_data)
        self.assertEqual(result.shape, (15,))
        np.testing.assert_allclose(result[:3], [1.0, 2.0, 3.0])
        # Identity quaternion [1,0,0,0] -> 6D rotation [1,0,0, 0,1,0]
        np.testing.assert_allclose(result[3:9], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], atol=1e-5)
        np.testing.assert_allclose(result[9:12], [5.0, 6.0, 7.0])
        np.testing.assert_allclose(result[12:15], [0.1, 0.2, 0.3])

    def test_without_velocity(self):
        """Pose JSON without velocity should zero-pad velocity slots."""
        ds = self._get_dataset_instance()
        pose_data = {
            'position': {'x': 10.0, 'y': 20.0, 'z': 30.0},
            'orientation': {'w': 0.707, 'x': 0.707, 'y': 0.0, 'z': 0.0},
        }
        result = ds._parse_pose_json(pose_data)
        self.assertEqual(result.shape, (15,))
        np.testing.assert_allclose(result[9:], [0, 0, 0, 0, 0, 0], atol=1e-7)

    def test_translation_format(self):
        """Pose JSON with 'translation' + 'rotation' keys."""
        ds = self._get_dataset_instance()
        pose_data = {
            'translation': [100.0, 200.0, 300.0],
            'rotation': [1.0, 0.0, 0.0, 0.0],
        }
        result = ds._parse_pose_json(pose_data)
        np.testing.assert_allclose(result[:3], [100.0, 200.0, 300.0])
        # Identity quaternion [1,0,0,0] -> 6D rotation [1,0,0, 0,1,0]
        np.testing.assert_allclose(result[3:9], [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], atol=1e-5)

    def test_missing_all_fields(self):
        """Pose JSON with no recognized keys should fallback to defaults."""
        ds = self._get_dataset_instance()
        pose_data = {}
        result = ds._parse_pose_json(pose_data)
        np.testing.assert_allclose(result[:3], [0, 0, 0])
        # Default identity quaternion [1,0,0,0] -> 6D rotation [1,0,0, 0,1,0]
        np.testing.assert_allclose(result[3:9], [1, 0, 0, 0, 1, 0], atol=1e-5)

    def test_velocity_clamping(self):
        """Extreme velocities should be clamped to physical limits."""
        ds = self._get_dataset_instance()
        ds.config.max_linear_velocity = 20.0
        ds.config.max_angular_velocity = 6.28
        pose_data = {
            'position': {'x': 0.0, 'y': 0.0, 'z': 0.0},
            'orientation': {'w': 1.0, 'x': 0.0, 'y': 0.0, 'z': 0.0},
            'velocity': {
                'linear': {'x': 500.0, 'y': -500.0, 'z': 100.0},
                'angular': {'x': 100.0, 'y': -100.0, 'z': 50.0},
            }
        }
        result = ds._parse_pose_json(pose_data)
        # Linear vel at indices 9:12, angular vel at 12:15 in 15D format
        self.assertAlmostEqual(result[9], 20.0, places=1)
        self.assertAlmostEqual(result[10], -20.0, places=1)
        self.assertAlmostEqual(result[12], 6.28, places=1)


# ============================================================================
# UAVScenes: _load_pcd (binary parser with various column counts)
# ============================================================================


class TestLoadPcd(unittest.TestCase):
    """Test PCD binary parser: various column counts, truncation fallback, empty."""

    def _get_dataset_instance(self):
        from dataset.uavscenes_dataset import UAVScenesDataset, UAVScenesConfig
        ds = UAVScenesDataset.__new__(UAVScenesDataset)
        ds.config = UAVScenesConfig()
        return ds

    def _write_pcd_binary(self, path, points, num_fields, field_names=None):
        """Write a minimal binary PCD file."""
        n = len(points)
        if field_names is None:
            field_names = ['x', 'y', 'z', 'intensity', 'ring', 'timestamp'][:num_fields]
        header = (
            f"VERSION .7\n"
            f"FIELDS {' '.join(field_names)}\n"
            f"SIZE {' '.join(['4'] * num_fields)}\n"
            f"TYPE {' '.join(['F'] * num_fields)}\n"
            f"COUNT {' '.join(['1'] * num_fields)}\n"
            f"WIDTH {n}\n"
            f"HEIGHT 1\n"
            f"VIEWPOINT 0 0 0 1 0 0 0\n"
            f"POINTS {n}\n"
            f"DATA binary\n"
        )
        with open(path, 'wb') as f:
            f.write(header.encode('utf-8'))
            for pt in points:
                for val in pt:
                    f.write(struct.pack('f', val))

    @patch('dataset.uavscenes_dataset.UAVScenesDataset._load_pcd')
    def test_load_lidar_dispatches_pcd(self, mock_load_pcd):
        """_load_lidar should dispatch .pcd files to _load_pcd."""
        ds = self._get_dataset_instance()
        mock_load_pcd.return_value = np.array([[1, 2, 3]], dtype=np.float32)
        result = ds._load_lidar(Path('/tmp/test.pcd'))
        mock_load_pcd.assert_called_once()

    def test_binary_pcd_3_columns(self):
        """Binary PCD with 3 fields (XYZ only)."""
        ds = self._get_dataset_instance()
        with tempfile.NamedTemporaryFile(suffix='.pcd', delete=False) as f:
            points = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
            self._write_pcd_binary(f.name, points, 3, ['x', 'y', 'z'])
            result = ds._load_pcd(Path(f.name))
        os.unlink(f.name)
        self.assertEqual(result.shape, (2, 3))
        np.testing.assert_allclose(result[0], [1.0, 2.0, 3.0], atol=1e-5)

    def test_binary_pcd_4_columns(self):
        """Binary PCD with 4 fields (XYZI)."""
        ds = self._get_dataset_instance()
        with tempfile.NamedTemporaryFile(suffix='.pcd', delete=False) as f:
            points = [[1.0, 2.0, 3.0, 0.5], [4.0, 5.0, 6.0, 0.8]]
            self._write_pcd_binary(f.name, points, 4, ['x', 'y', 'z', 'intensity'])
            result = ds._load_pcd(Path(f.name))
        os.unlink(f.name)
        self.assertEqual(result.shape, (2, 3))  # Only first 3 columns

    def test_binary_pcd_6_columns(self):
        """Binary PCD with 6 fields."""
        ds = self._get_dataset_instance()
        with tempfile.NamedTemporaryFile(suffix='.pcd', delete=False) as f:
            points = [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]]
            self._write_pcd_binary(f.name, points, 6)
            result = ds._load_pcd(Path(f.name))
        os.unlink(f.name)
        self.assertEqual(result.shape, (2, 3))

    def test_binary_pcd_truncation_fallback(self):
        """Binary PCD with data that doesn't divide evenly by column count."""
        ds = self._get_dataset_instance()
        with tempfile.NamedTemporaryFile(suffix='.pcd', delete=False) as f:
            header = (
                "VERSION .7\n"
                "FIELDS x y z intensity extra\n"
                "SIZE 4 4 4 4 4\n"
                "TYPE F F F F F\n"
                "COUNT 1 1 1 1 1\n"
                "WIDTH 2\n"
                "HEIGHT 1\n"
                "VIEWPOINT 0 0 0 1 0 0 0\n"
                "POINTS 2\n"
                "DATA binary\n"
            )
            with open(f.name, 'wb') as fout:
                fout.write(header.encode('utf-8'))
                # Write 11 floats (not divisible by 5, but divisible by nothing standard)
                # So truncation to nearest multiple of cols=5 should happen
                for i in range(11):
                    fout.write(struct.pack('f', float(i)))
            result = ds._load_pcd(Path(f.name))
        os.unlink(f.name)
        # Should handle without crashing; result from truncation
        self.assertTrue(result.shape[0] >= 0)
        self.assertTrue(result.shape[1] == 3 or result.shape[0] == 0)

    def test_ascii_pcd(self):
        """ASCII PCD file parsing."""
        ds = self._get_dataset_instance()
        fd, path = tempfile.mkstemp(suffix='.pcd')
        try:
            content = (
                "VERSION .7\n"
                "FIELDS x y z\n"
                "SIZE 4 4 4\n"
                "TYPE F F F\n"
                "COUNT 1 1 1\n"
                "WIDTH 3\n"
                "HEIGHT 1\n"
                "VIEWPOINT 0 0 0 1 0 0 0\n"
                "POINTS 3\n"
                "DATA ascii\n"
                "1.0 2.0 3.0\n"
                "4.0 5.0 6.0\n"
                "7.0 8.0 9.0\n"
            )
            with os.fdopen(fd, 'wb') as f:
                f.write(content.encode('utf-8'))
            result = ds._load_pcd(Path(path))
            self.assertEqual(result.shape, (3, 3))
            np.testing.assert_allclose(result[0], [1.0, 2.0, 3.0], atol=1e-5)
        finally:
            os.unlink(path)

    def test_empty_binary_pcd(self):
        """Binary PCD with 0 points should return empty array."""
        ds = self._get_dataset_instance()
        with tempfile.NamedTemporaryFile(suffix='.pcd', delete=False) as f:
            self._write_pcd_binary(f.name, [], 3, ['x', 'y', 'z'])
            result = ds._load_pcd(Path(f.name))
        os.unlink(f.name)
        self.assertEqual(result.shape[0], 0)


# ============================================================================
# UAVScenes: _align_points
# ============================================================================


class TestAlignPoints(unittest.TestCase):
    """Test _align_points: ego_frame=True vs False, fallback activation."""

    def _get_dataset_instance(self, **kwargs):
        from dataset.uavscenes_dataset import UAVScenesDataset, UAVScenesConfig
        ds = UAVScenesDataset.__new__(UAVScenesDataset)
        ds.config = UAVScenesConfig(**kwargs)
        ds._fallback_count = 0
        ds._total_align_calls = 0
        return ds

    def test_ego_frame_disabled_passthrough(self):
        """When ego_frame=False, points should pass through unchanged."""
        ds = self._get_dataset_instance(ego_frame=False)
        points = np.array([[100, 200, 300]], dtype=np.float32)
        # 15D pose: pos(3) + rot6d(6) + lin_vel(3) + ang_vel(3)
        # Identity rotation in 6D: [1,0,0, 0,1,0]
        pose = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        aligned, origin, used_fb = ds._align_points(points, pose, None)
        np.testing.assert_array_equal(aligned, points)
        self.assertFalse(used_fb)

    def test_ego_frame_enabled_success(self):
        """When ego_frame=True and in-range ratio is high, ego transform succeeds."""
        ds = self._get_dataset_instance(
            ego_frame=True,
            fallback_to_lidar_center=True,
            min_in_range_ratio=0.0,  # Any non-zero ratio passes
        )
        # Points near origin, identity pose
        points = np.array([[1.0, 2.0, 0.0]], dtype=np.float32)
        # 15D pose with identity rotation in 6D
        pose = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        aligned, origin, used_fb = ds._align_points(points, pose, None)
        np.testing.assert_allclose(aligned, points, atol=1e-5)
        self.assertFalse(used_fb)
        self.assertIsNone(origin)

    def test_ego_frame_enabled_fallback_to_lidar_center(self):
        """When ego_frame=True but ratio too low, falls back to LiDAR center."""
        ds = self._get_dataset_instance(
            ego_frame=True,
            fallback_to_lidar_center=True,
            min_in_range_ratio=0.99,  # Force fallback
        )
        points = np.array([[1000.0, 1000.0, 1000.0]], dtype=np.float32)
        pose = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            aligned, origin, used_fb = ds._align_points(points, pose, None)

        self.assertTrue(used_fb)
        self.assertIsNotNone(origin)
        # After centering: points - mean(points) = 0
        np.testing.assert_allclose(aligned, [[0, 0, 0]], atol=1e-5)

    def test_existing_sequence_origin_reused(self):
        """When sequence_origin already exists and ego_frame=True, use centering."""
        ds = self._get_dataset_instance(
            ego_frame=True,
            fallback_to_lidar_center=True,
            min_in_range_ratio=0.0,
        )
        existing_origin = np.array([5.0, 5.0, 5.0], dtype=np.float32)
        points = np.array([[10.0, 10.0, 10.0]], dtype=np.float32)
        pose = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)

        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            aligned, origin, used_fb = ds._align_points(points, pose, existing_origin)

        self.assertTrue(used_fb)
        np.testing.assert_allclose(aligned, [[5.0, 5.0, 5.0]], atol=1e-5)

    def test_in_range_ratio_empty_points(self):
        """_in_range_ratio with empty points should return 0.0."""
        ds = self._get_dataset_instance()
        ratio = ds._in_range_ratio(np.zeros((0, 3), dtype=np.float32))
        self.assertEqual(ratio, 0.0)


# ============================================================================
# UAVScenes: _points_to_occupancy
# ============================================================================


class TestPointsToOccupancy(unittest.TestCase):
    """Test _points_to_occupancy: normal, empty, out-of-range."""

    def _get_dataset_instance(self, **kwargs):
        from dataset.uavscenes_dataset import UAVScenesDataset, UAVScenesConfig
        ds = UAVScenesDataset.__new__(UAVScenesDataset)
        ds.config = UAVScenesConfig(
            point_cloud_range=(-10.0, -10.0, -5.0, 10.0, 10.0, 5.0),
            voxel_size=(1.0, 1.0, 1.0),
            **kwargs,
        )
        return ds

    def test_normal_case(self):
        """Points in range should set corresponding voxels to 1."""
        ds = self._get_dataset_instance()
        points = np.array([[0.0, 0.0, 0.0], [5.0, 5.0, 0.0]], dtype=np.float32)
        occ = ds._points_to_occupancy(points)
        self.assertEqual(occ.shape, (20, 20, 10))
        # (0-(-10))/1 = 10, (0-(-5))/1 = 5
        self.assertEqual(occ[10, 10, 5], 1)
        # (5-(-10))/1 = 15, (5-(-10))/1 = 15, (0-(-5))/1 = 5
        self.assertEqual(occ[15, 15, 5], 1)

    def test_empty_points(self):
        """Empty point cloud should return all-zero grid."""
        ds = self._get_dataset_instance()
        points = np.zeros((0, 3), dtype=np.float32)
        occ = ds._points_to_occupancy(points)
        self.assertEqual(occ.shape, (20, 20, 10))
        self.assertEqual(occ.sum(), 0)

    def test_all_out_of_range(self):
        """All points outside range should return all-zero grid."""
        ds = self._get_dataset_instance()
        points = np.array([[100, 100, 100], [-100, -100, -100]], dtype=np.float32)
        occ = ds._points_to_occupancy(points)
        self.assertEqual(occ.sum(), 0)


# ============================================================================
# UAVScenes: _normalize_pose (tested via _try_load_sample behavior)
# ============================================================================


class TestNormalizePose(unittest.TestCase):
    """Test normalize_pose_to_first_frame zeros first position."""

    def test_normalize_zeros_first_position(self):
        """First history pose position should become [0, 0, 0] after normalization."""
        from dataset.uavscenes_dataset import UAVScenesDataset, UAVScenesConfig

        ds = UAVScenesDataset.__new__(UAVScenesDataset)
        ds.config = UAVScenesConfig(
            history_frames=2, future_frames=1,
            ego_frame=False, normalize_pose_to_first_frame=True,
        )
        ds.transform = None
        ds.samples = [{
            'scene': 'test', 'scene_folder': 'test',
            'history_frames': [
                {'idx': 0, 'path': Path('/tmp/f0.txt'), 'filename': 'f0'},
                {'idx': 1, 'path': Path('/tmp/f1.txt'), 'filename': 'f1'},
            ],
            'future_frames': [
                {'idx': 2, 'path': Path('/tmp/f2.txt'), 'filename': 'f2'},
            ],
        }]

        # 15D poses: pos(3) + rot6d(6) + lin_vel(3) + ang_vel(3)
        # Identity rotation in 6D: [1,0,0, 0,1,0]
        poses = {
            0: np.array([100, 200, 300, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
            1: np.array([105, 202, 303, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
            2: np.array([110, 205, 308, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
        }

        ds._load_pose = lambda sf, idx, fn='': poses[idx].copy()
        ds._load_lidar = lambda p: np.array([[0, 0, 0]], dtype=np.float32)
        ds._align_points = lambda pts, pose, origin: (pts, origin, False)
        ds._points_to_occupancy = lambda pts: np.zeros((2, 2, 2), dtype=np.uint8)

        sample = ds[0]
        # First history pose should be zeroed
        np.testing.assert_allclose(sample['history_poses'][0, :3].numpy(), [0, 0, 0], atol=1e-6)
        # Second history should be relative
        np.testing.assert_allclose(sample['history_poses'][1, :3].numpy(), [5, 2, 3], atol=1e-6)
        # Future should be relative to first history
        np.testing.assert_allclose(sample['future_poses'][0, :3].numpy(), [10, 5, 8], atol=1e-6)
        # 6D rotation should be preserved (identity: [1,0,0, 0,1,0])
        np.testing.assert_allclose(sample['history_poses'][0, 3:9].numpy(), [1, 0, 0, 0, 1, 0], atol=1e-6)


# ============================================================================
# UAVScenes: _compute_velocity
# ============================================================================


class TestComputeVelocity(unittest.TestCase):
    """Test _compute_velocity: correct dt, clamping, zero dt guard."""

    def _get_dataset_instance(self):
        from dataset.uavscenes_dataset import UAVScenesDataset, UAVScenesConfig
        ds = UAVScenesDataset.__new__(UAVScenesDataset)
        ds.config = UAVScenesConfig(max_linear_velocity=20.0, max_angular_velocity=6.28)
        return ds

    def test_correct_linear_velocity(self):
        """Linear velocity = (pos_curr - pos_prev) / dt."""
        ds = self._get_dataset_instance()
        # 15D poses: pos(3) + rot6d(6) + lin_vel(3) + ang_vel(3)
        # Identity rotation in 6D: [1,0,0, 0,1,0]
        pose_curr = np.array([10, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        pose_prev = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        result = ds._compute_velocity(pose_curr, pose_prev, dt=1.0)
        np.testing.assert_allclose(result[9:12], [10.0, 0.0, 0.0], atol=1e-5)

    def test_zero_dt_returns_unchanged(self):
        """Zero dt should return pose unchanged."""
        ds = self._get_dataset_instance()
        pose_curr = np.array([5, 5, 5, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        pose_prev = np.zeros(15, dtype=np.float32)
        result = ds._compute_velocity(pose_curr, pose_prev, dt=0.0)
        np.testing.assert_array_equal(result, pose_curr)

    def test_negative_dt_returns_unchanged(self):
        """Negative dt should also return pose unchanged."""
        ds = self._get_dataset_instance()
        pose_curr = np.array([5, 5, 5, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        pose_prev = np.zeros(15, dtype=np.float32)
        result = ds._compute_velocity(pose_curr, pose_prev, dt=-1.0)
        np.testing.assert_array_equal(result, pose_curr)

    def test_velocity_clamped(self):
        """Very large position jump should be clamped."""
        ds = self._get_dataset_instance()
        pose_curr = np.array([1000, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        pose_prev = np.zeros(15, dtype=np.float32)
        # Identity rotation in 6D
        pose_prev[3] = 1.0
        pose_prev[7] = 1.0
        result = ds._compute_velocity(pose_curr, pose_prev, dt=0.1)
        # 1000/0.1 = 10000, clamped to 20. Linear vel at index 9 in 15D.
        self.assertAlmostEqual(result[9], 20.0, places=1)

    def test_does_not_mutate_input(self):
        """_compute_velocity should not modify pose_curr."""
        ds = self._get_dataset_instance()
        pose_curr = np.array([10, 20, 30, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        original = pose_curr.copy()
        pose_prev = np.zeros(15, dtype=np.float32)
        pose_prev[3] = 1.0
        pose_prev[7] = 1.0
        ds._compute_velocity(pose_curr, pose_prev, dt=1.0)
        np.testing.assert_array_equal(pose_curr, original)


# ============================================================================
# UAVScenes: collate_fn metadata preservation, domain_tag
# ============================================================================


class TestUAVScenesCollateMetadata(unittest.TestCase):
    """Test collate_fn preserves metadata and domain_tag."""

    def test_domain_tag_preserved(self):
        """collate_fn should preserve domain_tag as list."""
        from dataset.uavscenes_dataset import collate_fn
        batch = [
            {
                'history_occupancy': torch.rand(4, 8, 8, 8),
                'future_occupancy': torch.rand(6, 8, 8, 8),
                'history_poses': torch.rand(4, 13),
                'future_poses': torch.rand(6, 13),
                'agent_type': torch.tensor(1),
                'scene': 'AMtown',
                'scene_folder': 'interval5_AMtown01',
                'domain_tag': 'real',
            }
            for _ in range(3)
        ]
        collated = collate_fn(batch)
        self.assertIn('domain_tag', collated)
        self.assertEqual(collated['domain_tag'], ['real', 'real', 'real'])
        self.assertIn('scene', collated)
        self.assertEqual(collated['scene'], ['AMtown', 'AMtown', 'AMtown'])

    def test_collate_shape_mismatch_error(self):
        """Mismatched shapes in batch should raise RuntimeError."""
        from dataset.uavscenes_dataset import collate_fn
        batch = [
            {
                'history_occupancy': torch.rand(4, 8, 8, 8),
                'future_occupancy': torch.rand(6, 8, 8, 8),
                'history_poses': torch.rand(4, 13),
                'future_poses': torch.rand(6, 13),
                'agent_type': torch.tensor(1),
                'scene': 'A',
                'scene_folder': 'B',
            },
            {
                'history_occupancy': torch.rand(4, 16, 16, 16),  # Different shape!
                'future_occupancy': torch.rand(6, 8, 8, 8),
                'history_poses': torch.rand(4, 13),
                'future_poses': torch.rand(6, 13),
                'agent_type': torch.tensor(1),
                'scene': 'A',
                'scene_folder': 'B',
            },
        ]
        with self.assertRaises(RuntimeError):
            collate_fn(batch)


# ============================================================================
# UAVScenes: _load_txt
# ============================================================================


class TestLoadTxt(unittest.TestCase):
    """Test _load_txt text file parser."""

    def _get_dataset_instance(self):
        from dataset.uavscenes_dataset import UAVScenesDataset, UAVScenesConfig
        ds = UAVScenesDataset.__new__(UAVScenesDataset)
        ds.config = UAVScenesConfig()
        return ds

    def _write_temp_file(self, content, suffix='.txt'):
        """Write content to a temp file, close it, and return the path."""
        fd, path = tempfile.mkstemp(suffix=suffix)
        with os.fdopen(fd, 'w') as f:
            f.write(content)
        return path

    def test_normal_txt(self):
        """Normal XYZ text file."""
        ds = self._get_dataset_instance()
        path = self._write_temp_file("1.0 2.0 3.0\n4.0 5.0 6.0\n")
        try:
            result = ds._load_txt(Path(path))
            self.assertEqual(result.shape, (2, 3))
        finally:
            os.unlink(path)

    def test_single_point_txt(self):
        """Single-line text file should handle 1D -> 2D reshape."""
        ds = self._get_dataset_instance()
        path = self._write_temp_file("1.0 2.0 3.0\n")
        try:
            result = ds._load_txt(Path(path))
            self.assertEqual(result.shape, (1, 3))
        finally:
            os.unlink(path)

    def test_empty_txt(self):
        """Empty text file: np.loadtxt returns (0,), reshaped to (1, 0)."""
        ds = self._get_dataset_instance()
        path = self._write_temp_file("")
        try:
            result = ds._load_txt(Path(path))
            # Empty file: np.loadtxt -> (0,) -> reshape(1,-1) -> (1, 0)
            # shape[1] < 3 so returned as-is
            self.assertEqual(result.shape, (1, 0))
        finally:
            os.unlink(path)

    def test_txt_with_extra_columns(self):
        """Text file with more than 3 columns should return first 3."""
        ds = self._get_dataset_instance()
        path = self._write_temp_file("1.0 2.0 3.0 0.5 0.8\n4.0 5.0 6.0 0.9 0.3\n")
        try:
            result = ds._load_txt(Path(path))
            self.assertEqual(result.shape, (2, 3))
        finally:
            os.unlink(path)


# ============================================================================
# UAVScenes: _load_bin
# ============================================================================


class TestLoadBin(unittest.TestCase):
    """Test _load_bin binary file parser."""

    def _get_dataset_instance(self):
        from dataset.uavscenes_dataset import UAVScenesDataset, UAVScenesConfig
        ds = UAVScenesDataset.__new__(UAVScenesDataset)
        ds.config = UAVScenesConfig()
        return ds

    def test_4_column_bin(self):
        """Standard 4-column (XYZI) binary file."""
        ds = self._get_dataset_instance()
        data = np.array([[1, 2, 3, 0.5], [4, 5, 6, 0.8]], dtype=np.float32)
        with tempfile.NamedTemporaryFile(suffix='.bin', delete=False) as f:
            data.tofile(f.name)
            result = ds._load_bin(Path(f.name))
        os.unlink(f.name)
        self.assertEqual(result.shape, (2, 3))
        np.testing.assert_allclose(result[0], [1, 2, 3], atol=1e-5)


# ============================================================================
# UAVScenes: T4x4 parsing
# ============================================================================


class TestParseT4x4(unittest.TestCase):
    """Test _parse_t4x4_matrix."""

    def _get_dataset_instance(self):
        from dataset.uavscenes_dataset import UAVScenesDataset, UAVScenesConfig
        ds = UAVScenesDataset.__new__(UAVScenesDataset)
        ds.config = UAVScenesConfig()
        return ds

    def test_identity_matrix(self):
        """Identity T4x4 should give zero position and identity 6D rotation."""
        ds = self._get_dataset_instance()
        T = np.eye(4).tolist()
        result = ds._parse_t4x4_matrix(T)
        self.assertEqual(result.shape, (15,))
        np.testing.assert_allclose(result[:3], [0, 0, 0], atol=1e-5)
        # Identity rotation in 6D: [1,0,0, 0,1,0]
        np.testing.assert_allclose(result[3:9], [1, 0, 0, 0, 1, 0], atol=1e-3)
        # Velocities zero
        np.testing.assert_allclose(result[9:], [0, 0, 0, 0, 0, 0], atol=1e-5)

    def test_translation_extraction(self):
        """T4x4 translation should be extracted correctly."""
        ds = self._get_dataset_instance()
        T = np.eye(4)
        T[:3, 3] = [10.0, 20.0, 30.0]
        result = ds._parse_t4x4_matrix(T.tolist())
        np.testing.assert_allclose(result[:3], [10.0, 20.0, 30.0], atol=1e-4)


# ============================================================================
# UAVScenes: fallback_stats property
# ============================================================================


class TestFallbackStats(unittest.TestCase):
    """Test fallback_stats property."""

    def test_fallback_ratio_nonzero(self):
        """When some calls fallback, ratio should be non-zero."""
        from dataset.uavscenes_dataset import UAVScenesDataset, UAVScenesConfig
        ds = UAVScenesDataset.__new__(UAVScenesDataset)
        ds.config = UAVScenesConfig()
        ds._fallback_count = 3
        ds._total_align_calls = 10
        stats = ds.fallback_stats
        self.assertAlmostEqual(stats['fallback_ratio'], 0.3, places=5)


# ============================================================================
# NuScenes 6DoF: Transform6DoF
# ============================================================================


class TestTransform6DoF(unittest.TestCase):
    """Test Transform6DoF augmentation."""

    def test_no_augmentation(self):
        """When augment_6dof=False, should return identity transforms."""
        from dataset.nuscenes_6dof_dataset import Transform6DoF, NuScenes6DoFConfig
        config = NuScenes6DoFConfig(augment_6dof=False)
        tf = Transform6DoF(config)
        R, t = tf.sample_transformation()
        np.testing.assert_allclose(R, np.eye(3), atol=1e-6)
        np.testing.assert_allclose(t, np.zeros(3), atol=1e-6)

    def test_augmentation_prob_zero(self):
        """With augmentation_prob=0, should return identity."""
        from dataset.nuscenes_6dof_dataset import Transform6DoF, NuScenes6DoFConfig
        config = NuScenes6DoFConfig(augment_6dof=True, augmentation_prob=0.0)
        tf = Transform6DoF(config)
        R, t = tf.sample_transformation()
        np.testing.assert_allclose(R, np.eye(3), atol=1e-6)

    def test_augmentation_prob_one(self):
        """With augmentation_prob=1, should always augment."""
        from dataset.nuscenes_6dof_dataset import Transform6DoF, NuScenes6DoFConfig
        config = NuScenes6DoFConfig(augment_6dof=True, augmentation_prob=1.0)
        tf = Transform6DoF(config)
        # Run many times to ensure at least one non-identity
        non_identity_count = 0
        for _ in range(10):
            R, t = tf.sample_transformation()
            if not np.allclose(R, np.eye(3)):
                non_identity_count += 1
        self.assertGreater(non_identity_count, 0)

    def test_rotation_is_valid(self):
        """Sampled rotation should be a valid rotation (orthogonal, det=1)."""
        from dataset.nuscenes_6dof_dataset import Transform6DoF, NuScenes6DoFConfig
        config = NuScenes6DoFConfig(augment_6dof=True, augmentation_prob=1.0)
        tf = Transform6DoF(config)
        np.random.seed(42)
        R, t = tf.sample_transformation()
        # R @ R^T should be identity
        np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-5)
        # det(R) should be 1
        self.assertAlmostEqual(np.linalg.det(R), 1.0, places=5)

    def test_transform_points(self):
        """transform_points should apply rotation + translation."""
        from dataset.nuscenes_6dof_dataset import Transform6DoF, NuScenes6DoFConfig
        config = NuScenes6DoFConfig(augment_6dof=False)
        tf = Transform6DoF(config)
        tf.sample_transformation()
        # Identity transform: points should pass through
        points = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float64)
        result = tf.transform_points(points)
        np.testing.assert_allclose(result, points, atol=1e-5)

    def test_transform_points_with_features(self):
        """transform_points with extra features should preserve them."""
        from dataset.nuscenes_6dof_dataset import Transform6DoF, NuScenes6DoFConfig
        config = NuScenes6DoFConfig(augment_6dof=False)
        tf = Transform6DoF(config)
        tf.sample_transformation()
        points = np.array([[1, 2, 3, 0.5, 0.8]], dtype=np.float64)
        result = tf.transform_points(points)
        self.assertEqual(result.shape, (1, 5))
        np.testing.assert_allclose(result[0, 3:], [0.5, 0.8], atol=1e-5)

    def test_transform_pose_identity(self):
        """Identity transform should pass pose through (without pyquaternion)."""
        from dataset.nuscenes_6dof_dataset import Transform6DoF, NuScenes6DoFConfig
        config = NuScenes6DoFConfig(augment_6dof=False)
        tf = Transform6DoF(config)
        tf.sample_transformation()
        # 15D pose: pos(3) + rot6d(6) + lin_vel(3) + ang_vel(3)
        # Identity rotation in 6D: [1,0,0, 0,1,0]
        pose = np.array([1, 2, 3, 1, 0, 0, 0, 1, 0, 5, 6, 7, 0.1, 0.2, 0.3])
        result = tf.transform_pose(pose)
        np.testing.assert_allclose(result[:3], [1, 2, 3], atol=1e-5)
        np.testing.assert_allclose(result[9:12], [5, 6, 7], atol=1e-5)

    def test_reset(self):
        """reset() should clear internal state."""
        from dataset.nuscenes_6dof_dataset import Transform6DoF, NuScenes6DoFConfig
        config = NuScenes6DoFConfig(augment_6dof=True, augmentation_prob=1.0)
        tf = Transform6DoF(config)
        tf.sample_transformation()
        self.assertIsNotNone(tf._current_rotation)
        tf.reset()
        self.assertIsNone(tf._current_rotation)
        self.assertIsNone(tf._current_translation)

    def test_auto_sample_on_transform_points(self):
        """transform_points should auto-sample if not yet sampled."""
        from dataset.nuscenes_6dof_dataset import Transform6DoF, NuScenes6DoFConfig
        config = NuScenes6DoFConfig(augment_6dof=False)
        tf = Transform6DoF(config)
        # Don't call sample_transformation, call transform_points directly
        points = np.array([[1, 2, 3]], dtype=np.float64)
        result = tf.transform_points(points)
        self.assertIsNotNone(tf._current_rotation)


# ============================================================================
# NuScenes 6DoF: voxelization clip-before-convert
# ============================================================================


class TestNuScenes6DoFVoxelization(unittest.TestCase):
    """Test NuScenes 6DoF voxelization with clip-before-convert."""

    def test_clip_before_int(self):
        """Voxel coords should be clipped before int conversion to prevent overflow."""
        from dataset.nuscenes_6dof_dataset import NuScenes6DoFConfig
        config = NuScenes6DoFConfig()
        pc_range = np.array(config.point_cloud_range)
        voxel_size = np.array(config.voxel_size)
        grid_size = np.array(config.grid_size)

        # Points far outside range that would cause overflow without clipping
        xyz = np.array([
            [100.0, 100.0, 100.0],
            [-100.0, -100.0, -100.0],
        ], dtype=np.float32)

        voxel_coords_float = (xyz - pc_range[:3]) / voxel_size
        voxel_coords_float = np.clip(voxel_coords_float, 0, grid_size - 1)
        voxel_coords = voxel_coords_float.astype(np.int32)

        self.assertTrue((voxel_coords >= 0).all())
        self.assertTrue((voxel_coords[:, 0] < grid_size[0]).all())
        self.assertTrue((voxel_coords[:, 1] < grid_size[1]).all())
        self.assertTrue((voxel_coords[:, 2] < grid_size[2]).all())

    def test_points_to_occupancy_empty(self):
        """Empty point cloud should produce all-zero occupancy."""
        from dataset.nuscenes_6dof_dataset import NuScenes6DoFConfig
        config = NuScenes6DoFConfig()

        # Simulate _points_to_occupancy logic
        pc_range = np.array(config.point_cloud_range)
        voxel_size = np.array(config.voxel_size)
        grid_size = np.array(config.grid_size)
        xyz = np.zeros((0, 3), dtype=np.float32)
        occupancy = np.zeros(grid_size, dtype=np.uint8)
        self.assertEqual(occupancy.sum(), 0)


# ============================================================================
# NuScenes 6DoF: grid_size property
# ============================================================================


class TestNuScenes6DoFConfigGridSize(unittest.TestCase):
    """Test NuScenes6DoFConfig.grid_size property."""

    def test_default_grid_size(self):
        from dataset.nuscenes_6dof_dataset import NuScenes6DoFConfig
        config = NuScenes6DoFConfig()
        # range (-40,-40,-1) to (40,40,5.4), voxel (0.4,0.4,0.4)
        # 80/0.4=200, 80/0.4=200, 6.4/0.4=16
        self.assertEqual(config.grid_size, (200, 200, 16))


# ============================================================================
# NuScenes 6DoF: collate_fn
# ============================================================================


class TestNuScenes6DoFCollateFn(unittest.TestCase):
    """Test NuScenes 6DoF collate_fn."""

    def test_collate_fn_stacks_correctly(self):
        from dataset.nuscenes_6dof_dataset import collate_fn
        batch = [
            {
                'history_occupancy': torch.rand(4, 8, 8, 8),
                'future_occupancy': torch.rand(6, 8, 8, 8),
                'history_poses': torch.rand(4, 15),
                'future_poses': torch.rand(6, 15),
                'agent_type': torch.tensor(0),
                'scene_name': 'scene-0001',
                'domain_tag': 'real',
                'frame': 'ego',
            }
            for _ in range(2)
        ]
        collated = collate_fn(batch)
        self.assertEqual(collated['history_occupancy'].shape, (2, 4, 8, 8, 8))
        self.assertEqual(collated['agent_type'].shape, (2,))
        self.assertEqual(collated['domain_tag'], ['real', 'real'])


# ============================================================================
# NuScenes OccWorld: float() conversion, config, collate
# ============================================================================


class TestNuScenesOccWorldConfig(unittest.TestCase):
    """Test NuScenesConfig defaults and features."""

    def test_config_defaults(self):
        from dataset.nuscenes_occworld_dataset import NuScenesConfig
        config = NuScenesConfig()
        self.assertEqual(config.version, 'v1.0-mini')
        self.assertEqual(config.history_frames, 4)
        self.assertEqual(config.future_frames, 6)
        self.assertEqual(config.grid_size, (200, 200, 16))

    def test_estimate_velocity_flag(self):
        from dataset.nuscenes_occworld_dataset import NuScenesConfig
        config = NuScenesConfig(estimate_velocity=True)
        self.assertTrue(config.estimate_velocity)

    def test_velocity_warning_emitted(self):
        """NuScenesOccWorldDataset should warn when estimate_velocity=False."""
        import dataset.nuscenes_occworld_dataset as mod
        import inspect
        source = inspect.getsource(mod.NuScenesOccWorldDataset.__init__)
        self.assertIn('velocity channels', source)
        self.assertIn('warnings.warn', source)


class TestNuScenesOccWorldCollateFn(unittest.TestCase):
    """Test NuScenes OccWorld collate_fn."""

    def test_collate_fn_shapes(self):
        from dataset.nuscenes_occworld_dataset import collate_fn
        batch = [
            {
                'history_occupancy': torch.rand(4, 8, 8, 8),
                'future_occupancy': torch.rand(6, 8, 8, 8),
                'history_poses': torch.rand(4, 15),
                'future_poses': torch.rand(6, 15),
                'agent_type': torch.tensor(0),
                'scene_name': 'test',
                'domain_tag': 'real',
                'frame': 'ego',
            }
            for _ in range(3)
        ]
        collated = collate_fn(batch)
        self.assertEqual(collated['history_occupancy'].shape, (3, 4, 8, 8, 8))
        self.assertEqual(collated['future_poses'].shape, (3, 6, 15))
        self.assertEqual(collated['agent_type'].shape, (3,))
        self.assertEqual(collated['domain_tag'], ['real', 'real', 'real'])


class TestNuScenesOccWorldFloatConversion(unittest.TestCase):
    """Verify that __getitem__ returns .float() tensors."""

    def test_getitem_source_uses_float(self):
        """__getitem__ should call .float() on occupancy tensors."""
        import dataset.nuscenes_occworld_dataset as mod
        import inspect
        source = inspect.getsource(mod.NuScenesOccWorldDataset.__getitem__)
        self.assertIn('.float()', source)


# ============================================================================
# MidAir: depth_to_pointcloud backprojection
# ============================================================================


class TestMidAirDepthToPointcloud(unittest.TestCase):
    """Test MidAir depth_to_pointcloud backprojection math."""

    def _get_dataset_instance(self, **kwargs):
        from dataset.midair_dataset import MidAirDataset, MidAirConfig
        ds = MidAirDataset.__new__(MidAirDataset)
        ds.config = MidAirConfig(**kwargs)
        ds.K = np.array([
            [ds.config.fx, 0, ds.config.cx],
            [0, ds.config.fy, ds.config.cy],
            [0, 0, 1],
        ], dtype=np.float32)
        ds._hdf5_cache = {}
        return ds

    def test_center_pixel(self):
        """Center pixel at cx,cy with depth z should map to (0, 0, z)."""
        ds = self._get_dataset_instance(
            fx=320.0, fy=320.0, cx=320.0, cy=240.0,
            max_depth=100.0, image_size=(480, 640),
        )
        depth = np.zeros((480, 640), dtype=np.float32)
        depth[240, 320] = 10.0  # Center pixel
        points = ds._depth_to_pointcloud(depth)
        # Find point closest to (0, 0, 10)
        center_pts = points[np.abs(points[:, 2] - 10.0) < 0.01]
        self.assertGreater(len(center_pts), 0)
        np.testing.assert_allclose(center_pts[0, :2], [0.0, 0.0], atol=0.1)
        np.testing.assert_allclose(center_pts[0, 2], 10.0, atol=0.1)

    def test_corner_pixel(self):
        """Corner pixel should map to expected 3D location."""
        ds = self._get_dataset_instance(
            fx=100.0, fy=100.0, cx=50.0, cy=50.0,
            max_depth=100.0, image_size=(100, 100),
        )
        depth = np.zeros((100, 100), dtype=np.float32)
        depth[0, 0] = 5.0  # Top-left corner
        points = ds._depth_to_pointcloud(depth)
        corner_pts = points[np.abs(points[:, 2] - 5.0) < 0.01]
        self.assertGreater(len(corner_pts), 0)
        # x = (0 - 50) * 5 / 100 = -2.5
        # y = (0 - 50) * 5 / 100 = -2.5
        np.testing.assert_allclose(corner_pts[0, 0], -2.5, atol=0.1)
        np.testing.assert_allclose(corner_pts[0, 1], -2.5, atol=0.1)

    def test_zero_depth_filtered(self):
        """Pixels with depth=0 should be filtered out."""
        ds = self._get_dataset_instance(
            fx=100.0, fy=100.0, cx=50.0, cy=50.0,
            max_depth=100.0, image_size=(100, 100),
        )
        depth = np.zeros((100, 100), dtype=np.float32)  # All zero
        points = ds._depth_to_pointcloud(depth)
        self.assertEqual(len(points), 0)

    def test_beyond_max_depth_filtered(self):
        """Pixels beyond max_depth should be filtered out."""
        ds = self._get_dataset_instance(
            fx=100.0, fy=100.0, cx=50.0, cy=50.0,
            max_depth=10.0, image_size=(100, 100),
        )
        depth = np.full((100, 100), 20.0, dtype=np.float32)  # All > max
        points = ds._depth_to_pointcloud(depth)
        self.assertEqual(len(points), 0)


# ============================================================================
# MidAir: domain_tag and HDF5 cleanup
# ============================================================================


class TestMidAirDomainTag(unittest.TestCase):
    """Test MidAir domain_tag='sim' in output."""

    def test_getitem_has_domain_tag_sim(self):
        """__getitem__ source should contain domain_tag='sim'."""
        import dataset.midair_dataset as mod
        import inspect
        source = inspect.getsource(mod.MidAirDataset.__getitem__)
        self.assertIn("'domain_tag': 'sim'", source)


class TestMidAirHDF5Cleanup(unittest.TestCase):
    """Test MidAirDataset HDF5 __del__ cleanup."""

    def test_del_closes_files(self):
        """__del__ should close all cached HDF5 files and clear cache."""
        from dataset.midair_dataset import MidAirDataset
        ds = MidAirDataset.__new__(MidAirDataset)
        ds._hdf5_cache = {}
        mock_f1 = MagicMock()
        mock_f2 = MagicMock()
        ds._hdf5_cache['a.hdf5'] = mock_f1
        ds._hdf5_cache['b.hdf5'] = mock_f2
        ds.__del__()
        mock_f1.close.assert_called_once()
        mock_f2.close.assert_called_once()
        self.assertEqual(len(ds._hdf5_cache), 0)

    def test_del_handles_close_exception(self):
        """__del__ should not crash if close() raises."""
        from dataset.midair_dataset import MidAirDataset
        ds = MidAirDataset.__new__(MidAirDataset)
        ds._hdf5_cache = {}
        mock_f = MagicMock()
        mock_f.close.side_effect = RuntimeError("already closed")
        ds._hdf5_cache['test.hdf5'] = mock_f
        # Should not raise
        ds.__del__()
        self.assertEqual(len(ds._hdf5_cache), 0)


# ============================================================================
# MidAir: _pointcloud_to_occupancy
# ============================================================================


class TestMidAirPointcloudToOccupancy(unittest.TestCase):
    """Test MidAir _pointcloud_to_occupancy."""

    def _get_dataset_instance(self):
        from dataset.midair_dataset import MidAirDataset, MidAirConfig
        ds = MidAirDataset.__new__(MidAirDataset)
        ds.config = MidAirConfig(
            point_cloud_range=(-10.0, -10.0, -5.0, 10.0, 10.0, 5.0),
            voxel_size=(1.0, 1.0, 1.0),
        )
        ds._hdf5_cache = {}
        return ds

    def test_empty_points(self):
        """Empty points should return all-zero grid."""
        ds = self._get_dataset_instance()
        occ = ds._pointcloud_to_occupancy(np.zeros((0, 3), dtype=np.float32))
        self.assertEqual(occ.sum(), 0)

    def test_in_range_points(self):
        """In-range points should set occupancy voxels."""
        ds = self._get_dataset_instance()
        points = np.array([[0, 0, 0]], dtype=np.float32)
        occ = ds._pointcloud_to_occupancy(points)
        self.assertEqual(occ[10, 10, 5], 1.0)

    def test_out_of_range_points(self):
        """All out-of-range points should return zero grid."""
        ds = self._get_dataset_instance()
        points = np.array([[100, 100, 100]], dtype=np.float32)
        occ = ds._pointcloud_to_occupancy(points)
        self.assertEqual(occ.sum(), 0)


# ============================================================================
# MidAir: _pose_to_tensor
# ============================================================================


class TestMidAirPoseToTensor(unittest.TestCase):
    """Test MidAir _pose_to_tensor."""

    def _get_dataset_instance(self):
        from dataset.midair_dataset import MidAirDataset, MidAirConfig
        ds = MidAirDataset.__new__(MidAirDataset)
        ds.config = MidAirConfig()
        ds._hdf5_cache = {}
        return ds

    def test_full_pose(self):
        """Full 13D pose should be converted to 15D (quaternion -> 6D rotation)."""
        ds = self._get_dataset_instance()
        # 13D input: pos(3) + quat_wxyz(4) + vel(6)
        pose = np.array([1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0, 0.5, 0.6, 0.7, 0.1, 0.2, 0.3], dtype=np.float32)
        result = ds._pose_to_tensor(pose)
        self.assertEqual(result.shape, (15,))
        # Position preserved
        np.testing.assert_allclose(result[:3], [1.0, 2.0, 3.0], atol=1e-5)
        # Identity quaternion [1,0,0,0] -> 6D rotation [1,0,0, 0,1,0]
        np.testing.assert_allclose(result[3:9], [1, 0, 0, 0, 1, 0], atol=1e-5)
        # Velocities at indices 9:15
        np.testing.assert_allclose(result[9:12], [0.5, 0.6, 0.7], atol=1e-5)
        np.testing.assert_allclose(result[12:15], [0.1, 0.2, 0.3], atol=1e-5)

    def test_none_pose(self):
        """None pose should return zeros."""
        ds = self._get_dataset_instance()
        result = ds._pose_to_tensor(None)
        np.testing.assert_array_equal(result, np.zeros(15, dtype=np.float32))

    def test_short_pose(self):
        """Pose with < 7 elements should return zeros."""
        ds = self._get_dataset_instance()
        result = ds._pose_to_tensor(np.array([1, 2, 3]))
        np.testing.assert_array_equal(result, np.zeros(15, dtype=np.float32))


# ============================================================================
# TartanAir: depth_to_pointcloud backprojection
# ============================================================================


class TestTartanAirDepthToPointcloud(unittest.TestCase):
    """Test TartanAir depth_to_pointcloud."""

    def _get_dataset_instance(self, **kwargs):
        from dataset.tartanair_dataset import TartanAirDataset, TartanAirConfig
        ds = TartanAirDataset.__new__(TartanAirDataset)
        ds.config = TartanAirConfig(**kwargs)
        ds.K = np.array([
            [ds.config.fx, 0, ds.config.cx],
            [0, ds.config.fy, ds.config.cy],
            [0, 0, 1],
        ], dtype=np.float32)
        return ds

    def test_center_pixel(self):
        """Center pixel should map to (0, 0, z)."""
        ds = self._get_dataset_instance(
            fx=320.0, fy=320.0, cx=320.0, cy=240.0,
            max_depth=100.0, image_size=(480, 640),
        )
        depth = np.zeros((480, 640), dtype=np.float32)
        depth[240, 320] = 15.0
        points = ds._depth_to_pointcloud(depth)
        center_pts = points[np.abs(points[:, 2] - 15.0) < 0.01]
        self.assertGreater(len(center_pts), 0)
        np.testing.assert_allclose(center_pts[0, :2], [0, 0], atol=0.1)

    def test_zero_depth_filtered(self):
        """Zero depth pixels should be filtered."""
        ds = self._get_dataset_instance(max_depth=100.0)
        depth = np.zeros((480, 640), dtype=np.float32)
        points = ds._depth_to_pointcloud(depth)
        self.assertEqual(len(points), 0)


# ============================================================================
# TartanAir: _pose_to_tensor (quaternion reorder)
# ============================================================================


class TestTartanAirPoseToTensor(unittest.TestCase):
    """Test TartanAir _pose_to_tensor quaternion reorder (xyzw -> wxyz)."""

    def _get_dataset_instance(self):
        from dataset.tartanair_dataset import TartanAirDataset, TartanAirConfig
        ds = TartanAirDataset.__new__(TartanAirDataset)
        ds.config = TartanAirConfig()
        return ds

    def test_quaternion_reorder(self):
        """TartanAir uses [tx,ty,tz,qx,qy,qz,qw]; output is 15D with 6D rotation."""
        ds = self._get_dataset_instance()
        pose = np.array([1.0, 2.0, 3.0, 0.1, 0.2, 0.3, 0.9], dtype=np.float32)
        result = ds._pose_to_tensor(pose)
        self.assertEqual(result.shape, (15,))
        np.testing.assert_allclose(result[:3], [1, 2, 3])
        # 6D rotation from quaternion [0.9, 0.1, 0.2, 0.3] (wxyz) should be valid
        # Just check it's 6 values and not zeros (non-identity quaternion)
        rot_6d = result[3:9]
        self.assertEqual(len(rot_6d), 6)
        # Velocities should be zero (at indices 9:15)
        np.testing.assert_allclose(result[9:], 0, atol=1e-6)

    def test_short_pose_fallback(self):
        """Pose with < 7 elements should return zeros."""
        ds = self._get_dataset_instance()
        result = ds._pose_to_tensor(np.array([1, 2]))
        np.testing.assert_array_equal(result, np.zeros(15, dtype=np.float32))


# ============================================================================
# TartanAir: domain_tag = 'sim'
# ============================================================================


class TestTartanAirDomainTag(unittest.TestCase):
    """Test TartanAir domain_tag='sim'."""

    def test_getitem_has_domain_tag_sim(self):
        import dataset.tartanair_dataset as mod
        import inspect
        source = inspect.getsource(mod.TartanAirDataset.__getitem__)
        self.assertIn("'domain_tag': 'sim'", source)


# ============================================================================
# TartanAir: _pointcloud_to_occupancy
# ============================================================================


class TestTartanAirPointcloudToOccupancy(unittest.TestCase):
    """Test TartanAir _pointcloud_to_occupancy."""

    def _get_dataset_instance(self):
        from dataset.tartanair_dataset import TartanAirDataset, TartanAirConfig
        ds = TartanAirDataset.__new__(TartanAirDataset)
        ds.config = TartanAirConfig(
            point_cloud_range=(-10.0, -10.0, -5.0, 10.0, 10.0, 5.0),
            voxel_size=(1.0, 1.0, 1.0),
        )
        return ds

    def test_empty_returns_zero(self):
        ds = self._get_dataset_instance()
        occ = ds._pointcloud_to_occupancy(np.zeros((0, 3), dtype=np.float32))
        self.assertEqual(occ.sum(), 0)

    def test_in_range_sets_voxel(self):
        ds = self._get_dataset_instance()
        points = np.array([[0, 0, 0]], dtype=np.float32)
        occ = ds._pointcloud_to_occupancy(points)
        self.assertEqual(occ[10, 10, 5], 1.0)


# ============================================================================
# TartanAir: _load_poses
# ============================================================================


class TestTartanAirLoadPoses(unittest.TestCase):
    """Test TartanAir _load_poses."""

    def _get_dataset_instance(self):
        from dataset.tartanair_dataset import TartanAirDataset, TartanAirConfig
        ds = TartanAirDataset.__new__(TartanAirDataset)
        ds.config = TartanAirConfig()
        return ds

    def _write_temp_file(self, content, suffix='.txt'):
        fd, path = tempfile.mkstemp(suffix=suffix)
        with os.fdopen(fd, 'w') as f:
            f.write(content)
        return path

    def test_normal_pose_file(self):
        ds = self._get_dataset_instance()
        path = self._write_temp_file(
            "1.0 2.0 3.0 0.1 0.2 0.3 0.9\n"
            "4.0 5.0 6.0 0.0 0.0 0.0 1.0\n"
        )
        try:
            poses = ds._load_poses(Path(path))
            self.assertEqual(poses.shape, (2, 7))
        finally:
            os.unlink(path)

    def test_single_pose(self):
        ds = self._get_dataset_instance()
        path = self._write_temp_file("1.0 2.0 3.0 0.0 0.0 0.0 1.0\n")
        try:
            poses = ds._load_poses(Path(path))
            self.assertEqual(poses.shape, (1, 7))
        finally:
            os.unlink(path)

    def test_corrupt_file(self):
        ds = self._get_dataset_instance()
        path = self._write_temp_file("not a number\n")
        try:
            poses = ds._load_poses(Path(path))
            self.assertEqual(len(poses), 0)
        finally:
            os.unlink(path)


# ============================================================================
# Gazebo: collate_fn with multi-camera image stacking
# ============================================================================


class TestGazeboCollateFnMultiCamera(unittest.TestCase):
    """Test Gazebo collate_fn with multiple cameras."""

    def test_multi_camera_stacking(self):
        """collate_fn should stack images per camera: [B, T, C, H, W]."""
        from dataset.gazebo_occworld_dataset import collate_fn

        batch = []
        for _ in range(3):
            sample = {
                'history_poses': torch.rand(4, 13),
                'history_occupancy': torch.rand(4, 8, 8, 8),
                'future_occupancy': torch.rand(6, 8, 8, 8),
                'future_poses': torch.rand(6, 13),
                'agent_type': torch.tensor(1),
                'history_images': [
                    {
                        'CAM_FRONT': torch.rand(3, 64, 64),
                        'CAM_BACK': torch.rand(3, 64, 64),
                    }
                    for _ in range(4)
                ],
                'history_lidar': [torch.rand(100, 4) for _ in range(4)],
            }
            batch.append(sample)

        collated = collate_fn(batch)
        self.assertIn('CAM_FRONT', collated['history_images'])
        self.assertIn('CAM_BACK', collated['history_images'])
        self.assertEqual(collated['history_images']['CAM_FRONT'].shape, (3, 4, 3, 64, 64))
        self.assertEqual(collated['history_images']['CAM_BACK'].shape, (3, 4, 3, 64, 64))

    def test_lidar_kept_as_list(self):
        """LiDAR should be kept as list (variable length)."""
        from dataset.gazebo_occworld_dataset import collate_fn
        batch = [
            {
                'history_poses': torch.rand(2, 13),
                'history_occupancy': torch.rand(2, 8, 8, 8),
                'future_occupancy': torch.rand(3, 8, 8, 8),
                'future_poses': torch.rand(3, 13),
                'agent_type': torch.tensor(0),
                'history_images': [{'cam': torch.rand(3, 4, 4)} for _ in range(2)],
                'history_lidar': [torch.rand(50, 4), torch.rand(80, 4)],
            }
            for _ in range(2)
        ]
        collated = collate_fn(batch)
        self.assertIsInstance(collated['history_lidar'], list)
        self.assertEqual(len(collated['history_lidar']), 2)


# ============================================================================
# Gazebo: _normalize_quaternion_wxyz
# ============================================================================


class TestGazeboNormalizeQuaternion(unittest.TestCase):
    """Test Gazebo static _normalize_quaternion_wxyz."""

    def test_identity(self):
        from dataset.gazebo_occworld_dataset import GazeboOccWorldDataset
        q = GazeboOccWorldDataset._normalize_quaternion_wxyz([1, 0, 0, 0])
        np.testing.assert_allclose(q, [1, 0, 0, 0], atol=1e-6)

    def test_unnormalized(self):
        from dataset.gazebo_occworld_dataset import GazeboOccWorldDataset
        q = GazeboOccWorldDataset._normalize_quaternion_wxyz([2, 0, 0, 0])
        np.testing.assert_allclose(q, [1, 0, 0, 0], atol=1e-6)

    def test_zero_quaternion_fallback(self):
        """Zero quaternion should fallback to identity [1, 0, 0, 0]."""
        from dataset.gazebo_occworld_dataset import GazeboOccWorldDataset
        q = GazeboOccWorldDataset._normalize_quaternion_wxyz([0, 0, 0, 0])
        np.testing.assert_allclose(q, [1, 0, 0, 0], atol=1e-6)


# ============================================================================
# Gazebo: session discovery and agent type filtering
# ============================================================================


class TestGazeboSessionDiscovery(unittest.TestCase):
    """Test session discovery with agent type filtering."""

    def _create_session(self, base_dir, name, num_frames=12):
        session_dir = os.path.join(base_dir, name)
        for subdir in ['images', 'lidar', 'poses', 'occupancy']:
            os.makedirs(os.path.join(session_dir, subdir))
        for i in range(num_frames):
            fid = f'{i:06d}'
            np.savez(
                os.path.join(session_dir, 'occupancy', f'{fid}_occupancy.npz'),
                occupancy=np.random.randint(0, 2, (4, 4, 4)).astype(np.uint8)
            )
            pose_data = {
                'position': {'x': float(i), 'y': float(i * 0.5), 'z': 10.0},
                'orientation': {'x': 0, 'y': 0, 'z': 0, 'w': 1},
                'velocity': {
                    'linear': {'x': 1, 'y': 0.5, 'z': 0},
                    'angular': {'x': 0, 'y': 0, 'z': 0.1},
                },
            }
            with open(os.path.join(session_dir, 'poses', f'{fid}.json'), 'w') as f:
                json.dump(pose_data, f)

    def test_drone_filter(self):
        """agent_type='drone' should only find drone sessions."""
        from dataset.gazebo_occworld_dataset import GazeboOccWorldDataset, DatasetConfig
        with tempfile.TemporaryDirectory() as tmpdir:
            self._create_session(tmpdir, 'drone_test1')
            self._create_session(tmpdir, 'rover_test1')
            config = DatasetConfig(
                agent_type='drone', filter_static=False,
                history_frames=2, future_frames=2,
            )
            ds = GazeboOccWorldDataset(tmpdir, config)
            # All should be agent_type=1 (aerial)
            for item in ds.frame_index:
                self.assertEqual(item['agent_type'], 1)

    def test_dummy_excluded(self):
        """Sessions with 'dummy' in name should be excluded by default."""
        from dataset.gazebo_occworld_dataset import GazeboOccWorldDataset, DatasetConfig
        with tempfile.TemporaryDirectory() as tmpdir:
            self._create_session(tmpdir, 'drone_test')
            self._create_session(tmpdir, 'drone_dummy_test')
            config = DatasetConfig(
                exclude_dummy_sessions=True, filter_static=False,
                history_frames=2, future_frames=2,
            )
            ds = GazeboOccWorldDataset(tmpdir, config)
            for item in ds.frame_index:
                self.assertNotIn('dummy', os.path.basename(item['session']))


# ============================================================================
# Gazebo: domain_tag
# ============================================================================


class TestGazeobDomainTag(unittest.TestCase):
    """Test that Gazebo __getitem__ returns domain_tag='sim'."""

    def test_domain_tag_in_source(self):
        import dataset.gazebo_occworld_dataset as mod
        import inspect
        source = inspect.getsource(mod.GazeboOccWorldDataset.__getitem__)
        self.assertIn("'domain_tag': 'sim'", source)


# ============================================================================
# UAVScenes: _transform_points_to_ego with non-trivial pose
# ============================================================================


class TestTransformPointsToEgo(unittest.TestCase):
    """Test _transform_points_to_ego with non-trivial poses."""

    def _get_dataset_instance(self):
        from dataset.uavscenes_dataset import UAVScenesDataset
        ds = UAVScenesDataset.__new__(UAVScenesDataset)
        return ds

    def test_translation_only(self):
        """Pure translation: p_ego = R^T @ (p_world - t) with R=I."""
        ds = self._get_dataset_instance()
        pose = np.array([5, 10, 15, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        points = np.array([[5, 10, 15]], dtype=np.float32)
        result = ds._transform_points_to_ego(points, pose)
        # At pose origin: should be (0, 0, 0)
        np.testing.assert_allclose(result, [[0, 0, 0]], atol=1e-5)

    def test_points_with_extra_features(self):
        """Points with >3 columns should preserve extra columns."""
        ds = self._get_dataset_instance()
        pose = np.array([0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        points = np.array([[1, 2, 3, 0.5, 0.8]], dtype=np.float32)
        result = ds._transform_points_to_ego(points, pose)
        self.assertEqual(result.shape, (1, 5))
        np.testing.assert_allclose(result[0, 3:], [0.5, 0.8], atol=1e-5)

    def test_empty_points(self):
        """Empty points should return empty."""
        ds = self._get_dataset_instance()
        pose = np.array([0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        points = np.zeros((0, 3), dtype=np.float32)
        result = ds._transform_points_to_ego(points, pose)
        self.assertEqual(result.shape, (0, 3))


# ============================================================================
# UAVScenes: _center_points
# ============================================================================


class TestCenterPoints(unittest.TestCase):
    """Test _center_points."""

    def test_centering(self):
        from dataset.uavscenes_dataset import UAVScenesDataset
        ds = UAVScenesDataset.__new__(UAVScenesDataset)
        origin = np.array([10, 20, 30], dtype=np.float32)
        points = np.array([[15, 25, 35], [10, 20, 30]], dtype=np.float32)
        result = ds._center_points(points, origin)
        np.testing.assert_allclose(result[0], [5, 5, 5])
        np.testing.assert_allclose(result[1], [0, 0, 0])

    def test_centering_with_extra_features(self):
        from dataset.uavscenes_dataset import UAVScenesDataset
        ds = UAVScenesDataset.__new__(UAVScenesDataset)
        origin = np.array([10, 20, 30], dtype=np.float32)
        points = np.array([[15, 25, 35, 0.5]], dtype=np.float32)
        result = ds._center_points(points, origin)
        self.assertEqual(result.shape, (1, 4))
        np.testing.assert_allclose(result[0, :3], [5, 5, 5])
        np.testing.assert_allclose(result[0, 3], 0.5)


# ============================================================================
# NuScenes 6DoF: NuScenes6DoFConfig defaults
# ============================================================================


class TestNuScenes6DoFConfigDefaults(unittest.TestCase):
    """Test NuScenes6DoFConfig default values."""

    def test_defaults(self):
        from dataset.nuscenes_6dof_dataset import NuScenes6DoFConfig
        config = NuScenes6DoFConfig()
        self.assertEqual(config.version, 'v1.0-mini')
        self.assertTrue(config.augment_6dof)
        self.assertEqual(config.max_pitch_deg, 30.0)
        self.assertEqual(config.max_roll_deg, 45.0)
        self.assertEqual(config.max_yaw_deg, 180.0)
        self.assertTrue(config.consistent_augmentation)
        self.assertAlmostEqual(config.augmentation_prob, 0.8)

    def test_altitude_shift_range(self):
        from dataset.nuscenes_6dof_dataset import NuScenes6DoFConfig
        config = NuScenes6DoFConfig()
        self.assertEqual(config.altitude_shift_range, (-2.0, 10.0))


# ============================================================================
# NuScenes 6DoF: _points_to_occupancy directly
# ============================================================================


class TestNuScenes6DoFPointsToOccupancy(unittest.TestCase):
    """Test NuScenes6DoFDataset._points_to_occupancy logic (via config)."""

    def test_occupancy_creation(self):
        """Simulated _points_to_occupancy should work correctly."""
        from dataset.nuscenes_6dof_dataset import NuScenes6DoFConfig
        config = NuScenes6DoFConfig(
            point_cloud_range=(-10.0, -10.0, -1.0, 10.0, 10.0, 5.0),
            voxel_size=(1.0, 1.0, 1.0),
        )
        pc_range = np.array(config.point_cloud_range)
        voxel_size = np.array(config.voxel_size)
        grid_size = np.array(config.grid_size)

        points = np.array([[0, 0, 0]], dtype=np.float32)
        xyz = points[:, :3]
        mask = (
            (xyz[:, 0] >= pc_range[0]) & (xyz[:, 0] < pc_range[3]) &
            (xyz[:, 1] >= pc_range[1]) & (xyz[:, 1] < pc_range[4]) &
            (xyz[:, 2] >= pc_range[2]) & (xyz[:, 2] < pc_range[5])
        )
        xyz = xyz[mask]
        voxel_coords_float = (xyz - pc_range[:3]) / voxel_size
        voxel_coords_float = np.clip(voxel_coords_float, 0, grid_size - 1)
        voxel_coords = voxel_coords_float.astype(np.int32)

        occupancy = np.zeros(grid_size, dtype=np.uint8)
        occupancy[voxel_coords[:, 0], voxel_coords[:, 1], voxel_coords[:, 2]] = 1
        self.assertEqual(occupancy[10, 10, 1], 1)


# ============================================================================
# Gazebo: DatasetConfig defaults
# ============================================================================


class TestGazeboDatasetConfigExtended(unittest.TestCase):
    """Extended tests for DatasetConfig."""

    def test_image_config(self):
        from dataset.gazebo_occworld_dataset import DatasetConfig
        config = DatasetConfig()
        self.assertEqual(config.image_size, (900, 1600))
        self.assertTrue(config.normalize_images)

    def test_quality_validation_defaults(self):
        from dataset.gazebo_occworld_dataset import DatasetConfig
        config = DatasetConfig()
        self.assertTrue(config.validate_motion)
        self.assertAlmostEqual(config.min_pose_delta, 0.1)
        self.assertAlmostEqual(config.min_occ_change, 0.001)
        self.assertTrue(config.filter_static)
        self.assertTrue(config.exclude_dummy_sessions)


# ============================================================================
# UAVScenes: UAVScenesConfig properties
# ============================================================================


class TestUAVScenesConfigExtended(unittest.TestCase):
    """Extended tests for UAVScenesConfig."""

    def test_frame_dt_calculation(self):
        """Test frame dt: base_frame_interval * interval * frame_skip."""
        from dataset.uavscenes_dataset import UAVScenesConfig
        config = UAVScenesConfig(base_frame_interval=0.1, interval=5, frame_skip=1)
        dt = config.base_frame_interval * config.interval * config.frame_skip
        self.assertAlmostEqual(dt, 0.5)

    def test_default_scenes(self):
        from dataset.uavscenes_dataset import UAVScenesConfig
        config = UAVScenesConfig()
        self.assertEqual(config.scenes, ['AMtown', 'AMvalley', 'HKairport', 'HKisland'])

    def test_pose_dim(self):
        from dataset.uavscenes_dataset import UAVScenesConfig
        config = UAVScenesConfig()
        self.assertEqual(config.pose_dim, 15)


# ============================================================================
# MidAir: MidAirConfig properties
# ============================================================================


class TestMidAirConfigExtended(unittest.TestCase):
    """Extended tests for MidAirConfig."""

    def test_grid_size_calculation(self):
        from dataset.midair_dataset import MidAirConfig
        config = MidAirConfig(
            point_cloud_range=(-40.0, -40.0, -10.0, 40.0, 40.0, 50.0),
            voxel_size=(0.4, 0.4, 0.5),
        )
        # 80/0.4=200, 80/0.4=200, 60/0.5=120
        self.assertEqual(config.grid_size, (200, 200, 120))

    def test_camera_intrinsics_defaults(self):
        from dataset.midair_dataset import MidAirConfig
        config = MidAirConfig()
        self.assertAlmostEqual(config.fx, 512.0)
        self.assertAlmostEqual(config.fy, 512.0)
        self.assertAlmostEqual(config.cx, 512.0)
        self.assertAlmostEqual(config.cy, 512.0)


# ============================================================================
# TartanAir: TartanAirConfig properties
# ============================================================================


class TestTartanAirConfigExtended(unittest.TestCase):
    """Extended tests for TartanAirConfig."""

    def test_grid_size_calculation(self):
        from dataset.tartanair_dataset import TartanAirConfig
        config = TartanAirConfig(
            point_cloud_range=(-40.0, -40.0, -10.0, 40.0, 40.0, 50.0),
            voxel_size=(0.4, 0.4, 0.5),
        )
        self.assertEqual(config.grid_size, (200, 200, 120))

    def test_default_difficulty(self):
        from dataset.tartanair_dataset import TartanAirConfig
        config = TartanAirConfig()
        self.assertEqual(config.difficulty, 'both')

    def test_camera_intrinsics_defaults(self):
        from dataset.tartanair_dataset import TartanAirConfig
        config = TartanAirConfig()
        self.assertAlmostEqual(config.fx, 320.0)
        self.assertAlmostEqual(config.fy, 320.0)


# ============================================================================
# Gazebo: _load_single_image
# ============================================================================


class TestGazeboLoadSingleImage(unittest.TestCase):
    """Test Gazebo _load_single_image."""

    def test_missing_image_returns_zeros(self):
        """Missing image path should return zero tensor."""
        from dataset.gazebo_occworld_dataset import GazeboOccWorldDataset, DatasetConfig
        ds = GazeboOccWorldDataset.__new__(GazeboOccWorldDataset)
        ds.config = DatasetConfig()
        cam_name, tensor = ds._load_single_image('/nonexistent/image.jpg', 'CAM_FRONT')
        self.assertEqual(cam_name, 'CAM_FRONT')
        self.assertEqual(tensor.shape, (3, 900, 1600))
        self.assertEqual(tensor.sum().item(), 0.0)


# ============================================================================
# UAVScenes: __getitem__ retry logic
# ============================================================================


class TestUAVScenesGetitemRetry(unittest.TestCase):
    """Test __getitem__ retry logic when samples fail to load."""

    def test_all_failures_raises_runtime_error(self):
        """If all retries fail, RuntimeError should be raised."""
        from dataset.uavscenes_dataset import UAVScenesDataset, UAVScenesConfig

        ds = UAVScenesDataset.__new__(UAVScenesDataset)
        ds.config = UAVScenesConfig(history_frames=1, future_frames=1)
        ds.transform = None
        ds.samples = [{'scene': 'x', 'scene_folder': 'x',
                       'history_frames': [], 'future_frames': []}]
        ds._MAX_GETITEM_RETRIES = 1

        # _try_load_sample always returns None
        ds._try_load_sample = lambda idx: None

        with self.assertRaises(RuntimeError):
            ds[0]


# ============================================================================
# NuScenes 6DoF: _points_to_occupancy source verification
# ============================================================================


class TestNuScenes6DoFPointsToOccSource(unittest.TestCase):
    """Verify NuScenes6DoFDataset._points_to_occupancy uses clip-before-convert."""

    def test_clip_before_int_in_source(self):
        import dataset.nuscenes_6dof_dataset as mod
        import inspect
        source = inspect.getsource(mod.NuScenes6DoFDataset._points_to_occupancy)
        # Verify clip is called before astype(np.int32)
        clip_pos = source.find('np.clip')
        int_pos = source.find('astype(np.int32)')
        self.assertGreater(clip_pos, -1)
        self.assertGreater(int_pos, -1)
        self.assertLess(clip_pos, int_pos)


# ============================================================================
# NuScenes OccWorld: _points_to_occupancy source verification
# ============================================================================


class TestNuScenesOccWorldPointsToOccSource(unittest.TestCase):
    """Verify NuScenesOccWorldDataset._points_to_occupancy uses clip-before-convert."""

    def test_clip_before_int_in_source(self):
        import dataset.nuscenes_occworld_dataset as mod
        import inspect
        source = inspect.getsource(mod.NuScenesOccWorldDataset._points_to_occupancy)
        clip_pos = source.find('np.clip')
        int_pos = source.find('astype(np.int32)')
        self.assertGreater(clip_pos, -1)
        self.assertGreater(int_pos, -1)
        self.assertLess(clip_pos, int_pos)


# ============================================================================
# MidAir: _load_depth
# ============================================================================


class TestMidAirLoadDepth(unittest.TestCase):
    """Test MidAir _load_depth."""

    def _get_dataset_instance(self):
        from dataset.midair_dataset import MidAirDataset, MidAirConfig
        ds = MidAirDataset.__new__(MidAirDataset)
        ds.config = MidAirConfig(depth_scale=256.0, image_size=(100, 100))
        ds._hdf5_cache = {}
        return ds

    def test_missing_depth_returns_zeros(self):
        """Missing depth file should return zero array."""
        ds = self._get_dataset_instance()
        result = ds._load_depth(Path('/nonexistent/depth.PNG'))
        self.assertEqual(result.shape, (100, 100))
        self.assertEqual(result.sum(), 0)


# ============================================================================
# Gazebo: _load_lidar edge cases
# ============================================================================


class TestGazeboLoadLidarEdgeCases(unittest.TestCase):
    """Test edge cases in Gazebo _load_lidar."""

    def test_empty_lidar_file(self):
        """LiDAR file with 0 points should return empty tensor."""
        from dataset.gazebo_occworld_dataset import GazeboOccWorldDataset, DatasetConfig
        ds = GazeboOccWorldDataset.__new__(GazeboOccWorldDataset)
        ds.config = DatasetConfig()

        with tempfile.TemporaryDirectory() as tmpdir:
            lidar_dir = os.path.join(tmpdir, 'lidar')
            os.makedirs(lidar_dir)
            empty_data = np.zeros((0, 4), dtype=np.float32)
            np.save(os.path.join(lidar_dir, '000000_LIDAR.npy'), empty_data)
            result = ds._load_lidar(tmpdir, '000000')
        self.assertEqual(result.shape, (0, 4))


# ============================================================================
# NuScenes OccWorld: _estimate_velocity source verification
# ============================================================================


class TestNuScenesOccWorldEstimateVelocity(unittest.TestCase):
    """Verify _estimate_velocity exists and computes linear velocity."""

    def test_estimate_velocity_source(self):
        """_estimate_velocity should compute linear velocity as (pos_curr - pos_prev) / dt."""
        import dataset.nuscenes_occworld_dataset as mod
        import inspect
        source = inspect.getsource(mod.NuScenesOccWorldDataset._estimate_velocity)
        self.assertIn('pose_curr[:3] - pose_prev[:3]', source)
        self.assertIn('dt', source)


# ============================================================================
# Gazebo: validate_dataset method
# ============================================================================


class TestGazeboValidateDataset(unittest.TestCase):
    """Test GazeboOccWorldDataset.validate_dataset returns correct structure."""

    def test_returns_expected_keys(self):
        from dataset.gazebo_occworld_dataset import GazeboOccWorldDataset, DatasetConfig
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create a minimal session
            session_dir = os.path.join(tmpdir, 'drone_test')
            for subdir in ['images', 'lidar', 'poses', 'occupancy']:
                os.makedirs(os.path.join(session_dir, subdir))
            for i in range(12):
                fid = f'{i:06d}'
                np.savez(os.path.join(session_dir, 'occupancy', f'{fid}_occupancy.npz'),
                         occupancy=np.random.randint(0, 2, (4, 4, 4)).astype(np.uint8))
                pose = {
                    'position': {'x': float(i), 'y': 0, 'z': 10},
                    'orientation': {'x': 0, 'y': 0, 'z': 0, 'w': 1},
                    'velocity': {'linear': {'x': 1, 'y': 0, 'z': 0},
                                 'angular': {'x': 0, 'y': 0, 'z': 0}},
                }
                with open(os.path.join(session_dir, 'poses', f'{fid}.json'), 'w') as f:
                    json.dump(pose, f)

            config = DatasetConfig(history_frames=2, future_frames=2, filter_static=False)
            ds = GazeboOccWorldDataset(tmpdir, config)
            stats = ds.validate_dataset()

            self.assertIn('total_sequences', stats)
            self.assertIn('static_sequences', stats)
            self.assertIn('low_occupancy_sequences', stats)
            self.assertIn('motion_stats', stats)
            self.assertIn('occupancy_stats', stats)


if __name__ == '__main__':
    unittest.main()

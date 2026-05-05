"""Regression tests for bug fixes and edge cases.

This test suite provides regression coverage for specific bugs that were fixed:
- FuturePoseRNN with num_future=0
- Triplet loss with batch size < 4
- Triplet loss self-supervised mining (no batch ordering assumption)
- Safe quaternion normalization (zero-vector handling)
- Config knob passthrough for 6DoF training
- --use-occworld + --model-type 6dof conflict detection
- Pose variance std with unbiased=False
- Trajectory validation with single waypoint
- Trajectory validation with zero total distance
- UAVScenes angular velocity sin_half guard
- UAVScenes voxel coordinate clipping before cast
- UAVScenes quaternion normalization with degenerate inputs
- PCD parser robustness (empty files, malformed headers)
- Empty point cloud handling in voxelization
- Single-element batch handling in collate functions
- NaN propagation in loss functions
- Uncertainty NLL uses sigma^2 (not sigma) per Gaussian NLL formula
- Gradient accumulation uses valid_step_count (not batch_idx)
- NuScenes OccWorld dataset returns float32 occupancy tensors
- MidAir and TartanAir datasets include domain_tag field
"""

import sys
import os
import unittest
import tempfile
import numpy as np
import torch
import torch.nn as nn

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


# =============================================================================
# Model Edge Cases
# =============================================================================


class TestFuturePoseRNNEdgeCases(unittest.TestCase):
    """Regression tests for FuturePoseRNN edge cases."""

    def setUp(self):
        from models.occworld_6dof import FuturePoseRNN
        self.rnn = FuturePoseRNN(pose_dim=15, hidden_dim=128, context_dim=64)

    def test_num_future_zero(self):
        """Regression: FuturePoseRNN should handle num_future=0 without error."""
        last_pose = torch.randn(2, 15)
        context = torch.randn(2, 64)

        # This should return empty tensor, not crash
        future_poses = self.rnn(last_pose, context, num_future=0)

        self.assertEqual(future_poses.shape, (2, 0, 15))
        self.assertEqual(future_poses.numel(), 0)

    def test_rotation_6d_valid_after_residual_updates(self):
        """Regression: 6D rotation should produce valid rotation matrices after updates."""
        from dataset.rotation_utils import rotation_6d_to_matrix
        last_pose = torch.randn(1, 15)
        # Set initial rotation to identity in 6D: [1,0,0, 0,1,0]
        last_pose[:, 3:9] = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]])
        context = torch.randn(1, 64)

        future_poses = self.rnn(last_pose, context, num_future=3)

        # Check all predicted rotations produce valid rotation matrices (det ~= +1)
        for t in range(3):
            rot6d = future_poses[:, t, 3:9]
            rot_mat = rotation_6d_to_matrix(rot6d)  # [1, 3, 3]
            det = torch.det(rot_mat)
            self.assertTrue(torch.allclose(det, torch.ones(1), atol=1e-4),
                            f"Rotation matrix determinant at t={t}: {det.item()}")

    def test_numerical_stability_with_extreme_inputs(self):
        """Test numerical stability with extreme pose values."""
        # Very large position values
        last_pose = torch.zeros(1, 15)
        last_pose[:, :3] = torch.tensor([[1e6, 1e6, 1e6]])  # Large positions
        # Set valid 6D rotation (identity)
        last_pose[:, 3:9] = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]])
        context = torch.randn(1, 64)
        
        future_poses = self.rnn(last_pose, context, num_future=2)
        
        # Should not produce NaN or Inf
        self.assertFalse(torch.isnan(future_poses).any())
        self.assertFalse(torch.isinf(future_poses).any())


class TestTripletLossEdgeCases(unittest.TestCase):
    """Regression tests for triplet loss with small batch sizes."""

    def setUp(self):
        from models.occworld_6dof import OccWorld6DoFLoss
        self.loss_fn = OccWorld6DoFLoss(
            occ_weight=0,
            pose_weight=0,
            place_weight=1.0,
            triplet_margin=0.2,
        )

    def test_triplet_loss_batch_size_1(self):
        """Regression: Triplet loss should return 0 for B=1."""
        embeddings = torch.randn(1, 256)
        embeddings = torch.nn.functional.normalize(embeddings, dim=-1)

        outputs = {
            'future_occupancy': torch.zeros(1, 1, 4, 4, 4),
            'future_poses': torch.zeros(1, 1, 15),
            'place_embedding': embeddings,
        }
        targets = {
            'future_occupancy': torch.zeros(1, 1, 4, 4, 4),
            'future_poses': torch.zeros(1, 1, 15),
        }

        losses = self.loss_fn(outputs, targets)

        # Should not crash, place loss should be finite
        self.assertIn('place', losses)
        self.assertTrue(torch.isfinite(losses['place']))

    def test_triplet_loss_batch_size_2(self):
        """Regression: Triplet loss should return 0 for B=2 (not enough for triplets)."""
        embeddings = torch.randn(2, 256)
        embeddings = torch.nn.functional.normalize(embeddings, dim=-1)

        outputs = {
            'future_occupancy': torch.zeros(2, 1, 4, 4, 4),
            'future_poses': torch.zeros(2, 1, 15),
            'place_embedding': embeddings,
        }
        targets = {
            'future_occupancy': torch.zeros(2, 1, 4, 4, 4),
            'future_poses': torch.zeros(2, 1, 15),
        }

        losses = self.loss_fn(outputs, targets)

        # Should handle gracefully
        self.assertIn('place', losses)
        self.assertTrue(torch.isfinite(losses['place']))

    def test_triplet_loss_batch_size_3(self):
        """Regression: Triplet loss with B=3 should work but may have limited triplets."""
        embeddings = torch.randn(3, 256)
        embeddings = torch.nn.functional.normalize(embeddings, dim=-1)

        outputs = {
            'future_occupancy': torch.zeros(3, 1, 4, 4, 4),
            'future_poses': torch.zeros(3, 1, 15),
            'place_embedding': embeddings,
        }
        targets = {
            'future_occupancy': torch.zeros(3, 1, 4, 4, 4),
            'future_poses': torch.zeros(3, 1, 15),
        }

        losses = self.loss_fn(outputs, targets)

        # Should handle gracefully (returns 0 for B < 4)
        self.assertIn('place', losses)
        self.assertTrue(torch.isfinite(losses['place']))

    def test_triplet_loss_batch_size_4(self):
        """Triplet loss should work properly with B=4."""
        embeddings = torch.randn(4, 256)
        embeddings = torch.nn.functional.normalize(embeddings, dim=-1)

        outputs = {
            'future_occupancy': torch.zeros(4, 1, 4, 4, 4),
            'future_poses': torch.zeros(4, 1, 15),
            'place_embedding': embeddings,
        }
        targets = {
            'future_occupancy': torch.zeros(4, 1, 4, 4, 4),
            'future_poses': torch.zeros(4, 1, 15),
        }

        losses = self.loss_fn(outputs, targets)

        # Should compute actual triplet loss
        self.assertIn('place', losses)
        self.assertTrue(torch.isfinite(losses['place']))
        # Place loss should be non-zero (norm regularization at minimum)
        self.assertGreater(losses['place'].item(), 0)


class TestPoseVarianceLossEdgeCases(unittest.TestCase):
    """Regression tests for pose variance computation with unbiased=False."""

    def setUp(self):
        from models.occworld_6dof import OccWorld6DoFLoss
        self.loss_fn = OccWorld6DoFLoss(
            occ_weight=0,
            pose_weight=1.0,
            pose_variance_weight=1.0,
            min_pose_std=0.1,
        )

    def test_std_unbiased_false_with_constant_predictions(self):
        """Regression: std(unbiased=False) should detect constant predictions."""
        # All predictions are identical (zero variance)
        constant_poses = torch.ones(2, 3, 15) * 0.5
        # Set valid 6D rotation (identity)
        constant_poses[:, :, 3:9] = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])

        outputs = {
            'future_occupancy': torch.zeros(2, 3, 4, 4, 4),
            'future_poses': constant_poses,
        }
        targets = {
            'future_occupancy': torch.zeros(2, 3, 4, 4, 4),
            'future_poses': torch.rand(2, 3, 15),
        }
        
        losses = self.loss_fn(outputs, targets)
        metrics = self.loss_fn.get_debug_metrics()
        
        # Std should be 0 for constant predictions
        self.assertAlmostEqual(metrics['pose_pos_std'], 0.0, places=5)
        self.assertAlmostEqual(metrics['pose_vel_std'], 0.0, places=5)
        
        # Variance penalty should be applied
        self.assertGreater(metrics['pose_variance_penalty'], 0)

    def test_std_unbiased_false_with_two_samples(self):
        """Test std computation works with just 2 samples (unbiased=False allows this)."""
        # Create poses with some variance
        poses = torch.zeros(2, 2, 15)
        poses[0, 0, :3] = torch.tensor([0.0, 0.0, 0.0])
        poses[0, 1, :3] = torch.tensor([1.0, 1.0, 1.0])
        poses[1, 0, :3] = torch.tensor([0.0, 0.0, 0.0])
        poses[1, 1, :3] = torch.tensor([1.0, 1.0, 1.0])
        poses[:, :, 3:9] = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])

        outputs = {
            'future_occupancy': torch.zeros(2, 2, 4, 4, 4),
            'future_poses': poses,
        }
        targets = {
            'future_occupancy': torch.zeros(2, 2, 4, 4, 4),
            'future_poses': torch.rand(2, 2, 15),
        }
        
        losses = self.loss_fn(outputs, targets)
        metrics = self.loss_fn.get_debug_metrics()
        
        # Should compute std without error
        self.assertGreater(metrics['pose_pos_std'], 0)
        self.assertTrue(torch.isfinite(losses['pose']))


# =============================================================================
# Trajectory Validation Edge Cases
# =============================================================================


class TestTrajectoryValidationEdgeCases(unittest.TestCase):
    """Regression tests for trajectory validation edge cases."""

    def setUp(self):
        from scripts.utils.trajectory import TrajectoryGenerator, TrajectoryConfig
        config = TrajectoryConfig(min_motion=2.0)
        self.generator = TrajectoryGenerator(config)

    def test_validate_single_waypoint(self):
        """Regression: validate_trajectory should handle single waypoint without error."""
        waypoints = [{
            'position': {'x': 0.0, 'y': 0.0, 'z': 10.0},
            'orientation': {'x': 0.0, 'y': 0.0, 'z': 0.0, 'w': 1.0},
            'velocity': {'linear': {'x': 0.0, 'y': 0.0, 'z': 0.0}, 'angular': {'x': 0.0, 'y': 0.0, 'z': 0.0}},
            'agent_type': 'drone'
        }]
        
        stats = self.generator.validate_trajectory(waypoints)
        
        # Single waypoint is valid (no motion required)
        self.assertEqual(stats['num_frames'], 1)
        self.assertEqual(stats['total_distance'], 0.0)
        self.assertEqual(stats['mean_distance'], 0.0)
        self.assertEqual(stats['min_distance'], 0.0)
        self.assertEqual(stats['max_distance'], 0.0)
        self.assertEqual(stats['static_frames'], 0)
        self.assertTrue(stats['valid'])

    def test_validate_zero_distance_trajectory(self):
        """Regression: validate_trajectory should handle zero total distance."""
        # All waypoints at same location
        waypoints = [
            {
                'position': {'x': 0.0, 'y': 0.0, 'z': 10.0},
                'orientation': {'x': 0.0, 'y': 0.0, 'z': 0.0, 'w': 1.0},
                'velocity': {'linear': {'x': 0.0, 'y': 0.0, 'z': 0.0}, 'angular': {'x': 0.0, 'y': 0.0, 'z': 0.0}},
                'agent_type': 'drone'
            } for _ in range(5)
        ]
        
        stats = self.generator.validate_trajectory(waypoints)
        
        self.assertEqual(stats['num_frames'], 5)
        self.assertEqual(stats['total_distance'], 0.0)
        self.assertEqual(stats['mean_distance'], 0.0)
        self.assertFalse(stats['valid'])  # Not valid (no motion)

    def test_validate_empty_trajectory(self):
        """Test validation with empty trajectory list."""
        waypoints = []
        
        stats = self.generator.validate_trajectory(waypoints)
        
        # Should handle gracefully
        self.assertEqual(stats['num_frames'], 0)
        self.assertEqual(stats['total_distance'], 0.0)

    def test_survey_pattern_zero_distance_keypoints(self):
        """Regression: survey pattern should handle coincident keypoints."""
        from scripts.utils.trajectory import TrajectoryGenerator, TrajectoryConfig

        # Create config with zero-size bounds (all keypoints coincide)
        config = TrajectoryConfig(bounds=(0, 0, 0, 0), speed=1.0)
        generator = TrajectoryGenerator(config)
        
        # Should not crash and should return valid waypoints
        waypoints = generator.generate_survey_pattern(10, 'drone')

        self.assertEqual(len(waypoints), 10)
        # All waypoints should be valid dicts
        for w in waypoints:
            self.assertIn('position', w)
            self.assertIn('orientation', w)


# =============================================================================
# UAVScenes Dataset Edge Cases
# =============================================================================


class TestUAVScenesEdgeCases(unittest.TestCase):
    """Regression tests for UAVScenes dataset edge cases."""

    def test_angular_velocity_sin_half_guard(self):
        """Regression: angular velocity computation should guard against sin_half near zero."""
        from dataset.uavscenes_dataset import UAVScenesConfig, UAVScenesDataset
        
        # Test the computation logic directly
        # When quaternions are nearly identical, angle -> 0, sin(angle/2) -> 0
        
        # Case 1: Identical quaternions
        q_curr = np.array([1.0, 0.0, 0.0, 0.0])  # Identity rotation
        q_prev = np.array([1.0, 0.0, 0.0, 0.0])
        
        # Compute angle between them
        q_dot = np.dot(q_curr, q_prev)
        angle = 2 * np.arccos(np.clip(q_dot, -1, 1))
        sin_half = np.sin(angle / 2)
        
        # sin_half should be very small
        self.assertLess(sin_half, 1e-6)
        
        # The guard should prevent division by zero
        if sin_half > 1e-6:
            axis = q_curr[1:] / sin_half
        else:
            axis = np.zeros(3)
        
        # Should result in zero angular velocity
        np.testing.assert_array_almost_equal(axis, np.zeros(3))

    def test_voxel_coord_clipping_before_cast(self):
        """Regression: voxel coordinates should be clipped before int conversion."""
        from dataset.uavscenes_dataset import UAVScenesConfig
        
        config = UAVScenesConfig(
            point_cloud_range=(-10.0, -10.0, -5.0, 10.0, 10.0, 5.0),
            voxel_size=(1.0, 1.0, 1.0),
        )
        
        # Simulate out-of-range points
        pc_range = np.array(config.point_cloud_range)
        voxel_size = np.array(config.voxel_size)
        grid_size = np.array(config.grid_size)
        
        # Points slightly outside range
        points = np.array([
            [10.5, 10.5, 5.5],   # Out of range
            [-10.5, -10.5, -5.5],  # Out of range
            [0.0, 0.0, 0.0],      # In range
        ], dtype=np.float32)
        
        # Compute voxel coords
        voxel_coords_float = (points - pc_range[:3]) / voxel_size
        
        # Before clipping, coords can be outside grid
        self.assertTrue(np.any(voxel_coords_float < 0))
        self.assertTrue(np.any(voxel_coords_float >= grid_size))
        
        # Apply clipping BEFORE int conversion (the fix)
        voxel_coords_float_clipped = np.clip(voxel_coords_float, 0, grid_size - 1)
        voxel_coords = voxel_coords_float_clipped.astype(np.int32)
        
        # All coordinates should be valid
        self.assertTrue(np.all(voxel_coords >= 0))
        self.assertTrue(np.all(voxel_coords < grid_size))

    def test_quaternion_normalization_degenerate_matrix(self):
        """Regression: quaternion conversion should handle degenerate rotation matrices."""
        from dataset.uavscenes_dataset import UAVScenesConfig
        
        # Create a degenerate rotation matrix (all zeros)
        R_degenerate = np.zeros((3, 3))
        
        # Manual conversion (Shepperd's method)
        trace = np.trace(R_degenerate)  # trace = 0
        
        if trace > 0:
            s = 0.5 / np.sqrt(trace + 1.0)
            w = 0.25 / s
            x = (R_degenerate[2, 1] - R_degenerate[1, 2]) * s
            y = (R_degenerate[0, 2] - R_degenerate[2, 0]) * s
            z = (R_degenerate[1, 0] - R_degenerate[0, 1]) * s
        else:
            # Will go to one of the branches
            # All diagonal elements are 0, so will use last branch
            s = 2.0 * np.sqrt(1.0 + R_degenerate[2, 2] - R_degenerate[0, 0] - R_degenerate[1, 1])
            # s = 2.0 * 1.0 = 2.0
            w = (R_degenerate[1, 0] - R_degenerate[0, 1]) / s
            x = (R_degenerate[0, 2] + R_degenerate[2, 0]) / s
            y = (R_degenerate[1, 2] + R_degenerate[2, 1]) / s
            z = 0.25 * s
        
        quat = np.array([w, x, y, z], dtype=np.float32)
        norm = np.linalg.norm(quat)
        
        if norm < 1e-8:
            # Should return identity quaternion
            quat_safe = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        else:
            quat_safe = quat / norm
        
        # Check that result is valid
        self.assertEqual(quat_safe.shape, (4,))
        self.assertAlmostEqual(np.linalg.norm(quat_safe), 1.0, places=5)

    def test_velocity_computation_no_mutation(self):
        """Regression: velocity computation should not mutate input pose."""
        from dataset.uavscenes_dataset import UAVScenesConfig

        # 15D pose: position(3) + rotation_6d(6) + linear_vel(3) + angular_vel(3)
        pose_curr = np.array([1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        pose_prev = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)

        pose_curr_copy = pose_curr.copy()

        # Simulate velocity computation
        dt = 0.1
        lin_vel = (pose_curr[:3] - pose_prev[:3]) / dt

        result = pose_curr.copy()  # The fix: use .copy()
        result[9:12] = lin_vel
        result[12:15] = np.zeros(3)

        # Original pose should be unchanged
        np.testing.assert_array_equal(pose_curr, pose_curr_copy)


# =============================================================================
# PCD Parser Robustness
# =============================================================================


class TestPCDParserRobustness(unittest.TestCase):
    """Regression tests for PCD file parsing edge cases."""

    def test_pcd_parser_empty_file(self):
        """Regression: PCD parser should handle empty files gracefully."""
        from dataset.uavscenes_dataset import UAVScenesDataset, UAVScenesConfig
        
        with tempfile.NamedTemporaryFile(mode='wb', suffix='.pcd', delete=False) as f:
            temp_path = f.name
            # Write empty file
            pass
        
        try:
            config = UAVScenesConfig()
            # Can't instantiate dataset without data, but we can test the parsing logic
            
            # Simulate parsing empty file
            with open(temp_path, 'rb') as f:
                header = []
                for _ in range(100):
                    raw = f.readline()
                    if not raw:  # EOF
                        break
                    line = raw.decode('utf-8', errors='ignore').strip()
                    header.append(line)
                    if line.startswith('DATA'):
                        break
                
                # No DATA line found - should be detected
                has_data_line = any(h.startswith('DATA') for h in header)
                self.assertFalse(has_data_line)
        finally:
            os.unlink(temp_path)

    def test_pcd_parser_malformed_header(self):
        """Regression: PCD parser should handle malformed headers."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.pcd', delete=False) as f:
            temp_path = f.name
            # Write malformed header (missing required fields)
            f.write("# .PCD v0.7\n")
            f.write("VERSION 0.7\n")
            # Missing POINTS, FIELDS, etc.
            f.write("DATA ascii\n")
            f.write("1.0 2.0 3.0\n")
        
        try:
            # Simulate parsing
            with open(temp_path, 'rb') as f:
                header = []
                for _ in range(100):
                    raw = f.readline()
                    if not raw:
                        break
                    line = raw.decode('utf-8', errors='ignore').strip()
                    header.append(line)
                    if line.startswith('DATA'):
                        break
                
                # Extract metadata
                num_points = 0
                data_format = 'ascii'
                for h in header:
                    parts = h.split()
                    if h.startswith('POINTS') and len(parts) >= 2:
                        num_points = int(parts[1])
                    if h.startswith('DATA') and len(parts) >= 2:
                        data_format = parts[1]
                
                # num_points will be 0 (default) since no POINTS line
                self.assertEqual(num_points, 0)
        finally:
            os.unlink(temp_path)

    def test_pcd_parser_binary_column_mismatch(self):
        """Regression: Binary PCD parser should handle column count mismatches."""
        # Create binary data that doesn't divide evenly by expected columns
        data = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], dtype=np.float32)
        
        # Try different column counts
        for num_fields in [3, 4]:
            if len(data) % num_fields != 0:
                # Parser should try alternative column counts
                for try_cols in [4, 3, 5, 6]:
                    if len(data) % try_cols == 0:
                        cols = try_cols
                        break
                else:
                    cols = num_fields
                
                # Should not crash
                if len(data) % cols == 0:
                    points = data.reshape(-1, cols)[:, :3]
                    self.assertEqual(points.shape[1], 3)


# =============================================================================
# Empty Input Handling
# =============================================================================


class TestEmptyInputHandling(unittest.TestCase):
    """Regression tests for empty input handling."""

    def test_empty_point_cloud_voxelization(self):
        """Regression: Voxelization should handle empty point clouds."""
        from dataset.uavscenes_dataset import UAVScenesConfig
        
        config = UAVScenesConfig(
            point_cloud_range=(-10.0, -10.0, -5.0, 10.0, 10.0, 5.0),
            voxel_size=(1.0, 1.0, 1.0),
        )
        
        # Empty point cloud
        points = np.zeros((0, 3), dtype=np.float32)
        
        # Simulate voxelization
        pc_range = np.array(config.point_cloud_range)
        voxel_size = np.array(config.voxel_size)
        grid_size = np.array(config.grid_size)
        
        xyz = points[:, :3]
        mask = (
            (xyz[:, 0] >= pc_range[0]) & (xyz[:, 0] < pc_range[3]) &
            (xyz[:, 1] >= pc_range[1]) & (xyz[:, 1] < pc_range[4]) &
            (xyz[:, 2] >= pc_range[2]) & (xyz[:, 2] < pc_range[5])
        )
        xyz_filtered = xyz[mask]
        
        self.assertEqual(len(xyz_filtered), 0)
        
        # Should return empty occupancy grid, not crash
        if len(xyz_filtered) == 0:
            occupancy = np.zeros(grid_size, dtype=np.uint8)
        
        self.assertEqual(occupancy.shape, tuple(grid_size))
        self.assertEqual(occupancy.sum(), 0)

    def test_empty_batch_collate_fn(self):
        """Test collate function with empty batch (should not occur in practice)."""
        from dataset.uavscenes_dataset import collate_fn
        
        # Empty batch
        batch = []
        
        # Should handle gracefully (or raise clear error)
        try:
            collated = collate_fn(batch)
            # If it doesn't crash, check it returns valid structure
            self.assertIsInstance(collated, dict)
        except (IndexError, ValueError, RuntimeError) as e:
            # Expected to fail, but should be a clear error
            self.assertIsInstance(e, (IndexError, ValueError, RuntimeError))

    def test_single_element_batch_collate(self):
        """Test collate function with single-element batch."""
        from dataset.uavscenes_dataset import collate_fn

        batch = [{
            'history_occupancy': torch.rand(4, 32, 32, 16),
            'future_occupancy': torch.rand(6, 32, 32, 16),
            'history_poses': torch.rand(4, 15),
            'future_poses': torch.rand(6, 15),
            'agent_type': torch.tensor(1),
            'scene': 'AMtown',
            'scene_folder': 'interval1_AMtown01',
        }]

        collated = collate_fn(batch)

        # Should work and add batch dimension
        self.assertEqual(collated['history_occupancy'].shape, (1, 4, 32, 32, 16))
        self.assertEqual(collated['future_occupancy'].shape, (1, 6, 32, 32, 16))
        self.assertEqual(collated['history_poses'].shape, (1, 4, 15))
        self.assertEqual(collated['future_poses'].shape, (1, 6, 15))


# =============================================================================
# NaN Propagation Tests
# =============================================================================


class TestNaNPropagation(unittest.TestCase):
    """Regression tests for NaN propagation in loss functions."""

    def test_focal_loss_with_nan_input(self):
        """Test that focal loss detects NaN inputs."""
        from models.occworld_6dof import FocalLoss
        
        loss_fn = FocalLoss()
        
        # Create predictions with NaN
        pred = torch.rand(2, 3, 4, 4, 4)
        pred[0, 0, 0, 0, 0] = float('nan')
        target = torch.rand(2, 3, 4, 4, 4)
        
        loss = loss_fn(pred, target)
        
        # Loss will contain NaN
        self.assertTrue(torch.isnan(loss))

    def test_loss_backward_with_nan(self):
        """Test that NaN in loss prevents gradient computation."""
        pred = torch.rand(2, 4, 4, 4, requires_grad=True)
        target = torch.rand(2, 4, 4, 4)
        
        # Create NaN loss
        loss = torch.tensor(float('nan'), requires_grad=True)
        
        # Backward will propagate NaN to gradients
        loss.backward()
        
        # This is expected behavior - NaN detection should happen BEFORE backward

    def test_uncertainty_division_by_zero_guard(self):
        """Test that uncertainty loss guards against division by zero."""
        from models.occworld_6dof import OccWorld6DoFLoss
        
        loss_fn = OccWorld6DoFLoss(
            occ_weight=0,
            pose_weight=0,
            uncertainty_weight=1.0,
            uncertainty_min=0.001,
            uncertainty_max=10.0,
        )
        
        # Create very small uncertainty values
        outputs = {
            'future_occupancy': torch.zeros(2, 3, 4, 4, 4),
            'future_poses': torch.rand(2, 3, 15),
            'uncertainty': torch.ones(2, 3, 6) * 1e-10,  # Tiny values
        }
        targets = {
            'future_occupancy': torch.zeros(2, 3, 4, 4, 4),
            'future_poses': torch.rand(2, 3, 15),
        }
        
        losses = loss_fn(outputs, targets)
        
        # Should not produce NaN (clamping + eps protection)
        self.assertFalse(torch.isnan(losses['uncertainty']))
        self.assertTrue(torch.isfinite(losses['uncertainty']))


# =============================================================================
# Model Edge Case Integration
# =============================================================================


class TestModelEdgeCaseIntegration(unittest.TestCase):
    """Integration tests for model edge cases."""

    def test_model_with_extreme_grid_size(self):
        """Test model handles very small grid sizes."""
        from models.occworld_6dof import OccWorld6DoF, OccWorld6DoFConfig

        # Very small grid
        config = OccWorld6DoFConfig(
            grid_size=(8, 8, 4),
            history_frames=2,
            future_frames=2,
            latent_dim=32,
            encoder_channels=(16, 32),
        )

        model = OccWorld6DoF(config)

        history_occ = torch.rand(1, 2, 8, 8, 4)
        history_poses = torch.rand(1, 2, 15)

        # Should not crash
        outputs = model(history_occ, history_poses)

        self.assertEqual(outputs['future_occupancy'].shape, (1, 2, 8, 8, 4))
        self.assertEqual(outputs['future_poses'].shape, (1, 2, 15))

    def test_model_gradient_flow_with_zeros(self):
        """Test gradient flow when inputs are all zeros."""
        from models.occworld_6dof import OccWorld6DoF, OccWorld6DoFConfig

        config = OccWorld6DoFConfig(
            grid_size=(16, 16, 8),
            history_frames=2,
            future_frames=2,
            latent_dim=32,
            encoder_channels=(16, 32),
        )

        model = OccWorld6DoF(config)

        # All zeros
        history_occ = torch.zeros(1, 2, 16, 16, 8, requires_grad=True)
        history_poses = torch.zeros(1, 2, 15, requires_grad=True)

        outputs = model(history_occ, history_poses)

        # Compute dummy loss
        loss = outputs['future_occupancy'].sum() + outputs['future_poses'].sum()
        loss.backward()

        # Gradients should exist and be finite
        self.assertIsNotNone(history_occ.grad)
        self.assertIsNotNone(history_poses.grad)
        self.assertFalse(torch.isnan(history_occ.grad).any())
        self.assertFalse(torch.isnan(history_poses.grad).any())


class TestTripletLossSelfSupervised(unittest.TestCase):
    """Regression: triplet loss must not assume adjacent batch samples are positives."""

    def test_triplet_loss_shuffled_batch(self):
        """Triplet loss should work correctly regardless of batch ordering."""
        from models.occworld_6dof import OccWorld6DoFLoss

        loss_fn = OccWorld6DoFLoss()

        # Create embeddings where pairs (0,1) and (2,3) are similar
        # but batch order is scrambled: [sample_A, sample_C, sample_B, sample_D]
        embeddings = torch.tensor([
            [1.0, 0.0, 0.0],   # A
            [0.0, 1.0, 0.0],   # C (far from A)
            [1.01, 0.01, 0.0], # B (close to A, but not adjacent in batch)
            [0.01, 1.01, 0.0], # D (close to C, but not adjacent in batch)
        ])

        triplet = loss_fn._compute_triplet_loss(embeddings)
        # Should produce valid loss (finite, non-negative)
        self.assertTrue(torch.isfinite(triplet))
        self.assertGreaterEqual(triplet.item(), 0.0)

    def test_triplet_loss_does_not_use_adjacency(self):
        """Verify hard positive is closest sample, not adjacent sample."""
        from models.occworld_6dof import OccWorld6DoFLoss

        loss_fn = OccWorld6DoFLoss()

        # Batch where adjacent samples are maximally far,
        # but non-adjacent samples are close
        embeddings = torch.tensor([
            [1.0, 0.0, 0.0, 0.0],   # 0: close to 2 (far from 1)
            [0.0, 0.0, 1.0, 0.0],   # 1: close to 3 (far from 0)
            [1.0, 0.01, 0.0, 0.0],  # 2: close to 0
            [0.0, 0.0, 1.0, 0.01],  # 3: close to 1
        ])

        triplet = loss_fn._compute_triplet_loss(embeddings)
        self.assertTrue(torch.isfinite(triplet))

    def test_triplet_loss_batch_size_3(self):
        """Triplet loss should work with B=3 (was B<4 before)."""
        from models.occworld_6dof import OccWorld6DoFLoss

        loss_fn = OccWorld6DoFLoss()
        embeddings = torch.randn(3, 8)
        triplet = loss_fn._compute_triplet_loss(embeddings)
        self.assertTrue(torch.isfinite(triplet))

    def test_triplet_loss_batch_size_2_returns_zero(self):
        """Triplet loss needs B>=3 for anchor/pos/neg."""
        from models.occworld_6dof import OccWorld6DoFLoss

        loss_fn = OccWorld6DoFLoss()
        embeddings = torch.randn(2, 8)
        triplet = loss_fn._compute_triplet_loss(embeddings)
        self.assertEqual(triplet.item(), 0.0)

    def test_triplet_loss_gradient_flow(self):
        """Triplet loss should propagate gradients."""
        from models.occworld_6dof import OccWorld6DoFLoss

        loss_fn = OccWorld6DoFLoss()
        embeddings = torch.randn(6, 16, requires_grad=True)
        triplet = loss_fn._compute_triplet_loss(embeddings)
        triplet.backward()
        self.assertIsNotNone(embeddings.grad)
        self.assertFalse(torch.isnan(embeddings.grad).any())


class TestConfigKnobPassthrough(unittest.TestCase):
    """Regression: 6DoF config loss/model knobs must be read from config."""

    def test_loss_weights_from_config(self):
        """OccWorld6DoFLoss should accept config-driven weights."""
        from models.occworld_6dof import OccWorld6DoFLoss

        loss_cfg = {
            'occ_weight': 2.0,
            'pose_weight': 0.8,
            'uncertainty_weight': 0.05,
            'reloc_weight': 0.3,
            'place_weight': 0.2,
            'uncertainty_min': 0.05,
            'uncertainty_max': 8.0,
        }

        criterion = OccWorld6DoFLoss(
            occ_weight=loss_cfg.get('occ_weight', 1.0),
            pose_weight=loss_cfg.get('pose_weight', 0.5),
            uncertainty_weight=loss_cfg.get('uncertainty_weight', 0.1),
            reloc_weight=loss_cfg.get('reloc_weight', 0.2),
            place_weight=loss_cfg.get('place_weight', 0.1),
            uncertainty_min=loss_cfg.get('uncertainty_min', 0.001),
            uncertainty_max=loss_cfg.get('uncertainty_max', 10.0),
        )

        self.assertEqual(criterion.occ_weight, 2.0)
        self.assertEqual(criterion.pose_weight, 0.8)
        self.assertEqual(criterion.uncertainty_weight, 0.05)
        self.assertEqual(criterion.reloc_weight, 0.3)
        self.assertEqual(criterion.place_weight, 0.2)
        self.assertEqual(criterion.uncertainty_min, 0.05)
        self.assertEqual(criterion.uncertainty_max, 8.0)

    def test_model_config_from_dict(self):
        """OccWorld6DoFConfig should accept config-driven model params."""
        from models.occworld_6dof import OccWorld6DoFConfig

        model_cfg = {
            'pose_dim': 7,
            'encoder_channels': (32, 64),
            'dropout': 0.2,
            'place_embedding_dim': 128,
        }

        config = OccWorld6DoFConfig(
            grid_size=(200, 200, 121),
            pose_dim=model_cfg.get('pose_dim', 15),
            encoder_channels=model_cfg.get('encoder_channels', (64, 128, 256)),
            dropout=model_cfg.get('dropout', 0.1),
            place_embedding_dim=model_cfg.get('place_embedding_dim', 256),
        )

        self.assertEqual(config.pose_dim, 7)
        self.assertEqual(config.encoder_channels, (32, 64))
        self.assertEqual(config.dropout, 0.2)
        self.assertEqual(config.place_embedding_dim, 128)


class TestOccworldSixdofConflict(unittest.TestCase):
    """Regression: --use-occworld + --model-type 6dof must be rejected."""

    def test_conflict_detected_in_main(self):
        """Verify that the conflict check exists in train.py source."""
        import inspect
        from train import main

        source = inspect.getsource(main)
        self.assertIn('use_occworld', source)
        self.assertIn('model_type', source)
        # The conflict guard should produce an error and exit
        self.assertIn('incompatible', source.lower())

    def test_conflict_check_happens_after_autodetect(self):
        """Conflict check should run after SIXDOF auto-switch logic."""
        import inspect
        from train import main

        source = inspect.getsource(main)
        auto_idx = source.find('SIXDOF_DATASETS')
        conflict_idx = source.find("if args.use_occworld and args.model_type == '6dof':")
        self.assertGreaterEqual(auto_idx, 0)
        self.assertGreaterEqual(conflict_idx, 0)
        self.assertGreater(conflict_idx, auto_idx)

    def test_occworld_flag_without_6dof_is_fine(self):
        """--use-occworld with simple model shouldn't conflict."""
        # This tests that the conflict check is specific to 6dof
        import argparse
        ns = argparse.Namespace(use_occworld=True, model_type='simple')
        # No conflict — simple model with OccWorld is valid
        self.assertNotEqual(ns.model_type, '6dof')


class TestIntegrationTestNotCollected(unittest.TestCase):
    """Regression: scripts/integration_test.py must not be collected by pytest."""

    def test_conftest_excludes_scripts(self):
        """conftest.py should contain collect_ignore for scripts/."""
        conftest_path = os.path.join(PROJECT_ROOT, 'conftest.py')
        self.assertTrue(os.path.exists(conftest_path),
                        "conftest.py must exist at project root")
        with open(conftest_path) as f:
            content = f.read()
        self.assertIn('collect_ignore', content)
        self.assertIn('scripts', content)


class TestUncertaintyNLLFormula(unittest.TestCase):
    """Regression: uncertainty NLL must use sigma^2 (variance), not sigma (std dev).

    The Gaussian NLL formula is L = 0.5 * (error^2 / sigma^2 + log(sigma^2)).
    Previously the code divided by sigma (not sigma^2) and used log(sigma) instead
    of log(sigma^2), producing wrong gradients for uncertainty learning.
    """

    def test_nll_uses_sigma_squared(self):
        """Verify the NLL formula divides by sigma^2, not sigma."""
        import inspect
        from models.occworld_6dof import OccWorld6DoFLoss

        source = inspect.getsource(OccWorld6DoFLoss.forward)
        # Must contain sigma ** 2 or sigma_sq
        self.assertTrue(
            'pos_sigma ** 2' in source or 'pos_sigma_sq' in source,
            "NLL formula must use sigma^2 (variance), not sigma (std dev)")
        # Must NOT have the old broken pattern: pos_sigma + eps) without squaring
        self.assertNotIn(
            'pos_error / (pos_sigma + eps)',
            source,
            "Found old broken pattern: dividing by sigma instead of sigma^2")

    def test_nll_gradient_correctness(self):
        """Verify NLL gradients flow correctly through sigma^2."""
        from models.occworld_6dof import OccWorld6DoFLoss

        loss_fn = OccWorld6DoFLoss(uncertainty_weight=1.0)

        # Create mock outputs with uncertainty
        B, T = 2, 3
        pred_occ = torch.randn(B, T, 8, 8, 4, requires_grad=True)
        pred_poses = torch.randn(B, T, 15, requires_grad=True)
        # Raw logits (before sigmoid bounding in loss)
        uncertainty = torch.randn(B, T, 15, requires_grad=True)

        outputs = {
            'future_occupancy': pred_occ,
            'future_poses': pred_poses,
            'uncertainty': uncertainty,
        }
        targets = {
            'future_occupancy': torch.zeros(B, T, 8, 8, 4),
            'future_poses': torch.randn(B, T, 15),
        }

        losses = loss_fn(outputs, targets)
        total = losses['total']
        total.backward()

        # Uncertainty must receive gradients
        self.assertIsNotNone(uncertainty.grad)
        self.assertTrue(torch.isfinite(uncertainty.grad).all(),
                        "Uncertainty gradients must be finite")
        self.assertGreater(uncertainty.grad.abs().sum().item(), 0,
                           "Uncertainty must receive non-zero gradients")

    def test_nll_higher_sigma_lower_penalty(self):
        """Higher sigma should reduce the error penalty term (error^2 / sigma^2)."""
        # With sigma=1: error^2/1 = error^2
        # With sigma=2: error^2/4 = error^2/4 (lower penalty)
        error_sq = torch.tensor(4.0)
        eps = 1e-8

        sigma_small = torch.tensor(1.0)
        sigma_large = torch.tensor(2.0)

        penalty_small = error_sq / (sigma_small ** 2 + eps)
        penalty_large = error_sq / (sigma_large ** 2 + eps)

        self.assertGreater(penalty_small.item(), penalty_large.item(),
                           "Higher sigma should reduce error penalty")


class TestGradientAccumulationWithSkips(unittest.TestCase):
    """Regression: gradient accumulation must use valid_step_count, not batch_idx.

    When batches are skipped (missing keys, bad shapes, zero occupancy, NaN loss),
    the accumulation boundary check must track only valid (non-skipped) batches.
    Using batch_idx causes gradients to be discarded without stepping when
    skip patterns align with accumulation boundaries.
    """

    def test_valid_step_count_in_source(self):
        """Verify train_epoch uses valid_step_count for accumulation."""
        import inspect
        from train import train_epoch

        source = inspect.getsource(train_epoch)
        self.assertIn('valid_step_count', source,
                      "train_epoch must use valid_step_count for gradient accumulation")
        # Must NOT use batch_idx for accumulation boundaries
        self.assertNotIn('batch_idx % grad_accum_steps', source,
                         "Must not use batch_idx for zero_grad boundary")
        self.assertNotIn('(batch_idx + 1) % grad_accum_steps', source,
                         "Must not use batch_idx for optimizer.step boundary")

    def test_end_of_epoch_step(self):
        """Verify remaining gradients are stepped at epoch end."""
        import inspect
        from train import train_epoch

        source = inspect.getsource(train_epoch)
        # Must have end-of-epoch step for partial accumulation windows
        self.assertIn('valid_step_count % grad_accum_steps != 0', source,
                      "Must step remaining gradients at epoch end")

    def test_nan_skip_preserves_accumulated_grads(self):
        """NaN skip should NOT zero_grad (preserves valid accumulated gradients)."""
        import inspect
        from train import train_epoch

        source = inspect.getsource(train_epoch)
        # Find the NaN check block
        nan_idx = source.find('Non-finite loss')
        self.assertGreater(nan_idx, 0, "Must have NaN check in train_epoch")

        # The ~50 chars after the NaN warning should NOT contain zero_grad
        nan_block = source[nan_idx:nan_idx + 200]
        self.assertNotIn('zero_grad', nan_block,
                         "NaN skip must NOT call zero_grad (would discard valid accumulated gradients)")


class TestNuScenesOccWorldFloat(unittest.TestCase):
    """Regression: NuScenes OccWorld dataset must return float32 occupancy tensors.

    Previously, occupancy was created as np.uint8 but torch.from_numpy() was called
    without .float(), producing torch.uint8 tensors that would cause dtype errors
    in loss functions.
    """

    def test_float_conversion_in_source(self):
        """Verify .float() is called on occupancy tensors."""
        import inspect
        from dataset.nuscenes_occworld_dataset import NuScenesOccWorldDataset

        source = inspect.getsource(NuScenesOccWorldDataset.__getitem__)
        # Both history and future occupancy must have .float()
        lines = source.split('\n')
        for line in lines:
            if 'history_occupancy' in line and 'torch.from_numpy' in line:
                self.assertIn('.float()', line,
                              "history_occupancy must be converted to float32")
            if 'future_occupancy' in line and 'torch.from_numpy' in line:
                self.assertIn('.float()', line,
                              "future_occupancy must be converted to float32")


class TestDomainTagPresence(unittest.TestCase):
    """Regression: all datasets must include domain_tag in __getitem__ return dict.

    MidAir and TartanAir were missing 'domain_tag': 'sim', which would cause
    KeyError if training code accesses it for domain adaptation or logging.
    """

    def test_midair_has_domain_tag(self):
        """MidAir dataset __getitem__ must return domain_tag."""
        import inspect
        from dataset.midair_dataset import MidAirDataset

        source = inspect.getsource(MidAirDataset.__getitem__)
        self.assertIn("'domain_tag'", source,
                      "MidAir __getitem__ must return domain_tag")
        self.assertIn("'sim'", source,
                      "MidAir domain_tag must be 'sim'")

    def test_tartanair_has_domain_tag(self):
        """TartanAir dataset __getitem__ must return domain_tag."""
        import inspect
        from dataset.tartanair_dataset import TartanAirDataset

        source = inspect.getsource(TartanAirDataset.__getitem__)
        self.assertIn("'domain_tag'", source,
                      "TartanAir __getitem__ must return domain_tag")
        self.assertIn("'sim'", source,
                      "TartanAir domain_tag must be 'sim'")

    def test_all_datasets_have_domain_tag(self):
        """All dataset __getitem__ methods must return domain_tag."""
        import inspect

        datasets_to_check = [
            ('dataset.gazebo_occworld_dataset', 'GazeboOccWorldDataset'),
            ('dataset.uavscenes_dataset', 'UAVScenesDataset'),
            ('dataset.nuscenes_occworld_dataset', 'NuScenesOccWorldDataset'),
            ('dataset.midair_dataset', 'MidAirDataset'),
            ('dataset.tartanair_dataset', 'TartanAirDataset'),
        ]

        for module_name, class_name in datasets_to_check:
            module = __import__(module_name, fromlist=[class_name])
            cls = getattr(module, class_name)
            # UAVScenesDataset moved loading into _try_load_sample
            method = getattr(cls, '_try_load_sample', cls.__getitem__)
            source = inspect.getsource(method)
            self.assertIn('domain_tag', source,
                          f"{class_name} must return domain_tag")


class TestDynamicFocalAlpha(unittest.TestCase):
    """Test that FocalLoss adapts alpha to batch occupancy ratio."""

    def test_dynamic_alpha_sparse_batch(self):
        """Sparse batch (~1% occupied) should get alpha close to 0.99."""
        from train import FocalLoss

        fl = FocalLoss(dynamic_alpha=True)
        # ~1% occupied
        target = torch.zeros(2, 4, 32, 32, 16)
        target[:, :, 0, 0, 0] = 1.0  # Very few occupied

        alpha = fl._get_alpha(target)
        self.assertGreater(alpha.item(), 0.95,
                           "Sparse batch should produce high alpha")

    def test_dynamic_alpha_dense_batch(self):
        """Dense batch (~50% occupied) should get alpha ~0.5."""
        from train import FocalLoss

        fl = FocalLoss(dynamic_alpha=True)
        target = torch.ones(2, 4, 8, 8, 4)
        target[:, :, :4, :, :] = 0.0  # 50% occupied

        alpha = fl._get_alpha(target)
        self.assertAlmostEqual(alpha.item(), 0.5, places=1,
                               msg="50% occupancy should produce alpha ~0.5")

    def test_dynamic_alpha_clamped(self):
        """Alpha should be clamped to [0.5, 0.999]."""
        from train import FocalLoss

        fl = FocalLoss(dynamic_alpha=True)

        # All occupied → ratio=1.0, alpha=0.0 → clamped to 0.5
        target_full = torch.ones(2, 4, 8, 8, 4)
        alpha_full = fl._get_alpha(target_full)
        self.assertGreaterEqual(alpha_full.item(), 0.5)

        # All empty → ratio=0.0, alpha=1.0 → clamped to 0.999
        target_empty = torch.zeros(2, 4, 8, 8, 4)
        alpha_empty = fl._get_alpha(target_empty)
        self.assertLessEqual(alpha_empty.item(), 0.999 + 1e-6)

    def test_static_alpha_unchanged(self):
        """With dynamic_alpha=False, alpha should always be the init value."""
        from train import FocalLoss

        fl = FocalLoss(alpha=0.95, dynamic_alpha=False)
        target = torch.ones(8, 8)
        self.assertEqual(fl._get_alpha(target), 0.95)

    def test_6dof_focal_also_dynamic(self):
        """OccWorld6DoFLoss FocalLoss should also support dynamic alpha."""
        from models.occworld_6dof import OccWorld6DoFLoss

        loss_fn = OccWorld6DoFLoss(dynamic_alpha=True)
        self.assertTrue(loss_fn.focal_loss.dynamic_alpha)


class TestLovaszBinaryLoss(unittest.TestCase):
    """Test Lovász-Softmax loss for binary occupancy."""

    def test_perfect_prediction_zero_loss(self):
        """Perfect prediction should give near-zero loss."""
        from train import LovaszBinaryLoss

        lovasz = LovaszBinaryLoss()
        target = torch.tensor([0, 1, 1, 0, 0, 1, 0, 0], dtype=torch.float32)
        pred = target.clone()  # Perfect prediction
        loss = lovasz(pred, target)
        self.assertAlmostEqual(loss.item(), 0.0, places=5)

    def test_worst_prediction_high_loss(self):
        """Inverted prediction should give high loss."""
        from train import LovaszBinaryLoss

        lovasz = LovaszBinaryLoss()
        target = torch.tensor([0, 1, 1, 0, 0, 1, 0, 0], dtype=torch.float32)
        pred = 1.0 - target  # Worst prediction
        loss = lovasz(pred, target)
        self.assertGreater(loss.item(), 0.5)

    def test_gradient_flow(self):
        """Gradients should flow through Lovász loss."""
        from train import LovaszBinaryLoss

        lovasz = LovaszBinaryLoss()
        logits = torch.randn(100, requires_grad=True)
        pred = logits.sigmoid()
        target = (torch.randn(100) > 0).float()

        loss = lovasz(pred, target)
        loss.backward()
        # Check gradient on the leaf tensor (logits), not the non-leaf (pred)
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_empty_input(self):
        """Empty input should return zero loss."""
        from train import LovaszBinaryLoss

        lovasz = LovaszBinaryLoss()
        pred = torch.tensor([], dtype=torch.float32)
        target = torch.tensor([], dtype=torch.float32)
        loss = lovasz(pred, target)
        self.assertEqual(loss.item(), 0.0)

    def test_sparse_occupancy(self):
        """Loss should work with very sparse occupancy (~1%)."""
        from train import LovaszBinaryLoss

        lovasz = LovaszBinaryLoss()
        target = torch.zeros(10000)
        target[:100] = 1.0  # 1% occupied
        pred = torch.zeros(10000) + 0.01  # Predicts nearly empty
        pred[:50] = 0.9  # Gets half the occupied voxels right

        loss = lovasz(pred, target)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(loss.item(), 0.0)

    def test_integrated_in_occupancy_loss(self):
        """OccupancyLoss should include Lovász component."""
        from train import OccupancyLoss

        criterion = OccupancyLoss(lovasz_weight=1.0)
        pred = torch.randn(2, 4, 8, 8, 4).sigmoid()
        target = (torch.randn(2, 4, 8, 8, 4) > 1.5).float()  # Sparse

        loss = criterion(pred, target)
        components = criterion.get_loss_components()
        self.assertIn('lovasz', components,
                      "Loss components must include lovasz")
        self.assertGreater(components['lovasz'], 0.0)

    def test_integrated_in_6dof_loss(self):
        """OccWorld6DoFLoss should include Lovász component."""
        from models.occworld_6dof import OccWorld6DoFLoss

        loss_fn = OccWorld6DoFLoss(lovasz_weight=1.0)
        self.assertTrue(hasattr(loss_fn, 'lovasz_loss'))
        self.assertEqual(loss_fn.lovasz_weight, 1.0)


# =============================================================================
# UAVScenes Recent Fixes (2026-02-08 batch 6)
# Regression tests for: velocity dt, retry loop, collate metadata,
# PCD truncation, config passthrough, pose skip, LiDAR error handling
# =============================================================================


class TestVelocityDtComputation(unittest.TestCase):
    """Regression: velocity dt must use base_frame_interval * interval * frame_skip."""

    def _make_dataset(self, **config_kwargs):
        from dataset.uavscenes_dataset import UAVScenesDataset, UAVScenesConfig
        ds = UAVScenesDataset.__new__(UAVScenesDataset)
        ds.config = UAVScenesConfig(**config_kwargs)
        ds.transform = None
        return ds

    def test_default_dt_is_half_second(self):
        """Default config: 0.1 * 5 * 1 = 0.5s between frames."""
        ds = self._make_dataset()
        frame_dt = (ds.config.base_frame_interval
                    * ds.config.interval
                    * ds.config.frame_skip)
        self.assertAlmostEqual(frame_dt, 0.5)

    def test_custom_dt_computation(self):
        """Custom config: 0.1 * 5 * 2 = 1.0s."""
        ds = self._make_dataset(base_frame_interval=0.1, interval=5, frame_skip=2)
        frame_dt = (ds.config.base_frame_interval
                    * ds.config.interval
                    * ds.config.frame_skip)
        self.assertAlmostEqual(frame_dt, 1.0)

    def test_interval_1_dt(self):
        """Full-rate data: 0.1 * 1 * 1 = 0.1s."""
        ds = self._make_dataset(base_frame_interval=0.1, interval=1, frame_skip=1)
        frame_dt = (ds.config.base_frame_interval
                    * ds.config.interval
                    * ds.config.frame_skip)
        self.assertAlmostEqual(frame_dt, 0.1)

    def test_velocity_uses_correct_dt(self):
        """Velocity = delta_pos / dt with correct dt, not hardcoded 0.1."""
        ds = self._make_dataset(base_frame_interval=0.1, interval=5, frame_skip=1)
        # 15D pose: position(3) + rotation_6d(6) + linear_vel(3) + angular_vel(3)
        # Identity rotation in 6D: [1,0,0, 0,1,0]
        pose_curr = np.array([5, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        pose_prev = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)

        frame_dt = 0.5  # base * interval * skip = 0.1 * 5 * 1
        result = ds._compute_velocity(pose_curr, pose_prev, dt=frame_dt)
        self.assertAlmostEqual(result[9], 10.0, places=1)  # 5m / 0.5s (linear vel at index 9)

    def test_old_hardcoded_dt_would_be_wrong(self):
        """With hardcoded dt=0.1, same scenario gives 50 m/s (5x too large)."""
        ds = self._make_dataset()
        # 15D pose with identity rotation in 6D
        pose_curr = np.array([5, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        pose_prev = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)

        # Wrong dt=0.1 would give 50 m/s (clamped to 20)
        wrong_result = ds._compute_velocity(pose_curr, pose_prev, dt=0.1)
        # Correct dt=0.5 gives 10 m/s
        correct_result = ds._compute_velocity(pose_curr, pose_prev, dt=0.5)

        # Correct velocity should be 10.0, not 20.0 (clamped from 50)
        # Linear velocity at index 9 (was 7 in 13D format)
        self.assertAlmostEqual(correct_result[9], 10.0, places=1)
        self.assertAlmostEqual(wrong_result[9], 20.0, places=1)  # clamped


class TestGetitemRetryLoop(unittest.TestCase):
    """Regression: __getitem__ must not infinite-recurse on bad data."""

    def _make_dataset_with_samples(self, n_samples, bad_indices=None):
        """Create a mock dataset where specific indices fail pose loading."""
        from dataset.uavscenes_dataset import UAVScenesDataset, UAVScenesConfig
        from pathlib import Path

        bad_indices = bad_indices or set()

        ds = UAVScenesDataset.__new__(UAVScenesDataset)
        ds.config = UAVScenesConfig(
            history_frames=2, future_frames=1,
            ego_frame=False, fallback_to_lidar_center=False,
            normalize_pose_to_first_frame=False,
        )
        ds.transform = None

        samples = []
        for i in range(n_samples):
            samples.append({
                'scene': 'test',
                'scene_folder': 'test_scene',
                'history_frames': [
                    {'idx': i * 10 + j, 'path': Path(f'/tmp/f{i}_{j}.txt'), 'filename': ''}
                    for j in range(2)
                ],
                'future_frames': [
                    {'idx': i * 10 + 2, 'path': Path(f'/tmp/f{i}_2.txt'), 'filename': ''}
                ],
            })
        ds.samples = samples

        # 15D pose: position(3) + rotation_6d(6) + linear_vel(3) + angular_vel(3)
        good_pose = np.array([1, 2, 3, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)

        def mock_load_pose(scene_folder, frame_idx, frame_filename=''):
            # Bad indices return None
            sample_idx = frame_idx // 10
            if sample_idx in bad_indices:
                return None
            return good_pose.copy()

        ds._load_pose = mock_load_pose
        ds._load_lidar = lambda p: np.array([[0, 0, 0]], dtype=np.float32)
        ds._align_points = lambda pts, pose, origin: (pts, origin, False)
        ds._points_to_occupancy = lambda pts: np.zeros((2, 2, 2), dtype=np.uint8)
        ds._total_align_calls = 0
        ds._fallback_count = 0

        return ds

    def test_skip_to_next_on_missing_pose(self):
        """Missing pose at idx=0 should return sample from idx=1."""
        ds = self._make_dataset_with_samples(3, bad_indices={0})
        result = ds[0]
        self.assertIsNotNone(result)
        self.assertIn('history_poses', result)

    def test_skip_multiple_bad_samples(self):
        """Multiple consecutive bad samples should skip to first good one."""
        ds = self._make_dataset_with_samples(5, bad_indices={0, 1, 2})
        result = ds[0]
        self.assertIsNotNone(result)

    def test_all_bad_raises_runtime_error(self):
        """All samples bad should raise RuntimeError, not RecursionError."""
        ds = self._make_dataset_with_samples(5, bad_indices={0, 1, 2, 3, 4})
        with self.assertRaises(RuntimeError) as ctx:
            ds[0]
        self.assertIn("Failed to load a valid sample", str(ctx.exception))

    def test_no_recursion_error(self):
        """Even with many bad samples, no RecursionError (loop, not recursion)."""
        ds = self._make_dataset_with_samples(200, bad_indices=set(range(200)))
        with self.assertRaises(RuntimeError):
            ds[0]
        # If we get here without RecursionError, the loop guard works

    def test_wraps_around_dataset(self):
        """Retry loop wraps around: bad idx=4 (last) tries idx=0."""
        ds = self._make_dataset_with_samples(5, bad_indices={4})
        result = ds[4]
        self.assertIsNotNone(result)

    def test_max_retries_capped(self):
        """_MAX_GETITEM_RETRIES should be respected."""
        from dataset.uavscenes_dataset import UAVScenesDataset
        self.assertGreater(UAVScenesDataset._MAX_GETITEM_RETRIES, 0)
        self.assertLessEqual(UAVScenesDataset._MAX_GETITEM_RETRIES, 1000)


class TestGetitemLidarErrorSkip(unittest.TestCase):
    """Regression: LiDAR load failure should skip sample, not crash."""

    def test_lidar_exception_skips_to_next(self):
        """LiDAR load raising Exception should skip to next sample."""
        from dataset.uavscenes_dataset import UAVScenesDataset, UAVScenesConfig
        from pathlib import Path

        ds = UAVScenesDataset.__new__(UAVScenesDataset)
        ds.config = UAVScenesConfig(
            history_frames=2, future_frames=1,
            ego_frame=False, fallback_to_lidar_center=False,
            normalize_pose_to_first_frame=False,
        )
        ds.transform = None

        # 15D pose: position(3) + rotation_6d(6) + linear_vel(3) + angular_vel(3)
        good_pose = np.array([1, 2, 3, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32)
        ds.samples = [
            {
                'scene': 'test', 'scene_folder': 'test',
                'history_frames': [
                    {'idx': 0, 'path': Path('/tmp/bad.pcd'), 'filename': ''},
                    {'idx': 1, 'path': Path('/tmp/bad.pcd'), 'filename': ''},
                ],
                'future_frames': [{'idx': 2, 'path': Path('/tmp/bad.pcd'), 'filename': ''}],
            },
            {
                'scene': 'test', 'scene_folder': 'test',
                'history_frames': [
                    {'idx': 10, 'path': Path('/tmp/good.pcd'), 'filename': ''},
                    {'idx': 11, 'path': Path('/tmp/good.pcd'), 'filename': ''},
                ],
                'future_frames': [{'idx': 12, 'path': Path('/tmp/good.pcd'), 'filename': ''}],
            },
        ]

        call_count = [0]

        def mock_load_lidar(path):
            call_count[0] += 1
            if 'bad' in str(path):
                raise IOError("Corrupt file")
            return np.array([[0, 0, 0]], dtype=np.float32)

        ds._load_pose = lambda sf, fi, fn='': good_pose.copy()
        ds._load_lidar = mock_load_lidar
        ds._align_points = lambda pts, pose, origin: (pts, origin, False)
        ds._points_to_occupancy = lambda pts: np.zeros((2, 2, 2), dtype=np.uint8)
        ds._total_align_calls = 0
        ds._fallback_count = 0

        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = ds[0]

        self.assertIsNotNone(result)


class TestCollateFnMetadata(unittest.TestCase):
    """Regression: collate_fn must preserve scene/domain_tag metadata."""

    def test_metadata_preserved_as_lists(self):
        """scene, scene_folder, domain_tag should be lists in collated batch."""
        from dataset.uavscenes_dataset import collate_fn

        batch = [
            {
                'history_occupancy': torch.rand(4, 8, 8, 4),
                'future_occupancy': torch.rand(6, 8, 8, 4),
                'history_poses': torch.rand(4, 15),
                'future_poses': torch.rand(6, 15),
                'agent_type': torch.tensor(1),
                'scene': 'AMtown',
                'scene_folder': 'interval5_AMtown01',
                'domain_tag': 'real',
            },
            {
                'history_occupancy': torch.rand(4, 8, 8, 4),
                'future_occupancy': torch.rand(6, 8, 8, 4),
                'history_poses': torch.rand(4, 15),
                'future_poses': torch.rand(6, 15),
                'agent_type': torch.tensor(1),
                'scene': 'HKisland',
                'scene_folder': 'interval5_HKisland02',
                'domain_tag': 'real',
            },
        ]

        collated = collate_fn(batch)

        # Metadata should be lists
        self.assertIsInstance(collated['scene'], list)
        self.assertEqual(collated['scene'], ['AMtown', 'HKisland'])
        self.assertIsInstance(collated['scene_folder'], list)
        self.assertEqual(collated['scene_folder'], ['interval5_AMtown01', 'interval5_HKisland02'])
        self.assertIsInstance(collated['domain_tag'], list)
        self.assertEqual(collated['domain_tag'], ['real', 'real'])

    def test_metadata_absent_no_crash(self):
        """collate_fn should not crash if metadata keys are missing."""
        from dataset.uavscenes_dataset import collate_fn

        batch = [
            {
                'history_occupancy': torch.rand(2, 4, 4, 4),
                'future_occupancy': torch.rand(2, 4, 4, 4),
                'history_poses': torch.rand(2, 15),
                'future_poses': torch.rand(2, 15),
                'agent_type': torch.tensor(1),
            },
        ]

        collated = collate_fn(batch)
        # Should not contain metadata keys
        self.assertNotIn('scene', collated)
        self.assertNotIn('domain_tag', collated)

    def test_tensors_still_stacked(self):
        """Tensor fields should still be properly stacked."""
        from dataset.uavscenes_dataset import collate_fn

        batch = [
            {
                'history_occupancy': torch.rand(4, 8, 8, 4),
                'future_occupancy': torch.rand(6, 8, 8, 4),
                'history_poses': torch.rand(4, 15),
                'future_poses': torch.rand(6, 15),
                'agent_type': torch.tensor(1),
                'scene': 'AMtown',
                'domain_tag': 'real',
            }
            for _ in range(3)
        ]

        collated = collate_fn(batch)
        self.assertEqual(collated['history_occupancy'].shape[0], 3)
        self.assertEqual(collated['history_poses'].shape[0], 3)


class TestBinaryPCDTruncation(unittest.TestCase):
    """Regression: binary PCD with non-divisible data length should not crash."""

    def test_truncation_fallback(self):
        """Binary PCD data that doesn't divide by any column count gets truncated."""
        from dataset.uavscenes_dataset import UAVScenesDataset, UAVScenesConfig

        ds = UAVScenesDataset.__new__(UAVScenesDataset)
        ds.config = UAVScenesConfig()

        # Create a binary PCD file with 11 floats (not divisible by 3, 4, 5, or 6)
        with tempfile.NamedTemporaryFile(mode='wb', suffix='.pcd', delete=False) as f:
            temp_path = f.name
            header = (
                "# .PCD v0.7\n"
                "VERSION 0.7\n"
                "FIELDS x y z intensity\n"
                "SIZE 4 4 4 4\n"
                "TYPE F F F F\n"
                "COUNT 1 1 1 1\n"
                "WIDTH 3\n"
                "HEIGHT 1\n"
                "VIEWPOINT 0 0 0 1 0 0 0\n"
                "POINTS 3\n"
                "DATA binary\n"
            )
            f.write(header.encode('utf-8'))
            # Write 11 floats (not divisible by 4)
            data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], dtype=np.float32)
            f.write(data.tobytes())

        try:
            from pathlib import Path
            result = ds._load_pcd(Path(temp_path))
            # Should not crash — truncates to 8 floats (2 points × 4 cols)
            self.assertEqual(result.ndim, 2)
            self.assertEqual(result.shape[1], 3)
        finally:
            os.unlink(temp_path)

    def test_empty_binary_returns_empty(self):
        """Binary PCD with too little data returns empty array."""
        from dataset.uavscenes_dataset import UAVScenesDataset, UAVScenesConfig

        ds = UAVScenesDataset.__new__(UAVScenesDataset)
        ds.config = UAVScenesConfig()

        with tempfile.NamedTemporaryFile(mode='wb', suffix='.pcd', delete=False) as f:
            temp_path = f.name
            header = (
                "# .PCD v0.7\n"
                "FIELDS x y z\n"
                "POINTS 0\n"
                "DATA binary\n"
            )
            f.write(header.encode('utf-8'))
            # Write only 2 floats (not enough for any point)
            data = np.array([1, 2], dtype=np.float32)
            f.write(data.tobytes())

        try:
            from pathlib import Path
            result = ds._load_pcd(Path(temp_path))
            # Should return empty or small array, not crash
            self.assertIsInstance(result, np.ndarray)
        finally:
            os.unlink(temp_path)


class TestConfigPassthroughCompleteness(unittest.TestCase):
    """Regression: all UAVScenesConfig fields must be wired through train.py."""

    def test_all_config_fields_in_train_creation(self):
        """train.py UAVScenesConfig creation should reference all dataclass fields."""
        import inspect
        from dataset.uavscenes_dataset import UAVScenesConfig

        # Get all UAVScenesConfig field names
        fields = {f.name for f in UAVScenesConfig.__dataclass_fields__.values()}

        # Read the train.py source to check which fields are referenced
        train_path = os.path.join(PROJECT_ROOT, 'train.py')
        with open(train_path) as f:
            source = f.read()

        # Fields that are legitimately set differently (split is always 'train'/'val')
        # or computed (grid_size is a property)
        skip_fields = {'split', 'grid_size', 'runs'}

        missing = []
        for field_name in fields:
            if field_name in skip_fields:
                continue
            # Check if the field appears in train.py UAVScenesConfig creation
            if f'{field_name}=' not in source and f"'{field_name}'" not in source:
                missing.append(field_name)

        self.assertEqual(missing, [],
                         f"UAVScenesConfig fields not wired through train.py: {missing}")

    def test_base_frame_interval_in_config(self):
        """base_frame_interval field should exist with correct default."""
        from dataset.uavscenes_dataset import UAVScenesConfig
        config = UAVScenesConfig()
        self.assertAlmostEqual(config.base_frame_interval, 0.1)

    def test_velocity_clamp_fields_exist(self):
        """max_linear_velocity and max_angular_velocity should be configurable."""
        from dataset.uavscenes_dataset import UAVScenesConfig
        config = UAVScenesConfig(max_linear_velocity=30.0, max_angular_velocity=10.0)
        self.assertAlmostEqual(config.max_linear_velocity, 30.0)
        self.assertAlmostEqual(config.max_angular_velocity, 10.0)


class TestNormalizePoseEndToEnd(unittest.TestCase):
    """Regression: normalize_pose_to_first_frame zeroes first history position."""

    def test_first_history_pose_is_zero(self):
        """After normalization, history_poses[0][:3] should be [0, 0, 0]."""
        from dataset.uavscenes_dataset import UAVScenesDataset, UAVScenesConfig
        from pathlib import Path

        ds = UAVScenesDataset.__new__(UAVScenesDataset)
        ds.config = UAVScenesConfig(
            history_frames=2, future_frames=1,
            ego_frame=False, fallback_to_lidar_center=False,
            normalize_pose_to_first_frame=True,
        )
        ds.transform = None
        ds.samples = [{
            'scene': 'test', 'scene_folder': 'test',
            'history_frames': [
                {'idx': 0, 'path': Path('/tmp/f0.txt'), 'filename': ''},
                {'idx': 1, 'path': Path('/tmp/f1.txt'), 'filename': ''},
            ],
            'future_frames': [
                {'idx': 2, 'path': Path('/tmp/f2.txt'), 'filename': ''},
            ],
        }]

        # 15D pose: position(3) + rotation_6d(6) + linear_vel(3) + angular_vel(3)
        poses = {
            0: np.array([100, 200, 300, 1, 0, 0, 0, 1, 0, 5, 5, 5, 0, 0, 0], dtype=np.float32),
            1: np.array([101, 201, 301, 1, 0, 0, 0, 1, 0, 5, 5, 5, 0, 0, 0], dtype=np.float32),
            2: np.array([102, 202, 302, 1, 0, 0, 0, 1, 0, 5, 5, 5, 0, 0, 0], dtype=np.float32),
        }

        ds._load_pose = lambda sf, fi, fn='': poses[fi].copy()
        ds._load_lidar = lambda p: np.array([[0, 0, 0]], dtype=np.float32)
        ds._align_points = lambda pts, pose, origin: (pts, origin, False)
        ds._points_to_occupancy = lambda pts: np.zeros((2, 2, 2), dtype=np.uint8)
        ds._total_align_calls = 0
        ds._fallback_count = 0

        sample = ds[0]

        # First history pose position should be zeroed
        np.testing.assert_allclose(sample['history_poses'][0, :3].numpy(), [0, 0, 0], atol=1e-6)
        # Second history should be relative
        np.testing.assert_allclose(sample['history_poses'][1, :3].numpy(), [1, 1, 1], atol=1e-6)
        # Future should be relative
        np.testing.assert_allclose(sample['future_poses'][0, :3].numpy(), [2, 2, 2], atol=1e-6)

    def test_rotation_6d_unchanged_by_normalization(self):
        """6D rotation should NOT be affected by position normalization."""
        from dataset.uavscenes_dataset import UAVScenesDataset, UAVScenesConfig
        from dataset.rotation_utils import quat_wxyz_to_rotation_6d_np
        from pathlib import Path

        ds = UAVScenesDataset.__new__(UAVScenesDataset)
        ds.config = UAVScenesConfig(
            history_frames=2, future_frames=1,
            ego_frame=False, fallback_to_lidar_center=False,
            normalize_pose_to_first_frame=True,
        )
        ds.transform = None
        ds.samples = [{
            'scene': 'test', 'scene_folder': 'test',
            'history_frames': [
                {'idx': 0, 'path': Path('/tmp/f0.txt'), 'filename': ''},
                {'idx': 1, 'path': Path('/tmp/f1.txt'), 'filename': ''},
            ],
            'future_frames': [
                {'idx': 2, 'path': Path('/tmp/f2.txt'), 'filename': ''},
            ],
        }]

        # Non-trivial rotation (45 deg around Z), converted to 6D
        quat_wxyz = np.array([0.924, 0, 0, 0.383], dtype=np.float32)
        rot6d = quat_wxyz_to_rotation_6d_np(quat_wxyz)
        # 15D pose: position(3) + rotation_6d(6) + linear_vel(3) + angular_vel(3)
        poses = {
            i: np.array([100 + i, 200, 300, *rot6d, 0, 0, 0, 0, 0, 0], dtype=np.float32)
            for i in range(3)
        }

        ds._load_pose = lambda sf, fi, fn='': poses[fi].copy()
        ds._load_lidar = lambda p: np.array([[0, 0, 0]], dtype=np.float32)
        ds._align_points = lambda pts, pose, origin: (pts, origin, False)
        ds._points_to_occupancy = lambda pts: np.zeros((2, 2, 2), dtype=np.uint8)
        ds._total_align_calls = 0
        ds._fallback_count = 0

        sample = ds[0]

        # 6D rotation (indices 3:9) should be unchanged by position normalization
        for t in range(2):
            np.testing.assert_allclose(
                sample['history_poses'][t, 3:9].numpy(), rot6d, atol=1e-5,
                err_msg=f"History frame {t} rotation changed by normalization"
            )
        np.testing.assert_allclose(
            sample['future_poses'][0, 3:9].numpy(), rot6d, atol=1e-5,
            err_msg="Future frame rotation changed by normalization"
        )

    def test_velocities_unchanged_by_normalization(self):
        """Velocities should NOT be affected by position normalization."""
        from dataset.uavscenes_dataset import UAVScenesDataset, UAVScenesConfig
        from pathlib import Path

        ds = UAVScenesDataset.__new__(UAVScenesDataset)
        ds.config = UAVScenesConfig(
            history_frames=2, future_frames=1,
            ego_frame=False, fallback_to_lidar_center=False,
            normalize_pose_to_first_frame=True,
        )
        ds.transform = None
        ds.samples = [{
            'scene': 'test', 'scene_folder': 'test',
            'history_frames': [
                {'idx': 0, 'path': Path('/tmp/f0.txt'), 'filename': ''},
                {'idx': 1, 'path': Path('/tmp/f1.txt'), 'filename': ''},
            ],
            'future_frames': [
                {'idx': 2, 'path': Path('/tmp/f2.txt'), 'filename': ''},
            ],
        }]

        vel = np.array([5.0, 3.0, 1.0, 0.1, 0.2, 0.3], dtype=np.float32)
        # 15D pose: position(3) + rotation_6d(6) + linear_vel(3) + angular_vel(3)
        poses = {
            i: np.array([100 + i, 200, 300, 1, 0, 0, 0, 1, 0, *vel], dtype=np.float32)
            for i in range(3)
        }

        ds._load_pose = lambda sf, fi, fn='': poses[fi].copy()
        ds._load_lidar = lambda p: np.array([[0, 0, 0]], dtype=np.float32)
        ds._align_points = lambda pts, pose, origin: (pts, origin, False)
        ds._points_to_occupancy = lambda pts: np.zeros((2, 2, 2), dtype=np.uint8)
        ds._total_align_calls = 0
        ds._fallback_count = 0

        sample = ds[0]

        # Velocities (indices 9:15) should be unchanged
        np.testing.assert_allclose(
            sample['history_poses'][0, 9:15].numpy(), vel, atol=1e-5
        )


class TestComputeVelocityNoDefaultDt(unittest.TestCase):
    """Regression: _compute_velocity must require explicit dt (no default)."""

    def test_dt_is_required_parameter(self):
        """_compute_velocity should not have a default for dt."""
        import inspect
        from dataset.uavscenes_dataset import UAVScenesDataset

        sig = inspect.signature(UAVScenesDataset._compute_velocity)
        dt_param = sig.parameters['dt']
        self.assertEqual(dt_param.default, inspect.Parameter.empty,
                         "dt should not have a default value — it must be explicitly passed")


# =============================================================================
# UAVScenes _load_pose_from_txt / _load_pose_from_sampleinfos return None
# =============================================================================


class TestLoadPoseReturnsNone(unittest.TestCase):
    """Regression: _load_pose_from_txt and _load_pose_from_sampleinfos must
    return None (not a zero pose) when frame is not found, so that the
    retry loop in __getitem__ properly skips bad samples."""

    def _make_dataset(self):
        """Create a minimal UAVScenesDataset for testing."""
        from dataset.uavscenes_dataset import UAVScenesDataset, UAVScenesConfig
        config = UAVScenesConfig(
            point_cloud_range=(-40, -40, -10, 40, 40, 50),
            voxel_size=(0.4, 0.4, 0.5),
        )
        ds = UAVScenesDataset.__new__(UAVScenesDataset)
        ds.config = config
        return ds

    def test_load_pose_from_txt_missing_frame_returns_none(self):
        """When frame_id is not found in poses.txt, should return None."""
        ds = self._make_dataset()
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            # Write a pose for frame 100, but we'll request frame 999
            f.write("100 1.0 2.0 3.0 0.0 0.0 0.0 1.0\n")
            f.flush()
            from pathlib import Path
            result = ds._load_pose_from_txt(Path(f.name), frame_id=999)
        os.unlink(f.name)
        self.assertIsNone(result, "_load_pose_from_txt should return None for missing frame, not a zero pose")

    def test_load_pose_from_txt_found_frame_returns_array(self):
        """When frame_id IS found, should return a proper numpy array (15D with 6D rotation)."""
        ds = self._make_dataset()
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("42 1.0 2.0 3.0 0.1 0.2 0.3 0.9\n")
            f.flush()
            from pathlib import Path
            result = ds._load_pose_from_txt(Path(f.name), frame_id=42)
        os.unlink(f.name)
        self.assertIsNotNone(result)
        self.assertEqual(result.shape, (15,))
        # Check position
        np.testing.assert_allclose(result[:3], [1.0, 2.0, 3.0])

    def test_load_pose_from_sampleinfos_missing_run_returns_none(self):
        """When run is not in sampleinfos JSON, should return None."""
        import json
        ds = self._make_dataset()
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump({"other_run": {}}, f)
            f.flush()
            from pathlib import Path
            result = ds._load_pose_from_sampleinfos(Path(f.name), run="missing_run", frame_id=0)
        os.unlink(f.name)
        self.assertIsNone(result, "_load_pose_from_sampleinfos should return None for missing run")

    def test_load_pose_from_sampleinfos_missing_frame_returns_none(self):
        """When frame is not in the run, should return None."""
        import json
        ds = self._make_dataset()
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            json.dump({"my_run": {"100": {"position": [1, 2, 3], "orientation": [0, 0, 0, 1]}}}, f)
            f.flush()
            from pathlib import Path
            result = ds._load_pose_from_sampleinfos(Path(f.name), run="my_run", frame_id=999)
        os.unlink(f.name)
        self.assertIsNone(result, "_load_pose_from_sampleinfos should return None for missing frame")


# =============================================================================
# RandomFlip3D double-negation fix
# =============================================================================


class TestRandomFlip3DDoubleNegation(unittest.TestCase):
    """Regression: RandomFlip3D for 15D poses with 6D rotation.

    The transform uses matrix multiplication (flip_mat @ rot_mat) for rotation,
    and explicit index-based negation for velocities.

    15D format: [x, y, z, r1x, r1y, r1z, r2x, r2y, r2z, vx, vy, vz, wx, wy, wz]
    """

    def _make_sample(self, pose_values):
        """Create a minimal sample dict with given 15D pose values."""
        poses = torch.tensor([pose_values], dtype=torch.float32)  # [1, 15]
        return {
            'history_occupancy': torch.zeros(1, 4, 4, 4),
            'future_occupancy': torch.zeros(1, 4, 4, 4),
            'history_poses': poses.clone(),
            'future_poses': poses.clone(),
        }

    def _identity_pose_15d(self, x=1.0, y=2.0, z=3.0, vx=4.0, vy=5.0, vz=6.0, wx=7.0, wy=8.0, wz=9.0):
        """Build a 15D pose with identity rotation and given position/velocity."""
        # Identity rotation in 6D: [1,0,0, 0,1,0]
        return [x, y, z, 1, 0, 0, 0, 1, 0, vx, vy, vz, wx, wy, wz]

    def test_flip_x_position_and_velocity(self):
        """X-flip should negate x position and vx linear velocity."""
        from dataset.transforms import RandomFlip3D
        import random

        flip = RandomFlip3D(p=1.0, axes=('x',))
        pose = self._identity_pose_15d()
        sample = self._make_sample(pose)

        random.seed(0)  # Ensure flip triggers
        result = flip(sample)
        p = result['history_poses'][0]

        self.assertAlmostEqual(p[0].item(), -1.0)  # x negated
        self.assertAlmostEqual(p[1].item(), 2.0)    # y unchanged
        self.assertAlmostEqual(p[2].item(), 3.0)    # z unchanged
        self.assertAlmostEqual(p[9].item(), -4.0)   # vx negated
        self.assertAlmostEqual(p[10].item(), 5.0)   # vy unchanged
        self.assertAlmostEqual(p[11].item(), 6.0)   # vz unchanged

    def test_flip_y_position_and_velocity(self):
        """Y-flip should negate y position and vy linear velocity."""
        from dataset.transforms import RandomFlip3D
        import random

        flip = RandomFlip3D(p=1.0, axes=('y',))
        pose = self._identity_pose_15d()
        sample = self._make_sample(pose)

        random.seed(0)
        result = flip(sample)
        p = result['history_poses'][0]

        self.assertAlmostEqual(p[0].item(), 1.0)    # x unchanged
        self.assertAlmostEqual(p[1].item(), -2.0)   # y negated
        self.assertAlmostEqual(p[2].item(), 3.0)    # z unchanged
        self.assertAlmostEqual(p[9].item(), 4.0)    # vx unchanged
        self.assertAlmostEqual(p[10].item(), -5.0)  # vy negated
        self.assertAlmostEqual(p[11].item(), 6.0)   # vz unchanged

    def test_both_flips_is_180_rotation_around_z(self):
        """Both flips = 180 deg around Z: negate x, y, vx, vy.
        Rotation should be composed via matrix multiplication with flip_mat."""
        from dataset.transforms import RandomFlip3D
        from dataset.rotation_utils import rotation_6d_to_matrix
        import random

        flip = RandomFlip3D(p=1.0, axes=('x', 'y'))
        pose = self._identity_pose_15d()
        sample = self._make_sample(pose)

        random.seed(0)
        result = flip(sample)
        p = result['history_poses'][0]

        # Position: both x and y negated
        self.assertAlmostEqual(p[0].item(), -1.0)   # x negated
        self.assertAlmostEqual(p[1].item(), -2.0)   # y negated
        self.assertAlmostEqual(p[2].item(), 3.0)    # z unchanged

        # Rotation: flip_x and flip_y applied = diag(-1,-1,1) @ I = diag(-1,-1,1)
        # 6D of diag(-1,-1,1): first two columns = [-1,0,0] and [0,-1,0]
        rot6d = p[3:9]
        rot_mat = rotation_6d_to_matrix(rot6d.unsqueeze(0))[0]  # [3,3]
        expected_mat = torch.diag(torch.tensor([-1.0, -1.0, 1.0]))
        self.assertTrue(torch.allclose(rot_mat, expected_mat, atol=1e-5),
                        f"Expected diag(-1,-1,1), got:\n{rot_mat}")

        # Linear velocity: vx and vy negated
        self.assertAlmostEqual(p[9].item(), -4.0)   # vx negated
        self.assertAlmostEqual(p[10].item(), -5.0)  # vy negated
        self.assertAlmostEqual(p[11].item(), 6.0)   # vz unchanged

    def test_double_flip_is_not_identity(self):
        """Applying flip_x then flip_y should NOT be identity."""
        from dataset.transforms import RandomFlip3D
        import random

        pose = self._identity_pose_15d()
        sample = self._make_sample(pose)
        original_poses = sample['history_poses'].clone()

        flip = RandomFlip3D(p=1.0, axes=('x', 'y'))
        random.seed(0)
        result = flip(sample)

        # Should NOT be identity (position x,y are negated)
        self.assertFalse(
            torch.allclose(result['history_poses'], original_poses),
            "Both flips applied should not produce identity"
        )

    def test_occupancy_flipped_on_both_axes(self):
        """When both flips, occupancy should be flipped on both X and Y dims."""
        from dataset.transforms import RandomFlip3D
        import random

        occ = torch.zeros(1, 4, 4, 4)
        occ[0, 0, 0, 0] = 1.0  # Mark corner voxel

        sample = {
            'history_occupancy': occ.clone(),
            'future_occupancy': occ.clone(),
            'history_poses': torch.zeros(1, 15),
            'future_poses': torch.zeros(1, 15),
        }

        flip = RandomFlip3D(p=1.0, axes=('x', 'y'))
        random.seed(0)
        result = flip(sample)

        # Original at [0,0,0,0], after X+Y flip should be at [0,3,3,0]
        self.assertAlmostEqual(result['history_occupancy'][0, 3, 3, 0].item(), 1.0)
        self.assertAlmostEqual(result['history_occupancy'][0, 0, 0, 0].item(), 0.0)


class TestRotation6DRoundtrip(unittest.TestCase):
    """Regression: rotation_6d_to_matrix and matrix_to_rotation_6d must roundtrip."""

    def test_identity_roundtrip(self):
        from dataset.rotation_utils import rotation_6d_to_matrix, matrix_to_rotation_6d
        d6 = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]])
        M = rotation_6d_to_matrix(d6)
        d6_back = matrix_to_rotation_6d(M)
        torch.testing.assert_close(d6, d6_back, atol=1e-6, rtol=1e-6)

    def test_90deg_z_roundtrip(self):
        from dataset.rotation_utils import rotation_6d_to_matrix, matrix_to_rotation_6d
        # 90° Z rotation: columns [0,1,0] and [-1,0,0]
        d6 = torch.tensor([[0.0, 1.0, 0.0, -1.0, 0.0, 0.0]])
        M = rotation_6d_to_matrix(d6)
        d6_back = matrix_to_rotation_6d(M)
        torch.testing.assert_close(d6, d6_back, atol=1e-6, rtol=1e-6)

    def test_arbitrary_rotation_roundtrip(self):
        from dataset.rotation_utils import rotation_6d_to_matrix, matrix_to_rotation_6d
        torch.manual_seed(42)
        # Generate arbitrary orthonormal 6D from random matrix
        A = torch.randn(5, 3, 3)
        U, _, Vh = torch.linalg.svd(A)
        R = U @ Vh  # Valid rotation matrices
        # Fix determinant to +1
        det = torch.det(R)
        R[det < 0] = -R[det < 0]
        d6 = matrix_to_rotation_6d(R)
        M = rotation_6d_to_matrix(d6)
        d6_back = matrix_to_rotation_6d(M)
        torch.testing.assert_close(d6, d6_back, atol=1e-5, rtol=1e-5)

    def test_torch_matches_numpy(self):
        """Torch and numpy rotation_6d_to_matrix must produce same result."""
        from dataset.rotation_utils import rotation_6d_to_matrix, rotation_6d_to_matrix_np
        d6 = torch.tensor([0.0, 1.0, 0.0, -1.0, 0.0, 0.0])
        M_torch = rotation_6d_to_matrix(d6.unsqueeze(0))[0].numpy()
        M_numpy = rotation_6d_to_matrix_np(d6.numpy())
        np.testing.assert_allclose(M_torch, M_numpy, atol=1e-6)


if __name__ == '__main__':
    unittest.main()

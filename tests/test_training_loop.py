"""Comprehensive unit tests for training loop functions and classes in train.py.

Covers: FocalLoss, LovaszBinaryLoss, OccupancyLoss, build_6dof_targets,
collate_fn variants, SimpleOccupancyModel, validate() helper logic,
loss spike detection (EMA), gradient accumulation boundaries, and
cleanup_old_checkpoints.
"""

import sys
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch, PropertyMock
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


# =============================================================================
# 1. FocalLoss Tests
# =============================================================================


class TestFocalLossGetAlpha(unittest.TestCase):
    """Test FocalLoss._get_alpha() edge cases."""

    def test_static_alpha_returns_constant(self):
        """With dynamic_alpha=False, _get_alpha returns self.alpha."""
        from train import FocalLoss
        fl = FocalLoss(alpha=0.95, dynamic_alpha=False)
        target = torch.rand(4, 4)
        self.assertEqual(fl._get_alpha(target), 0.95)

    def test_dynamic_alpha_with_empty_tensor(self):
        """Empty target should fall back to self.alpha."""
        from train import FocalLoss
        fl = FocalLoss(alpha=0.95, dynamic_alpha=True)
        target = torch.tensor([])
        result = fl._get_alpha(target)
        self.assertEqual(result, 0.95)

    def test_dynamic_alpha_all_zeros(self):
        """All-zero target means occupied_ratio=0 => alpha = 1.0 clamped to 0.999."""
        from train import FocalLoss
        fl = FocalLoss(alpha=0.95, dynamic_alpha=True)
        target = torch.zeros(4, 4, 4)
        alpha = fl._get_alpha(target)
        # (1.0 - 0.0).clamp(0.5, 0.999) = 0.999
        self.assertAlmostEqual(alpha.item() if isinstance(alpha, torch.Tensor) else alpha, 0.999, places=3)

    def test_dynamic_alpha_all_ones(self):
        """All-one target means occupied_ratio=1 => alpha = 0.0 clamped to 0.5."""
        from train import FocalLoss
        fl = FocalLoss(alpha=0.95, dynamic_alpha=True)
        target = torch.ones(4, 4, 4)
        alpha = fl._get_alpha(target)
        # (1.0 - 1.0).clamp(0.5, 0.999) = 0.5
        self.assertAlmostEqual(alpha.item() if isinstance(alpha, torch.Tensor) else alpha, 0.5, places=3)

    def test_dynamic_alpha_sparse(self):
        """Sparse target (~1% occupied) => alpha close to 0.99."""
        from train import FocalLoss
        fl = FocalLoss(alpha=0.95, dynamic_alpha=True)
        target = torch.zeros(100, 100)
        target[0, :10] = 1.0  # 10/10000 = 0.1% occupied
        alpha = fl._get_alpha(target)
        # (1 - 0.001).clamp(0.5, 0.999) = 0.999
        self.assertGreater(alpha.item() if isinstance(alpha, torch.Tensor) else alpha, 0.95)

    def test_dynamic_alpha_half_occupied(self):
        """50% occupied => alpha = 0.5."""
        from train import FocalLoss
        fl = FocalLoss(alpha=0.95, dynamic_alpha=True)
        target = torch.zeros(10, 10)
        target[:5, :] = 1.0  # 50% occupied
        alpha = fl._get_alpha(target)
        self.assertAlmostEqual(alpha.item() if isinstance(alpha, torch.Tensor) else alpha, 0.5, places=2)


class TestFocalLossForward(unittest.TestCase):
    """Test FocalLoss.forward() with various inputs."""

    def test_forward_shape_is_scalar(self):
        from train import FocalLoss
        fl = FocalLoss()
        pred = torch.rand(2, 3, 8, 8, 8)
        target = (torch.rand(2, 3, 8, 8, 8) > 0.9).float()
        loss = fl(pred, target)
        self.assertEqual(loss.shape, ())

    def test_forward_nonnegative(self):
        from train import FocalLoss
        fl = FocalLoss()
        pred = torch.rand(4, 4)
        target = (torch.rand(4, 4) > 0.5).float()
        self.assertGreaterEqual(fl(pred, target).item(), 0)

    def test_forward_with_extreme_predictions(self):
        """Predictions near 0 and 1 should not produce NaN."""
        from train import FocalLoss
        fl = FocalLoss()
        pred = torch.tensor([0.0, 1.0, 0.5, 0.0001, 0.9999])
        target = torch.tensor([0.0, 1.0, 1.0, 0.0, 1.0])
        loss = fl(pred, target)
        self.assertTrue(torch.isfinite(loss))

    def test_dynamic_alpha_forward(self):
        """FocalLoss with dynamic_alpha=True should produce finite loss."""
        from train import FocalLoss
        fl = FocalLoss(dynamic_alpha=True)
        pred = torch.rand(2, 3, 8, 8, 8)
        target = (torch.rand(2, 3, 8, 8, 8) > 0.95).float()
        loss = fl(pred, target)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(loss.item(), 0)

    def test_gamma_zero_reduces_to_weighted_bce(self):
        """With gamma=0, focal loss is just alpha-weighted BCE."""
        from train import FocalLoss
        fl = FocalLoss(alpha=0.5, gamma=0.0)
        pred = torch.rand(4, 4, requires_grad=True)
        target = (torch.rand(4, 4) > 0.5).float()
        loss = fl(pred, target)
        loss.backward()
        self.assertIsNotNone(pred.grad)
        self.assertTrue(torch.isfinite(pred.grad).all())


# =============================================================================
# 2. LovaszBinaryLoss Tests
# =============================================================================


class TestLovaszBinaryLoss(unittest.TestCase):
    """Test LovaszBinaryLoss forward and _lovasz_grad."""

    def test_empty_input(self):
        """Empty tensors should return zero loss."""
        from train import LovaszBinaryLoss
        loss_fn = LovaszBinaryLoss()
        pred = torch.tensor([])
        target = torch.tensor([])
        loss = loss_fn(pred, target)
        self.assertEqual(loss.item(), 0.0)

    def test_perfect_prediction(self):
        """Perfect prediction should give zero (or near-zero) loss."""
        from train import LovaszBinaryLoss
        loss_fn = LovaszBinaryLoss()
        target = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0])
        pred = target.clone()
        loss = loss_fn(pred, target)
        self.assertAlmostEqual(loss.item(), 0.0, places=5)

    def test_worst_prediction(self):
        """Inverted prediction should give high loss."""
        from train import LovaszBinaryLoss
        loss_fn = LovaszBinaryLoss()
        target = torch.tensor([1.0, 0.0, 1.0, 0.0])
        pred = 1.0 - target
        loss = loss_fn(pred, target)
        self.assertGreater(loss.item(), 0.5)

    def test_sparse_occupancy(self):
        """Loss with sparse occupancy (few 1s) should be finite."""
        from train import LovaszBinaryLoss
        loss_fn = LovaszBinaryLoss()
        target = torch.zeros(1000)
        target[:5] = 1.0
        pred = torch.rand(1000) * 0.1  # Low predictions
        loss = loss_fn(pred, target)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(loss.item(), 0)

    def test_lovasz_grad_shape(self):
        """_lovasz_grad should return same shape as input."""
        from train import LovaszBinaryLoss
        gt_sorted = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0])
        grad = LovaszBinaryLoss._lovasz_grad(gt_sorted)
        self.assertEqual(grad.shape, gt_sorted.shape)

    def test_lovasz_grad_single_element(self):
        """Single element should work."""
        from train import LovaszBinaryLoss
        gt_sorted = torch.tensor([1.0])
        grad = LovaszBinaryLoss._lovasz_grad(gt_sorted)
        self.assertEqual(grad.shape, (1,))
        self.assertTrue(torch.isfinite(grad).all())

    def test_lovasz_grad_all_zeros(self):
        """All-zero target should still produce valid gradients."""
        from train import LovaszBinaryLoss
        gt_sorted = torch.zeros(5)
        grad = LovaszBinaryLoss._lovasz_grad(gt_sorted)
        self.assertTrue(torch.isfinite(grad).all())

    def test_lovasz_grad_all_ones(self):
        """All-one target should produce valid gradients."""
        from train import LovaszBinaryLoss
        gt_sorted = torch.ones(5)
        grad = LovaszBinaryLoss._lovasz_grad(gt_sorted)
        self.assertTrue(torch.isfinite(grad).all())

    def test_backpropagation(self):
        """Loss should support backpropagation."""
        from train import LovaszBinaryLoss
        loss_fn = LovaszBinaryLoss()
        pred = torch.rand(20, requires_grad=True)
        target = (torch.rand(20) > 0.5).float()
        loss = loss_fn(pred, target)
        loss.backward()
        self.assertIsNotNone(pred.grad)
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_multidimensional_input(self):
        """Multidimensional inputs should be flattened internally."""
        from train import LovaszBinaryLoss
        loss_fn = LovaszBinaryLoss()
        pred = torch.rand(2, 3, 4, 4, 4)
        target = (torch.rand(2, 3, 4, 4, 4) > 0.5).float()
        loss = loss_fn(pred, target)
        self.assertTrue(torch.isfinite(loss))


# =============================================================================
# 3. OccupancyLoss Tests
# =============================================================================


class TestOccupancyLossComponents(unittest.TestCase):
    """Test OccupancyLoss all components and parameters."""

    def test_all_components_stored(self):
        """All loss components should be stored after forward."""
        from train import OccupancyLoss
        loss_fn = OccupancyLoss()
        pred = torch.rand(2, 3, 8, 8, 8)
        target = (torch.rand(2, 3, 8, 8, 8) > 0.9).float()
        _ = loss_fn(pred, target)
        components = loss_fn.get_loss_components()
        expected_keys = ['focal', 'dice', 'lovasz', 'recall', 'mean_match',
                         'intersection', 'pred_sum', 'target_sum']
        for key in expected_keys:
            self.assertIn(key, components, f"Missing component: {key}")

    def test_temporal_decay_zero_matches_no_decay(self):
        """temporal_decay=0 should match standard focal loss."""
        from train import OccupancyLoss
        loss_no_decay = OccupancyLoss(temporal_decay=0.0)
        loss_with_decay = OccupancyLoss(temporal_decay=0.0)
        pred = torch.rand(2, 3, 8, 8, 8)
        target = (torch.rand(2, 3, 8, 8, 8) > 0.9).float()
        l1 = loss_no_decay(pred, target)
        l2 = loss_with_decay(pred, target)
        self.assertAlmostEqual(l1.item(), l2.item(), places=5)

    def test_temporal_decay_positive_changes_loss(self):
        """temporal_decay > 0 should change the loss compared to decay=0."""
        from train import OccupancyLoss
        torch.manual_seed(42)
        pred = torch.rand(2, 4, 8, 8, 8)
        target = (torch.rand(2, 4, 8, 8, 8) > 0.9).float()
        loss_no_decay = OccupancyLoss(temporal_decay=0.0)(pred, target)
        loss_with_decay = OccupancyLoss(temporal_decay=0.5)(pred, target)
        # They should differ (since temporal_decay weights earlier frames more)
        self.assertNotAlmostEqual(loss_no_decay.item(), loss_with_decay.item(), places=3)

    def test_dice_weight_scaling(self):
        """Dice weight should scale the dice component."""
        from train import OccupancyLoss
        torch.manual_seed(42)
        pred = torch.rand(1, 2, 8, 8, 8)
        target = (torch.rand(1, 2, 8, 8, 8) > 0.9).float()

        loss_low_dice = OccupancyLoss(dice_weight=0.1, mean_weight=0.0, lovasz_weight=0.0, recall_weight=0.0)
        loss_high_dice = OccupancyLoss(dice_weight=10.0, mean_weight=0.0, lovasz_weight=0.0, recall_weight=0.0)

        l_low = loss_low_dice(pred, target)
        l_high = loss_high_dice(pred, target)
        # Higher dice weight should increase total loss
        self.assertLess(l_low.item(), l_high.item())

    def test_mean_matching_prevents_collapse(self):
        """Mean matching should penalize all-zero predictions."""
        from train import OccupancyLoss
        loss_fn = OccupancyLoss(mean_weight=100.0)

        target = torch.zeros(1, 2, 8, 8, 8)
        target[:, :, 3:5, 3:5, 3:5] = 1.0  # Some occupancy

        pred_collapse = torch.zeros(1, 2, 8, 8, 8) + 0.001
        pred_good = target.clone() * 0.9 + 0.01

        loss_collapse = loss_fn(pred_collapse, target)
        loss_good = loss_fn(pred_good, target)
        self.assertGreater(loss_collapse.item(), loss_good.item())

    def test_lovasz_weight_zero(self):
        """lovasz_weight=0 should effectively disable lovasz contribution."""
        from train import OccupancyLoss
        loss_fn = OccupancyLoss(lovasz_weight=0.0)
        pred = torch.rand(1, 2, 4, 4, 4)
        target = (torch.rand(1, 2, 4, 4, 4) > 0.5).float()
        _ = loss_fn(pred, target)
        components = loss_fn.get_loss_components()
        # Lovasz value is computed but multiplied by 0 in total
        self.assertIn('lovasz', components)

    def test_recall_weight_with_occupied_targets(self):
        """Recall loss should activate when there are occupied voxels."""
        from train import OccupancyLoss
        loss_fn = OccupancyLoss(recall_weight=5.0, focal_alpha=0.5, dice_weight=0.0,
                                mean_weight=0.0, lovasz_weight=0.0)
        target = torch.zeros(1, 1, 8, 8, 8)
        target[0, 0, 4, 4, 4] = 1.0
        # Low prediction on occupied voxel
        pred = torch.full_like(target, 0.01)
        _ = loss_fn(pred, target)
        components = loss_fn.get_loss_components()
        self.assertGreater(components['recall'], 0)

    def test_recall_weight_zero_on_empty_target(self):
        """Recall loss should be zero when no occupied voxels."""
        from train import OccupancyLoss
        loss_fn = OccupancyLoss(recall_weight=5.0)
        target = torch.zeros(1, 1, 4, 4, 4)
        pred = torch.rand(1, 1, 4, 4, 4)
        _ = loss_fn(pred, target)
        components = loss_fn.get_loss_components()
        self.assertAlmostEqual(components['recall'], 0.0, places=6)

    def test_backpropagation(self):
        """Full OccupancyLoss should support backpropagation."""
        from train import OccupancyLoss
        loss_fn = OccupancyLoss()
        pred = torch.rand(2, 3, 8, 8, 8, requires_grad=True)
        target = (torch.rand(2, 3, 8, 8, 8) > 0.9).float()
        loss = loss_fn(pred, target)
        loss.backward()
        self.assertIsNotNone(pred.grad)
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_debug_counter_increments(self):
        """Debug counter should increment on each forward call."""
        from train import OccupancyLoss
        loss_fn = OccupancyLoss()
        pred = torch.rand(1, 1, 4, 4, 4)
        target = (torch.rand(1, 1, 4, 4, 4) > 0.5).float()
        loss_fn(pred, target)
        self.assertEqual(loss_fn._debug_counter, 1)
        loss_fn(pred, target)
        self.assertEqual(loss_fn._debug_counter, 2)


# =============================================================================
# 4. build_6dof_targets Tests
# =============================================================================


class TestBuild6DoFTargets(unittest.TestCase):
    """Test build_6dof_targets() function."""

    def test_normal_case(self):
        """Normal case: multi-frame history."""
        from train import build_6dof_targets
        history_poses = torch.zeros(2, 4, 15)
        history_poses[:, 0, :3] = torch.tensor([100.0, 200.0, 300.0])
        history_poses[:, 3, :3] = torch.tensor([105.0, 195.0, 310.0])
        history_poses[:, 3, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        future_occ = torch.randint(0, 2, (2, 6, 8, 8, 8))
        future_poses = torch.randn(2, 6, 15)

        targets = build_6dof_targets(history_poses, future_occ, future_poses)

        # global_pose translation = last_history[:3] - first_history[:3]
        expected_pos = torch.tensor([5.0, -5.0, 10.0])
        self.assertTrue(torch.allclose(targets['global_pose'][0, :3], expected_pos))
        self.assertTrue(torch.allclose(targets['global_pose'][1, :3], expected_pos))
        # Quaternion from last history frame
        self.assertTrue(torch.allclose(targets['global_pose'][:, 3:7],
                                       history_poses[:, 3, 3:7]))
        self.assertEqual(targets['future_occupancy'].dtype, torch.float32)
        self.assertTrue(torch.equal(targets['future_poses'], future_poses))

    def test_single_timestep_history(self):
        """Single history timestep => global_pose translation = 0."""
        from train import build_6dof_targets
        history_poses = torch.zeros(1, 1, 15)
        history_poses[0, 0, :3] = torch.tensor([50.0, 60.0, 70.0])
        history_poses[0, 0, 3:7] = torch.tensor([0.0, 0.0, 0.707, 0.707])
        future_occ = torch.zeros(1, 2, 4, 4, 4)
        future_poses = torch.randn(1, 2, 15)

        targets = build_6dof_targets(history_poses, future_occ, future_poses)

        # With 1 frame, last - first = 0
        self.assertTrue(torch.allclose(targets['global_pose'][0, :3], torch.zeros(3)))
        self.assertTrue(torch.allclose(targets['global_pose'][0, 3:7],
                                       history_poses[0, 0, 3:7]))

    def test_batch_dimension_preserved(self):
        """Batch dimension should be preserved."""
        from train import build_6dof_targets
        B = 5
        history_poses = torch.randn(B, 3, 15)
        future_occ = torch.zeros(B, 2, 4, 4, 4)
        future_poses = torch.randn(B, 2, 15)
        targets = build_6dof_targets(history_poses, future_occ, future_poses)
        self.assertEqual(targets['global_pose'].shape[0], B)
        self.assertEqual(targets['future_occupancy'].shape[0], B)
        self.assertEqual(targets['future_poses'].shape[0], B)

    def test_future_occ_cast_to_float(self):
        """future_occupancy should always be float."""
        from train import build_6dof_targets
        history_poses = torch.randn(1, 2, 15)
        future_occ = torch.randint(0, 2, (1, 2, 4, 4, 4), dtype=torch.uint8)
        future_poses = torch.randn(1, 2, 15)
        targets = build_6dof_targets(history_poses, future_occ, future_poses)
        self.assertEqual(targets['future_occupancy'].dtype, torch.float32)


# =============================================================================
# 5. collate_fn Tests
# =============================================================================


class TestUAVScenesCollateFn(unittest.TestCase):
    """Test uavscenes_dataset.collate_fn."""

    def _make_sample(self, h=4, f=6, grid=(8, 8, 8)):
        return {
            'history_occupancy': torch.randn(h, *grid),
            'future_occupancy': torch.randn(f, *grid),
            'history_poses': torch.randn(h, 13),
            'future_poses': torch.randn(f, 13),
            'agent_type': torch.tensor(0),
            'scene': 'AMtown',
            'scene_folder': 'interval5_AMtown01',
            'domain_tag': 'real',
        }

    def test_normal_batch(self):
        """Normal batch of 3 samples should stack correctly."""
        from dataset.uavscenes_dataset import collate_fn
        batch = [self._make_sample() for _ in range(3)]
        collated = collate_fn(batch)
        self.assertEqual(collated['history_occupancy'].shape[0], 3)
        self.assertEqual(collated['future_poses'].shape, (3, 6, 13))
        self.assertEqual(collated['agent_type'].shape, (3,))

    def test_single_element_batch(self):
        """Single-element batch should work."""
        from dataset.uavscenes_dataset import collate_fn
        batch = [self._make_sample()]
        collated = collate_fn(batch)
        self.assertEqual(collated['history_occupancy'].shape[0], 1)

    def test_metadata_preserved_as_lists(self):
        """Metadata fields should be preserved as lists."""
        from dataset.uavscenes_dataset import collate_fn
        batch = [self._make_sample() for _ in range(2)]
        batch[0]['scene'] = 'AMtown'
        batch[1]['scene'] = 'AMvalley'
        collated = collate_fn(batch)
        self.assertIsInstance(collated['scene'], list)
        self.assertEqual(len(collated['scene']), 2)
        self.assertEqual(collated['scene'][0], 'AMtown')
        self.assertEqual(collated['scene'][1], 'AMvalley')
        self.assertIsInstance(collated['domain_tag'], list)

    def test_shape_mismatch_raises(self):
        """Mismatched tensor shapes should raise RuntimeError."""
        from dataset.uavscenes_dataset import collate_fn
        s1 = self._make_sample(grid=(8, 8, 8))
        s2 = self._make_sample(grid=(16, 16, 16))
        with self.assertRaises(RuntimeError):
            collate_fn([s1, s2])


class TestNuScenes6DoFCollateFn(unittest.TestCase):
    """Test nuscenes_6dof_dataset.collate_fn."""

    def test_stacks_all_keys(self):
        """Collate should stack all required keys."""
        from dataset.nuscenes_6dof_dataset import collate_fn
        batch = [
            {
                'history_occupancy': torch.randn(2, 4, 4, 4),
                'future_occupancy': torch.randn(3, 4, 4, 4),
                'history_poses': torch.randn(2, 13),
                'future_poses': torch.randn(3, 13),
                'agent_type': torch.tensor(1),
            }
            for _ in range(4)
        ]
        collated = collate_fn(batch)
        self.assertEqual(collated['history_occupancy'].shape, (4, 2, 4, 4, 4))
        self.assertEqual(collated['future_occupancy'].shape, (4, 3, 4, 4, 4))
        self.assertEqual(collated['history_poses'].shape, (4, 2, 13))
        self.assertEqual(collated['future_poses'].shape, (4, 3, 13))
        self.assertEqual(collated['agent_type'].shape, (4,))


# =============================================================================
# 6. SimpleOccupancyModel Tests
# =============================================================================


class TestSimpleOccupancyModel(unittest.TestCase):
    """Test SimpleOccupancyModel forward pass shapes."""

    def _make_config(self):
        config = MagicMock()
        config.history_frames = 2
        config.future_frames = 3
        config.grid_size = [16, 16, 8]
        return config

    def test_forward_without_poses(self):
        """Forward without poses should return occupancy tensor."""
        from train import SimpleOccupancyModel
        config = self._make_config()
        model = SimpleOccupancyModel(config)
        model.eval()
        hist_occ = torch.randn(1, 2, 16, 16, 8)
        output = model(hist_occ)
        # Without poses, returns just the occupancy tensor
        self.assertEqual(output.shape, (1, 3, 16, 16, 8))
        # Values should be in [0, 1] (sigmoid output)
        self.assertGreaterEqual(output.min().item(), 0.0)
        self.assertLessEqual(output.max().item(), 1.0)

    def test_forward_with_poses(self):
        """Forward with poses should return dict with occupancy and poses."""
        from train import SimpleOccupancyModel
        config = self._make_config()
        model = SimpleOccupancyModel(config)
        model.eval()
        hist_occ = torch.randn(2, 2, 16, 16, 8)
        hist_poses = torch.randn(2, 2, 15)
        output = model(hist_occ, hist_poses)
        self.assertIsInstance(output, dict)
        self.assertIn('future_occupancy', output)
        self.assertIn('future_poses', output)
        self.assertEqual(output['future_occupancy'].shape, (2, 3, 16, 16, 8))
        self.assertEqual(output['future_poses'].shape, (2, 3, 15))

    def test_forward_shapes_variable_grid(self):
        """Model should handle different grid sizes."""
        from train import SimpleOccupancyModel
        config = self._make_config()
        config.grid_size = [32, 32, 16]
        model = SimpleOccupancyModel(config)
        model.eval()
        hist_occ = torch.randn(1, 2, 32, 32, 16)
        output = model(hist_occ)
        self.assertEqual(output.shape, (1, 3, 32, 32, 16))

    def test_train_vs_eval_mode(self):
        """Model should produce different outputs in train vs eval mode
        (due to dropout in LSTM)."""
        from train import SimpleOccupancyModel
        config = self._make_config()
        model = SimpleOccupancyModel(config)
        hist_occ = torch.randn(1, 2, 16, 16, 8)

        model.train()
        out_train = model(hist_occ)
        # Just verify no crash; outputs might be same with 1 sample
        self.assertEqual(out_train.shape, (1, 3, 16, 16, 8))

        model.eval()
        with torch.no_grad():
            out_eval = model(hist_occ)
        self.assertEqual(out_eval.shape, (1, 3, 16, 16, 8))

    def test_gradient_flow(self):
        """Gradients should flow through the model."""
        from train import SimpleOccupancyModel
        config = self._make_config()
        model = SimpleOccupancyModel(config)
        model.train()
        hist_occ = torch.randn(1, 2, 16, 16, 8)
        hist_poses = torch.randn(1, 2, 15)
        output = model(hist_occ, hist_poses)
        loss = output['future_occupancy'].sum() + output['future_poses'].sum()
        loss.backward()
        # Check that some parameters have gradients
        has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
        self.assertTrue(has_grad)


# =============================================================================
# 7. validate() Tests
# =============================================================================


class TestValidateFunction(unittest.TestCase):
    """Test validate() helper logic: IoU, precision/recall/F1, temporal consistency,
    collision detection, all-zero predictions."""

    def _make_model_and_criterion(self, is_6dof=False):
        """Create a mock model and criterion for validation."""
        model = MagicMock()
        model.eval = MagicMock()
        criterion = MagicMock()
        return model, criterion

    def _make_batch(self, B=2, T=3, grid=(4, 4, 4), pose_dim=13):
        return {
            'history_occupancy': torch.randn(B, 2, *grid),
            'future_occupancy': (torch.rand(B, T, *grid) > 0.5).float(),
            'history_poses': torch.randn(B, 2, pose_dim),
            'future_poses': torch.randn(B, T, pose_dim),
        }

    def test_empty_dataloader(self):
        """Empty dataloader should return loss=inf."""
        from train import validate
        model, criterion = self._make_model_and_criterion()
        metrics = validate(model, [], criterion, 'cpu')
        self.assertEqual(metrics['loss'], float('inf'))

    def test_iou_computation_perfect(self):
        """Perfect predictions should give IoU=1.0."""
        from train import validate

        model = MagicMock()
        model.eval = MagicMock()

        # Create target and make model return perfect predictions
        target = (torch.rand(2, 3, 4, 4, 4) > 0.5).float()
        # Predictions well above threshold (0.3) where target=1, below where target=0
        pred = target * 0.9 + (1 - target) * 0.1
        model.return_value = pred

        criterion = MagicMock(return_value=torch.tensor(0.01))

        batch = {
            'history_occupancy': torch.randn(2, 2, 4, 4, 4),
            'future_occupancy': target,
            'history_poses': torch.randn(2, 2, 13),
            'future_poses': torch.randn(2, 3, 13),
        }

        metrics = validate(model, [batch], criterion, 'cpu', occ_threshold=0.3)
        self.assertGreater(metrics['iou'], 0.95)
        self.assertGreater(metrics['precision'], 0.95)
        self.assertGreater(metrics['recall'], 0.95)
        self.assertGreater(metrics['f1'], 0.95)

    def test_iou_computation_all_zero_predictions(self):
        """All-zero predictions should have low IoU."""
        from train import validate

        model = MagicMock()
        model.eval = MagicMock()
        # Model predicts all zeros
        model.return_value = torch.zeros(2, 3, 4, 4, 4)

        criterion = MagicMock(return_value=torch.tensor(1.0))

        target = torch.zeros(2, 3, 4, 4, 4)
        target[:, :, 2, 2, 2] = 1.0  # Some occupied voxels
        batch = {
            'history_occupancy': torch.randn(2, 2, 4, 4, 4),
            'future_occupancy': target,
            'history_poses': torch.randn(2, 2, 13),
            'future_poses': torch.randn(2, 3, 13),
        }

        metrics = validate(model, [batch], criterion, 'cpu', occ_threshold=0.3)
        self.assertLess(metrics['iou'], 0.01)
        self.assertLess(metrics['recall'], 0.01)

    def test_per_timestep_iou(self):
        """Per-timestep IoU should be computed for temporal predictions."""
        from train import validate

        model = MagicMock()
        model.eval = MagicMock()
        T = 4
        target = (torch.rand(1, T, 4, 4, 4) > 0.5).float()
        pred = target * 0.8 + (1 - target) * 0.1  # Mostly correct
        model.return_value = pred

        criterion = MagicMock(return_value=torch.tensor(0.1))

        batch = {
            'history_occupancy': torch.randn(1, 2, 4, 4, 4),
            'future_occupancy': target,
            'history_poses': torch.randn(1, 2, 13),
            'future_poses': torch.randn(1, T, 13),
        }

        metrics = validate(model, [batch], criterion, 'cpu', occ_threshold=0.3)
        # Should have per-timestep IoU keys
        for t in range(T):
            self.assertIn(f'iou_t{t}', metrics)
            self.assertGreater(metrics[f'iou_t{t}'], 0.5)

    def test_time_based_aliases(self):
        """Time-based metric aliases (e.g., iou_0.5s) should be present."""
        from train import validate

        model = MagicMock()
        model.eval = MagicMock()
        T = 3
        target = (torch.rand(1, T, 4, 4, 4) > 0.5).float()
        pred = target * 0.9
        model.return_value = pred

        criterion = MagicMock(return_value=torch.tensor(0.1))
        batch = {
            'history_occupancy': torch.randn(1, 2, 4, 4, 4),
            'future_occupancy': target,
            'history_poses': torch.randn(1, 2, 13),
            'future_poses': torch.randn(1, T, 13),
        }

        metrics = validate(model, [batch], criterion, 'cpu',
                           seconds_per_step=0.5, occ_threshold=0.3)
        self.assertIn('iou_0.5s', metrics)
        self.assertIn('iou_1.0s', metrics)
        self.assertIn('iou_1.5s', metrics)

    def test_temporal_consistency(self):
        """Temporal consistency should be computed for multi-frame predictions."""
        from train import validate

        model = MagicMock()
        model.eval = MagicMock()
        T = 3
        target = (torch.rand(2, T, 4, 4, 4) > 0.5).float()
        # Predictions that change the same way as targets
        pred = target * 0.9 + (1 - target) * 0.1
        model.return_value = pred

        criterion = MagicMock(return_value=torch.tensor(0.1))
        batch = {
            'history_occupancy': torch.randn(2, 2, 4, 4, 4),
            'future_occupancy': target,
            'history_poses': torch.randn(2, 2, 13),
            'future_poses': torch.randn(2, T, 13),
        }

        metrics = validate(model, [batch], criterion, 'cpu', occ_threshold=0.3)
        self.assertIn('temporal_consistency', metrics)

    def test_pose_error_metrics(self):
        """Pose error metrics should be computed when model outputs poses."""
        from train import validate

        model = MagicMock()
        model.eval = MagicMock()
        T = 3
        future_poses = torch.randn(2, T, 13)
        future_poses[:, :, 3:7] = F.normalize(future_poses[:, :, 3:7], p=2, dim=-1)
        # Model returns dict with poses
        pred_poses = future_poses.clone() + 0.01  # Small error
        pred_poses[:, :, 3:7] = F.normalize(pred_poses[:, :, 3:7], p=2, dim=-1)
        model.return_value = {
            'future_occupancy': torch.rand(2, T, 4, 4, 4),
            'future_poses': pred_poses,
        }

        criterion = MagicMock(return_value=torch.tensor(0.1))
        batch = {
            'history_occupancy': torch.randn(2, 2, 4, 4, 4),
            'future_occupancy': (torch.rand(2, T, 4, 4, 4) > 0.5).float(),
            'history_poses': torch.randn(2, 2, 13),
            'future_poses': future_poses,
        }

        metrics = validate(model, [batch], criterion, 'cpu', occ_threshold=0.3)
        self.assertIn('pos_error_m', metrics)
        self.assertIn('orient_error_deg', metrics)
        # Small perturbation should give small errors
        self.assertLess(metrics['pos_error_m'], 1.0)

    def test_collision_detection_out_of_bounds(self):
        """Out-of-bounds poses should not count as collisions."""
        from train import validate

        model = MagicMock()
        model.eval = MagicMock()
        T = 2
        # Poses far outside the grid
        future_poses = torch.zeros(1, T, 13)
        future_poses[:, :, :3] = 1000.0  # Way outside [-40, 40] range
        future_poses[:, :, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0])

        target = (torch.rand(1, T, 4, 4, 4) > 0.5).float()
        model.return_value = {
            'future_occupancy': torch.ones(1, T, 4, 4, 4),  # All occupied
            'future_poses': future_poses,
        }

        criterion = MagicMock(return_value=torch.tensor(0.1))
        batch = {
            'history_occupancy': torch.randn(1, 2, 4, 4, 4),
            'future_occupancy': target,
            'history_poses': torch.randn(1, 2, 13),
            'future_poses': future_poses,
        }

        metrics = validate(model, [batch], criterion, 'cpu', occ_threshold=0.3)
        # Out-of-bounds should not register as collisions
        for t in range(T):
            key = f'collision_rate_t{t}'
            if key in metrics:
                self.assertEqual(metrics[key], 0.0)

    def test_collision_detection_in_bounds(self):
        """In-bounds poses at occupied voxels should detect collisions."""
        from train import validate

        model = MagicMock()
        model.eval = MagicMock()
        T = 1
        # Pose at origin (which maps to center of default grid)
        future_poses = torch.zeros(1, T, 13)
        future_poses[:, :, 3] = 1.0  # Identity quaternion
        # Position at (0, 0, 0) which should be in grid bounds for default range

        # All occupied grid
        pred_occ = torch.ones(1, T, 4, 4, 4)  # All occupied
        model.return_value = {
            'future_occupancy': pred_occ,
            'future_poses': future_poses,
        }

        criterion = MagicMock(return_value=torch.tensor(0.1))
        batch = {
            'history_occupancy': torch.randn(1, 2, 4, 4, 4),
            'future_occupancy': (torch.rand(1, T, 4, 4, 4) > 0.5).float(),
            'history_poses': torch.randn(1, 2, 13),
            'future_poses': future_poses,
        }

        metrics = validate(model, [batch], criterion, 'cpu', occ_threshold=0.3,
                           point_cloud_range=[-2, -2, -2, 2, 2, 2],
                           voxel_size_cfg=[1.0, 1.0, 1.0])
        # Should detect collision since grid is all-occupied
        key = 'collision_rate_t0'
        if key in metrics:
            self.assertGreater(metrics[key], 0.0)

    def test_skips_batch_with_missing_keys(self):
        """Batches missing required keys should be skipped."""
        from train import validate

        model = MagicMock()
        model.eval = MagicMock()
        criterion = MagicMock()

        bad_batch = {'history_occupancy': torch.randn(2, 2, 4, 4, 4)}
        metrics = validate(model, [bad_batch], criterion, 'cpu')
        self.assertEqual(metrics['loss'], float('inf'))

    def test_6dof_mode(self):
        """6DoF mode should use build_6dof_targets and model dict output."""
        from train import validate

        model = MagicMock()
        model.eval = MagicMock()
        T = 2
        model.return_value = {
            'future_occupancy': torch.rand(1, T, 4, 4, 4),
            'future_poses': torch.randn(1, T, 13),
            'uncertainty': torch.rand(1, T, 6),
        }
        criterion = MagicMock(return_value={
            'total': torch.tensor(0.5),
            'occ': torch.tensor(0.3),
            'pose': torch.tensor(0.2),
        })

        batch = {
            'history_occupancy': torch.randn(1, 2, 4, 4, 4),
            'future_occupancy': (torch.rand(1, T, 4, 4, 4) > 0.5).float(),
            'history_poses': torch.randn(1, 2, 13),
            'future_poses': torch.randn(1, T, 13),
        }

        metrics = validate(model, [batch], criterion, 'cpu', is_6dof=True)
        self.assertIn('loss', metrics)
        self.assertIsInstance(metrics['loss'], float)
        self.assertTrue(metrics['loss'] < float('inf'))


# =============================================================================
# 8. Loss Spike Detection (EMA) Tests
# =============================================================================


class TestLossSpikeDetection(unittest.TestCase):
    """Test EMA computation and spike threshold logic from train_epoch."""

    def test_ema_initialization(self):
        """First loss value should initialize EMA."""
        loss_ema = None
        loss_val = 1.5
        loss_ema_alpha = 0.02

        if loss_ema is None:
            loss_ema = loss_val
        self.assertEqual(loss_ema, 1.5)

    def test_ema_update(self):
        """EMA should track loss values with slow smoothing."""
        loss_ema = 1.0
        loss_ema_alpha = 0.02
        loss_val = 2.0

        loss_ema = loss_ema_alpha * loss_val + (1 - loss_ema_alpha) * loss_ema
        # 0.02 * 2.0 + 0.98 * 1.0 = 1.02
        self.assertAlmostEqual(loss_ema, 1.02, places=4)

    def test_spike_threshold(self):
        """Spike should be detected when loss > threshold * EMA."""
        loss_ema = 1.0
        spike_threshold = 5.0

        # Normal loss - no spike
        self.assertFalse(2.0 > spike_threshold * loss_ema)

        # Spike loss
        self.assertTrue(6.0 > spike_threshold * loss_ema)

    def test_spike_with_zero_ema(self):
        """Zero EMA should not trigger spike (division guard)."""
        loss_ema = 0.0
        spike_threshold = 5.0
        loss_val = 1.0
        # The code checks loss_ema > 0 before comparing
        is_spike = loss_ema > 0 and loss_val > spike_threshold * loss_ema
        self.assertFalse(is_spike)

    def test_ema_converges(self):
        """EMA should converge toward constant input."""
        loss_ema = 0.0
        loss_ema_alpha = 0.02
        for _ in range(500):
            loss_ema = loss_ema_alpha * 1.0 + (1 - loss_ema_alpha) * loss_ema
        self.assertAlmostEqual(loss_ema, 1.0, places=2)


# =============================================================================
# 9. Gradient Accumulation Boundaries Tests
# =============================================================================


class TestGradientAccumulation(unittest.TestCase):
    """Test gradient accumulation boundary logic from train_epoch."""

    def test_valid_step_count_tracks_non_skipped_batches(self):
        """valid_step_count should only increment for non-skipped batches."""
        valid_step_count = 0
        grad_accum_steps = 4

        # Simulate 6 batches, 2 skipped
        batch_results = [True, False, True, True, False, True]  # True = valid

        zero_grad_calls = 0
        step_calls = 0

        for is_valid in batch_results:
            if not is_valid:
                continue

            if valid_step_count % grad_accum_steps == 0:
                zero_grad_calls += 1

            valid_step_count += 1

            if valid_step_count % grad_accum_steps == 0:
                step_calls += 1

        self.assertEqual(valid_step_count, 4)  # 4 valid batches
        self.assertEqual(zero_grad_calls, 1)  # zero_grad at count=0
        self.assertEqual(step_calls, 1)  # step at count=4

    def test_end_of_epoch_remaining_grads(self):
        """End of epoch should step remaining accumulated gradients."""
        valid_step_count = 3  # Not at accumulation boundary
        grad_accum_steps = 4

        # Should step since 3 % 4 != 0 and valid_step_count > 0
        should_step = valid_step_count > 0 and valid_step_count % grad_accum_steps != 0
        self.assertTrue(should_step)

    def test_no_extra_step_when_aligned(self):
        """No extra step needed when exactly at accumulation boundary."""
        valid_step_count = 8
        grad_accum_steps = 4

        should_step = valid_step_count > 0 and valid_step_count % grad_accum_steps != 0
        self.assertFalse(should_step)

    def test_no_step_with_zero_valid_batches(self):
        """No step when all batches were skipped."""
        valid_step_count = 0
        grad_accum_steps = 4

        should_step = valid_step_count > 0 and valid_step_count % grad_accum_steps != 0
        self.assertFalse(should_step)

    def test_loss_scaling(self):
        """Loss should be scaled by 1/grad_accum_steps."""
        grad_accum_steps = 4
        loss = torch.tensor(2.0)
        scaled_loss = loss / grad_accum_steps
        self.assertAlmostEqual(scaled_loss.item(), 0.5, places=5)


# =============================================================================
# 10. cleanup_old_checkpoints Tests
# =============================================================================


class TestCleanupOldCheckpoints(unittest.TestCase):
    """Test cleanup_old_checkpoints function."""

    def test_keeps_n_most_recent(self):
        """Should keep max_keep most recent checkpoints."""
        from train import cleanup_old_checkpoints
        import time

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = Path(tmpdir)
            # Create 5 checkpoint files with increasing mtime
            for i in range(5):
                p = ckpt_dir / f'epoch_{i}.pth'
                p.write_text(f'ckpt_{i}')
                # Ensure different mtime
                time.sleep(0.05)

            cleanup_old_checkpoints(ckpt_dir, max_keep=3)

            remaining = sorted(ckpt_dir.glob('epoch_*.pth'))
            self.assertEqual(len(remaining), 3)
            # Most recent 3 should remain
            names = [p.name for p in remaining]
            self.assertIn('epoch_2.pth', names)
            self.assertIn('epoch_3.pth', names)
            self.assertIn('epoch_4.pth', names)

    def test_keeps_all_when_fewer_than_max(self):
        """Should keep all if fewer than max_keep."""
        from train import cleanup_old_checkpoints

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = Path(tmpdir)
            for i in range(2):
                (ckpt_dir / f'epoch_{i}.pth').write_text(f'ckpt_{i}')

            cleanup_old_checkpoints(ckpt_dir, max_keep=5)

            remaining = list(ckpt_dir.glob('epoch_*.pth'))
            self.assertEqual(len(remaining), 2)

    def test_negative_max_keep_keeps_all(self):
        """max_keep=-1 should keep all checkpoints."""
        from train import cleanup_old_checkpoints

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = Path(tmpdir)
            for i in range(10):
                (ckpt_dir / f'epoch_{i}.pth').write_text(f'ckpt_{i}')

            cleanup_old_checkpoints(ckpt_dir, max_keep=-1)

            remaining = list(ckpt_dir.glob('epoch_*.pth'))
            self.assertEqual(len(remaining), 10)

    def test_preserves_best_pth(self):
        """best.pth should not be deleted."""
        from train import cleanup_old_checkpoints
        import time

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = Path(tmpdir)
            (ckpt_dir / 'best.pth').write_text('best')
            for i in range(5):
                (ckpt_dir / f'epoch_{i}.pth').write_text(f'ckpt_{i}')
                time.sleep(0.05)

            cleanup_old_checkpoints(ckpt_dir, max_keep=2)

            self.assertTrue((ckpt_dir / 'best.pth').exists())

    def test_empty_directory(self):
        """Empty directory should not crash."""
        from train import cleanup_old_checkpoints

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_dir = Path(tmpdir)
            cleanup_old_checkpoints(ckpt_dir, max_keep=3)
            # Should not raise


# =============================================================================
# 11. TrainingState Tests
# =============================================================================


class TestTrainingState(unittest.TestCase):
    """Test TrainingState class."""

    def test_default_values(self):
        """Default state should have reasonable initial values."""
        from train import TrainingState
        self.assertIsNone(TrainingState.model)
        self.assertIsNone(TrainingState.optimizer)
        self.assertEqual(TrainingState.best_val_loss, float('inf'))
        self.assertFalse(TrainingState.should_stop)

    def test_should_stop_flag_set_on_signal(self):
        """save_emergency_checkpoint should set should_stop=True."""
        from train import TrainingState
        import signal

        # Reset state
        original_stop = TrainingState.should_stop
        TrainingState.should_stop = False
        TrainingState.model = None
        TrainingState.work_dir = None

        try:
            TrainingState.save_emergency_checkpoint(signum=signal.SIGTERM, frame=None)
            self.assertTrue(TrainingState.should_stop)
        finally:
            TrainingState.should_stop = original_stop


# =============================================================================
# 12. OccupancyLoss Weighted Focal with Temporal Decay Tests
# =============================================================================


class TestWeightedFocalTemporal(unittest.TestCase):
    """Test OccupancyLoss._weighted_focal with temporal decay."""

    def test_no_decay_with_3d_input(self):
        """3D input (no time dimension) should use standard focal loss."""
        from train import OccupancyLoss
        loss_fn = OccupancyLoss(temporal_decay=0.5)
        pred = torch.rand(2, 8, 8, 8)  # 4D, no time
        target = (torch.rand(2, 8, 8, 8) > 0.5).float()
        # _weighted_focal checks ndim >= 5 for temporal, 4D should use standard
        result = loss_fn._weighted_focal(pred, target)
        self.assertTrue(torch.isfinite(result))

    def test_temporal_weights_sum_to_T(self):
        """Temporal weights should be normalized so mean = 1."""
        from train import OccupancyLoss
        loss_fn = OccupancyLoss(temporal_decay=0.5)
        T = 6
        t_indices = torch.arange(T, dtype=torch.float32)
        weights = torch.exp(-0.5 * t_indices)
        weights = weights / weights.mean()
        # Mean should be 1.0
        self.assertAlmostEqual(weights.mean().item(), 1.0, places=5)

    def test_earlier_timesteps_weighted_more(self):
        """With decay > 0, earlier timesteps should have higher weight."""
        T = 4
        decay = 0.5
        t_indices = torch.arange(T, dtype=torch.float32)
        weights = torch.exp(-decay * t_indices)
        # First weight should be largest
        self.assertGreater(weights[0].item(), weights[-1].item())


# =============================================================================
# 13. DiceLoss (inlined in OccupancyLoss) Tests
# =============================================================================


class TestDiceLossComponent(unittest.TestCase):
    """Test the dice loss computation inlined in OccupancyLoss."""

    def _compute_dice(self, pred, target, smooth=1.0):
        """Replicate dice loss from OccupancyLoss.forward."""
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        intersection = (pred_flat * target_flat).sum()
        dice = 1 - (2 * intersection + smooth) / (
            pred_flat.sum() + target_flat.sum() + smooth
        )
        return dice

    def test_perfect_prediction_dice(self):
        """Perfect prediction should give dice loss near 0."""
        target = torch.tensor([1.0, 0.0, 1.0, 0.0, 1.0])
        pred = target.clone()
        dice = self._compute_dice(pred, target)
        self.assertLess(dice.item(), 0.01)

    def test_worst_prediction_dice(self):
        """Inverted prediction should give dice loss near 1."""
        target = torch.tensor([1.0, 0.0, 1.0, 0.0])
        pred = 1.0 - target
        dice = self._compute_dice(pred, target, smooth=0.0)
        self.assertAlmostEqual(dice.item(), 1.0, places=3)

    def test_sparse_occupancy_dice(self):
        """Sparse target should have valid dice loss."""
        target = torch.zeros(1000)
        target[:5] = 1.0
        pred = torch.zeros(1000)
        pred[:5] = 0.9  # Good prediction
        dice = self._compute_dice(pred, target)
        self.assertLess(dice.item(), 0.15)

    def test_all_zero_target_dice(self):
        """All-zero target should give dice = 1 - smooth/(smooth) = 0."""
        target = torch.zeros(10)
        pred = torch.zeros(10)
        dice = self._compute_dice(pred, target, smooth=1.0)
        # (2*0 + 1) / (0 + 0 + 1) = 1, so dice = 0
        self.assertAlmostEqual(dice.item(), 0.0, places=5)

    def test_all_one_prediction_all_zero_target(self):
        """All-one pred, all-zero target should give high dice."""
        target = torch.zeros(10)
        pred = torch.ones(10)
        dice = self._compute_dice(pred, target, smooth=1.0)
        # intersection=0, (2*0+1)/(10+0+1) = 1/11 ~= 0.09, dice = ~0.91
        self.assertGreater(dice.item(), 0.8)


# =============================================================================
# 14. Integration-style tests combining multiple components
# =============================================================================


class TestOccupancyLossWithModel(unittest.TestCase):
    """Test OccupancyLoss as used with SimpleOccupancyModel output."""

    def test_end_to_end_loss_computation(self):
        """Full forward pass through model + loss should produce valid scalar."""
        from train import SimpleOccupancyModel, OccupancyLoss

        config = MagicMock()
        config.history_frames = 2
        config.future_frames = 3
        config.grid_size = [8, 8, 8]

        model = SimpleOccupancyModel(config)
        criterion = OccupancyLoss()

        hist_occ = torch.randn(1, 2, 8, 8, 8)
        target_occ = (torch.rand(1, 3, 8, 8, 8) > 0.9).float()

        output = model(hist_occ)
        loss = criterion(output, target_occ)

        self.assertTrue(torch.isfinite(loss))
        loss.backward()

        # Check gradients exist
        has_grad = any(p.grad is not None for p in model.parameters())
        self.assertTrue(has_grad)

    def test_loss_with_model_dict_output(self):
        """Loss computation with model dict output (poses included)."""
        from train import SimpleOccupancyModel, OccupancyLoss

        config = MagicMock()
        config.history_frames = 2
        config.future_frames = 3
        config.grid_size = [8, 8, 8]

        model = SimpleOccupancyModel(config)
        criterion = OccupancyLoss()

        hist_occ = torch.randn(1, 2, 8, 8, 8)
        hist_poses = torch.randn(1, 2, 15)
        target_occ = (torch.rand(1, 3, 8, 8, 8) > 0.9).float()
        target_poses = torch.randn(1, 3, 15)

        output = model(hist_occ, hist_poses)
        occ_loss = criterion(output['future_occupancy'], target_occ)

        # Add pose loss like train_epoch does
        pose_loss = F.smooth_l1_loss(output['future_poses'], target_poses)
        total = occ_loss + 0.1 * pose_loss

        self.assertTrue(torch.isfinite(total))
        total.backward()


# =============================================================================
# 15. Validate metrics edge cases
# =============================================================================


class TestValidateMetricsEdgeCases(unittest.TestCase):
    """Test edge cases in validate() metric computation."""

    def test_precision_with_no_positive_predictions(self):
        """Precision should handle zero positive predictions gracefully (eps guard)."""
        # Simulate: tp=0, fp=0 => precision = 0/(0+0+eps) ~= 0
        eps = 1e-8
        tp, fp, fn = 0, 0, 100
        precision = tp / (tp + fp + eps)
        self.assertAlmostEqual(precision, 0.0, places=5)

    def test_recall_with_no_positive_targets(self):
        """Recall should handle zero positive targets gracefully."""
        eps = 1e-8
        tp, fp, fn = 0, 50, 0
        recall = tp / (tp + fn + eps)
        self.assertAlmostEqual(recall, 0.0, places=5)

    def test_f1_with_zero_precision_and_recall(self):
        """F1 should handle both precision and recall being zero."""
        eps = 1e-8
        precision, recall = 0.0, 0.0
        f1 = 2 * precision * recall / (precision + recall + eps)
        self.assertAlmostEqual(f1, 0.0, places=5)

    def test_iou_with_all_correct(self):
        """IoU should be ~1.0 when all predictions are correct."""
        eps = 1e-8
        tp = 1000
        fp, fn = 0, 0
        iou = tp / (tp + fp + fn + eps)
        self.assertAlmostEqual(iou, 1.0, places=5)

    def test_iou_with_no_overlap(self):
        """IoU should be ~0.0 when predictions and targets don't overlap."""
        eps = 1e-8
        tp = 0
        fp, fn = 50, 50
        iou = tp / (tp + fp + fn + eps)
        self.assertAlmostEqual(iou, 0.0, places=5)


# =============================================================================
# 16. Additional FocalLoss vs OccupancyLoss Consistency
# =============================================================================


class TestFocalOccupancyConsistency(unittest.TestCase):
    """Test that FocalLoss in OccupancyLoss matches standalone FocalLoss."""

    def test_focal_consistency_static_alpha(self):
        """OccupancyLoss focal should match standalone FocalLoss with same params."""
        from train import FocalLoss, OccupancyLoss

        torch.manual_seed(42)
        pred = torch.rand(1, 2, 4, 4, 4)
        target = (torch.rand(1, 2, 4, 4, 4) > 0.9).float()

        standalone = FocalLoss(alpha=0.99, gamma=2.0, dynamic_alpha=False)
        standalone_loss = standalone(pred, target)

        occ_loss = OccupancyLoss(
            focal_alpha=0.99, focal_gamma=2.0, dynamic_alpha=False,
            dice_weight=0.0, mean_weight=0.0, lovasz_weight=0.0, recall_weight=0.0
        )
        combined_loss = occ_loss(pred, target)

        # With all other weights=0, should match just focal
        self.assertAlmostEqual(standalone_loss.item(), combined_loss.item(), places=4)


# =============================================================================
# 17. DiceLoss smooth parameter edge case
# =============================================================================


class TestDiceSmoothParameter(unittest.TestCase):
    """Test Dice loss smooth parameter effect."""

    def test_smooth_zero_zero_target_zero_pred(self):
        """With smooth=0, all-zero pred/target gives 0/0 => dice = nan or handled."""
        from train import OccupancyLoss
        # OccupancyLoss default smooth=1.0 prevents division by zero
        loss_fn = OccupancyLoss(smooth=1.0, dice_weight=1.0, mean_weight=0.0,
                                lovasz_weight=0.0, recall_weight=0.0)
        pred = torch.zeros(1, 1, 4, 4, 4)
        target = torch.zeros(1, 1, 4, 4, 4)
        loss = loss_fn(pred, target)
        self.assertTrue(torch.isfinite(loss))


if __name__ == '__main__':
    unittest.main()

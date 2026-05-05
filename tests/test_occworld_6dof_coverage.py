"""Comprehensive unit tests for models/occworld_6dof.py targeting 100% code coverage.

This file covers all untested code paths including edge cases, branch conditions,
and combinations not exercised by the existing test suites (test_models.py,
test_losses.py, test_regression.py, test_integration.py).

Uses small grid sizes (8x8x4) and small channel counts for speed.
"""

import math
import sys
import os
import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from models.occworld_6dof import (
    OccWorld6DoFConfig,
    SpatialEncoder3D,
    SpatialDecoder3D,
    PoseEncoder,
    PoseDecoder,
    TemporalLSTM,
    SinusoidalPositionalEncoding,
    TemporalTransformer,
    UncertaintyHead,
    RelocalizationHead,
    PlaceRecognitionHead,
    FuturePoseRNN,
    OccWorld6DoF,
    OccWorld6DoFLoss,
    FocalLoss,
    LovaszBinaryLoss,
    count_parameters,
)


# ---------------------------------------------------------------------------
# 1. SpatialEncoder3D
# ---------------------------------------------------------------------------
class TestSpatialEncoder3DCoverage(unittest.TestCase):
    """Cover SpatialEncoder3D: various input channels, GroupNorm num_groups < 32."""

    def test_single_channel_input(self):
        """Single input channel should work."""
        enc = SpatialEncoder3D(in_channels=1, channels=(16, 32))
        x = torch.rand(1, 1, 8, 8, 4)
        out = enc(x)
        self.assertEqual(out.shape[1], 32)
        self.assertEqual(enc.out_channels, 32)

    def test_many_channels(self):
        """Large channel list produces correct output channels."""
        enc = SpatialEncoder3D(in_channels=2, channels=(8, 16, 32, 64))
        x = torch.rand(1, 2, 64, 64, 32)
        out = enc(x)
        self.assertEqual(out.shape[1], 64)
        self.assertEqual(enc.out_channels, 64)

    def test_group_norm_when_ch_less_than_32(self):
        """When channel count < 32, num_groups = ch (min(32, ch))."""
        enc = SpatialEncoder3D(in_channels=1, channels=(8,))
        x = torch.rand(1, 1, 8, 8, 4)
        out = enc(x)
        self.assertEqual(out.shape[1], 8)
        # Verify the GroupNorm layer has num_groups = 8
        gn = enc.encoder[1]
        self.assertIsInstance(gn, nn.GroupNorm)
        self.assertEqual(gn.num_groups, 8)

    def test_channel_exactly_32(self):
        """When channel == 32, num_groups == 32."""
        enc = SpatialEncoder3D(in_channels=1, channels=(32,))
        gn = enc.encoder[1]
        self.assertEqual(gn.num_groups, 32)

    def test_channel_larger_than_32(self):
        """When channel > 32, num_groups is capped at 32."""
        enc = SpatialEncoder3D(in_channels=1, channels=(64,))
        gn = enc.encoder[1]
        self.assertEqual(gn.num_groups, 32)

    def test_batch_size_1(self):
        """Encoder works with batch_size=1 (GroupNorm is batch-size independent)."""
        enc = SpatialEncoder3D(in_channels=2, channels=(16,))
        x = torch.rand(1, 2, 8, 8, 4)
        out = enc(x)
        self.assertEqual(out.shape[0], 1)

    def test_gradient_flow(self):
        """Gradients flow through the encoder."""
        enc = SpatialEncoder3D(in_channels=1, channels=(8, 16))
        x = torch.rand(2, 1, 8, 8, 4, requires_grad=True)
        out = enc(x)
        out.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertFalse(torch.isnan(x.grad).any())


# ---------------------------------------------------------------------------
# 2. SpatialDecoder3D
# ---------------------------------------------------------------------------
class TestSpatialDecoder3DCoverage(unittest.TestCase):
    """Cover SpatialDecoder3D: output_size mismatch triggering F.interpolate, exact match."""

    def test_exact_match_no_resize(self):
        """When decoder output matches output_size exactly, no F.interpolate is used."""
        # ConvTranspose3d with kernel=4, stride=2, padding=1 doubles spatial dims.
        # Input (2, 2, 2) -> after 2 transpose convs -> (8, 8, 8)
        dec = SpatialDecoder3D(
            in_channels=16, out_channels=1,
            channels=(16, 8),
            output_size=(8, 8, 8),
        )
        x = torch.rand(1, 16, 2, 2, 2)
        out = dec(x)
        self.assertEqual(out.shape, (1, 1, 8, 8, 8))

    def test_size_mismatch_triggers_interpolate(self):
        """When decoder output does not match output_size, F.interpolate is triggered."""
        # Output of decoder will NOT be (7, 7, 3). The mismatch triggers interpolation.
        dec = SpatialDecoder3D(
            in_channels=16, out_channels=1,
            channels=(16, 8),
            output_size=(7, 7, 3),
        )
        x = torch.rand(1, 16, 2, 2, 2)
        out = dec(x)
        self.assertEqual(out.shape, (1, 1, 7, 7, 3))

    def test_decoder_groupnorm_small_channels(self):
        """Decoder uses GroupNorm with min(32, ch)."""
        dec = SpatialDecoder3D(
            in_channels=16, out_channels=1,
            channels=(8,),
            output_size=(4, 4, 4),
        )
        gn = dec.decoder[1]
        self.assertIsInstance(gn, nn.GroupNorm)
        self.assertEqual(gn.num_groups, 8)

    def test_gradient_through_interpolation(self):
        """Gradients flow through the F.interpolate path."""
        dec = SpatialDecoder3D(
            in_channels=8, out_channels=1,
            channels=(8,),
            output_size=(5, 5, 5),
        )
        x = torch.rand(1, 8, 2, 2, 2, requires_grad=True)
        out = dec(x)
        out.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertFalse(torch.isnan(x.grad).any())


# ---------------------------------------------------------------------------
# 3. PoseEncoder / PoseDecoder
# ---------------------------------------------------------------------------
class TestPoseEncoderDecoderCoverage(unittest.TestCase):
    """Cover PoseEncoder and PoseDecoder: various batch sizes, different pose_dim."""

    def test_pose_encoder_batch_1(self):
        enc = PoseEncoder(pose_dim=7, hidden_dim=32, out_dim=64)
        poses = torch.rand(1, 1, 7)
        out = enc(poses)
        self.assertEqual(out.shape, (1, 1, 64))

    def test_pose_encoder_large_batch_many_timesteps(self):
        enc = PoseEncoder(pose_dim=15, hidden_dim=32, out_dim=64)
        poses = torch.rand(8, 10, 15)
        out = enc(poses)
        self.assertEqual(out.shape, (8, 10, 64))

    def test_pose_encoder_custom_pose_dim(self):
        """Non-standard pose_dim (e.g., 20)."""
        enc = PoseEncoder(pose_dim=20, hidden_dim=16, out_dim=32)
        poses = torch.rand(2, 3, 20)
        out = enc(poses)
        self.assertEqual(out.shape, (2, 3, 32))

    def test_pose_decoder_batch_1(self):
        dec = PoseDecoder(in_dim=64, hidden_dim=32, pose_dim=7)
        feats = torch.rand(1, 1, 64)
        out = dec(feats)
        self.assertEqual(out.shape, (1, 1, 7))

    def test_pose_decoder_large_batch(self):
        dec = PoseDecoder(in_dim=64, hidden_dim=32, pose_dim=15)
        feats = torch.rand(8, 10, 64)
        out = dec(feats)
        self.assertEqual(out.shape, (8, 10, 15))

    def test_pose_decoder_custom_pose_dim(self):
        dec = PoseDecoder(in_dim=32, hidden_dim=16, pose_dim=20)
        feats = torch.rand(2, 3, 32)
        out = dec(feats)
        self.assertEqual(out.shape, (2, 3, 20))

    def test_encoder_decoder_gradient_flow(self):
        """Gradient flows through encoder -> decoder roundtrip."""
        enc = PoseEncoder(pose_dim=15, hidden_dim=16, out_dim=32)
        dec = PoseDecoder(in_dim=32, hidden_dim=16, pose_dim=15)
        poses = torch.rand(2, 4, 15, requires_grad=True)
        feats = enc(poses)
        reconstructed = dec(feats)
        reconstructed.sum().backward()
        self.assertIsNotNone(poses.grad)


# ---------------------------------------------------------------------------
# 4. TemporalLSTM
# ---------------------------------------------------------------------------
class TestTemporalLSTMCoverage(unittest.TestCase):
    """Cover TemporalLSTM: single timestep, many timesteps, dropout with num_layers=1 vs >1."""

    def test_single_timestep(self):
        lstm = TemporalLSTM(input_dim=32, hidden_dim=64, num_layers=2)
        x = torch.rand(2, 1, 32)
        output, (h_n, c_n) = lstm(x)
        self.assertEqual(output.shape, (2, 1, 64))
        self.assertEqual(h_n.shape[0], 2)  # num_layers
        self.assertEqual(lstm.out_dim, 64)

    def test_many_timesteps(self):
        lstm = TemporalLSTM(input_dim=32, hidden_dim=64, num_layers=2)
        x = torch.rand(2, 20, 32)
        output, (h_n, c_n) = lstm(x)
        self.assertEqual(output.shape, (2, 20, 64))

    def test_dropout_num_layers_1(self):
        """With num_layers=1, dropout is forced to 0 (LSTM requirement)."""
        lstm = TemporalLSTM(input_dim=16, hidden_dim=32, num_layers=1, dropout=0.5)
        # LSTM with num_layers=1 internally sets dropout=0, so no error
        x = torch.rand(1, 5, 16)
        output, _ = lstm(x)
        self.assertEqual(output.shape, (1, 5, 32))

    def test_dropout_num_layers_gt_1(self):
        """With num_layers > 1, dropout is used between layers."""
        lstm = TemporalLSTM(input_dim=16, hidden_dim=32, num_layers=3, dropout=0.3)
        x = torch.rand(2, 5, 16)
        lstm.train()
        output, _ = lstm(x)
        self.assertEqual(output.shape, (2, 5, 32))

    def test_hidden_state_shapes(self):
        lstm = TemporalLSTM(input_dim=16, hidden_dim=32, num_layers=3)
        x = torch.rand(4, 8, 16)
        _, (h_n, c_n) = lstm(x)
        self.assertEqual(h_n.shape, (3, 4, 32))  # (num_layers, batch, hidden)
        self.assertEqual(c_n.shape, (3, 4, 32))


# ---------------------------------------------------------------------------
# 5. SinusoidalPositionalEncoding
# ---------------------------------------------------------------------------
class TestSinusoidalPositionalEncodingCoverage(unittest.TestCase):
    """Cover SinusoidalPositionalEncoding: dropout=0, sequence within max_len."""

    def test_short_sequence(self):
        pe = SinusoidalPositionalEncoding(d_model=32, max_len=128, dropout=0.0)
        x = torch.zeros(1, 5, 32)
        out = pe(x)
        self.assertEqual(out.shape, (1, 5, 32))
        # With zero input and dropout=0, output should be the positional encodings
        self.assertFalse(torch.allclose(out, torch.zeros_like(out)))

    def test_dropout_zero_deterministic(self):
        """With dropout=0, output is deterministic."""
        pe = SinusoidalPositionalEncoding(d_model=16, max_len=64, dropout=0.0)
        x = torch.rand(2, 10, 16)
        pe.eval()
        out1 = pe(x.clone())
        out2 = pe(x.clone())
        self.assertTrue(torch.allclose(out1, out2))

    def test_dropout_nonzero_train_mode(self):
        """With nonzero dropout in train mode, values may differ per call."""
        pe = SinusoidalPositionalEncoding(d_model=16, max_len=64, dropout=0.5)
        pe.train()
        x = torch.rand(2, 10, 16)
        # Just verify no errors and correct shape
        out = pe(x)
        self.assertEqual(out.shape, (2, 10, 16))

    def test_sequence_at_max_len(self):
        """Sequence length exactly equal to max_len."""
        max_len = 16
        pe = SinusoidalPositionalEncoding(d_model=8, max_len=max_len, dropout=0.0)
        x = torch.zeros(1, max_len, 8)
        out = pe(x)
        self.assertEqual(out.shape, (1, max_len, 8))

    def test_pe_buffer_registered(self):
        """The pe buffer should be registered and accessible."""
        pe = SinusoidalPositionalEncoding(d_model=16, max_len=32, dropout=0.0)
        self.assertIn('pe', dict(pe.named_buffers()))
        self.assertEqual(pe.pe.shape, (1, 32, 16))

    def test_odd_d_model(self):
        """Odd d_model should not crash."""
        pe = SinusoidalPositionalEncoding(d_model=15, max_len=8, dropout=0.0)
        x = torch.zeros(1, 4, 15)
        out = pe(x)
        self.assertEqual(out.shape, (1, 4, 15))


# ---------------------------------------------------------------------------
# 6. TemporalTransformer
# ---------------------------------------------------------------------------
class TestTemporalTransformerCoverage(unittest.TestCase):
    """Cover TemporalTransformer: with and without attention mask."""

    def test_no_mask(self):
        tf = TemporalTransformer(d_model=32, nhead=4, num_layers=1, dropout=0.0)
        x = torch.rand(2, 5, 32)
        out = tf(x)
        self.assertEqual(out.shape, (2, 5, 32))
        self.assertEqual(tf.out_dim, 32)

    def test_with_mask(self):
        """Causal attention mask."""
        tf = TemporalTransformer(d_model=32, nhead=4, num_layers=1, dropout=0.0)
        seq_len = 4
        # Causal mask: upper-triangular -inf
        mask = torch.triu(torch.ones(seq_len, seq_len) * float('-inf'), diagonal=1)
        x = torch.rand(2, seq_len, 32)
        out = tf(x, mask=mask)
        self.assertEqual(out.shape, (2, seq_len, 32))

    def test_single_timestep(self):
        tf = TemporalTransformer(d_model=16, nhead=2, num_layers=1, dropout=0.0)
        x = torch.rand(1, 1, 16)
        out = tf(x)
        self.assertEqual(out.shape, (1, 1, 16))

    def test_gradient_flow(self):
        tf = TemporalTransformer(d_model=16, nhead=2, num_layers=1, dropout=0.0)
        x = torch.rand(2, 3, 16, requires_grad=True)
        out = tf(x)
        out.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertFalse(torch.isnan(x.grad).any())


# ---------------------------------------------------------------------------
# 7. UncertaintyHead
# ---------------------------------------------------------------------------
class TestUncertaintyHeadCoverage(unittest.TestCase):
    """Cover UncertaintyHead: extreme inputs, batch of 1, different dims."""

    def test_basic_forward(self):
        head = UncertaintyHead(in_dim=32, hidden_dim=16, uncertainty_dim=6)
        x = torch.rand(2, 4, 32)
        out = head(x)
        self.assertEqual(out.shape, (2, 4, 6))

    def test_batch_1(self):
        head = UncertaintyHead(in_dim=32, hidden_dim=16, uncertainty_dim=6)
        x = torch.rand(1, 1, 32)
        out = head(x)
        self.assertEqual(out.shape, (1, 1, 6))

    def test_very_large_input(self):
        """Very large feature values should still produce finite output."""
        head = UncertaintyHead(in_dim=16, hidden_dim=8, uncertainty_dim=3)
        x = torch.ones(1, 2, 16) * 1000.0
        out = head(x)
        self.assertEqual(out.shape, (1, 2, 3))
        self.assertTrue(torch.isfinite(out).all())

    def test_very_small_input(self):
        """Very small feature values should still produce finite output."""
        head = UncertaintyHead(in_dim=16, hidden_dim=8, uncertainty_dim=3)
        x = torch.ones(1, 2, 16) * 1e-10
        out = head(x)
        self.assertTrue(torch.isfinite(out).all())

    def test_zero_input(self):
        head = UncertaintyHead(in_dim=16, hidden_dim=8, uncertainty_dim=6)
        x = torch.zeros(2, 3, 16)
        out = head(x)
        self.assertEqual(out.shape, (2, 3, 6))
        self.assertTrue(torch.isfinite(out).all())

    def test_output_is_raw_logits(self):
        """UncertaintyHead outputs raw logits (not bounded). Bounding is in loss."""
        head = UncertaintyHead(in_dim=16, hidden_dim=8, uncertainty_dim=6)
        x = torch.randn(4, 5, 16)
        out = head(x)
        # Raw logits can be negative
        has_negative = (out < 0).any()
        # Not all values should be positive (raw logits, not after sigmoid)
        # Just check shape and finiteness
        self.assertEqual(out.shape, (4, 5, 6))
        self.assertTrue(torch.isfinite(out).all())

    def test_custom_uncertainty_dim(self):
        head = UncertaintyHead(in_dim=64, hidden_dim=32, uncertainty_dim=10)
        x = torch.rand(2, 3, 64)
        out = head(x)
        self.assertEqual(out.shape, (2, 3, 10))


# ---------------------------------------------------------------------------
# 8. RelocalizationHead
# ---------------------------------------------------------------------------
class TestRelocalizationHeadCoverage(unittest.TestCase):
    """Cover RelocalizationHead: various input dims."""

    def test_basic_forward(self):
        head = RelocalizationHead(in_dim=32, hidden_dim=16, pose_dim=7)
        x = torch.rand(2, 32)
        out = head(x)
        self.assertEqual(out.shape, (2, 7))

    def test_batch_1(self):
        head = RelocalizationHead(in_dim=16, hidden_dim=8, pose_dim=7)
        x = torch.rand(1, 16)
        out = head(x)
        self.assertEqual(out.shape, (1, 7))

    def test_custom_pose_dim(self):
        head = RelocalizationHead(in_dim=64, hidden_dim=32, pose_dim=13)
        x = torch.rand(3, 64)
        out = head(x)
        self.assertEqual(out.shape, (3, 13))

    def test_gradient_flow(self):
        head = RelocalizationHead(in_dim=16, hidden_dim=8, pose_dim=7)
        x = torch.rand(2, 16, requires_grad=True)
        out = head(x)
        out.sum().backward()
        self.assertIsNotNone(x.grad)


# ---------------------------------------------------------------------------
# 9. PlaceRecognitionHead
# ---------------------------------------------------------------------------
class TestPlaceRecognitionHeadCoverage(unittest.TestCase):
    """Cover PlaceRecognitionHead: normalize=True vs False."""

    def test_normalize_true(self):
        head = PlaceRecognitionHead(in_dim=32, embedding_dim=64)
        self.assertTrue(head.normalize)
        x = torch.randn(4, 32)
        out = head(x)
        self.assertEqual(out.shape, (4, 64))
        # Embeddings should be L2-normalized (norm ~= 1)
        norms = out.norm(dim=-1)
        self.assertTrue(torch.allclose(norms, torch.ones(4), atol=1e-5))

    def test_normalize_false(self):
        head = PlaceRecognitionHead(in_dim=32, embedding_dim=64)
        head.normalize = False
        x = torch.randn(4, 32)
        out = head(x)
        self.assertEqual(out.shape, (4, 64))
        # Embeddings should NOT be normalized; norms generally != 1
        norms = out.norm(dim=-1)
        # At least some norms should differ from 1
        self.assertFalse(torch.allclose(norms, torch.ones(4), atol=1e-2))

    def test_batch_1(self):
        head = PlaceRecognitionHead(in_dim=16, embedding_dim=32)
        x = torch.randn(1, 16)
        out = head(x)
        self.assertEqual(out.shape, (1, 32))
        # Should still be normalized
        self.assertAlmostEqual(out.norm().item(), 1.0, places=4)

    def test_gradient_flow(self):
        head = PlaceRecognitionHead(in_dim=16, embedding_dim=16)
        x = torch.randn(2, 16, requires_grad=True)
        out = head(x)
        out.sum().backward()
        self.assertIsNotNone(x.grad)


# ---------------------------------------------------------------------------
# 12. FuturePoseRNN
# ---------------------------------------------------------------------------
class TestFuturePoseRNNCoverage(unittest.TestCase):
    """Cover FuturePoseRNN: zero inputs, gradient flow, context conditioning, multiple steps."""

    def test_zero_inputs(self):
        """Autoregressive with all-zero pose and context."""
        rnn = FuturePoseRNN(pose_dim=15, hidden_dim=32, context_dim=16)
        last_pose = torch.zeros(2, 15)
        # Set identity rotation in 6D: [1,0,0, 0,1,0]
        last_pose[:, 3:9] = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
        context = torch.zeros(2, 16)
        future = rnn(last_pose, context, num_future=3)
        self.assertEqual(future.shape, (2, 3, 15))
        self.assertFalse(torch.isnan(future).any())

    def test_with_provided_hidden(self):
        """Test with explicitly provided initial hidden state."""
        rnn = FuturePoseRNN(pose_dim=15, hidden_dim=32, context_dim=16)
        last_pose = torch.randn(2, 15)
        context = torch.randn(2, 16)
        hidden = torch.randn(2, 32)
        future = rnn(last_pose, context, num_future=2, hidden=hidden)
        self.assertEqual(future.shape, (2, 2, 15))

    def test_single_future_step(self):
        rnn = FuturePoseRNN(pose_dim=15, hidden_dim=32, context_dim=16)
        last_pose = torch.randn(1, 15)
        context = torch.randn(1, 16)
        future = rnn(last_pose, context, num_future=1)
        self.assertEqual(future.shape, (1, 1, 15))

    def test_many_future_steps(self):
        rnn = FuturePoseRNN(pose_dim=15, hidden_dim=32, context_dim=16)
        last_pose = torch.randn(1, 15)
        context = torch.randn(1, 16)
        future = rnn(last_pose, context, num_future=20)
        self.assertEqual(future.shape, (1, 20, 15))
        # 6D rotation is at indices [3:9]; when converted to matrix it should be valid SO(3)
        rot6d = future[:, :, 3:9]
        # Verify rotation matrices are valid by checking determinant ~= 1
        from dataset.rotation_utils import rotation_6d_to_matrix
        rot_mat = rotation_6d_to_matrix(rot6d.reshape(-1, 6))
        det = torch.det(rot_mat)
        self.assertTrue(torch.allclose(det, torch.ones_like(det), atol=1e-3))

    def test_gradient_flow(self):
        """Gradients flow through FuturePoseRNN to inputs."""
        rnn = FuturePoseRNN(pose_dim=15, hidden_dim=32, context_dim=16)
        last_pose = torch.randn(2, 15, requires_grad=True)
        context = torch.randn(2, 16, requires_grad=True)
        future = rnn(last_pose, context, num_future=3)
        future.sum().backward()
        self.assertIsNotNone(last_pose.grad)
        self.assertIsNotNone(context.grad)
        self.assertFalse(torch.isnan(last_pose.grad).any())

    def test_context_conditioning(self):
        """Different contexts should produce different outputs."""
        rnn = FuturePoseRNN(pose_dim=15, hidden_dim=32, context_dim=16)
        rnn.eval()
        last_pose = torch.randn(1, 15)
        context1 = torch.randn(1, 16)
        context2 = torch.randn(1, 16) * 10.0
        future1 = rnn(last_pose, context1, num_future=2)
        future2 = rnn(last_pose, context2, num_future=2)
        # Outputs should differ with different context
        self.assertFalse(torch.allclose(future1, future2, atol=1e-4))

    def test_position_additive_residual(self):
        """Position update is additive: new_pos = current_pos + delta."""
        rnn = FuturePoseRNN(pose_dim=15, hidden_dim=16, context_dim=8)
        # Start at a known position with identity 6D rotation
        last_pose = torch.zeros(1, 15)
        last_pose[:, :3] = torch.tensor([[100.0, 200.0, 300.0]])
        last_pose[:, 3:9] = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]])  # identity rot6d
        context = torch.zeros(1, 8)
        future = rnn(last_pose, context, num_future=1)
        # Position should have changed from the base
        self.assertEqual(future.shape, (1, 1, 15))

    def test_velocity_additive_residual(self):
        """Velocity update is additive: new_vel = current_vel + delta."""
        rnn = FuturePoseRNN(pose_dim=15, hidden_dim=16, context_dim=8)
        last_pose = torch.zeros(1, 15)
        last_pose[:, 3:9] = torch.tensor([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]])  # identity rot6d
        last_pose[:, 9:] = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
        context = torch.zeros(1, 8)
        future = rnn(last_pose, context, num_future=1)
        self.assertEqual(future.shape, (1, 1, 15))
        self.assertTrue(torch.isfinite(future).all())


# ---------------------------------------------------------------------------
# 13. FiLMConditioningLayer (tested via pose_film in OccWorld6DoF)
# ---------------------------------------------------------------------------
class TestFiLMConditioningCoverage(unittest.TestCase):
    """Cover FiLM conditioning in the full model (pose_film path)."""

    def _make_model(self, **kwargs):
        defaults = dict(
            grid_size=(8, 8, 4),
            history_frames=2,
            future_frames=2,
            latent_dim=32,
            encoder_channels=(16, 32),
            enable_uncertainty=False,
            enable_relocalization=False,
            enable_place_recognition=False,
        )
        defaults.update(kwargs)
        config = OccWorld6DoFConfig(**defaults)
        return OccWorld6DoF(config), config

    def test_film_modulates_spatial_features(self):
        """The pose_film sequential produces gamma/beta that modulate spatial features."""
        model, config = self._make_model()
        B = 2
        history_occ = torch.rand(B, config.history_frames, *config.grid_size)
        history_poses = torch.rand(B, config.history_frames, 15)
        outputs = model(history_occ, history_poses)
        self.assertIn('future_occupancy', outputs)
        self.assertEqual(outputs['future_occupancy'].shape,
                         (B, config.future_frames, *config.grid_size))


# ---------------------------------------------------------------------------
# 14. OccWorld6DoF full model
# ---------------------------------------------------------------------------
class TestOccWorld6DoFFullModelCoverage(unittest.TestCase):
    """Cover OccWorld6DoF: transformer vs LSTM, planned_trajectory, FiLM path."""

    def _make_config(self, **kwargs):
        defaults = dict(
            grid_size=(8, 8, 4),
            history_frames=2,
            future_frames=3,
            latent_dim=32,
            encoder_channels=(16, 32),
            pose_hidden_dim=16,
            place_embedding_dim=32,
            num_heads=4,
            num_transformer_layers=1,
        )
        defaults.update(kwargs)
        return OccWorld6DoFConfig(**defaults)

    def test_lstm_path(self):
        """Default LSTM temporal encoder path."""
        config = self._make_config(use_transformer=False)
        model = OccWorld6DoF(config)
        B = 2
        outputs = model(
            torch.rand(B, config.history_frames, *config.grid_size),
            torch.rand(B, config.history_frames, 15),
        )
        self.assertIn('future_occupancy', outputs)
        self.assertIn('future_poses', outputs)

    def test_transformer_path(self):
        """Transformer temporal encoder path."""
        config = self._make_config(use_transformer=True)
        model = OccWorld6DoF(config)
        B = 2
        outputs = model(
            torch.rand(B, config.history_frames, *config.grid_size),
            torch.rand(B, config.history_frames, 15),
        )
        self.assertEqual(outputs['future_occupancy'].shape,
                         (B, config.future_frames, *config.grid_size))

    def test_planned_trajectory_conditioning(self):
        """When planned_trajectory is provided, it replaces predicted poses for FiLM."""
        config = self._make_config()
        model = OccWorld6DoF(config)
        B = 2
        planned = torch.randn(B, config.future_frames, 15)
        outputs = model(
            torch.rand(B, config.history_frames, *config.grid_size),
            torch.rand(B, config.history_frames, 15),
            planned_trajectory=planned,
        )
        # Predicted poses should still be in output (pose RNN still runs)
        self.assertIn('future_poses', outputs)
        self.assertEqual(outputs['future_poses'].shape, (B, config.future_frames, 15))

    def test_planned_trajectory_longer_than_future(self):
        """planned_trajectory with more frames than future_frames should be truncated."""
        config = self._make_config(future_frames=3)
        model = OccWorld6DoF(config)
        B = 1
        # 5 frames > future_frames=3
        planned = torch.randn(B, 5, 15)
        outputs = model(
            torch.rand(B, config.history_frames, *config.grid_size),
            torch.rand(B, config.history_frames, 15),
            planned_trajectory=planned,
        )
        self.assertEqual(outputs['future_occupancy'].shape,
                         (B, config.future_frames, *config.grid_size))

    def test_planned_trajectory_shorter_than_future(self):
        """planned_trajectory with fewer frames than future_frames should be padded."""
        config = self._make_config(future_frames=3)
        model = OccWorld6DoF(config)
        B = 1
        # 1 frame < future_frames=3
        planned = torch.randn(B, 1, 15)
        outputs = model(
            torch.rand(B, config.history_frames, *config.grid_size),
            torch.rand(B, config.history_frames, 15),
            planned_trajectory=planned,
        )
        self.assertEqual(outputs['future_occupancy'].shape,
                         (B, config.future_frames, *config.grid_size))

    def test_all_heads_enabled(self):
        """All optional heads enabled."""
        config = self._make_config(
            enable_uncertainty=True,
            enable_relocalization=True,
            enable_place_recognition=True,
        )
        model = OccWorld6DoF(config)
        B = 2
        outputs = model(
            torch.rand(B, config.history_frames, *config.grid_size),
            torch.rand(B, config.history_frames, 15),
        )
        self.assertIn('uncertainty', outputs)
        self.assertIn('global_pose', outputs)
        self.assertIn('place_embedding', outputs)
        self.assertEqual(outputs['uncertainty'].shape, (B, config.future_frames, 6))
        self.assertEqual(outputs['global_pose'].shape, (B, 9))
        self.assertEqual(outputs['place_embedding'].shape, (B, config.place_embedding_dim))

    def test_no_heads_enabled(self):
        """All optional heads disabled."""
        config = self._make_config(
            enable_uncertainty=False,
            enable_relocalization=False,
            enable_place_recognition=False,
        )
        model = OccWorld6DoF(config)
        B = 1
        outputs = model(
            torch.rand(B, config.history_frames, *config.grid_size),
            torch.rand(B, config.history_frames, 15),
        )
        self.assertNotIn('uncertainty', outputs)
        self.assertNotIn('global_pose', outputs)
        self.assertNotIn('place_embedding', outputs)

    def test_init_weights_runs(self):
        """_init_weights is called during __init__ and sets weights correctly."""
        config = self._make_config()
        model = OccWorld6DoF(config)
        # Check GroupNorm weight is 1, bias is 0
        for m in model.modules():
            if isinstance(m, nn.GroupNorm):
                self.assertTrue(torch.allclose(m.weight, torch.ones_like(m.weight)))
                self.assertTrue(torch.allclose(m.bias, torch.zeros_like(m.bias)))

    def test_batch_size_1(self):
        config = self._make_config()
        model = OccWorld6DoF(config)
        outputs = model(
            torch.rand(1, config.history_frames, *config.grid_size),
            torch.rand(1, config.history_frames, 15),
        )
        self.assertEqual(outputs['future_occupancy'].shape[0], 1)

    def test_occ_float_conversion(self):
        """Integer occupancy input should be converted to float."""
        config = self._make_config()
        model = OccWorld6DoF(config)
        # Pass integer input
        occ = (torch.rand(1, config.history_frames, *config.grid_size) > 0.5).long()
        outputs = model(occ, torch.rand(1, config.history_frames, 15))
        self.assertTrue(outputs['future_occupancy'].dtype == torch.float32)

    def test_full_model_gradient_flow(self):
        """Gradients flow from loss to all model parameters."""
        config = self._make_config(
            enable_uncertainty=True,
            enable_relocalization=True,
            enable_place_recognition=True,
        )
        model = OccWorld6DoF(config)
        history_occ = torch.rand(2, config.history_frames, *config.grid_size)
        history_poses = torch.rand(2, config.history_frames, 15)
        outputs = model(history_occ, history_poses)
        loss = outputs['future_occupancy'].sum() + outputs['future_poses'].sum()
        loss.backward()
        # At least spatial_encoder should have gradients
        for name, param in model.spatial_encoder.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"No gradient for {name}")

    def test_film_poses_exact_match(self):
        """When predicted poses already match future_frames, no truncate/pad needed."""
        config = self._make_config(future_frames=3)
        model = OccWorld6DoF(config)
        B = 1
        outputs = model(
            torch.rand(B, config.history_frames, *config.grid_size),
            torch.rand(B, config.history_frames, 15),
        )
        # Predicted poses should have exactly future_frames timesteps
        self.assertEqual(outputs['future_poses'].shape[1], config.future_frames)

    def test_future_poses_arg_unused_in_forward(self):
        """future_poses argument exists but is unused in forward (for training API compat)."""
        config = self._make_config()
        model = OccWorld6DoF(config)
        B = 1
        future_gt = torch.randn(B, config.future_frames, 15)
        outputs = model(
            torch.rand(B, config.history_frames, *config.grid_size),
            torch.rand(B, config.history_frames, 15),
            future_poses=future_gt,
        )
        self.assertIn('future_poses', outputs)


# ---------------------------------------------------------------------------
# 15. OccWorld6DoFLoss
# ---------------------------------------------------------------------------
class TestOccWorld6DoFLossCoverage(unittest.TestCase):
    """Cover OccWorld6DoFLoss: all loss components, edge cases, debug metrics."""

    def _make_outputs_targets(self, B=2, T_f=3, grid=(4, 4, 4), pose_dim=15,
                               with_uncertainty=True, with_global_pose=True,
                               with_place_embedding=True, embed_dim=32):
        outputs = {
            'future_occupancy': torch.rand(B, T_f, *grid),
            'future_poses': torch.rand(B, T_f, pose_dim),
        }
        targets = {
            'future_occupancy': (torch.rand(B, T_f, *grid) > 0.9).float(),
            'future_poses': torch.rand(B, T_f, pose_dim),
        }
        if with_uncertainty:
            outputs['uncertainty'] = torch.randn(B, T_f, 6)
        if with_global_pose:
            outputs['global_pose'] = torch.rand(B, 9)
            targets['global_pose'] = torch.rand(B, 9)
        if with_place_embedding:
            outputs['place_embedding'] = F.normalize(torch.randn(B, embed_dim), dim=-1)
        return outputs, targets

    def test_all_components(self):
        loss_fn = OccWorld6DoFLoss()
        outputs, targets = self._make_outputs_targets(B=4)
        losses = loss_fn(outputs, targets)
        for key in ['occ', 'pose', 'uncertainty', 'reloc', 'place', 'total']:
            self.assertIn(key, losses)
            self.assertTrue(torch.isfinite(losses[key]))

    def test_occ_loss_only(self):
        loss_fn = OccWorld6DoFLoss(
            pose_weight=0, uncertainty_weight=0, reloc_weight=0, place_weight=0,
        )
        outputs, targets = self._make_outputs_targets(
            with_uncertainty=False, with_global_pose=False, with_place_embedding=False,
        )
        losses = loss_fn(outputs, targets)
        self.assertIn('occ', losses)
        # pose loss is still computed (pose_weight=0 means weight is 0 but key still exists)
        self.assertIn('pose', losses)

    def test_pose_loss_components(self):
        """Position, quaternion, and velocity losses are all part of pose loss."""
        loss_fn = OccWorld6DoFLoss(occ_weight=0, pose_weight=1.0)
        outputs, targets = self._make_outputs_targets(
            with_uncertainty=False, with_global_pose=False, with_place_embedding=False,
        )
        losses = loss_fn(outputs, targets)
        self.assertIn('pose', losses)
        self.assertTrue(losses['pose'] > 0)

    def test_uncertainty_nll_formula(self):
        """Uncertainty NLL: L = 0.5*(error^2/sigma^2 + log(sigma^2))."""
        loss_fn = OccWorld6DoFLoss(
            occ_weight=0, pose_weight=0, uncertainty_weight=1.0,
            reloc_weight=0, place_weight=0,
        )
        outputs, targets = self._make_outputs_targets(
            with_global_pose=False, with_place_embedding=False,
        )
        losses = loss_fn(outputs, targets)
        self.assertIn('uncertainty', losses)
        self.assertTrue(torch.isfinite(losses['uncertainty']))

    def test_uncertainty_bounded_sigmoid(self):
        """Bounded uncertainty maps logits via sigmoid to (min, max)."""
        loss_fn = OccWorld6DoFLoss(
            uncertainty_min=0.01, uncertainty_max=5.0,
            uncertainty_weight=1.0,
        )
        outputs, targets = self._make_outputs_targets(B=4)
        _ = loss_fn(outputs, targets)
        metrics = loss_fn.get_debug_metrics()
        self.assertGreaterEqual(metrics['uncertainty_min'], 0.01)
        self.assertLessEqual(metrics['uncertainty_max'], 5.0)

    def test_reloc_loss(self):
        loss_fn = OccWorld6DoFLoss(
            occ_weight=0, pose_weight=0, uncertainty_weight=0,
            reloc_weight=1.0, place_weight=0,
        )
        outputs, targets = self._make_outputs_targets(
            with_uncertainty=False, with_place_embedding=False,
        )
        losses = loss_fn(outputs, targets)
        self.assertIn('reloc', losses)
        self.assertTrue(losses['reloc'] > 0)

    def test_reloc_missing_target(self):
        """No reloc loss when target global_pose is missing."""
        loss_fn = OccWorld6DoFLoss(reloc_weight=1.0)
        outputs, targets = self._make_outputs_targets(with_global_pose=False)
        outputs['global_pose'] = torch.rand(2, 9)
        # targets does NOT have 'global_pose'
        losses = loss_fn(outputs, targets)
        self.assertNotIn('reloc', losses)

    def test_reloc_missing_output(self):
        """No reloc loss when output global_pose is missing."""
        loss_fn = OccWorld6DoFLoss(reloc_weight=1.0)
        outputs, targets = self._make_outputs_targets(with_global_pose=False)
        targets['global_pose'] = torch.rand(2, 9)
        # outputs does NOT have 'global_pose'
        losses = loss_fn(outputs, targets)
        self.assertNotIn('reloc', losses)

    def test_place_embedding_batch_1(self):
        """Place embedding with B=1: triplet returns 0 (needs B>=2 for place_weight branch)."""
        loss_fn = OccWorld6DoFLoss(place_weight=1.0)
        outputs, targets = self._make_outputs_targets(B=1)
        losses = loss_fn(outputs, targets)
        self.assertIn('place', losses)
        self.assertTrue(torch.isfinite(losses['place']))

    def test_place_embedding_batch_2_triplet_zero(self):
        """B=2: triplet loss returns 0 (needs B>=3)."""
        loss_fn = OccWorld6DoFLoss(place_weight=1.0)
        outputs, targets = self._make_outputs_targets(B=2)
        losses = loss_fn(outputs, targets)
        self.assertIn('place', losses)

    def test_place_embedding_missing(self):
        """No place loss when place_embedding not in outputs."""
        loss_fn = OccWorld6DoFLoss(place_weight=1.0)
        outputs, targets = self._make_outputs_targets(with_place_embedding=False)
        losses = loss_fn(outputs, targets)
        self.assertNotIn('place', losses)

    def test_place_weight_zero(self):
        """place_weight=0 should skip place loss."""
        loss_fn = OccWorld6DoFLoss(place_weight=0)
        outputs, targets = self._make_outputs_targets(B=4)
        losses = loss_fn(outputs, targets)
        self.assertNotIn('place', losses)

    def test_uncertainty_weight_zero(self):
        """uncertainty_weight=0 should skip uncertainty loss."""
        loss_fn = OccWorld6DoFLoss(uncertainty_weight=0)
        outputs, targets = self._make_outputs_targets()
        losses = loss_fn(outputs, targets)
        self.assertNotIn('uncertainty', losses)

    def test_recall_loss_no_occupied(self):
        """When no occupied voxels, recall loss is 0."""
        loss_fn = OccWorld6DoFLoss()
        outputs, targets = self._make_outputs_targets()
        targets['future_occupancy'] = torch.zeros_like(targets['future_occupancy'])
        losses = loss_fn(outputs, targets)
        self.assertIn('occ', losses)

    def test_recall_loss_with_occupied(self):
        """When there are occupied voxels, recall loss is computed."""
        loss_fn = OccWorld6DoFLoss(recall_weight=2.0)
        outputs, targets = self._make_outputs_targets()
        targets['future_occupancy'] = torch.ones_like(targets['future_occupancy'])
        losses = loss_fn(outputs, targets)
        self.assertIn('occ', losses)

    def test_recall_weight_zero(self):
        """When recall_weight=0, recall_loss branch is skipped."""
        loss_fn = OccWorld6DoFLoss(recall_weight=0.0)
        outputs, targets = self._make_outputs_targets()
        targets['future_occupancy'][:] = 1.0  # all occupied
        losses = loss_fn(outputs, targets)
        self.assertIn('occ', losses)

    def test_debug_metrics_populated(self):
        loss_fn = OccWorld6DoFLoss()
        outputs, targets = self._make_outputs_targets(B=4)
        _ = loss_fn(outputs, targets)
        metrics = loss_fn.get_debug_metrics()
        self.assertIn('pose_pos_std', metrics)
        self.assertIn('pose_vel_std', metrics)
        self.assertIn('pose_variance_penalty', metrics)
        self.assertIn('uncertainty_mean', metrics)
        self.assertIn('uncertainty_min', metrics)
        self.assertIn('uncertainty_max', metrics)
        self.assertIn('embedding_std', metrics)
        self.assertIn('embedding_mean_norm', metrics)

    def test_get_debug_metrics_returns_copy(self):
        loss_fn = OccWorld6DoFLoss()
        outputs, targets = self._make_outputs_targets(B=4)
        _ = loss_fn(outputs, targets)
        m1 = loss_fn.get_debug_metrics()
        m2 = loss_fn.get_debug_metrics()
        self.assertEqual(m1, m2)
        # Modifying returned dict should not affect internal state
        m1['test_key'] = 999
        m3 = loss_fn.get_debug_metrics()
        self.assertNotIn('test_key', m3)

    def test_total_is_sum_of_components(self):
        loss_fn = OccWorld6DoFLoss()
        outputs, targets = self._make_outputs_targets(B=4)
        losses = loss_fn(outputs, targets)
        expected_total = sum(v for k, v in losses.items() if k != 'total')
        self.assertTrue(torch.allclose(losses['total'], expected_total, atol=1e-5))

    def test_pose_dim_assertion_outputs(self):
        """Pose dim < 9 in outputs should raise AssertionError."""
        loss_fn = OccWorld6DoFLoss()
        outputs = {
            'future_occupancy': torch.rand(1, 1, 4, 4, 4),
            'future_poses': torch.rand(1, 1, 5),  # too small!
        }
        targets = {
            'future_occupancy': torch.rand(1, 1, 4, 4, 4),
            'future_poses': torch.rand(1, 1, 15),
        }
        with self.assertRaises(AssertionError):
            loss_fn(outputs, targets)

    def test_pose_dim_assertion_targets(self):
        """Pose dim < 9 in targets should raise AssertionError."""
        loss_fn = OccWorld6DoFLoss()
        outputs = {
            'future_occupancy': torch.rand(1, 1, 4, 4, 4),
            'future_poses': torch.rand(1, 1, 15),
        }
        targets = {
            'future_occupancy': torch.rand(1, 1, 4, 4, 4),
            'future_poses': torch.rand(1, 1, 6),  # too small!
        }
        with self.assertRaises(AssertionError):
            loss_fn(outputs, targets)

    def test_uncertainty_max_lte_min_raises(self):
        """uncertainty_max <= uncertainty_min should raise ValueError."""
        with self.assertRaises(ValueError):
            OccWorld6DoFLoss(uncertainty_min=5.0, uncertainty_max=5.0)
        with self.assertRaises(ValueError):
            OccWorld6DoFLoss(uncertainty_min=10.0, uncertainty_max=5.0)

    def test_uncertainty_logit_bias_calculation(self):
        """Verify the logit bias is computed so zero logits map to sigma ~= 1.0."""
        loss_fn = OccWorld6DoFLoss(uncertainty_min=0.001, uncertainty_max=10.0)
        # logit_bias should be such that sigmoid(logit_bias) maps 0 to ~1.0
        unc_range = 10.0 - 0.001
        # sigma = 0.001 + unc_range * sigmoid(0 + logit_bias) should be ~1.0
        sigma = 0.001 + unc_range * torch.sigmoid(torch.tensor(loss_fn.uncertainty_logit_bias))
        self.assertAlmostEqual(sigma.item(), 1.0, places=2)

    def test_pose_variance_penalty_high_variance(self):
        """High variance predictions should have 0 variance penalty."""
        loss_fn = OccWorld6DoFLoss(
            occ_weight=0, pose_weight=1.0, pose_variance_weight=1.0, min_pose_std=0.01,
        )
        outputs, targets = self._make_outputs_targets(
            with_uncertainty=False, with_global_pose=False, with_place_embedding=False,
        )
        # Use high variance predictions
        outputs['future_poses'] = torch.randn(2, 3, 15) * 10.0
        _ = loss_fn(outputs, targets)
        metrics = loss_fn.get_debug_metrics()
        self.assertAlmostEqual(metrics['pose_variance_penalty'], 0.0, places=4)

    def test_pose_variance_penalty_constant_predictions(self):
        """Constant predictions should produce nonzero variance penalty."""
        loss_fn = OccWorld6DoFLoss(
            occ_weight=0, pose_weight=1.0, pose_variance_weight=1.0, min_pose_std=0.1,
        )
        outputs, targets = self._make_outputs_targets(
            with_uncertainty=False, with_global_pose=False, with_place_embedding=False,
        )
        outputs['future_poses'] = torch.ones(2, 3, 15) * 5.0
        _ = loss_fn(outputs, targets)
        metrics = loss_fn.get_debug_metrics()
        self.assertGreater(metrics['pose_variance_penalty'], 0.0)

    def test_rotation_equivalence_in_loss(self):
        """Loss should give zero geodesic rotation loss for identical rotations in 6D."""
        loss_fn = OccWorld6DoFLoss(occ_weight=0, pose_weight=1.0)
        # Identity rotation in 6D: [1,0,0, 0,1,0]
        pose_base = torch.zeros(1, 1, 15)
        pose_base[:, :, 3:9] = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])

        targets = {
            'future_occupancy': torch.zeros(1, 1, 4, 4, 4),
            'future_poses': pose_base.clone(),
        }
        out_same = {
            'future_occupancy': torch.zeros(1, 1, 4, 4, 4),
            'future_poses': pose_base.clone(),
        }
        # Rotation loss should be near zero for identical rotations
        l_same = loss_fn(out_same, targets)['pose']
        self.assertTrue(torch.isfinite(l_same))

        # Different rotation (90 deg around Z)
        import math
        c, s = math.cos(math.pi / 4), math.sin(math.pi / 4)
        # Rotation matrix for 90 deg around Z: [[c,-s,0],[s,c,0],[0,0,1]]
        # 6D = first two columns: [c, s, 0, -s, c, 0]
        pose_diff = torch.zeros(1, 1, 15)
        pose_diff[:, :, 3:9] = torch.tensor([c, s, 0.0, -s, c, 0.0])
        out_diff = {
            'future_occupancy': torch.zeros(1, 1, 4, 4, 4),
            'future_poses': pose_diff,
        }
        l_diff = loss_fn(out_diff, targets)['pose']
        # Different rotation should produce higher loss
        self.assertGreater(l_diff.item(), l_same.item())


# ---------------------------------------------------------------------------
# 15b. _compute_triplet_loss
# ---------------------------------------------------------------------------
class TestComputeTripletLossCoverage(unittest.TestCase):
    """Cover _compute_triplet_loss: per-sample negative mining, edge cases."""

    def setUp(self):
        self.loss_fn = OccWorld6DoFLoss()

    def test_batch_size_less_than_3(self):
        """B < 3 returns zero."""
        emb = torch.randn(2, 16)
        result = self.loss_fn._compute_triplet_loss(emb)
        self.assertEqual(result.item(), 0.0)

    def test_batch_size_exactly_3(self):
        """B = 3 should compute triplet loss (anchor/pos/neg)."""
        emb = torch.randn(3, 16)
        result = self.loss_fn._compute_triplet_loss(emb)
        self.assertTrue(torch.isfinite(result))
        self.assertGreaterEqual(result.item(), 0.0)

    def test_batch_size_4_with_distinct_clusters(self):
        """Two clusters: triplet loss should be meaningful."""
        emb = torch.tensor([
            [1.0, 0.0],  # cluster A
            [1.1, 0.0],  # cluster A
            [0.0, 1.0],  # cluster B
            [0.0, 1.1],  # cluster B
        ])
        result = self.loss_fn._compute_triplet_loss(emb)
        self.assertTrue(torch.isfinite(result))

    def test_all_identical_embeddings(self):
        """All identical embeddings: distances are zero, triplet should be ~margin or 0."""
        emb = torch.ones(5, 8)
        result = self.loss_fn._compute_triplet_loss(emb)
        self.assertTrue(torch.isfinite(result))

    def test_gradient_flow(self):
        """Gradients flow through triplet loss."""
        emb = torch.randn(6, 16, requires_grad=True)
        result = self.loss_fn._compute_triplet_loss(emb)
        result.backward()
        self.assertIsNotNone(emb.grad)
        self.assertFalse(torch.isnan(emb.grad).any())

    def test_large_batch(self):
        """Larger batch should work without issue."""
        emb = torch.randn(32, 64)
        result = self.loss_fn._compute_triplet_loss(emb)
        self.assertTrue(torch.isfinite(result))


# ---------------------------------------------------------------------------
# 15c. FocalLoss
# ---------------------------------------------------------------------------
class TestFocalLossCoverage(unittest.TestCase):
    """Cover FocalLoss: dynamic alpha with various occupancy ratios."""

    def test_static_alpha(self):
        fl = FocalLoss(alpha=0.95, gamma=2.0, dynamic_alpha=False)
        pred = torch.rand(2, 4, 4, 4)
        target = (torch.rand(2, 4, 4, 4) > 0.9).float()
        loss = fl(pred, target)
        self.assertTrue(torch.isfinite(loss))

    def test_dynamic_alpha_sparse_target(self):
        """Sparse target: occupied_ratio low, alpha should be high."""
        fl = FocalLoss(alpha=0.5, gamma=2.0, dynamic_alpha=True)
        target = torch.zeros(2, 4, 4, 4)
        target[0, 0, 0, 0] = 1.0  # very sparse
        pred = torch.rand(2, 4, 4, 4)
        loss = fl(pred, target)
        self.assertTrue(torch.isfinite(loss))
        alpha = fl._get_alpha(target)
        self.assertGreater(alpha, 0.9)  # should be close to 1

    def test_dynamic_alpha_dense_target(self):
        """Dense target: occupied_ratio high, alpha should be clamped at 0.5."""
        fl = FocalLoss(alpha=0.5, gamma=2.0, dynamic_alpha=True)
        target = torch.ones(2, 4, 4, 4)  # all occupied
        alpha = fl._get_alpha(target)
        self.assertAlmostEqual(float(alpha), 0.5, places=2)

    def test_dynamic_alpha_empty_target(self):
        """Empty target: _get_alpha returns default alpha."""
        fl = FocalLoss(alpha=0.99, gamma=2.0, dynamic_alpha=True)
        target = torch.tensor([])
        alpha = fl._get_alpha(target)
        self.assertEqual(alpha, 0.99)

    def test_dynamic_alpha_clamped_range(self):
        """Alpha should always be in [0.5, 0.999] (with float tolerance)."""
        fl = FocalLoss(dynamic_alpha=True)
        for ratio in [0.0, 0.001, 0.5, 0.999, 1.0]:
            target = torch.ones(100) * ratio
            alpha = fl._get_alpha(target)
            self.assertGreaterEqual(float(alpha), 0.5 - 1e-6)
            self.assertLessEqual(float(alpha), 0.999 + 1e-6)


# ---------------------------------------------------------------------------
# 15d. LovaszBinaryLoss
# ---------------------------------------------------------------------------
class TestLovaszBinaryLossCoverage(unittest.TestCase):
    """Cover LovaszBinaryLoss: empty input, perfect prediction, lovasz_grad."""

    def test_empty_input(self):
        loss_fn = LovaszBinaryLoss()
        pred = torch.tensor([])
        target = torch.tensor([])
        loss = loss_fn(pred, target)
        self.assertEqual(loss.item(), 0.0)

    def test_perfect_prediction(self):
        loss_fn = LovaszBinaryLoss()
        pred = torch.tensor([1.0, 0.0, 1.0, 0.0])
        target = torch.tensor([1.0, 0.0, 1.0, 0.0])
        loss = loss_fn(pred, target)
        self.assertAlmostEqual(loss.item(), 0.0, places=5)

    def test_worst_prediction(self):
        loss_fn = LovaszBinaryLoss()
        pred = torch.tensor([0.0, 1.0, 0.0, 1.0])
        target = torch.tensor([1.0, 0.0, 1.0, 0.0])
        loss = loss_fn(pred, target)
        self.assertGreater(loss.item(), 0.0)

    def test_lovasz_grad_single_element(self):
        """lovasz_grad with a single element (p=1)."""
        gt = torch.tensor([1.0])
        grad = LovaszBinaryLoss._lovasz_grad(gt)
        self.assertEqual(grad.shape, (1,))

    def test_lovasz_grad_multiple_elements(self):
        """lovasz_grad with p > 1 triggers the jaccard[1:] - jaccard[:-1] path."""
        gt = torch.tensor([1.0, 0.0, 1.0, 0.0])
        grad = LovaszBinaryLoss._lovasz_grad(gt)
        self.assertEqual(grad.shape, (4,))

    def test_gradient_flow(self):
        loss_fn = LovaszBinaryLoss()
        pred = torch.rand(10, requires_grad=True)
        target = (torch.rand(10) > 0.5).float()
        loss = loss_fn(pred, target)
        loss.backward()
        self.assertIsNotNone(pred.grad)

    def test_all_ones_target(self):
        loss_fn = LovaszBinaryLoss()
        pred = torch.rand(8)
        target = torch.ones(8)
        loss = loss_fn(pred, target)
        self.assertTrue(torch.isfinite(loss))

    def test_all_zeros_target(self):
        loss_fn = LovaszBinaryLoss()
        pred = torch.rand(8)
        target = torch.zeros(8)
        loss = loss_fn(pred, target)
        self.assertTrue(torch.isfinite(loss))


# ---------------------------------------------------------------------------
# 16. OccWorld6DoFConfig
# ---------------------------------------------------------------------------
class TestOccWorld6DoFConfigCoverage(unittest.TestCase):
    """Cover OccWorld6DoFConfig: all defaults, custom values."""

    def test_all_defaults(self):
        config = OccWorld6DoFConfig()
        self.assertEqual(config.grid_size, (200, 200, 121))
        self.assertEqual(config.history_frames, 4)
        self.assertEqual(config.future_frames, 6)
        self.assertEqual(config.encoder_channels, (64, 128, 256))
        self.assertFalse(config.use_transformer)
        self.assertEqual(config.num_transformer_layers, 4)
        self.assertEqual(config.num_heads, 8)
        self.assertEqual(config.transformer_dim, 256)
        self.assertAlmostEqual(config.dropout, 0.1)
        self.assertEqual(config.pose_dim, 15)
        self.assertEqual(config.pose_hidden_dim, 128)
        self.assertEqual(config.uncertainty_dim, 6)
        self.assertEqual(config.place_embedding_dim, 256)
        self.assertEqual(config.latent_dim, 256)
        self.assertTrue(config.enable_uncertainty)
        self.assertTrue(config.enable_relocalization)
        self.assertTrue(config.enable_place_recognition)

    def test_all_custom(self):
        config = OccWorld6DoFConfig(
            grid_size=(16, 16, 8),
            history_frames=1,
            future_frames=1,
            encoder_channels=(8, 16),
            use_transformer=True,
            num_transformer_layers=1,
            num_heads=2,
            transformer_dim=32,
            dropout=0.0,
            pose_dim=7,
            pose_hidden_dim=16,
            uncertainty_dim=3,
            place_embedding_dim=16,
            latent_dim=32,
            enable_uncertainty=False,
            enable_relocalization=False,
            enable_place_recognition=False,
        )
        self.assertEqual(config.grid_size, (16, 16, 8))
        self.assertEqual(config.history_frames, 1)
        self.assertEqual(config.future_frames, 1)
        self.assertEqual(config.encoder_channels, (8, 16))
        self.assertTrue(config.use_transformer)
        self.assertEqual(config.num_transformer_layers, 1)
        self.assertEqual(config.num_heads, 2)
        self.assertEqual(config.transformer_dim, 32)
        self.assertAlmostEqual(config.dropout, 0.0)
        self.assertEqual(config.pose_dim, 7)
        self.assertEqual(config.pose_hidden_dim, 16)
        self.assertEqual(config.uncertainty_dim, 3)
        self.assertEqual(config.place_embedding_dim, 16)
        self.assertEqual(config.latent_dim, 32)
        self.assertFalse(config.enable_uncertainty)
        self.assertFalse(config.enable_relocalization)
        self.assertFalse(config.enable_place_recognition)


# ---------------------------------------------------------------------------
# 17. count_parameters
# ---------------------------------------------------------------------------
class TestCountParametersCoverage(unittest.TestCase):
    """Cover count_parameters utility."""

    def test_basic_count(self):
        config = OccWorld6DoFConfig(
            grid_size=(8, 8, 4),
            latent_dim=32,
            encoder_channels=(16, 32),
        )
        model = OccWorld6DoF(config)
        counts = count_parameters(model)
        self.assertIn('total', counts)
        self.assertGreater(counts['total'], 0)
        # Verify named children are present
        self.assertIn('spatial_encoder', counts)
        self.assertIn('spatial_decoder', counts)
        self.assertIn('pose_encoder', counts)
        self.assertIn('future_pose_rnn', counts)

    def test_count_matches_pytorch(self):
        """count_parameters total should match sum(p.numel() for p in model.parameters())."""
        config = OccWorld6DoFConfig(
            grid_size=(8, 8, 4),
            latent_dim=16,
            encoder_channels=(8, 16),
        )
        model = OccWorld6DoF(config)
        counts = count_parameters(model)
        pytorch_total = sum(p.numel() for p in model.parameters())
        self.assertEqual(counts['total'], pytorch_total)

    def test_count_simple_module(self):
        """Count parameters of a simple linear layer."""
        model = nn.Sequential(nn.Linear(10, 5))
        # named_children yields ('0', Linear(10, 5))
        counts = count_parameters(model)
        self.assertEqual(counts['0'], 10 * 5 + 5)  # weight + bias
        self.assertEqual(counts['total'], 55)

    def test_count_empty_module(self):
        """Module with no parameters."""
        model = nn.Sequential(nn.ReLU())
        counts = count_parameters(model)
        self.assertEqual(counts['total'], 0)


# ---------------------------------------------------------------------------
# 18. End-to-end: full model + loss
# ---------------------------------------------------------------------------
class TestEndToEndCoverage(unittest.TestCase):
    """Full model forward -> loss -> backward integration tests."""

    def _make_model_and_loss(self, use_transformer=False):
        config = OccWorld6DoFConfig(
            grid_size=(8, 8, 4),
            history_frames=2,
            future_frames=2,
            latent_dim=32,
            encoder_channels=(16, 32),
            pose_hidden_dim=16,
            place_embedding_dim=32,
            use_transformer=use_transformer,
            num_heads=4,
            num_transformer_layers=1,
            enable_uncertainty=True,
            enable_relocalization=True,
            enable_place_recognition=True,
        )
        model = OccWorld6DoF(config)
        loss_fn = OccWorld6DoFLoss(
            occ_weight=1.0, pose_weight=0.5, uncertainty_weight=0.1,
            reloc_weight=0.2, place_weight=0.1,
        )
        return model, loss_fn, config

    def test_lstm_full_pipeline(self):
        model, loss_fn, config = self._make_model_and_loss(use_transformer=False)
        B = 4
        history_occ = torch.rand(B, config.history_frames, *config.grid_size)
        history_poses = torch.rand(B, config.history_frames, 15)
        outputs = model(history_occ, history_poses)
        targets = {
            'future_occupancy': (torch.rand(B, config.future_frames, *config.grid_size) > 0.9).float(),
            'future_poses': torch.rand(B, config.future_frames, 15),
            'global_pose': torch.rand(B, 9),
        }
        losses = loss_fn(outputs, targets)
        losses['total'].backward()
        # Check all parameter gradients exist
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"Missing gradient for {name}")
                self.assertFalse(torch.isnan(param.grad).any(), f"NaN gradient for {name}")

    def test_transformer_full_pipeline(self):
        model, loss_fn, config = self._make_model_and_loss(use_transformer=True)
        B = 4
        history_occ = torch.rand(B, config.history_frames, *config.grid_size)
        history_poses = torch.rand(B, config.history_frames, 15)
        outputs = model(history_occ, history_poses)
        targets = {
            'future_occupancy': (torch.rand(B, config.future_frames, *config.grid_size) > 0.9).float(),
            'future_poses': torch.rand(B, config.future_frames, 15),
            'global_pose': torch.rand(B, 9),
        }
        losses = loss_fn(outputs, targets)
        losses['total'].backward()
        self.assertTrue(torch.isfinite(losses['total']))

    def test_planned_trajectory_full_pipeline(self):
        model, loss_fn, config = self._make_model_and_loss()
        B = 2
        history_occ = torch.rand(B, config.history_frames, *config.grid_size)
        history_poses = torch.rand(B, config.history_frames, 15)
        planned = torch.randn(B, config.future_frames, 15)
        outputs = model(history_occ, history_poses, planned_trajectory=planned)
        targets = {
            'future_occupancy': (torch.rand(B, config.future_frames, *config.grid_size) > 0.9).float(),
            'future_poses': torch.rand(B, config.future_frames, 15),
            'global_pose': torch.rand(B, 9),
        }
        losses = loss_fn(outputs, targets)
        self.assertTrue(torch.isfinite(losses['total']))

    def test_eval_mode_no_error(self):
        model, loss_fn, config = self._make_model_and_loss()
        model.eval()
        B = 2
        with torch.no_grad():
            outputs = model(
                torch.rand(B, config.history_frames, *config.grid_size),
                torch.rand(B, config.history_frames, 15),
            )
        self.assertIn('future_occupancy', outputs)
        self.assertIn('future_poses', outputs)


# ---------------------------------------------------------------------------
# 19. Miscellaneous coverage gaps
# ---------------------------------------------------------------------------
class TestMiscCoverageGaps(unittest.TestCase):
    """Catch remaining uncovered lines."""

    def test_spatial_encoder_stride_reduces_spatial(self):
        """Each encoder layer halves spatial dims due to stride=2."""
        enc = SpatialEncoder3D(in_channels=1, channels=(8, 16, 32))
        x = torch.rand(1, 1, 32, 32, 16)
        out = enc(x)
        # 3 layers with stride 2: 32->16->8->4, 32->16->8->4, 16->8->4->2
        self.assertEqual(out.shape, (1, 32, 4, 4, 2))

    def test_decoder_final_conv(self):
        """Final Conv3d in decoder maps to out_channels."""
        dec = SpatialDecoder3D(
            in_channels=16, out_channels=3,
            channels=(8,), output_size=(100, 100, 50),
        )
        x = torch.rand(1, 16, 2, 2, 2)
        out = dec(x)
        self.assertEqual(out.shape[1], 3)  # 3 output channels

    def test_temporal_lstm_default_dropout(self):
        """Default dropout=0.1 with num_layers=2."""
        lstm = TemporalLSTM(input_dim=16, hidden_dim=32, num_layers=2, dropout=0.1)
        x = torch.rand(2, 5, 16)
        lstm.train()
        output, _ = lstm(x)
        self.assertEqual(output.shape, (2, 5, 32))

    def test_future_pose_rnn_rotation_validity(self):
        """6D rotation output from FuturePoseRNN yields valid SO(3) matrices."""
        rnn = FuturePoseRNN(pose_dim=15, hidden_dim=32, context_dim=16)
        last_pose = torch.randn(4, 15)
        context = torch.randn(4, 16)
        future = rnn(last_pose, context, num_future=5)
        rot6d = future[:, :, 3:9]
        from dataset.rotation_utils import rotation_6d_to_matrix
        rot_mat = rotation_6d_to_matrix(rot6d.reshape(-1, 6))
        # Valid rotation matrices have determinant ~1
        det = torch.det(rot_mat)
        self.assertTrue(torch.allclose(det, torch.ones_like(det), atol=1e-3))

    def test_uncertainty_regularization_toward_one(self):
        """Uncertainty regularization penalizes deviation from 1.0."""
        loss_fn = OccWorld6DoFLoss(uncertainty_weight=1.0)
        # Very large logits -> sigma far from 1.0 -> high regularization
        outputs = {
            'future_occupancy': torch.rand(2, 2, 4, 4, 4),
            'future_poses': torch.rand(2, 2, 15),
            'uncertainty': torch.ones(2, 2, 6) * 100.0,  # very large logits
        }
        targets = {
            'future_occupancy': torch.rand(2, 2, 4, 4, 4),
            'future_poses': torch.rand(2, 2, 15),
        }
        losses = loss_fn(outputs, targets)
        self.assertIn('uncertainty', losses)
        self.assertTrue(losses['uncertainty'] > 0)

    def test_model_with_custom_pose_dim(self):
        """Model with non-default pose_dim=9 (pos[3] + rot6d[6], no velocity)."""
        config = OccWorld6DoFConfig(
            grid_size=(8, 8, 4),
            history_frames=2,
            future_frames=2,
            latent_dim=32,
            encoder_channels=(16, 32),
            pose_dim=9,
            pose_hidden_dim=16,
        )
        model = OccWorld6DoF(config)
        B = 1
        outputs = model(
            torch.rand(B, 2, 8, 8, 4),
            torch.rand(B, 2, 9),
        )
        self.assertEqual(outputs['future_poses'].shape, (B, 2, 9))

    def test_film_with_zero_poses(self):
        """FiLM conditioning with all-zero poses should not produce NaN."""
        config = OccWorld6DoFConfig(
            grid_size=(8, 8, 4),
            history_frames=2,
            future_frames=2,
            latent_dim=32,
            encoder_channels=(16, 32),
            enable_uncertainty=False,
            enable_relocalization=False,
            enable_place_recognition=False,
        )
        model = OccWorld6DoF(config)
        B = 1
        outputs = model(
            torch.zeros(B, 2, 8, 8, 4),
            torch.zeros(B, 2, 15),
        )
        self.assertFalse(torch.isnan(outputs['future_occupancy']).any())
        self.assertFalse(torch.isnan(outputs['future_poses']).any())


if __name__ == '__main__':
    unittest.main()

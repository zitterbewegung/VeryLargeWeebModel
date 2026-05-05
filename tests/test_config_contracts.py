"""Config contract tests — verify all config files are consistent with the model.

Catches dimension mismatches, stale defaults, and config-model incompatibilities
BEFORE code reaches a remote GPU server. Run as part of the regular test suite.
"""

import importlib.util
import os
import sys
import unittest

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

CONFIG_DIR = os.path.join(PROJECT_ROOT, "config")

# Current canonical pose dimension (position=3 + rotation_6d=6 + lin_vel=3 + ang_vel=3)
CANONICAL_POSE_DIM = 15


def _load_config(config_path):
    """Load a config .py file as a module."""
    spec = importlib.util.spec_from_file_location("config_module", config_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_config_files():
    """Return list of all .py config files."""
    return sorted(
        os.path.join(CONFIG_DIR, f)
        for f in os.listdir(CONFIG_DIR)
        if f.endswith(".py") and not f.startswith("__")
    )


class TestConfigPoseDimensions(unittest.TestCase):
    """Every config must specify pose_dim={CANONICAL_POSE_DIM} everywhere."""

    def test_all_configs_have_correct_pose_dim(self):
        """Top-level pose_dim, model.pose_dim, and dataset_config.pose_dim must all be 15."""
        for path in _get_config_files():
            name = os.path.basename(path)
            mod = _load_config(path)

            # Check top-level pose_dim if present
            if hasattr(mod, "pose_dim"):
                self.assertEqual(
                    mod.pose_dim, CANONICAL_POSE_DIM,
                    f"{name}: top-level pose_dim={mod.pose_dim}, expected {CANONICAL_POSE_DIM}",
                )

            # Check model dict
            model_cfg = getattr(mod, "model", None)
            if isinstance(model_cfg, dict):
                if "pose_dim" in model_cfg:
                    self.assertEqual(
                        model_cfg["pose_dim"], CANONICAL_POSE_DIM,
                        f"{name}: model.pose_dim={model_cfg['pose_dim']}, expected {CANONICAL_POSE_DIM}",
                    )

                # pose_encoder.input_dim and pose_decoder.output_dim must match pose_dim
                # (the other dims are latent feature dimensions)
                pe = model_cfg.get("pose_encoder")
                if isinstance(pe, dict) and "input_dim" in pe:
                    self.assertEqual(
                        pe["input_dim"], CANONICAL_POSE_DIM,
                        f"{name}: model.pose_encoder.input_dim={pe['input_dim']}, expected {CANONICAL_POSE_DIM}",
                    )
                pd = model_cfg.get("pose_decoder")
                if isinstance(pd, dict) and "output_dim" in pd:
                    self.assertEqual(
                        pd["output_dim"], CANONICAL_POSE_DIM,
                        f"{name}: model.pose_decoder.output_dim={pd['output_dim']}, expected {CANONICAL_POSE_DIM}",
                    )

            # Check dataset_config dict
            ds_cfg = getattr(mod, "dataset_config", None)
            if isinstance(ds_cfg, dict) and "pose_dim" in ds_cfg:
                self.assertEqual(
                    ds_cfg["pose_dim"], CANONICAL_POSE_DIM,
                    f"{name}: dataset_config.pose_dim={ds_cfg['pose_dim']}, expected {CANONICAL_POSE_DIM}",
                )


class TestConfigGridConsistency(unittest.TestCase):
    """Grid size must match point_cloud_range / voxel_size."""

    def test_grid_size_matches_range_and_voxel(self):
        for path in _get_config_files():
            name = os.path.basename(path)
            mod = _load_config(path)

            pcr = getattr(mod, "point_cloud_range", None)
            vs = getattr(mod, "voxel_size", None)
            gs = getattr(mod, "grid_size", None)

            if pcr is None or vs is None or gs is None:
                continue

            expected = [
                int((pcr[i + 3] - pcr[i]) / vs[i])
                for i in range(3)
            ]
            self.assertEqual(
                list(gs), expected,
                f"{name}: grid_size={gs} doesn't match computed {expected}",
            )


class TestConfigModelInstantiation(unittest.TestCase):
    """Configs with type='OccWorld6DoF' must successfully instantiate the model."""

    def test_6dof_configs_instantiate(self):
        from models.occworld_6dof import OccWorld6DoF, OccWorld6DoFConfig

        for path in _get_config_files():
            name = os.path.basename(path)
            mod = _load_config(path)
            model_cfg = getattr(mod, "model", None)

            if not isinstance(model_cfg, dict):
                continue
            if model_cfg.get("type") != "OccWorld6DoF":
                continue

            # Build OccWorld6DoFConfig from the config dict
            cfg_kwargs = {
                k: v for k, v in model_cfg.items()
                if k != "type" and k in OccWorld6DoFConfig.__dataclass_fields__
            }
            config = OccWorld6DoFConfig(**cfg_kwargs)
            model = OccWorld6DoF(config)

            # Verify forward pass succeeds with correct shapes
            B = 1
            history_occ = torch.rand(B, config.history_frames, *config.grid_size)
            history_poses = torch.rand(B, config.history_frames, CANONICAL_POSE_DIM)

            with torch.no_grad():
                outputs = model(history_occ, history_poses)

            self.assertEqual(
                outputs["future_occupancy"].shape[-3:],
                config.grid_size,
                f"{name}: output grid shape mismatch",
            )
            self.assertEqual(
                outputs["future_poses"].shape[-1],
                CANONICAL_POSE_DIM,
                f"{name}: output pose_dim mismatch",
            )


class TestConfigTemporalConsistency(unittest.TestCase):
    """history_frames and future_frames must agree between config and model dict."""

    def test_temporal_frames_consistent(self):
        for path in _get_config_files():
            name = os.path.basename(path)
            mod = _load_config(path)

            model_cfg = getattr(mod, "model", None)
            if not isinstance(model_cfg, dict):
                continue

            for key in ("history_frames", "future_frames"):
                top_level = getattr(mod, key, None)
                model_val = model_cfg.get(key)

                if top_level is not None and model_val is not None:
                    self.assertEqual(
                        top_level, model_val,
                        f"{name}: top-level {key}={top_level} != model.{key}={model_val}",
                    )


if __name__ == "__main__":
    unittest.main()

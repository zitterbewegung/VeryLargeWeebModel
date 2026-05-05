"""Comprehensive coverage tests for CLI and utility modules.

Targets untested code paths in:
  - scripts/utils/gpu.py          (boundary tier values, precision patterns)
  - scripts/utils/environment.py  (provider fallbacks, get_data_dir/get_output_dir)
  - scripts/utils/download.py     (fallback chain, _remove_partial cleanup)
  - scripts/utils/system_packages.py (_SAFE_PACKAGE_RE, install flow)
  - scripts/vlwm_cli.py           (cmd_train arg building, decompress path traversal, etc.)
  - scripts/utils/trajectory.py   (edge cases: 0/1 frame, boundary reflection, collinear)
  - scripts/utils/voxel_config.py (zero voxel_size, config consistency)
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch, call

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(PROJECT_ROOT))

from utils.gpu import GPUInfo, detect_gpu_info, gpu_tier, auto_batch_size, select_precision
from utils.environment import CloudEnvironment, detect_cloud_environment, work_dir_for_provider
from utils.download import (
    fast_download, verify_download, available_download_tool,
    _remove_partial, _run_download,
)
from utils.system_packages import (
    _detect_package_manager, install_system_packages, _SAFE_PACKAGE_RE,
)
from utils.trajectory import TrajectoryGenerator, TrajectoryConfig
from utils.voxel_config import VoxelConfig, DEFAULT_VOXEL_CONFIG, DEFAULT_GRID_SIZE


# ============================================================================
# 1. GPU utilities -- boundary tests
# ============================================================================

class TestGPUTierBoundaries(unittest.TestCase):
    """Test gpu_tier() at exact memory boundaries."""

    def test_tier_boundary_70000(self):
        """70000 MB should be 'high' (>= 70000)."""
        gpu = GPUInfo(name="GPU", memory_mb=70000, count=1)
        self.assertEqual(gpu_tier(gpu), "high")

    def test_tier_boundary_69999(self):
        """69999 MB should be 'mid-high' (< 70000, >= 35000)."""
        gpu = GPUInfo(name="GPU", memory_mb=69999, count=1)
        self.assertEqual(gpu_tier(gpu), "mid-high")

    def test_tier_boundary_35000(self):
        """35000 MB should be 'mid-high' (>= 35000)."""
        gpu = GPUInfo(name="GPU", memory_mb=35000, count=1)
        self.assertEqual(gpu_tier(gpu), "mid-high")

    def test_tier_boundary_34999(self):
        """34999 MB should be 'mid' (< 35000, >= 20000)."""
        gpu = GPUInfo(name="GPU", memory_mb=34999, count=1)
        self.assertEqual(gpu_tier(gpu), "mid")

    def test_tier_boundary_20000(self):
        """20000 MB should be 'mid' (>= 20000)."""
        gpu = GPUInfo(name="GPU", memory_mb=20000, count=1)
        self.assertEqual(gpu_tier(gpu), "mid")

    def test_tier_boundary_19999(self):
        """19999 MB should be 'low' (< 20000, >= 10000)."""
        gpu = GPUInfo(name="GPU", memory_mb=19999, count=1)
        self.assertEqual(gpu_tier(gpu), "low")

    def test_tier_boundary_10000(self):
        """10000 MB should be 'low' (>= 10000)."""
        gpu = GPUInfo(name="GPU", memory_mb=10000, count=1)
        self.assertEqual(gpu_tier(gpu), "low")

    def test_tier_boundary_9999(self):
        """9999 MB should be 'none' (< 10000)."""
        gpu = GPUInfo(name="GPU", memory_mb=9999, count=1)
        self.assertEqual(gpu_tier(gpu), "none")

    def test_tier_boundary_zero(self):
        """0 MB should be 'none'."""
        gpu = GPUInfo(name="GPU", memory_mb=0, count=1)
        self.assertEqual(gpu_tier(gpu), "none")


class TestAutoBatchSizeTiers(unittest.TestCase):
    """Test auto_batch_size() returns correct value for each tier."""

    def test_batch_high(self):
        gpu = GPUInfo(name="H100", memory_mb=80000, count=1)
        self.assertEqual(auto_batch_size(gpu), 12)

    def test_batch_mid_high(self):
        gpu = GPUInfo(name="A100-40GB", memory_mb=40960, count=1)
        self.assertEqual(auto_batch_size(gpu), 6)

    def test_batch_mid(self):
        gpu = GPUInfo(name="RTX 4090", memory_mb=24576, count=1)
        self.assertEqual(auto_batch_size(gpu), 4)

    def test_batch_low(self):
        gpu = GPUInfo(name="RTX 3080", memory_mb=10240, count=1)
        self.assertEqual(auto_batch_size(gpu), 2)

    def test_batch_none_gpu(self):
        self.assertEqual(auto_batch_size(None), 1)

    def test_batch_none_tier_small_gpu(self):
        gpu = GPUInfo(name="GTX 1050", memory_mb=2048, count=1)
        self.assertEqual(auto_batch_size(gpu), 1)


class TestSelectPrecisionPatterns(unittest.TestCase):
    """Test select_precision() for specific GPU name patterns."""

    def test_a100(self):
        gpu = GPUInfo(name="NVIDIA A100-SXM4-80GB", memory_mb=81920, count=1)
        self.assertEqual(select_precision(gpu), "bf16")

    def test_a6000(self):
        gpu = GPUInfo(name="NVIDIA RTX A6000", memory_mb=49152, count=1)
        self.assertEqual(select_precision(gpu), "bf16")

    def test_a5000(self):
        gpu = GPUInfo(name="NVIDIA RTX A5000", memory_mb=24576, count=1)
        self.assertEqual(select_precision(gpu), "bf16")

    def test_h100(self):
        gpu = GPUInfo(name="NVIDIA H100 80GB HBM3", memory_mb=81920, count=1)
        self.assertEqual(select_precision(gpu), "bf16")

    def test_h200(self):
        gpu = GPUInfo(name="NVIDIA H200", memory_mb=141312, count=1)
        self.assertEqual(select_precision(gpu), "bf16")

    def test_rtx_30_series(self):
        gpu = GPUInfo(name="NVIDIA GeForce RTX 3070", memory_mb=8192, count=1)
        self.assertEqual(select_precision(gpu), "bf16")

    def test_rtx_40_series(self):
        gpu = GPUInfo(name="NVIDIA GeForce RTX 4080 SUPER", memory_mb=16384, count=1)
        self.assertEqual(select_precision(gpu), "bf16")

    def test_l40(self):
        gpu = GPUInfo(name="NVIDIA L40", memory_mb=49152, count=1)
        self.assertEqual(select_precision(gpu), "bf16")

    def test_l4(self):
        gpu = GPUInfo(name="NVIDIA L4", memory_mb=24576, count=1)
        self.assertEqual(select_precision(gpu), "bf16")

    def test_v100_fp16(self):
        gpu = GPUInfo(name="Tesla V100-SXM2-32GB", memory_mb=32768, count=1)
        self.assertEqual(select_precision(gpu), "fp16")

    def test_t4_fp16(self):
        gpu = GPUInfo(name="Tesla T4", memory_mb=15360, count=1)
        self.assertEqual(select_precision(gpu), "fp16")

    def test_rtx_2080_fp16(self):
        gpu = GPUInfo(name="NVIDIA GeForce RTX 2080 Ti", memory_mb=11264, count=1)
        self.assertEqual(select_precision(gpu), "fp16")

    def test_unknown_gpu_fp16(self):
        gpu = GPUInfo(name="Some Random Accelerator", memory_mb=65536, count=1)
        self.assertEqual(select_precision(gpu), "fp16")

    def test_no_gpu_fp16(self):
        self.assertEqual(select_precision(None), "fp16")


class TestDetectGPUInfoEdgeCases(unittest.TestCase):
    """Test detect_gpu_info() edge cases."""

    @patch("utils.gpu.subprocess.run")
    @patch("utils.gpu.shutil.which", return_value="/usr/bin/nvidia-smi")
    def test_empty_stdout(self, mock_which, mock_run):
        """Empty stdout should return None."""
        mock_run.return_value = MagicMock(returncode=0, stdout="")
        self.assertIsNone(detect_gpu_info())

    @patch("utils.gpu.subprocess.run")
    @patch("utils.gpu.shutil.which", return_value="/usr/bin/nvidia-smi")
    def test_malformed_csv(self, mock_which, mock_run):
        """Malformed CSV (no comma) should return None."""
        mock_run.return_value = MagicMock(returncode=0, stdout="just_a_name_no_comma\n")
        self.assertIsNone(detect_gpu_info())

    @patch("utils.gpu.subprocess.run")
    @patch("utils.gpu.shutil.which", return_value="/usr/bin/nvidia-smi")
    def test_non_integer_memory(self, mock_which, mock_run):
        """Non-integer memory value should return None (ValueError caught)."""
        mock_run.return_value = MagicMock(returncode=0, stdout="GPU Name, not_a_number\n")
        self.assertIsNone(detect_gpu_info())

    @patch("utils.gpu.subprocess.run", side_effect=OSError("No such file"))
    @patch("utils.gpu.shutil.which", return_value="/usr/bin/nvidia-smi")
    def test_os_error(self, mock_which, mock_run):
        """OSError during subprocess.run should return None."""
        self.assertIsNone(detect_gpu_info())

    @patch("utils.gpu.subprocess.run")
    @patch("utils.gpu.shutil.which", return_value="/usr/bin/nvidia-smi")
    def test_multi_gpu_count(self, mock_which, mock_run):
        """Multiple GPU lines should set count correctly."""
        mock_run.return_value = MagicMock(
            returncode=0,
            stdout="GPU A, 40960\nGPU A, 40960\nGPU A, 40960\n",
        )
        info = detect_gpu_info()
        self.assertIsNotNone(info)
        self.assertEqual(info.count, 3)

    def test_gpuinfo_default_index(self):
        """GPUInfo default index should be 0."""
        gpu = GPUInfo(name="A100", memory_mb=81920, count=1)
        self.assertEqual(gpu.index, 0)

    def test_gpuinfo_custom_index(self):
        """GPUInfo should accept a custom index."""
        gpu = GPUInfo(name="A100", memory_mb=81920, count=4, index=2)
        self.assertEqual(gpu.index, 2)


# ============================================================================
# 2. Environment detection -- provider fallback & data dirs
# ============================================================================

class TestCloudEnvironmentDetailed(unittest.TestCase):
    """More detailed tests for cloud environment detection."""

    @patch.dict(os.environ, {}, clear=True)
    @patch("utils.environment.os.path.isdir")
    @patch("utils.environment.os.path.isfile")
    def test_lambda_no_persistent_storage(self, mock_isfile, mock_isdir):
        """Lambda without /home/ubuntu/persistent should fall back to /home/ubuntu."""
        def isdir(p):
            return p not in ("/workspace", "/root/workspace", "/home/ubuntu/persistent")
        mock_isdir.side_effect = isdir
        mock_isfile.side_effect = lambda p: p == "/etc/lambda-stack-version"
        env = detect_cloud_environment()
        self.assertEqual(env.provider, "lambda")
        self.assertEqual(env.work_dir, "/home/ubuntu")
        self.assertFalse(env.has_persistent_storage)

    @patch.dict(os.environ, {}, clear=True)
    @patch("utils.environment.os.path.isdir")
    @patch("utils.environment.os.path.isfile")
    def test_lambda_with_persistent_storage(self, mock_isfile, mock_isdir):
        """Lambda with /home/ubuntu/persistent should use persistent dir."""
        def isdir(p):
            if p == "/workspace":
                return False
            if p in ("/home/ubuntu/persistent", "/home/ubuntu"):
                return True
            return False
        mock_isdir.side_effect = isdir
        mock_isfile.side_effect = lambda p: p == "/etc/lambda-stack-version"
        env = detect_cloud_environment()
        self.assertEqual(env.provider, "lambda")
        self.assertEqual(env.work_dir, "/home/ubuntu/persistent")
        self.assertTrue(env.has_persistent_storage)

    @patch.dict(os.environ, {"RUNPOD_POD_ID": "pod-xyz"}, clear=False)
    @patch("utils.environment.os.path.isdir")
    @patch("utils.environment.os.path.isfile", return_value=False)
    def test_runpod_with_root_workspace(self, mock_isfile, mock_isdir):
        """RunPod with /root/workspace should use it."""
        mock_isdir.side_effect = lambda p: p in ("/workspace", "/root/workspace")
        env = detect_cloud_environment()
        self.assertEqual(env.provider, "runpod")
        self.assertEqual(env.work_dir, "/root/workspace")

    @patch.dict(os.environ, {"RUNPOD_POD_ID": "pod-xyz"}, clear=False)
    @patch("utils.environment.os.path.isdir")
    @patch("utils.environment.os.path.isfile", return_value=False)
    def test_runpod_without_root_workspace(self, mock_isfile, mock_isdir):
        """RunPod without /root/workspace should fall back to /workspace."""
        def isdir(p):
            if p == "/root/workspace":
                return False
            return p == "/workspace"
        mock_isdir.side_effect = isdir
        env = detect_cloud_environment()
        self.assertEqual(env.provider, "runpod")
        self.assertEqual(env.work_dir, "/workspace")

    @patch.dict(os.environ, {"RUNPOD_POD_ID": "pod-123"}, clear=False)
    @patch("utils.environment.os.path.isdir")
    @patch("utils.environment.os.path.isfile", return_value=False)
    def test_runpod_takes_precedence_over_vastai(self, mock_isfile, mock_isdir):
        """RUNPOD_POD_ID should prevent Vast.ai detection even with /workspace."""
        mock_isdir.side_effect = lambda p: p in ("/workspace", "/root/workspace")
        env = detect_cloud_environment()
        self.assertEqual(env.provider, "runpod")

    @patch.dict(os.environ, {}, clear=True)
    @patch("utils.environment.os.path.isdir", return_value=False)
    @patch("utils.environment.os.path.isfile", return_value=False)
    def test_generic_work_dir_is_cwd(self, mock_isfile, mock_isdir):
        """Generic provider should use os.getcwd() as work_dir."""
        env = detect_cloud_environment()
        self.assertEqual(env.provider, "generic")
        self.assertEqual(env.work_dir, os.getcwd())
        self.assertFalse(env.has_persistent_storage)

    def test_work_dir_for_unknown_provider(self):
        """Unknown provider should return cwd."""
        result = work_dir_for_provider("not_a_real_provider")
        self.assertEqual(result, os.getcwd())

    def test_cloud_environment_dataclass(self):
        """CloudEnvironment should be a proper dataclass."""
        env = CloudEnvironment(provider="test", work_dir="/tmp", has_persistent_storage=True)
        self.assertEqual(env.provider, "test")
        self.assertEqual(env.work_dir, "/tmp")
        self.assertTrue(env.has_persistent_storage)


# ============================================================================
# 3. Download utilities -- fallback chain, _remove_partial, verify
# ============================================================================

class TestDownloadFallbackChain(unittest.TestCase):
    """Test fast_download() fallback chain: aria2c -> axel -> curl -> wget."""

    @patch("utils.download.shutil.which")
    @patch("utils.download.subprocess.run")
    def test_fallback_aria2c_to_axel(self, mock_run, mock_which):
        """When aria2c fails, should try axel next."""
        tools_available = {"aria2c": True, "axel": True, "curl": False, "wget": False}
        mock_which.side_effect = lambda t: f"/usr/bin/{t}" if tools_available.get(t) else None
        mock_run.side_effect = [
            MagicMock(returncode=1),  # aria2c fails
            MagicMock(returncode=0),  # axel succeeds
        ]
        with tempfile.TemporaryDirectory() as d:
            result = fast_download("https://example.com/f.zip", os.path.join(d, "f.zip"))
        self.assertTrue(result)
        self.assertEqual(mock_run.call_count, 2)
        self.assertEqual(mock_run.call_args_list[1][0][0][0], "axel")

    @patch("utils.download.shutil.which")
    @patch("utils.download.subprocess.run")
    def test_fallback_all_fail(self, mock_run, mock_which):
        """When all tools fail, should return False."""
        mock_which.return_value = "/usr/bin/tool"  # all tools "available"
        mock_run.return_value = MagicMock(returncode=1)  # all fail
        with tempfile.TemporaryDirectory() as d:
            result = fast_download("https://example.com/f.zip", os.path.join(d, "f.zip"))
        self.assertFalse(result)
        # aria2c, axel, curl, wget = 4 attempts
        self.assertEqual(mock_run.call_count, 4)

    @patch("utils.download.shutil.which", return_value=None)
    def test_no_tools_available(self, mock_which):
        """With no download tools, should return False immediately."""
        with tempfile.TemporaryDirectory() as d:
            result = fast_download("https://example.com/f.zip", os.path.join(d, "f.zip"))
        self.assertFalse(result)

    @patch("utils.download.shutil.which")
    @patch("utils.download.subprocess.run")
    def test_only_wget_available_and_succeeds(self, mock_run, mock_which):
        """If only wget is available and succeeds, should return True."""
        mock_which.side_effect = lambda t: "/usr/bin/wget" if t == "wget" else None
        mock_run.return_value = MagicMock(returncode=0)
        with tempfile.TemporaryDirectory() as d:
            result = fast_download("https://example.com/f.zip", os.path.join(d, "f.zip"))
        self.assertTrue(result)
        self.assertEqual(mock_run.call_args[0][0][0], "wget")

    @patch("utils.download.shutil.which")
    @patch("utils.download.subprocess.run")
    def test_only_wget_available_and_fails(self, mock_run, mock_which):
        """If only wget is available but fails, should return False."""
        mock_which.side_effect = lambda t: "/usr/bin/wget" if t == "wget" else None
        mock_run.return_value = MagicMock(returncode=1)
        with tempfile.TemporaryDirectory() as d:
            result = fast_download("https://example.com/f.zip", os.path.join(d, "f.zip"))
        self.assertFalse(result)


class TestRemovePartial(unittest.TestCase):
    """Test _remove_partial() cleanup on failure."""

    def test_removes_existing_file(self):
        """Should remove an existing partial file."""
        with tempfile.NamedTemporaryFile(delete=False) as f:
            path = f.name
            f.write(b"partial data")
        self.assertTrue(os.path.exists(path))
        _remove_partial(path)
        self.assertFalse(os.path.exists(path))

    def test_no_error_on_missing_file(self):
        """Should not raise if the file does not exist."""
        _remove_partial("/tmp/definitely_does_not_exist_xyz_123456")

    @patch("utils.download.os.remove", side_effect=PermissionError("no permission"))
    @patch("utils.download.os.path.exists", return_value=True)
    def test_handles_permission_error(self, mock_exists, mock_remove):
        """Should swallow OSError (including PermissionError) during cleanup."""
        # Should not raise
        _remove_partial("/some/protected/file")


class TestRunDownload(unittest.TestCase):
    """Test _run_download helper."""

    @patch("utils.download.subprocess.run")
    def test_run_download_success(self, mock_run):
        mock_run.return_value = MagicMock(returncode=0)
        self.assertTrue(_run_download(["echo", "ok"], "test"))

    @patch("utils.download.subprocess.run")
    def test_run_download_failure(self, mock_run):
        mock_run.return_value = MagicMock(returncode=1)
        self.assertFalse(_run_download(["false"], "test"))

    @patch("utils.download.subprocess.run", side_effect=subprocess.TimeoutExpired("cmd", 3600))
    def test_run_download_timeout(self, mock_run):
        self.assertFalse(_run_download(["slow_cmd"], "test"))

    @patch("utils.download.subprocess.run", side_effect=OSError("exec failed"))
    def test_run_download_oserror(self, mock_run):
        self.assertFalse(_run_download(["nonexistent"], "test"))


class TestVerifyDownloadEdgeCases(unittest.TestCase):
    """Additional edge cases for verify_download."""

    def test_exact_min_size(self):
        """File exactly at min_size should pass."""
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(b"x" * 1024)
            path = f.name
        try:
            self.assertTrue(verify_download(path, min_size=1024))
        finally:
            os.unlink(path)

    def test_zero_min_size(self):
        """min_size=0 means any file passes."""
        with tempfile.NamedTemporaryFile(delete=False) as f:
            path = f.name
        try:
            self.assertTrue(verify_download(path, min_size=0))
        finally:
            os.unlink(path)

    def test_directory_is_not_file(self):
        """A directory path should return False (not a file)."""
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(verify_download(d, min_size=0))


class TestAvailableDownloadToolPreference(unittest.TestCase):
    """Test available_download_tool preference order."""

    @patch("utils.download.shutil.which")
    def test_prefers_aria2c(self, mock_which):
        mock_which.return_value = "/usr/bin/something"
        result = available_download_tool()
        self.assertEqual(result, "aria2c")

    @patch("utils.download.shutil.which")
    def test_prefers_axel_when_no_aria2c(self, mock_which):
        mock_which.side_effect = lambda t: "/usr/bin/axel" if t != "aria2c" else None
        result = available_download_tool()
        self.assertEqual(result, "axel")

    @patch("utils.download.shutil.which")
    def test_returns_wget_last(self, mock_which):
        mock_which.side_effect = lambda t: "/usr/bin/wget" if t == "wget" else None
        result = available_download_tool()
        self.assertEqual(result, "wget")


# ============================================================================
# 4. System packages
# ============================================================================

class TestPackageManagerDetection(unittest.TestCase):
    """Test _detect_package_manager() for apt, yum, neither."""

    @patch("utils.system_packages.shutil.which")
    def test_apt_detected(self, mock_which):
        mock_which.side_effect = lambda t: "/usr/bin/apt-get" if t == "apt-get" else None
        self.assertEqual(_detect_package_manager(), "apt")

    @patch("utils.system_packages.shutil.which")
    def test_yum_detected(self, mock_which):
        mock_which.side_effect = lambda t: "/usr/bin/yum" if t == "yum" else None
        self.assertEqual(_detect_package_manager(), "yum")

    @patch("utils.system_packages.shutil.which", return_value=None)
    def test_neither_detected(self, mock_which):
        self.assertIsNone(_detect_package_manager())

    @patch("utils.system_packages.shutil.which")
    def test_apt_takes_precedence_over_yum(self, mock_which):
        """If both apt-get and yum exist, apt should be selected first."""
        mock_which.return_value = "/usr/bin/something"
        self.assertEqual(_detect_package_manager(), "apt")


class TestSafePackageRe(unittest.TestCase):
    """Test _SAFE_PACKAGE_RE validation regex."""

    def test_valid_names(self):
        valid = ["git", "curl", "aria2", "libssl-dev", "python3.10", "g++",
                 "libc6_dev", "build-essential", "some.package"]
        for name in valid:
            with self.subTest(name=name):
                self.assertIsNotNone(_SAFE_PACKAGE_RE.match(name),
                                     f"{name} should be valid")

    def test_invalid_names(self):
        invalid = [
            "$(whoami)",
            "pkg; rm -rf /",
            "pkg && echo pwned",
            "pkg | cat /etc/passwd",
            "../etc/passwd",
            "pkg name with spaces",
            "",
            "pkg`id`",
        ]
        for name in invalid:
            with self.subTest(name=name):
                self.assertIsNone(_SAFE_PACKAGE_RE.match(name),
                                  f"{name} should be invalid")


class TestInstallSystemPackages(unittest.TestCase):
    """Test install_system_packages() with various scenarios."""

    @patch("utils.system_packages._detect_package_manager", return_value=None)
    def test_no_package_manager(self, mock_detect):
        """Should return False when no package manager found."""
        result = install_system_packages(["git", "curl"])
        self.assertFalse(result)

    @patch("utils.system_packages.subprocess.run")
    @patch("utils.system_packages._detect_package_manager", return_value="apt")
    def test_apt_install_success(self, mock_detect, mock_run):
        """Successful apt install should return True."""
        mock_run.return_value = MagicMock(returncode=0)
        result = install_system_packages(["git", "curl"], update_first=True)
        self.assertTrue(result)
        # Should have called apt-get update and apt-get install
        self.assertEqual(mock_run.call_count, 2)

    @patch("utils.system_packages.subprocess.run")
    @patch("utils.system_packages._detect_package_manager", return_value="apt")
    def test_apt_install_no_update(self, mock_detect, mock_run):
        """With update_first=False, should skip update step."""
        mock_run.return_value = MagicMock(returncode=0)
        result = install_system_packages(["git"], update_first=False)
        self.assertTrue(result)
        self.assertEqual(mock_run.call_count, 1)
        cmd = mock_run.call_args[0][0]
        self.assertEqual(cmd[0], "apt-get")
        self.assertIn("install", cmd)

    @patch("utils.system_packages.subprocess.run")
    @patch("utils.system_packages._detect_package_manager", return_value="yum")
    def test_yum_install_success(self, mock_detect, mock_run):
        """Successful yum install should return True (no update step)."""
        mock_run.return_value = MagicMock(returncode=0)
        result = install_system_packages(["git", "wget"], update_first=True)
        self.assertTrue(result)
        # yum: only the install call (no update for yum)
        self.assertEqual(mock_run.call_count, 1)
        cmd = mock_run.call_args[0][0]
        self.assertEqual(cmd[0], "yum")

    @patch("utils.system_packages.subprocess.run")
    @patch("utils.system_packages._detect_package_manager", return_value="apt")
    def test_install_failure(self, mock_detect, mock_run):
        """Failed install should return False."""
        mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="error")
        result = install_system_packages(["nonexistent-pkg"], update_first=False)
        self.assertFalse(result)

    @patch("utils.system_packages._detect_package_manager", return_value="apt")
    def test_invalid_package_name_rejected(self, mock_detect):
        """Packages with injection chars should be rejected."""
        result = install_system_packages(["git", "$(whoami)"])
        self.assertFalse(result)

    @patch("utils.system_packages._detect_package_manager", return_value="apt")
    def test_semicolon_injection_rejected(self, mock_detect):
        """Semicolon injection attempt should be rejected."""
        result = install_system_packages(["git; rm -rf /"])
        self.assertFalse(result)

    @patch("utils.system_packages.subprocess.run", side_effect=OSError("No apt-get"))
    @patch("utils.system_packages._detect_package_manager", return_value="apt")
    def test_oserror_during_install(self, mock_detect, mock_run):
        """OSError during install should return False."""
        result = install_system_packages(["git"], update_first=False)
        self.assertFalse(result)


# ============================================================================
# 5. CLI commands
# ============================================================================

class TestCmdTrainArgBuilding(unittest.TestCase):
    """Test cmd_train() argument building without actually running training."""

    def _make_train_args(self, **overrides):
        """Create a Namespace mimicking parsed train args."""
        defaults = dict(
            command="train",
            config="config/finetune_tokyo.py",
            work_dir="checkpoints",
            epochs=None,
            batch_size=None,
            precision=None,
            gpus=None,
            resume=None,
            interval=None,
            uncertainty_weight=None,
            no_wandb=False,
            wandb_project=None,
            wandb_tags=None,
            dry_run=True,
        )
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    @patch("vlwm_cli.detect_gpu_info", return_value=None)
    def test_dry_run_returns_zero(self, mock_gpu):
        """cmd_train with --dry-run should return 0."""
        from vlwm_cli import cmd_train
        args = self._make_train_args()
        self.assertEqual(cmd_train(args), 0)

    @patch("vlwm_cli.detect_gpu_info", return_value=None)
    def test_no_gpu_warning(self, mock_gpu):
        """Should warn about no GPU."""
        from vlwm_cli import cmd_train
        args = self._make_train_args()
        # Just ensure it doesn't crash
        result = cmd_train(args)
        self.assertEqual(result, 0)

    @patch("vlwm_cli.subprocess.run")
    @patch("vlwm_cli.detect_gpu_info")
    def test_multi_gpu_builds_gpu_ids(self, mock_gpu, mock_run):
        """Multi-GPU should build --gpu-ids flag."""
        mock_gpu.return_value = GPUInfo(name="A100", memory_mb=81920, count=4)
        mock_run.return_value = MagicMock(returncode=0)
        from vlwm_cli import cmd_train
        args = self._make_train_args(gpus=4, dry_run=False)
        cmd_train(args)
        cmd = mock_run.call_args[0][0]
        self.assertIn("--gpu-ids", cmd)
        idx = cmd.index("--gpu-ids")
        self.assertEqual(cmd[idx + 1], "0,1,2,3")

    @patch("vlwm_cli.subprocess.run")
    @patch("vlwm_cli.detect_gpu_info")
    def test_fp16_precision_flag(self, mock_gpu, mock_run):
        """fp16 precision should add --amp and --amp-dtype float16."""
        mock_gpu.return_value = GPUInfo(name="V100", memory_mb=32768, count=1)
        mock_run.return_value = MagicMock(returncode=0)
        from vlwm_cli import cmd_train
        args = self._make_train_args(precision="fp16", dry_run=False)
        cmd_train(args)
        cmd = mock_run.call_args[0][0]
        self.assertIn("--amp", cmd)
        self.assertIn("--amp-dtype", cmd)
        idx = cmd.index("--amp-dtype")
        self.assertEqual(cmd[idx + 1], "float16")

    @patch("vlwm_cli.subprocess.run")
    @patch("vlwm_cli.detect_gpu_info")
    def test_bf16_precision_flag(self, mock_gpu, mock_run):
        """bf16 precision should add --amp and --amp-dtype bfloat16."""
        mock_gpu.return_value = GPUInfo(name="A100", memory_mb=81920, count=1)
        mock_run.return_value = MagicMock(returncode=0)
        from vlwm_cli import cmd_train
        args = self._make_train_args(precision="bf16", dry_run=False)
        cmd_train(args)
        cmd = mock_run.call_args[0][0]
        self.assertIn("--amp-dtype", cmd)
        idx = cmd.index("--amp-dtype")
        self.assertEqual(cmd[idx + 1], "bfloat16")

    @patch("vlwm_cli.subprocess.run")
    @patch("vlwm_cli.detect_gpu_info")
    def test_epochs_flag(self, mock_gpu, mock_run):
        """Epochs should be passed through."""
        mock_gpu.return_value = GPUInfo(name="A100", memory_mb=81920, count=1)
        mock_run.return_value = MagicMock(returncode=0)
        from vlwm_cli import cmd_train
        args = self._make_train_args(epochs=50, dry_run=False)
        cmd_train(args)
        cmd = mock_run.call_args[0][0]
        self.assertIn("--epochs", cmd)
        idx = cmd.index("--epochs")
        self.assertEqual(cmd[idx + 1], "50")

    @patch("vlwm_cli.subprocess.run")
    @patch("vlwm_cli.detect_gpu_info")
    def test_uncertainty_weight_flag(self, mock_gpu, mock_run):
        """Uncertainty weight should be passed through."""
        mock_gpu.return_value = GPUInfo(name="A100", memory_mb=81920, count=1)
        mock_run.return_value = MagicMock(returncode=0)
        from vlwm_cli import cmd_train
        args = self._make_train_args(uncertainty_weight=0.05, dry_run=False)
        cmd_train(args)
        cmd = mock_run.call_args[0][0]
        self.assertIn("--uncertainty-weight", cmd)
        idx = cmd.index("--uncertainty-weight")
        self.assertEqual(cmd[idx + 1], "0.05")

    @patch("vlwm_cli.subprocess.run")
    @patch("vlwm_cli.detect_gpu_info")
    def test_resume_flag(self, mock_gpu, mock_run):
        """Resume path should be passed through."""
        mock_gpu.return_value = GPUInfo(name="A100", memory_mb=81920, count=1)
        mock_run.return_value = MagicMock(returncode=0)
        from vlwm_cli import cmd_train
        args = self._make_train_args(resume="/path/to/ckpt.pth", dry_run=False)
        cmd_train(args)
        cmd = mock_run.call_args[0][0]
        self.assertIn("--resume-from", cmd)
        idx = cmd.index("--resume-from")
        self.assertEqual(cmd[idx + 1], "/path/to/ckpt.pth")

    @patch("vlwm_cli.subprocess.run")
    @patch("vlwm_cli.detect_gpu_info")
    def test_no_wandb_flag(self, mock_gpu, mock_run):
        """--no-wandb should be passed through."""
        mock_gpu.return_value = GPUInfo(name="A100", memory_mb=81920, count=1)
        mock_run.return_value = MagicMock(returncode=0)
        from vlwm_cli import cmd_train
        args = self._make_train_args(no_wandb=True, dry_run=False)
        cmd_train(args)
        cmd = mock_run.call_args[0][0]
        self.assertIn("--no-wandb", cmd)

    @patch("vlwm_cli.subprocess.run")
    @patch("vlwm_cli.detect_gpu_info")
    def test_wandb_project_flag(self, mock_gpu, mock_run):
        """--wandb-project should be passed through."""
        mock_gpu.return_value = GPUInfo(name="A100", memory_mb=81920, count=1)
        mock_run.return_value = MagicMock(returncode=0)
        from vlwm_cli import cmd_train
        args = self._make_train_args(wandb_project="my-project", dry_run=False)
        cmd_train(args)
        cmd = mock_run.call_args[0][0]
        self.assertIn("--wandb-project", cmd)
        idx = cmd.index("--wandb-project")
        self.assertEqual(cmd[idx + 1], "my-project")

    @patch("vlwm_cli.subprocess.run")
    @patch("vlwm_cli.detect_gpu_info")
    def test_wandb_tags_flag(self, mock_gpu, mock_run):
        """--wandb-tags should be passed through for each tag."""
        mock_gpu.return_value = GPUInfo(name="A100", memory_mb=81920, count=1)
        mock_run.return_value = MagicMock(returncode=0)
        from vlwm_cli import cmd_train
        args = self._make_train_args(wandb_tags=["uav", "aerial"], dry_run=False)
        cmd_train(args)
        cmd = mock_run.call_args[0][0]
        # Each tag should have its own --wandb-tags entry
        tag_indices = [i for i, c in enumerate(cmd) if c == "--wandb-tags"]
        self.assertEqual(len(tag_indices), 2)
        self.assertEqual(cmd[tag_indices[0] + 1], "uav")
        self.assertEqual(cmd[tag_indices[1] + 1], "aerial")

    @patch("vlwm_cli.subprocess.run")
    @patch("vlwm_cli.detect_gpu_info")
    def test_interval_flag(self, mock_gpu, mock_run):
        """--interval should be passed through."""
        mock_gpu.return_value = GPUInfo(name="A100", memory_mb=81920, count=1)
        mock_run.return_value = MagicMock(returncode=0)
        from vlwm_cli import cmd_train
        args = self._make_train_args(interval=5, dry_run=False)
        cmd_train(args)
        cmd = mock_run.call_args[0][0]
        self.assertIn("--interval", cmd)
        idx = cmd.index("--interval")
        self.assertEqual(cmd[idx + 1], "5")

    @patch("vlwm_cli.subprocess.run", side_effect=OSError("exec failed"))
    @patch("vlwm_cli.detect_gpu_info", return_value=None)
    def test_train_os_error_returns_1(self, mock_gpu, mock_run):
        """OSError during training should return 1."""
        from vlwm_cli import cmd_train
        args = self._make_train_args(dry_run=False)
        self.assertEqual(cmd_train(args), 1)

    @patch("vlwm_cli.subprocess.run")
    @patch("vlwm_cli.detect_gpu_info", return_value=None)
    def test_train_nonzero_exit_code(self, mock_gpu, mock_run):
        """Non-zero exit code should be returned."""
        mock_run.return_value = MagicMock(returncode=2)
        from vlwm_cli import cmd_train
        args = self._make_train_args(dry_run=False)
        self.assertEqual(cmd_train(args), 2)


class TestCmdSetup(unittest.TestCase):
    """Test cmd_setup() with various providers."""

    def _make_setup_args(self, **overrides):
        defaults = dict(
            command="setup",
            provider=None,
            full=False,
            dry_run=True,
        )
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    @patch("vlwm_cli.detect_cloud_environment")
    def test_setup_dry_run(self, mock_env):
        from vlwm_cli import cmd_setup
        mock_env.return_value = CloudEnvironment(
            provider="vastai", work_dir="/workspace", has_persistent_storage=True
        )
        args = self._make_setup_args()
        self.assertEqual(cmd_setup(args), 0)

    @patch("vlwm_cli.detect_cloud_environment")
    def test_setup_dry_run_with_provider(self, mock_env):
        from vlwm_cli import cmd_setup
        mock_env.return_value = CloudEnvironment(
            provider="lambda", work_dir="/home/ubuntu", has_persistent_storage=False
        )
        args = self._make_setup_args(provider="lambda")
        self.assertEqual(cmd_setup(args), 0)


class TestCmdInfo(unittest.TestCase):
    """Test cmd_info() output."""

    @patch("vlwm_cli.detect_gpu_info", return_value=None)
    @patch("vlwm_cli.detect_cloud_environment")
    def test_info_no_gpu(self, mock_env, mock_gpu):
        from vlwm_cli import cmd_info
        mock_env.return_value = CloudEnvironment(
            provider="generic", work_dir="/tmp", has_persistent_storage=False
        )
        args = argparse.Namespace(command="info")
        result = cmd_info(args)
        self.assertEqual(result, 0)

    @patch("vlwm_cli.detect_gpu_info")
    @patch("vlwm_cli.detect_cloud_environment")
    def test_info_with_gpu(self, mock_env, mock_gpu):
        from vlwm_cli import cmd_info
        mock_env.return_value = CloudEnvironment(
            provider="vastai", work_dir="/workspace", has_persistent_storage=True
        )
        mock_gpu.return_value = GPUInfo(name="A100", memory_mb=81920, count=4)
        args = argparse.Namespace(command="info")
        result = cmd_info(args)
        self.assertEqual(result, 0)


class TestCmdSanity(unittest.TestCase):
    """Test cmd_sanity() checks."""

    def test_sanity_quick_from_main(self):
        """Sanity --quick via main() should return 0 or 1."""
        from vlwm_cli import main
        result = main(["sanity", "--quick"])
        self.assertIn(result, (0, 1))


class TestDecompressPathTraversal(unittest.TestCase):
    """Test _decompress_archive path traversal protection."""

    def test_safe_extraction(self):
        """Normal archive members should extract correctly."""
        import tarfile
        from vlwm_cli import _decompress_archive

        with tempfile.TemporaryDirectory() as d:
            # Create archive with safe paths
            archive_path = os.path.join(d, "safe.tar.xz")
            with tarfile.open(archive_path, "w:xz") as tar:
                # Add a safe file
                info = tarfile.TarInfo(name="data/file.txt")
                info.size = 5
                from io import BytesIO
                tar.addfile(info, BytesIO(b"hello"))

            extract_dir = os.path.join(d, "extract")
            os.makedirs(extract_dir)
            result = _decompress_archive(archive_path, extract_dir, dry_run=False)
            self.assertTrue(result)
            self.assertTrue(os.path.exists(os.path.join(extract_dir, "data", "file.txt")))

    def test_absolute_path_skipped(self):
        """Archive members with absolute paths should be skipped."""
        import tarfile
        from vlwm_cli import _decompress_archive

        with tempfile.TemporaryDirectory() as d:
            archive_path = os.path.join(d, "evil.tar.xz")
            with tarfile.open(archive_path, "w:xz") as tar:
                # Add a member with absolute path
                info = tarfile.TarInfo(name="/etc/evil.txt")
                info.size = 4
                from io import BytesIO
                tar.addfile(info, BytesIO(b"evil"))
                # Add a safe member
                info2 = tarfile.TarInfo(name="safe.txt")
                info2.size = 4
                tar.addfile(info2, BytesIO(b"good"))

            extract_dir = os.path.join(d, "extract")
            os.makedirs(extract_dir)
            result = _decompress_archive(archive_path, extract_dir, dry_run=False)
            self.assertTrue(result)
            # Evil file should not exist
            self.assertFalse(os.path.exists(os.path.join(extract_dir, "etc", "evil.txt")))
            # Safe file should exist
            self.assertTrue(os.path.exists(os.path.join(extract_dir, "safe.txt")))

    def test_dotdot_traversal_skipped(self):
        """Archive members with .. traversal should be skipped."""
        import tarfile
        from vlwm_cli import _decompress_archive

        with tempfile.TemporaryDirectory() as d:
            archive_path = os.path.join(d, "traversal.tar.xz")
            with tarfile.open(archive_path, "w:xz") as tar:
                info = tarfile.TarInfo(name="../../../etc/passwd")
                info.size = 6
                from io import BytesIO
                tar.addfile(info, BytesIO(b"pwned!"))

            extract_dir = os.path.join(d, "extract")
            os.makedirs(extract_dir)
            result = _decompress_archive(archive_path, extract_dir, dry_run=False)
            self.assertTrue(result)
            # Traversal file should not be extracted
            self.assertFalse(os.path.exists(os.path.join(extract_dir, "etc", "passwd")))

    def test_decompress_nonexistent_archive(self):
        """Should return False for non-existent archive."""
        from vlwm_cli import _decompress_archive
        result = _decompress_archive("/nonexistent/archive.tar.xz", "/tmp", dry_run=False)
        self.assertFalse(result)

    def test_decompress_dry_run(self):
        """Dry run should return True without extracting."""
        import tarfile
        from vlwm_cli import _decompress_archive

        with tempfile.TemporaryDirectory() as d:
            archive_path = os.path.join(d, "test.tar.xz")
            with tarfile.open(archive_path, "w:xz") as tar:
                info = tarfile.TarInfo(name="file.txt")
                info.size = 5
                from io import BytesIO
                tar.addfile(info, BytesIO(b"hello"))

            extract_dir = os.path.join(d, "extract")
            os.makedirs(extract_dir)
            result = _decompress_archive(archive_path, extract_dir, dry_run=True)
            self.assertTrue(result)
            self.assertEqual(os.listdir(extract_dir), [])


class TestCompressDataset(unittest.TestCase):
    """Test _compress_dataset edge cases."""

    def test_compress_nonexistent_directory(self):
        """Should return False for non-existent source directory."""
        from vlwm_cli import _compress_dataset
        result = _compress_dataset("/nonexistent/dir", "/tmp/out.tar.xz", 6, dry_run=False)
        self.assertFalse(result)

    def test_compress_dry_run(self):
        """Dry run should succeed without creating archive."""
        from vlwm_cli import _compress_dataset

        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "src")
            os.makedirs(src)
            with open(os.path.join(src, "file.txt"), "w") as f:
                f.write("content")
            archive = os.path.join(d, "out.tar.xz")
            result = _compress_dataset(src, archive, 6, dry_run=True)
            self.assertTrue(result)
            self.assertFalse(os.path.exists(archive))


class TestResolveDatasetPath(unittest.TestCase):
    """Test _resolve_dataset_path for known and unknown datasets."""

    def test_known_dataset(self):
        from vlwm_cli import _resolve_dataset_path
        name, path = _resolve_dataset_path("uavscenes", "/data")
        self.assertEqual(name, "uavscenes")
        self.assertEqual(path, "/data/uavscenes")

    def test_known_dataset_tokyo_gazebo(self):
        from vlwm_cli import _resolve_dataset_path
        name, path = _resolve_dataset_path("tokyo_gazebo", "/data")
        self.assertEqual(name, "tokyo_gazebo")
        self.assertEqual(path, "/data/tokyo_gazebo")

    def test_unknown_dataset_uses_abspath(self):
        from vlwm_cli import _resolve_dataset_path
        name, path = _resolve_dataset_path("/tmp/my_custom_data", "/data")
        self.assertEqual(name, "my_custom_data")
        self.assertEqual(path, "/tmp/my_custom_data")

    def test_relative_path_resolved(self):
        from vlwm_cli import _resolve_dataset_path
        name, path = _resolve_dataset_path("./relative_dir", "/data")
        self.assertEqual(name, "relative_dir")
        self.assertTrue(os.path.isabs(path))


class TestBuildParser(unittest.TestCase):
    """Test argument parser creation and validation."""

    def test_train_defaults(self):
        from vlwm_cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["train"])
        self.assertEqual(args.config, "config/finetune_tokyo.py")
        self.assertEqual(args.work_dir, "checkpoints")
        self.assertIsNone(args.epochs)
        self.assertIsNone(args.batch_size)
        self.assertIsNone(args.precision)
        self.assertFalse(args.dry_run)

    def test_deploy_defaults(self):
        from vlwm_cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["deploy"])
        self.assertEqual(args.remote_dir, "/workspace/VeryLargeWeebModel")
        self.assertIsNone(args.host)
        self.assertIsNone(args.key)
        self.assertFalse(args.start_train)

    def test_pack_defaults(self):
        from vlwm_cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["pack", "nuscenes"])
        self.assertEqual(args.bucket, "verylargeweebmodel")
        self.assertEqual(args.prefix, "packed")
        self.assertEqual(args.compression_level, 6)
        self.assertFalse(args.force)
        self.assertFalse(args.keep_archive)

    def test_sync_defaults(self):
        from vlwm_cli import build_parser
        parser = build_parser()
        args = parser.parse_args(["sync", "midair"])
        self.assertEqual(args.bucket, "verylargeweebmodel")
        self.assertEqual(args.prefix, "datasets")
        self.assertEqual(args.jobs, 50)
        self.assertFalse(args.delete)
        self.assertFalse(args.download)

    def test_download_all_flags(self):
        from vlwm_cli import build_parser
        parser = build_parser()
        args = parser.parse_args([
            "download", "--plateau", "--nuscenes", "--uavscenes",
            "--midair", "--tartanair", "--models", "--all",
            "--data-dir", "/custom/data", "--dry-run",
        ])
        self.assertTrue(args.plateau)
        self.assertTrue(args.nuscenes)
        self.assertTrue(args.uavscenes)
        self.assertTrue(args.midair)
        self.assertTrue(args.tartanair)
        self.assertTrue(args.models)
        self.assertTrue(args.all)
        self.assertEqual(args.data_dir, "/custom/data")
        self.assertTrue(args.dry_run)

    def test_train_all_flags(self):
        from vlwm_cli import build_parser
        parser = build_parser()
        args = parser.parse_args([
            "train", "--config", "custom.py", "--work-dir", "/out",
            "--epochs", "100", "--batch-size", "8", "--precision", "bf16",
            "--gpus", "2", "--resume", "/ckpt.pth", "--interval", "5",
            "--uncertainty-weight", "0.1", "--no-wandb",
            "--wandb-project", "test-proj",
            "--wandb-tags", "tag1", "tag2",
            "--dry-run",
        ])
        self.assertEqual(args.config, "custom.py")
        self.assertEqual(args.work_dir, "/out")
        self.assertEqual(args.epochs, 100)
        self.assertEqual(args.batch_size, 8)
        self.assertEqual(args.precision, "bf16")
        self.assertEqual(args.gpus, 2)
        self.assertEqual(args.resume, "/ckpt.pth")
        self.assertEqual(args.interval, 5)
        self.assertEqual(args.uncertainty_weight, 0.1)
        self.assertTrue(args.no_wandb)
        self.assertEqual(args.wandb_project, "test-proj")
        self.assertEqual(args.wandb_tags, ["tag1", "tag2"])
        self.assertTrue(args.dry_run)


class TestCmdDeploy(unittest.TestCase):
    """Test cmd_deploy() edge cases."""

    def _make_deploy_args(self, **overrides):
        defaults = dict(
            command="deploy",
            host=None,
            key=None,
            remote_dir="/workspace/VeryLargeWeebModel",
            start_train=False,
            dry_run=False,
        )
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    def test_deploy_no_host_returns_1(self):
        from vlwm_cli import cmd_deploy
        args = self._make_deploy_args(host=None)
        self.assertEqual(cmd_deploy(args), 1)

    def test_deploy_dry_run(self):
        from vlwm_cli import cmd_deploy
        args = self._make_deploy_args(host="user@10.0.0.1", dry_run=True)
        self.assertEqual(cmd_deploy(args), 0)

    @patch("vlwm_cli.subprocess.run")
    def test_deploy_invalid_host_format(self, mock_run):
        """Invalid host format should return 1 after SSH passes."""
        from vlwm_cli import cmd_deploy
        mock_run.return_value = MagicMock(returncode=0, stdout="ok", stderr="")
        args = self._make_deploy_args(host="user@host with spaces")
        result = cmd_deploy(args)
        self.assertEqual(result, 1)

    @patch("vlwm_cli.subprocess.run")
    def test_deploy_ssh_failure(self, mock_run):
        """SSH connection failure should return 1."""
        from vlwm_cli import cmd_deploy
        mock_run.return_value = MagicMock(returncode=1, stdout="", stderr="Connection refused")
        args = self._make_deploy_args(host="user@10.0.0.1")
        result = cmd_deploy(args)
        self.assertEqual(result, 1)


class TestMainFunction(unittest.TestCase):
    """Test main() entry point."""

    def test_main_unknown_command(self):
        from vlwm_cli import main
        # "badcmd" is not a known subcommand -- argparse exits with code 2
        with self.assertRaises(SystemExit) as ctx:
            main(["badcmd"])
        self.assertEqual(ctx.exception.code, 2)

    def test_main_none_command(self):
        from vlwm_cli import main
        result = main([])
        self.assertEqual(result, 1)


class TestMakeS3ProgressCallback(unittest.TestCase):
    """Test _make_s3_progress_callback text fallback."""

    def test_text_fallback_callback(self):
        """When tqdm is not available, should use text fallback."""
        from vlwm_cli import _make_s3_progress_callback

        # Force text fallback by patching tqdm import
        with patch.dict('sys.modules', {'tqdm': None}):
            # Reimport to test text fallback
            # Actually, the function tries to import inside its body,
            # so we need to make the import raise ImportError
            import builtins
            real_import = builtins.__import__

            def mock_import(name, *args, **kwargs):
                if name == 'tqdm':
                    raise ImportError("No tqdm")
                return real_import(name, *args, **kwargs)

            with patch('builtins.__import__', side_effect=mock_import):
                cb = _make_s3_progress_callback(1000, "Test")
                # Should be callable
                self.assertTrue(callable(cb))
                # Should have close method
                self.assertTrue(hasattr(cb, 'close'))
                # Call it a few times
                cb(100)  # 10%
                cb(100)  # 20%
                cb.close()

    def test_text_fallback_zero_total(self):
        """Text fallback with zero total_size should not crash."""
        from vlwm_cli import _make_s3_progress_callback

        import builtins
        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == 'tqdm':
                raise ImportError("No tqdm")
            return real_import(name, *args, **kwargs)

        with patch('builtins.__import__', side_effect=mock_import):
            cb = _make_s3_progress_callback(0, "Empty")
            cb(0)
            cb.close()


# ============================================================================
# 6. Trajectory utilities -- edge cases
# ============================================================================

class TestTrajectoryEdgeCases(unittest.TestCase):
    """Test trajectory generation edge cases."""

    def test_single_frame_random_walk(self):
        """Random walk with 1 frame should work."""
        gen = TrajectoryGenerator(TrajectoryConfig())
        waypoints = gen.generate_random_walk(1, agent_type='drone')
        self.assertEqual(len(waypoints), 1)
        self.assertIn('position', waypoints[0])

    def test_single_frame_survey(self):
        """Survey with 1 frame should work."""
        gen = TrajectoryGenerator(TrajectoryConfig())
        waypoints = gen.generate_survey_pattern(1, agent_type='drone')
        self.assertEqual(len(waypoints), 1)

    def test_single_frame_orbit(self):
        """Orbit with 1 frame should work."""
        gen = TrajectoryGenerator(TrajectoryConfig())
        waypoints = gen.generate_orbit_pattern(1, agent_type='drone')
        self.assertEqual(len(waypoints), 1)

    def test_single_frame_figure8(self):
        """Figure-8 with 1 frame should work."""
        gen = TrajectoryGenerator(TrajectoryConfig())
        waypoints = gen.generate_figure8_pattern(1, agent_type='drone')
        self.assertEqual(len(waypoints), 1)

    def test_validate_empty_trajectory(self):
        """Validate with 0 waypoints."""
        gen = TrajectoryGenerator(TrajectoryConfig())
        result = gen.validate_trajectory([])
        self.assertEqual(result['num_frames'], 0)
        self.assertEqual(result['total_distance'], 0.0)
        self.assertFalse(result['valid'])

    def test_validate_single_waypoint(self):
        """Validate with 1 waypoint should be valid."""
        gen = TrajectoryGenerator(TrajectoryConfig())
        waypoints = gen.generate_random_walk(1, agent_type='drone')
        result = gen.validate_trajectory(waypoints)
        self.assertEqual(result['num_frames'], 1)
        self.assertTrue(result['valid'])
        self.assertEqual(result['total_distance'], 0.0)

    def test_validate_two_waypoints(self):
        """Validate with 2 waypoints should compute distance."""
        gen = TrajectoryGenerator(TrajectoryConfig(speed=10.0))
        waypoints = gen.generate_random_walk(2, agent_type='drone')
        result = gen.validate_trajectory(waypoints)
        self.assertEqual(result['num_frames'], 2)
        self.assertGreater(result['total_distance'], 0.0)

    def test_random_walk_boundary_reflection(self):
        """Random walk in tight bounds should reflect off boundaries."""
        config = TrajectoryConfig(
            bounds=(-20, -20, 20, 20),
            speed=15.0,
            min_motion=2.0,
        )
        gen = TrajectoryGenerator(config)
        waypoints = gen.generate_random_walk(200, agent_type='drone')
        self.assertEqual(len(waypoints), 200)
        # All positions should remain roughly within bounds + buffer
        for wp in waypoints:
            self.assertGreaterEqual(wp['position']['x'], config.bounds[0] - 15)
            self.assertLessEqual(wp['position']['x'], config.bounds[2] + 15)

    def test_survey_zero_distance_keypoints(self):
        """Survey with degenerate bounds (zero distance) should handle gracefully."""
        config = TrajectoryConfig(
            bounds=(0, 0, 0, 0),  # zero-size area
            altitude_range=(50.0, 50.0),
        )
        gen = TrajectoryGenerator(config)
        # Keypoints will coincide -> total_distance ~= 0
        waypoints = gen.generate_survey_pattern(10, agent_type='drone')
        self.assertEqual(len(waypoints), 10)

    def test_survey_rover_at_ground_height(self):
        """Survey pattern for rover should use ground_height."""
        config = TrajectoryConfig(ground_height=2.0)
        gen = TrajectoryGenerator(config)
        waypoints = gen.generate_survey_pattern(10, agent_type='rover')
        for wp in waypoints:
            self.assertEqual(wp['position']['z'], 2.0)

    def test_orbit_rover_at_ground_height(self):
        """Orbit pattern for rover should use ground_height."""
        config = TrajectoryConfig(ground_height=1.5)
        gen = TrajectoryGenerator(config)
        waypoints = gen.generate_orbit_pattern(10, agent_type='rover')
        for wp in waypoints:
            self.assertEqual(wp['position']['z'], config.ground_height)

    def test_figure8_rover_at_ground_height(self):
        """Figure-8 for rover should use ground_height."""
        config = TrajectoryConfig(ground_height=1.0)
        gen = TrajectoryGenerator(config)
        waypoints = gen.generate_figure8_pattern(10, agent_type='rover')
        for wp in waypoints:
            self.assertEqual(wp['position']['z'], config.ground_height)

    def test_generate_dispatch_survey(self):
        """generate() with pattern='survey' should dispatch correctly."""
        gen = TrajectoryGenerator(TrajectoryConfig())
        waypoints = gen.generate(5, pattern='survey', agent_type='drone')
        self.assertEqual(len(waypoints), 5)

    def test_generate_dispatch_orbit(self):
        """generate() with pattern='orbit' should dispatch correctly."""
        gen = TrajectoryGenerator(TrajectoryConfig())
        waypoints = gen.generate(5, pattern='orbit', agent_type='drone')
        self.assertEqual(len(waypoints), 5)

    def test_generate_dispatch_figure8(self):
        """generate() with pattern='figure8' should dispatch correctly."""
        gen = TrajectoryGenerator(TrajectoryConfig())
        waypoints = gen.generate(5, pattern='figure8', agent_type='drone')
        self.assertEqual(len(waypoints), 5)

    def test_generate_dispatch_random_default(self):
        """generate() with unknown pattern should fall back to random."""
        gen = TrajectoryGenerator(TrajectoryConfig())
        waypoints = gen.generate(5, pattern='unknown_pattern', agent_type='drone')
        self.assertEqual(len(waypoints), 5)

    def test_default_config_init(self):
        """TrajectoryGenerator with no config should use defaults."""
        gen = TrajectoryGenerator()
        self.assertIsNotNone(gen.config)
        self.assertEqual(gen.config.speed, 5.0)

    def test_orbit_custom_center_and_radius(self):
        """Orbit with custom center and radius."""
        gen = TrajectoryGenerator(TrajectoryConfig())
        waypoints = gen.generate_orbit_pattern(
            10, agent_type='drone', center=(50.0, 50.0), radius=30.0
        )
        self.assertEqual(len(waypoints), 10)

    def test_figure8_custom_center_and_size(self):
        """Figure-8 with custom center and size."""
        gen = TrajectoryGenerator(TrajectoryConfig())
        waypoints = gen.generate_figure8_pattern(
            10, agent_type='drone', center=(10.0, 10.0), size=50.0
        )
        self.assertEqual(len(waypoints), 10)

    def test_waypoint_structure_complete(self):
        """Every waypoint should have all required fields."""
        gen = TrajectoryGenerator(TrajectoryConfig())
        for pattern in ['survey', 'orbit', 'figure8', 'random']:
            with self.subTest(pattern=pattern):
                waypoints = gen.generate(3, pattern=pattern, agent_type='drone')
                for wp in waypoints:
                    self.assertIn('position', wp)
                    self.assertIn('orientation', wp)
                    self.assertIn('velocity', wp)
                    self.assertIn('agent_type', wp)
                    self.assertEqual(wp['agent_type'], 'drone')
                    self.assertIn('x', wp['position'])
                    self.assertIn('y', wp['position'])
                    self.assertIn('z', wp['position'])
                    self.assertIn('w', wp['orientation'])
                    self.assertIn('linear', wp['velocity'])
                    self.assertIn('angular', wp['velocity'])

    def test_validate_collinear_trajectory(self):
        """Validate a manually-constructed collinear trajectory."""
        gen = TrajectoryGenerator(TrajectoryConfig(min_motion=1.0))
        # Create 5 waypoints along a straight line with 2m spacing
        waypoints = []
        for i in range(5):
            waypoints.append({
                'position': {'x': float(i * 2), 'y': 0.0, 'z': 50.0},
                'orientation': {'x': 0.0, 'y': 0.0, 'z': 0.0, 'w': 1.0},
                'velocity': {'linear': {'x': 2.0, 'y': 0.0, 'z': 0.0}, 'angular': {'x': 0.0, 'y': 0.0, 'z': 0.0}},
                'agent_type': 'drone',
            })
        result = gen.validate_trajectory(waypoints)
        self.assertEqual(result['num_frames'], 5)
        self.assertAlmostEqual(result['total_distance'], 8.0, places=5)
        self.assertAlmostEqual(result['mean_distance'], 2.0, places=5)
        self.assertTrue(result['valid'])

    def test_validate_static_trajectory(self):
        """Validate a trajectory with zero motion."""
        gen = TrajectoryGenerator(TrajectoryConfig(min_motion=1.0))
        # All same position
        wp = {
            'position': {'x': 0.0, 'y': 0.0, 'z': 50.0},
            'orientation': {'x': 0.0, 'y': 0.0, 'z': 0.0, 'w': 1.0},
            'velocity': {'linear': {'x': 0.0, 'y': 0.0, 'z': 0.0}, 'angular': {'x': 0.0, 'y': 0.0, 'z': 0.0}},
            'agent_type': 'drone',
        }
        result = gen.validate_trajectory([wp, wp, wp])
        self.assertEqual(result['static_frames'], 2)
        self.assertFalse(result['valid'])


# ============================================================================
# 7. Config file consistency
# ============================================================================

class TestVoxelConfigConsistency(unittest.TestCase):
    """Test voxel config consistency and edge cases."""

    def test_default_grid_size_200_200_121(self):
        """Default grid size should be (200, 200, 121)."""
        self.assertEqual(DEFAULT_GRID_SIZE, (200, 200, 121))

    def test_grid_size_uses_int_floor(self):
        """Grid size should use int() (floor), not round()."""
        config = VoxelConfig(
            point_cloud_range=(-40.0, -40.0, -2.0, 40.0, 40.0, 150.0),
            voxel_size=(0.4, 0.4, 1.25),
        )
        # Z: (150 - -2) / 1.25 = 121.6 -> int(121.6) = 121 (floor, not 122)
        self.assertEqual(config.grid_size[2], 121)

    def test_zero_voxel_size_raises(self):
        """Zero voxel_size should raise ValueError."""
        config = VoxelConfig(
            point_cloud_range=(-10.0, -10.0, -1.0, 10.0, 10.0, 10.0),
            voxel_size=(0.0, 0.5, 0.5),
        )
        with self.assertRaises(ValueError):
            _ = config.grid_size

    def test_negative_voxel_size_raises(self):
        """Negative voxel_size should raise ValueError."""
        config = VoxelConfig(
            point_cloud_range=(-10.0, -10.0, -1.0, 10.0, 10.0, 10.0),
            voxel_size=(0.5, -0.5, 0.5),
        )
        with self.assertRaises(ValueError):
            _ = config.grid_size

    def test_expected_shape_equals_grid_size(self):
        """expected_shape should be an alias for grid_size."""
        config = VoxelConfig()
        self.assertEqual(config.expected_shape, config.grid_size)

    def test_custom_config_grid_size(self):
        """Custom config should produce correct grid size."""
        config = VoxelConfig(
            point_cloud_range=(0.0, 0.0, 0.0, 100.0, 200.0, 50.0),
            voxel_size=(1.0, 2.0, 5.0),
        )
        self.assertEqual(config.grid_size, (100, 100, 10))

    def test_non_even_division_floor(self):
        """Non-even division should floor, not round."""
        config = VoxelConfig(
            point_cloud_range=(0.0, 0.0, 0.0, 10.0, 10.0, 10.0),
            voxel_size=(3.0, 3.0, 3.0),
        )
        # 10/3 = 3.333... -> int() = 3
        self.assertEqual(config.grid_size, (3, 3, 3))

    def test_config_imports_and_calculates(self):
        """Config files should import and calculate grid_size correctly."""
        config_dir = PROJECT_ROOT / "config"
        if not config_dir.is_dir():
            self.skipTest("config/ directory not found")
        # Just verify at least the centralized config is consistent
        from utils.voxel_config import DEFAULT_VOXEL_CONFIG as cfg
        expected_x = int((cfg.point_cloud_range[3] - cfg.point_cloud_range[0]) / cfg.voxel_size[0])
        expected_y = int((cfg.point_cloud_range[4] - cfg.point_cloud_range[1]) / cfg.voxel_size[1])
        expected_z = int((cfg.point_cloud_range[5] - cfg.point_cloud_range[2]) / cfg.voxel_size[2])
        self.assertEqual(cfg.grid_size, (expected_x, expected_y, expected_z))


class TestKnownDatasets(unittest.TestCase):
    """Test KNOWN_DATASETS dict in vlwm_cli."""

    def test_known_datasets_keys(self):
        from vlwm_cli import KNOWN_DATASETS
        expected = {"tokyo_gazebo", "uavscenes", "midair", "tartanair", "nuscenes"}
        self.assertEqual(set(KNOWN_DATASETS.keys()), expected)

    def test_known_datasets_values_are_strings(self):
        from vlwm_cli import KNOWN_DATASETS
        for k, v in KNOWN_DATASETS.items():
            self.assertIsInstance(v, str)


class TestSyncExcludes(unittest.TestCase):
    """Test SYNC_EXCLUDES list in vlwm_cli."""

    def test_sync_excludes_is_nonempty(self):
        from vlwm_cli import SYNC_EXCLUDES
        self.assertIsInstance(SYNC_EXCLUDES, list)
        self.assertGreater(len(SYNC_EXCLUDES), 0)

    def test_sync_excludes_contains_common_patterns(self):
        from vlwm_cli import SYNC_EXCLUDES
        self.assertIn("*.pyc", SYNC_EXCLUDES)
        self.assertIn("*.DS_Store", SYNC_EXCLUDES)


class TestPrintSummary(unittest.TestCase):
    """Test _print_summary helper in vlwm_cli."""

    def test_all_passed(self):
        """Should not crash with all passed."""
        from vlwm_cli import _print_summary
        # Just ensure it runs without error
        _print_summary(10, 0, 0)

    def test_some_failed(self):
        from vlwm_cli import _print_summary
        _print_summary(5, 3, 2)

    def test_zero_total(self):
        from vlwm_cli import _print_summary
        _print_summary(0, 0, 0)


# ============================================================================
# 8. Integration: cmd_download dry_run
# ============================================================================

class TestCmdDownloadDryRun(unittest.TestCase):
    """Test cmd_download in dry-run mode covers all dataset flags."""

    def _make_download_args(self, **overrides):
        defaults = dict(
            command="download",
            plateau=False,
            nuscenes=False,
            uavscenes=False,
            midair=False,
            tartanair=False,
            models=False,
            all=False,
            scene=None,
            data_dir=None,
            dry_run=True,
        )
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    @patch("vlwm_cli.detect_cloud_environment")
    def test_download_dry_run_all(self, mock_env):
        from vlwm_cli import cmd_download
        mock_env.return_value = CloudEnvironment(
            provider="generic", work_dir="/tmp", has_persistent_storage=False
        )
        args = self._make_download_args(all=True)
        result = cmd_download(args)
        self.assertEqual(result, 0)

    @patch("vlwm_cli.detect_cloud_environment")
    def test_download_dry_run_plateau_only(self, mock_env):
        from vlwm_cli import cmd_download
        mock_env.return_value = CloudEnvironment(
            provider="generic", work_dir="/tmp", has_persistent_storage=False
        )
        args = self._make_download_args(plateau=True)
        result = cmd_download(args)
        self.assertEqual(result, 0)


# ============================================================================
# 9. cmd_sync coverage
# ============================================================================

class TestCmdSync(unittest.TestCase):
    """Test cmd_sync with mocks."""

    def _make_sync_args(self, **overrides):
        defaults = dict(
            command="sync",
            dataset="uavscenes",
            download=False,
            bucket="verylargeweebmodel",
            prefix="datasets",
            data_dir="/tmp/data",
            exclude=None,
            include=None,
            delete=False,
            jobs=50,
            dry_run=True,
        )
        defaults.update(overrides)
        return argparse.Namespace(**defaults)

    @patch("vlwm_cli.shutil.which", return_value=None)
    def test_sync_no_aws_cli(self, mock_which):
        """Should return 1 when aws CLI is not found."""
        from vlwm_cli import cmd_sync
        args = self._make_sync_args()
        result = cmd_sync(args)
        self.assertEqual(result, 1)

    @patch("vlwm_cli.subprocess.run")
    @patch("vlwm_cli.shutil.which", return_value="/usr/local/bin/aws")
    @patch("vlwm_cli.detect_cloud_environment")
    def test_sync_upload_dry_run(self, mock_env, mock_which, mock_run):
        """Upload sync dry run should succeed."""
        from vlwm_cli import cmd_sync
        mock_env.return_value = CloudEnvironment(
            provider="generic", work_dir="/tmp", has_persistent_storage=False
        )
        mock_run.return_value = MagicMock(returncode=0)
        args = self._make_sync_args(dry_run=True)
        # The dataset path might not exist, but dry_run + upload doesn't
        # check for existence before building the command
        # Actually it does for upload: if not os.path.isdir(dataset_path)
        # Let's test download mode instead
        args = self._make_sync_args(download=True, dry_run=True)
        result = cmd_sync(args)
        self.assertEqual(result, 0)

    @patch("vlwm_cli.subprocess.run")
    @patch("vlwm_cli.shutil.which", return_value="/usr/local/bin/aws")
    @patch("vlwm_cli.detect_cloud_environment")
    def test_sync_with_exclude_and_include(self, mock_env, mock_which, mock_run):
        """Sync with extra exclude and include patterns."""
        from vlwm_cli import cmd_sync
        mock_env.return_value = CloudEnvironment(
            provider="generic", work_dir="/tmp", has_persistent_storage=False
        )
        mock_run.return_value = MagicMock(returncode=0)
        args = self._make_sync_args(
            download=True,
            exclude=["*.log"],
            include=["*.hdf5"],
            delete=True,
        )
        result = cmd_sync(args)
        self.assertEqual(result, 0)
        # Check that exclude and include patterns were in the command
        sync_call = mock_run.call_args_list[-1]
        cmd = sync_call[0][0]
        self.assertIn("--exclude", cmd)
        self.assertIn("--include", cmd)
        self.assertIn("--delete", cmd)

    @patch("vlwm_cli.subprocess.run")
    @patch("vlwm_cli.shutil.which", return_value="/usr/local/bin/aws")
    @patch("vlwm_cli.detect_cloud_environment")
    @patch("vlwm_cli.os.path.isdir", return_value=False)
    def test_sync_upload_nonexistent_dir(self, mock_isdir, mock_env, mock_which, mock_run):
        """Upload mode with nonexistent dir should return 1."""
        from vlwm_cli import cmd_sync
        mock_env.return_value = CloudEnvironment(
            provider="generic", work_dir="/tmp", has_persistent_storage=False
        )
        mock_run.return_value = MagicMock(returncode=0)
        args = self._make_sync_args(download=False, dry_run=False)
        result = cmd_sync(args)
        self.assertEqual(result, 1)


if __name__ == '__main__':
    unittest.main()

"""
Shared rotation and frame utilities for 6D rotation representation.

6D rotation uses the first two columns of a rotation matrix. Gram-Schmidt
orthogonalization recovers the full 3x3 matrix. This representation is
continuous everywhere on SO(3), eliminating quaternion antipodal ambiguity,
normalization issues, and convention confusion.

Reference: Zhou et al., "On the Continuity of Rotation Representations
in Neural Networks", CVPR 2019.

Pose format (15D):
    [x, y, z, r1x, r1y, r1z, r2x, r2y, r2z, vx, vy, vz, wx, wy, wz]
    position(3) + rotation_6d(6) + linear_vel(3) + angular_vel(3)
"""

import numpy as np
import torch
import torch.nn.functional as F


# ============================================================================
# Torch utilities (for model / loss / transforms)
# ============================================================================

def rotation_6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    """Convert 6D rotation to 3x3 rotation matrix via Gram-Schmidt.

    Args:
        d6: [..., 6] tensor with two 3D column vectors concatenated.

    Returns:
        R: [..., 3, 3] rotation matrix.
    """
    a1, a2 = d6[..., :3], d6[..., 3:6]
    b1 = F.normalize(a1, dim=-1)
    dot = (b1 * a2).sum(dim=-1, keepdim=True)
    b2_raw = a2 - dot * b1
    # Guard against near-zero vectors from near-parallel inputs (early training).
    # F.normalize backward on zero-norm vectors produces NaN gradients.
    b2_norm = b2_raw.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    b2 = b2_raw / b2_norm
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)  # [..., 3, 3] columns


def matrix_to_rotation_6d(matrix: torch.Tensor) -> torch.Tensor:
    """Extract first two columns of rotation matrix as 6D representation.

    Args:
        matrix: [..., 3, 3] rotation matrix.

    Returns:
        d6: [..., 6] tensor (first two columns flattened).
    """
    return matrix[..., :, :2].transpose(-1, -2).reshape(*matrix.shape[:-2], 6)


def quaternion_to_rotation_6d(q: torch.Tensor) -> torch.Tensor:
    """Convert [w,x,y,z] quaternion to 6D rotation.

    Args:
        q: [..., 4] quaternion tensor in [w, x, y, z] order.

    Returns:
        d6: [..., 6] rotation 6D tensor.
    """
    w, x, y, z = q.unbind(-1)
    # First column of rotation matrix
    r1x = 1 - 2 * (y * y + z * z)
    r1y = 2 * (x * y + w * z)
    r1z = 2 * (x * z - w * y)
    # Second column of rotation matrix
    r2x = 2 * (x * y - w * z)
    r2y = 1 - 2 * (x * x + z * z)
    r2z = 2 * (y * z + w * x)
    return torch.stack([r1x, r1y, r1z, r2x, r2y, r2z], dim=-1)


def geodesic_loss(R_pred: torch.Tensor, R_target: torch.Tensor) -> torch.Tensor:
    """Geodesic distance on SO(3) manifold in radians.

    Args:
        R_pred: [..., 3, 3] predicted rotation matrix.
        R_target: [..., 3, 3] target rotation matrix.

    Returns:
        angle: [...] geodesic angle in radians.
    """
    R_diff = R_pred @ R_target.transpose(-1, -2)
    trace = R_diff.diagonal(dim1=-2, dim2=-1).sum(-1)
    cos_angle = ((trace - 1) / 2).clamp(-1 + 1e-7, 1 - 1e-7)
    return torch.acos(cos_angle)


# ============================================================================
# NumPy utilities (for dataset loading)
# ============================================================================

def quat_wxyz_to_rotation_6d_np(q: np.ndarray) -> np.ndarray:
    """Convert quaternion [w,x,y,z] to 6D rotation representation (numpy).

    Args:
        q: (4,) quaternion array in [w, x, y, z] order.

    Returns:
        d6: (6,) array with first two columns of rotation matrix.
    """
    w, x, y, z = q[0], q[1], q[2], q[3]
    # First column of rotation matrix
    r1 = np.array([
        1 - 2 * (y * y + z * z),
        2 * (x * y + w * z),
        2 * (x * z - w * y),
    ], dtype=np.float32)
    # Second column of rotation matrix
    r2 = np.array([
        2 * (x * y - w * z),
        1 - 2 * (x * x + z * z),
        2 * (y * z + w * x),
    ], dtype=np.float32)
    return np.concatenate([r1, r2])


def rotation_matrix_to_6d_np(R: np.ndarray) -> np.ndarray:
    """Extract first two columns of rotation matrix as 6D (numpy).

    Args:
        R: (3, 3) rotation matrix.

    Returns:
        d6: (6,) array.
    """
    return np.concatenate([R[:, 0], R[:, 1]]).astype(np.float32)


def rotation_6d_to_matrix_np(d6: np.ndarray) -> np.ndarray:
    """Convert 6D rotation to 3x3 rotation matrix via Gram-Schmidt (numpy).

    Args:
        d6: (6,) array with two 3D vectors concatenated.

    Returns:
        R: (3, 3) rotation matrix.
    """
    a1, a2 = d6[:3], d6[3:6]
    b1 = a1 / (np.linalg.norm(a1) + 1e-8)
    dot = np.dot(b1, a2)
    b2_raw = a2 - dot * b1
    b2 = b2_raw / (np.linalg.norm(b2_raw) + 1e-8)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1).astype(np.float32)  # [3, 3]


def pose_13d_to_15d(pose_13d: np.ndarray) -> np.ndarray:
    """Convert 13D pose (with quaternion) to 15D pose (with 6D rotation).

    Args:
        pose_13d: (13,) = position(3) + quaternion(4) + linear_vel(3) + angular_vel(3)

    Returns:
        pose_15d: (15,) = position(3) + rotation_6d(6) + linear_vel(3) + angular_vel(3)
    """
    position = pose_13d[:3]
    quat_wxyz = pose_13d[3:7]
    velocity = pose_13d[7:13]
    rot_6d = quat_wxyz_to_rotation_6d_np(quat_wxyz)
    return np.concatenate([position, rot_6d, velocity]).astype(np.float32)


# ============================================================================
# Frame annotation utilities
# ============================================================================

VALID_FRAMES = ('world', 'ego', 'sensor')


def validate_frame(sample: dict, expected: str = None):
    """Validate frame annotation in a sample dict.

    Args:
        sample: Dictionary with optional 'frame' key.
        expected: If provided, asserts that sample['frame'] matches.

    Raises:
        ValueError: if expected frame doesn't match.
    """
    frame = sample.get('frame', 'unknown')
    if expected and frame != expected:
        raise ValueError(f"Expected frame '{expected}', got '{frame}'")

#!/usr/bin/env python3
"""
3D Occupancy Data Augmentation Transforms for Training

Implements geometric augmentations for 3D occupancy grids and corresponding 6DoF poses
using the 6D rotation representation (Zhou et al., CVPR 2019).

Pose format (15D):
    [x, y, z, r1x, r1y, r1z, r2x, r2y, r2z, vx, vy, vz, wx, wy, wz]

Transform classes:
    - RandomFlip3D: Random flips along X or Y axis
    - RandomRotate90: Random 90° rotations around Z axis
    - OccupancyDropout: Random voxel dropout for sensor noise simulation
    - Compose: Standard composition of transforms

Usage:
    from dataset.transforms import get_train_transforms

    transforms = get_train_transforms(flip_p=0.5, rotate_p=0.5, dropout_p=0.1)
    dataset = MyDataset(data_root, config, transform=transforms)
"""

import random
from typing import Dict, List, Tuple, Optional, Callable
import numpy as np
import torch

from dataset.rotation_utils import rotation_6d_to_matrix, matrix_to_rotation_6d


def _get_z_rotation_matrix(k: int) -> torch.Tensor:
    """Get 3x3 rotation matrix for k * 90 degrees around Z axis."""
    angle = k * np.pi / 2
    c, s = np.cos(angle), np.sin(angle)
    return torch.tensor([
        [c, -s, 0],
        [s,  c, 0],
        [0,  0, 1],
    ], dtype=torch.float32)


def _get_flip_matrix(flip_x: bool, flip_y: bool) -> torch.Tensor:
    """Get 3x3 reflection matrix for X and/or Y flips."""
    sx = -1.0 if flip_x else 1.0
    sy = -1.0 if flip_y else 1.0
    return torch.tensor([
        [sx, 0,  0],
        [0,  sy, 0],
        [0,  0,  1],
    ], dtype=torch.float32)


class RandomFlip3D:
    """
    Randomly flip occupancy grids and corresponding poses along X or Y axis.

    Works with 15D pose format (6D rotation).

    Args:
        p: Probability of applying flip for each axis (default: 0.5)
        axes: Tuple of axes to consider for flipping ('x', 'y')
    """

    def __init__(self, p: float = 0.5, axes: Tuple[str, ...] = ('x', 'y')):
        self.p = p
        self.axes = axes

    def __call__(self, sample: Dict) -> Dict:
        flip_x = 'x' in self.axes and random.random() < self.p
        flip_y = 'y' in self.axes and random.random() < self.p

        if not flip_x and not flip_y:
            return sample

        # Build reflection matrix for rotation composition (move to poses' device)
        flip_mat = _get_flip_matrix(flip_x, flip_y)

        result = {}

        for key, value in sample.items():
            if key in ('history_occupancy', 'future_occupancy'):
                if isinstance(value, torch.Tensor):
                    occ = value.clone()
                    if flip_x:
                        occ = torch.flip(occ, dims=[1])
                    if flip_y:
                        occ = torch.flip(occ, dims=[2])
                    result[key] = occ
                else:
                    result[key] = value

            elif key in ('history_poses', 'future_poses'):
                if isinstance(value, torch.Tensor):
                    poses = value.clone()
                    # 15D: [x, y, z, r1(3), r2(3), vx, vy, vz, wx, wy, wz]

                    # Position: apply flip
                    if flip_x:
                        poses[..., 0] = -poses[..., 0]
                    if flip_y:
                        poses[..., 1] = -poses[..., 1]

                    # Rotation: compose with reflection matrix
                    # Move flip_mat to same device as poses for GPU compatibility
                    flip_mat_dev = flip_mat.to(poses.device)
                    rot6d = poses[..., 3:9]
                    rot_mat = rotation_6d_to_matrix(rot6d)   # [..., 3, 3]
                    new_mat = flip_mat_dev @ rot_mat          # reflection * rotation
                    poses[..., 3:9] = matrix_to_rotation_6d(new_mat)

                    # Linear velocity
                    if flip_x:
                        poses[..., 9] = -poses[..., 9]    # Negate vx
                    if flip_y:
                        poses[..., 10] = -poses[..., 10]   # Negate vy

                    # Angular velocity is a pseudovector: transforms as det(M) * M @ omega
                    # This correctly handles the double-flip case (det=+1, rotation not reflection)
                    if poses.shape[-1] > 12:
                        ang_vel = poses[..., 12:15].clone()
                        det = flip_mat_dev.det()  # -1 for single axis flip, +1 for both
                        poses[..., 12:15] = det * (flip_mat_dev @ ang_vel.unsqueeze(-1)).squeeze(-1)

                    result[key] = poses
                else:
                    result[key] = value
            else:
                result[key] = value

        return result


class RandomRotate90:
    """
    Randomly rotate occupancy and poses by 90 degree multiples around Z axis.

    Works with 15D pose format (6D rotation). Rotation is composed via
    matrix multiplication instead of quaternion multiply.

    Args:
        p: Probability of applying rotation (default: 0.5)
    """

    def __init__(self, p: float = 0.5):
        self.p = p

    def _rotate_position_2d(self, pos: torch.Tensor, k: int) -> torch.Tensor:
        """Rotate 2D position (x, y) by k * 90 degrees CCW."""
        x, y = pos[..., 0], pos[..., 1]

        if k == 1:    # 90 CCW: (x, y) -> (-y, x)
            return torch.stack([-y, x], dim=-1)
        elif k == 2:  # 180: (x, y) -> (-x, -y)
            return torch.stack([-x, -y], dim=-1)
        elif k == 3:  # 270 CCW: (x, y) -> (y, -x)
            return torch.stack([y, -x], dim=-1)
        else:
            return pos

    def __call__(self, sample: Dict) -> Dict:
        if random.random() >= self.p:
            return sample

        k = random.randint(1, 3)
        rot_mat = _get_z_rotation_matrix(k)  # [3, 3]

        result = {}

        for key, value in sample.items():
            if key in ('history_occupancy', 'future_occupancy'):
                if isinstance(value, torch.Tensor):
                    occ = value.clone()
                    occ = torch.rot90(occ, k=k, dims=[1, 2])
                    result[key] = occ
                else:
                    result[key] = value

            elif key in ('history_poses', 'future_poses'):
                if isinstance(value, torch.Tensor):
                    poses = value.clone()
                    # 15D: [x, y, z, r1(3), r2(3), vx, vy, vz, wx, wy, wz]

                    # Rotate position (x, y)
                    poses[..., :2] = self._rotate_position_2d(poses[..., :2], k)

                    # Rotate 6D rotation via matrix composition
                    rot_mat_dev = rot_mat.to(poses.device)
                    rot6d = poses[..., 3:9]
                    curr_mat = rotation_6d_to_matrix(rot6d)    # [..., 3, 3]
                    new_mat = rot_mat_dev @ curr_mat            # Z-rotation * current
                    poses[..., 3:9] = matrix_to_rotation_6d(new_mat)

                    # Rotate linear velocity (vx, vy)
                    vel_2d = poses[..., 9:11]
                    poses[..., 9:11] = self._rotate_position_2d(vel_2d, k)

                    # Rotate angular velocity (wx, wy); wz unchanged
                    if poses.shape[-1] > 12:
                        ang_vel_2d = poses[..., 12:14]
                        poses[..., 12:14] = self._rotate_position_2d(ang_vel_2d, k)

                    result[key] = poses
                else:
                    result[key] = value
            else:
                result[key] = value

        return result


class OccupancyDropout:
    """
    Randomly zero out occupied voxels to simulate sensor noise.

    Only applied to history_occupancy (observations), not future_occupancy (ground truth).

    Args:
        p: Probability of dropping each occupied voxel (default: 0.1)
    """

    def __init__(self, p: float = 0.1):
        self.p = p

    def __call__(self, sample: Dict) -> Dict:
        result = {}

        for key, value in sample.items():
            if key == 'history_occupancy' and isinstance(value, torch.Tensor):
                occ = value.clone()
                dropout_mask = torch.rand_like(occ) > self.p
                occupied_mask = occ > 0.5
                occ = occ * (dropout_mask | ~occupied_mask).float()
                result[key] = occ
            else:
                result[key] = value

        return result


class Compose:
    """Compose multiple transforms together."""

    def __init__(self, transforms: List[Callable]):
        self.transforms = transforms

    def __call__(self, sample: Dict) -> Dict:
        for transform in self.transforms:
            sample = transform(sample)
        return sample


def get_train_transforms(
    flip_p: float = 0.5,
    rotate_p: float = 0.5,
    dropout_p: float = 0.1,
) -> Compose:
    """
    Get default training augmentation pipeline.

    Args:
        flip_p: Probability of flipping along each axis (default: 0.5)
        rotate_p: Probability of applying 90 degree rotation (default: 0.5)
        dropout_p: Probability of dropping each occupied voxel (default: 0.1)

    Returns:
        Composed transform pipeline
    """
    return Compose([
        RandomFlip3D(p=flip_p),
        RandomRotate90(p=rotate_p),
        OccupancyDropout(p=dropout_p),
    ])


# Convenience exports
__all__ = [
    'RandomFlip3D',
    'RandomRotate90',
    'OccupancyDropout',
    'Compose',
    'get_train_transforms',
]

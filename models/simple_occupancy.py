"""
SimpleOccupancyModel — 3DoF occupancy prediction model.

Predicts future occupancy grids and 3DoF poses (x, y, yaw) for ground vehicles.
For full 6DoF (aerial vehicles), use OccWorld6DoF model instead.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset.rotation_utils import rotation_6d_to_matrix, matrix_to_rotation_6d


class SimpleOccupancyModel(nn.Module):
    """
    3DoF Occupancy prediction model for ground vehicles.

    Predicts:
    - Future occupancy grids
    - Future 3DoF poses (x, y, yaw) for ground vehicles

    For full 6DoF (aerial vehicles), use OccWorld6DoF model instead.
    """

    def __init__(self, config):
        super().__init__()

        # Get dimensions from config
        self.history_frames = getattr(config, 'history_frames', 4)
        self.future_frames = getattr(config, 'future_frames', 6)

        grid_size = getattr(config, 'grid_size', [200, 200, 121])
        self.grid_x, self.grid_y, self.grid_z = grid_size

        # 3DoF: x, y, yaw (for ground vehicles)
        # vs 6DoF: x, y, z, qx, qy, qz, qw
        self.pose_dim = 15  # Input pose dim (6D rotation format)
        self.output_pose_dim = 15  # Output all pose components
        self.latent_dim = 256

        # Simple 3D encoder for occupancy
        # GroupNorm: works with batch_size=1 and multi-GPU (no batch statistics)
        self.encoder = nn.Sequential(
            nn.Conv3d(self.history_frames, 64, kernel_size=3, padding=1),
            nn.GroupNorm(16, 64),
            nn.ReLU(inplace=True),
            nn.Conv3d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(32, 128),
            nn.ReLU(inplace=True),
            nn.Conv3d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(32, 256),
            nn.ReLU(inplace=True),
        )

        # Adaptive pooling for fixed-size output
        self.adaptive_pool = nn.AdaptiveAvgPool3d((4, 4, 4))

        # Pose encoder - processes history poses
        self.pose_encoder = nn.Sequential(
            nn.Linear(self.pose_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, self.latent_dim),
        )

        # Fusion layer - combines spatial and pose features
        spatial_features = 256 * 4 * 4 * 4
        self.spatial_proj = nn.Linear(spatial_features, self.latent_dim)
        self.fusion = nn.Sequential(
            nn.Linear(self.latent_dim * 2, self.latent_dim),
            nn.ReLU(),
            nn.Linear(self.latent_dim, self.latent_dim),
        )

        # Temporal modeling (LSTM)
        self.temporal = nn.LSTM(
            input_size=self.latent_dim,
            hidden_size=self.latent_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.1,
        )

        # Decoder for future occupancy
        self.to_spatial = nn.Linear(self.latent_dim, 256 * 4 * 4 * 4)
        self.decoder = nn.Sequential(
            nn.ConvTranspose3d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(32, 128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose3d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(16, 64),
            nn.ReLU(inplace=True),
            nn.Conv3d(64, self.future_frames, kernel_size=3, padding=1),
        )

        # Pose decoder - predicts future poses autoregressively
        self.pose_gru = nn.GRUCell(self.pose_dim + self.latent_dim, self.latent_dim)
        self.pose_out = nn.Linear(self.latent_dim, self.output_pose_dim)

    def forward(self, history_occupancy, history_poses=None, future_poses=None):
        """
        Forward pass.

        Args:
            history_occupancy: [B, T_h, X, Y, Z] - Past occupancy grids
            history_poses: [B, T_h, 15] - Past poses (6D rotation format)
            future_poses: [B, T_f, 15] - Future poses (for teacher forcing, optional)

        Returns:
            Dict with:
                - future_occupancy: [B, T_f, X, Y, Z]
                - future_poses: [B, T_f, 15] (if history_poses provided)
        """
        batch_size = history_occupancy.shape[0]
        device = history_occupancy.device
        target_shape = history_occupancy.shape[2:]  # [X, Y, Z]

        # Encode spatial features from occupancy
        x = history_occupancy.float()
        encoded = self.encoder(x)  # [B, 256, X/4, Y/4, Z/4]
        pooled = self.adaptive_pool(encoded)  # [B, 256, 4, 4, 4]
        spatial_flat = pooled.view(batch_size, -1)  # [B, 256*4*4*4]
        spatial_proj = self.spatial_proj(spatial_flat)  # [B, latent_dim]

        # Encode poses if available
        if history_poses is not None:
            # Encode each pose in history
            B, T, D = history_poses.shape
            poses_flat = history_poses.view(B * T, D)
            pose_features = self.pose_encoder(poses_flat).view(B, T, -1)  # [B, T, latent_dim]

            # Fuse spatial and pose features for each timestep
            spatial_expanded = spatial_proj.unsqueeze(1).expand(-1, T, -1)  # [B, T, latent_dim]
            fused_seq = torch.cat([spatial_expanded, pose_features], dim=-1)  # [B, T, latent_dim*2]
            fused_seq = self.fusion(fused_seq.reshape(B * T, -1)).reshape(B, T, -1)  # [B, T, latent_dim]
        else:
            fused_seq = spatial_proj.unsqueeze(1)  # [B, 1, latent_dim]

        # Temporal modeling over full history sequence
        temporal_out, (h_n, c_n) = self.temporal(fused_seq)
        context = h_n[-1]  # [B, latent_dim]

        # Decode future occupancy
        spatial_for_decode = self.to_spatial(context)  # [B, 256*4*4*4]
        spatial_for_decode = spatial_for_decode.view(batch_size, 256, 4, 4, 4)
        future_occ_logits = self.decoder(spatial_for_decode)  # [B, T_f, X', Y', Z']

        # Resize to match target dimensions
        if future_occ_logits.shape[2:] != target_shape:
            future_occ_logits = F.interpolate(
                future_occ_logits,
                size=target_shape,
                mode='trilinear',
                align_corners=False
            )

        future_occupancy = torch.sigmoid(future_occ_logits)

        # Predict future poses if history poses are available
        predicted_poses = None
        if history_poses is not None:
            predicted_poses = []
            last_pose = history_poses[:, -1, :]  # [B, 15]
            hidden = context  # Use context as initial hidden state

            for t in range(self.future_frames):
                # Combine last pose with context
                inp = torch.cat([last_pose, context], dim=-1)
                hidden = self.pose_gru(inp, hidden)
                pose_delta = self.pose_out(hidden)

                # Position: additive residual
                new_pos = last_pose[..., :3] + pose_delta[..., :3]

                # Orientation: matrix multiplication (proper SO(3) composition)
                delta_rot6d = pose_delta[..., 3:9]
                current_rot6d = last_pose[..., 3:9]
                delta_mat = rotation_6d_to_matrix(delta_rot6d)
                current_mat = rotation_6d_to_matrix(current_rot6d)
                new_mat = current_mat @ delta_mat
                new_rot6d = matrix_to_rotation_6d(new_mat)

                # Velocity: additive residual
                new_vel = last_pose[..., 9:] + pose_delta[..., 9:]

                current_pose = torch.cat([new_pos, new_rot6d, new_vel], dim=-1)
                predicted_poses.append(current_pose)
                last_pose = current_pose

            predicted_poses = torch.stack(predicted_poses, dim=1)  # [B, T_f, 15]

        # Return dict for consistency with 6DoF model
        if predicted_poses is not None:
            return {
                'future_occupancy': future_occupancy,
                'future_poses': predicted_poses,
            }
        else:
            # For backwards compatibility, return just occupancy
            return future_occupancy

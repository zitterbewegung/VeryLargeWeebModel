"""
Occupancy loss functions for sparse voxel grid prediction.

Handles extreme class imbalance (~0.83% occupied voxels) with:
- Focal Loss: down-weights easy (empty) voxels, focuses on hard (occupied) examples
- Dice Loss: optimizes overlap
- Lovász-Softmax Loss: directly optimizes IoU via Lovász extension
- Mean-matching: prevents collapse to all-zeros
- Recall loss: penalizes missed occupied voxels
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss for extremely imbalanced binary classification.

    Focal loss down-weights easy examples (empty voxels) and focuses on hard examples
    (occupied voxels). Much better than weighted BCE for sparse occupancy grids.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        alpha: Weight for positive class (occupied). Set high for sparse data (e.g., 0.95 for 1% occupancy)
        gamma: Focusing parameter. Higher = more focus on hard examples. Default 2.0 works well.
        dynamic_alpha: If True, alpha is computed per-batch from actual occupancy ratio.
    """

    def __init__(self, alpha=0.95, gamma=2.0, dynamic_alpha=False):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.dynamic_alpha = dynamic_alpha

    def forward(self, pred, target):
        # Clamp predictions to avoid log(0)
        pred = pred.clamp(min=1e-7, max=1 - 1e-7)

        # Binary cross entropy per element
        bce = -target * torch.log(pred) - (1 - target) * torch.log(1 - pred)

        # Focal weight: (1 - p_t)^gamma
        p_t = torch.where(target == 1, pred, 1 - pred)
        focal_weight = (1 - p_t) ** self.gamma

        # Alpha weight: alpha for positive, (1-alpha) for negative
        alpha = self._get_alpha(target)
        alpha_weight = torch.where(target == 1, alpha, 1 - alpha)

        focal_loss = alpha_weight * focal_weight * bce
        return focal_loss.mean()

    def _get_alpha(self, target):
        """Return alpha, adapting to batch occupancy ratio if dynamic."""
        if self.dynamic_alpha:
            if target.numel() == 0:
                return self.alpha
            occupied_ratio = target.sum() / target.numel()
            return (1.0 - occupied_ratio).clamp(min=0.5, max=0.999)
        return self.alpha


class LovaszBinaryLoss(nn.Module):
    """Lovász-Softmax loss for binary occupancy prediction.

    Directly optimizes the IoU (Jaccard index) using the Lovász extension,
    a tight convex surrogate that computes exact subgradients of IoU.

    Reference: Berman et al., "The Lovász-Softmax loss" (CVPR 2018)
    """

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_flat = pred.reshape(-1)
        target_flat = target.reshape(-1).float()

        if target_flat.numel() == 0:
            return pred_flat.sum() * 0.0

        errors = (target_flat - pred_flat).abs()
        errors_sorted, perm = torch.sort(errors, dim=0, descending=True)
        target_sorted = target_flat[perm]

        grad = self._lovasz_grad(target_sorted)
        return torch.dot(errors_sorted, grad)

    @staticmethod
    def _lovasz_grad(gt_sorted: torch.Tensor) -> torch.Tensor:
        """Gradient of Lovász extension w.r.t sorted errors (Alg. 1 in paper)."""
        p = len(gt_sorted)
        gts = gt_sorted.sum()
        intersection = gts - gt_sorted.cumsum(0)
        union = gts + (1.0 - gt_sorted).cumsum(0)
        jaccard = 1.0 - intersection / (union + 1e-8)
        if p > 1:
            jaccard[1:] = jaccard[1:] - jaccard[:-1]
        return jaccard


class OccupancyLoss(nn.Module):
    """
    Combined Focal + Dice + Mean-matching loss for sparse occupancy prediction.

    Uses:
    - Focal Loss: handles extreme class imbalance
    - Dice Loss: optimizes for overlap
    - Mean-matching: prevents collapse to all-zeros by ensuring pred mean ≈ target mean

    Args:
        focal_alpha: Weight for occupied class (0.99 for ~1% occupancy)
        focal_gamma: Focusing parameter (2.0 = standard)
        dice_weight: Weight for Dice loss
        mean_weight: Weight for mean-matching regularization
        smooth: Smoothing factor for Dice loss
    """

    def __init__(self, focal_alpha=0.99, focal_gamma=2.0, dynamic_alpha=True, dice_weight=1.0,
                 mean_weight=10.0, lovasz_weight=1.0, recall_weight=2.0, smooth=1.0, temporal_decay=0.0):
        super().__init__()
        self.focal_loss = FocalLoss(alpha=focal_alpha, gamma=focal_gamma, dynamic_alpha=dynamic_alpha)
        self.dice_weight = dice_weight
        self.mean_weight = mean_weight
        self.lovasz_loss = LovaszBinaryLoss()
        self.lovasz_weight = lovasz_weight
        self.recall_weight = recall_weight
        self.smooth = smooth
        self.temporal_decay = temporal_decay
        self._debug_counter = 0
        # Store last loss components for logging
        self._last_components = {}

    def get_loss_components(self):
        """Return the last computed loss components for logging."""
        return self._last_components

    def _weighted_focal(self, pred, target):
        """Compute focal loss with optional temporal decay weights.

        When temporal_decay > 0 and input has a time dimension (ndim >= 5),
        earlier timesteps get higher weight via exponential decay:
            w_t = exp(-decay * t), normalized so mean weight = 1.
        """
        if self.temporal_decay > 0 and pred.ndim >= 5:
            # pred shape: [B, T, X, Y, Z] — dim 1 is time
            T = pred.shape[1]
            t_indices = torch.arange(T, device=pred.device, dtype=pred.dtype)
            weights = torch.exp(-self.temporal_decay * t_indices)
            weights = weights / weights.mean()  # normalize so mean = 1
            # Reshape for broadcasting: [1, T, 1, 1, 1]
            weights = weights.view(1, T, *([1] * (pred.ndim - 2)))

            # Compute per-element focal loss and apply weights
            pred_c = pred.clamp(min=1e-7, max=1 - 1e-7)
            bce = -target * torch.log(pred_c) - (1 - target) * torch.log(1 - pred_c)
            p_t = torch.where(target == 1, pred_c, 1 - pred_c)
            focal_weight = (1 - p_t) ** self.focal_loss.gamma
            alpha = self.focal_loss._get_alpha(target)
            alpha_weight = torch.where(target == 1, alpha, 1 - alpha)
            focal_per_elem = alpha_weight * focal_weight * bce
            return (focal_per_elem * weights).mean()
        else:
            return self.focal_loss(pred, target)

    def forward(self, pred, target):
        # Debug: Print data stats every 100 batches
        self._debug_counter += 1
        if self._debug_counter % 100 == 1:
            print(f"  [LOSS DEBUG] pred shape: {pred.shape}, target shape: {target.shape}")
            print(f"  [LOSS DEBUG] pred dtype: {pred.dtype}, target dtype: {target.dtype}")
            print(f"  [LOSS DEBUG] pred range: [{pred.min().item():.6f}, {pred.max().item():.6f}]")
            print(f"  [LOSS DEBUG] target range: [{target.min().item():.6f}, {target.max().item():.6f}]")
            print(f"  [LOSS DEBUG] target unique values: {torch.unique(target).tolist()[:10]}")

        # Focal loss: handles class imbalance, focuses on hard examples
        focal = self._weighted_focal(pred, target)

        # Dice loss: optimizes for overlap, complements focal loss
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        intersection = (pred_flat * target_flat).sum()
        dice_loss = 1 - (2 * intersection + self.smooth) / (
            pred_flat.sum() + target_flat.sum() + self.smooth
        )

        # Mean-matching regularization: prevents collapse to all-zeros
        # Forces model to predict same average occupancy as target
        pred_mean = pred.mean()
        target_mean = target.mean()
        mean_loss = F.mse_loss(pred_mean, target_mean)

        # Lovász loss: directly optimizes IoU
        lovasz = self.lovasz_loss(pred, target)

        # Recall loss: penalize missed occupied voxels (false negatives)
        occupied_mask = target_flat > 0.5
        if self.recall_weight > 0 and occupied_mask.any():
            occupied_preds = pred_flat[occupied_mask]
            recall_loss = -torch.log(occupied_preds.clamp(min=1e-6)).mean()
        else:
            recall_loss = pred_flat.sum() * 0.0

        total_loss = (focal + self.dice_weight * dice_loss + self.mean_weight * mean_loss
                      + self.lovasz_weight * lovasz + self.recall_weight * recall_loss)

        # Store components for wandb logging
        self._last_components = {
            'focal': focal.item(),
            'dice': dice_loss.item(),
            'lovasz': lovasz.item(),
            'recall': recall_loss.item(),
            'mean_match': mean_loss.item(),
            'intersection': intersection.item(),
            'pred_sum': pred_flat.sum().item(),
            'target_sum': target_flat.sum().item(),
        }

        # Debug: Print loss components every 100 batches
        if self._debug_counter % 100 == 1:
            print(f"  [LOSS DEBUG] focal: {focal.item():.6f}, dice: {dice_loss.item():.6f}, mean: {mean_loss.item():.6f}")
            print(f"  [LOSS DEBUG] total: {total_loss.item():.6f}")

        return total_loss

"""Validation and metrics for occupancy world model training."""

import torch
import torch.nn.functional as F

from .trainer import build_6dof_targets


def validate(model, dataloader, criterion, device, is_6dof=False, seconds_per_step=0.5, occ_threshold=0.3,
             point_cloud_range=None, voxel_size_cfg=None):
    """Validate model with task-specific metrics (IoU, precision, recall, pose errors).

    When predictions have a time dimension (ndim >= 5), also computes:
    - Per-timestep IoU (iou_t0, iou_t1, ...)
    - Temporal consistency (cosine similarity of frame-to-frame voxel changes)
    - Collision rates (predicted ego trajectory vs predicted occupancy)
    - Time-based metric aliases (e.g., iou_0.5s, iou_1.0s, ...)
    """
    model.eval()
    total_loss = 0
    num_batches = 0

    # Occupancy metrics accumulators
    tp_sum = 0  # true positives
    fp_sum = 0  # false positives
    fn_sum = 0  # false negatives
    tn_sum = 0  # true negatives

    # Per-timestep accumulators (up to 20 timesteps)
    MAX_T = 20
    tp_per_t = [0.0] * MAX_T
    fp_per_t = [0.0] * MAX_T
    fn_per_t = [0.0] * MAX_T
    has_temporal = False

    # Temporal consistency accumulator
    temporal_consistency_sum = 0.0
    temporal_consistency_count = 0

    # Pose metrics accumulators
    pos_errors = []
    orient_errors = []

    # Collision metric accumulators
    collision_counts = [0.0] * MAX_T
    collision_totals = [0] * MAX_T

    with torch.no_grad():
        for batch in dataloader:
            required_keys = ['history_occupancy', 'future_occupancy', 'history_poses', 'future_poses']
            if any(k not in batch for k in required_keys):
                continue

            history_occ = batch['history_occupancy'].to(device)
            future_occ = batch['future_occupancy'].to(device)
            history_poses = batch['history_poses'].to(device)
            future_poses = batch['future_poses'].to(device)

            if is_6dof:
                outputs = model(history_occ, history_poses, future_poses)
                pred_occ = outputs['future_occupancy']
                pred_poses_val = outputs.get('future_poses')
                targets = build_6dof_targets(history_poses, future_occ, future_poses)
                losses = criterion(outputs, targets)
                loss = losses['total']
            else:
                output = model(history_occ, history_poses, future_poses)

                if isinstance(output, dict):
                    pred_occ = output['future_occupancy']
                    pred_poses_val = output.get('future_poses')
                    occ_loss = criterion(pred_occ, future_occ.float())
                    if pred_poses_val is not None:
                        pose_loss = F.smooth_l1_loss(pred_poses_val, future_poses)
                        loss = occ_loss + 0.1 * pose_loss
                    else:
                        loss = occ_loss
                else:
                    pred_occ = output
                    pred_poses_val = None
                    loss = criterion(pred_occ, future_occ.float())

            total_loss += loss.item()
            num_batches += 1

            # Compute occupancy metrics (binarize predictions at threshold)
            pred_binary = (pred_occ > occ_threshold).float()
            target_binary = (future_occ > 0).float()
            tp_sum += (pred_binary * target_binary).sum().item()
            fp_sum += (pred_binary * (1 - target_binary)).sum().item()
            fn_sum += ((1 - pred_binary) * target_binary).sum().item()
            tn_sum += ((1 - pred_binary) * (1 - target_binary)).sum().item()

            # Per-timestep metrics when time dimension exists
            if pred_binary.ndim >= 5:
                has_temporal = True
                T = min(pred_binary.shape[1], MAX_T)
                for t in range(T):
                    pred_t = pred_binary[:, t]
                    target_t = target_binary[:, t]
                    tp_per_t[t] += (pred_t * target_t).sum().item()
                    fp_per_t[t] += (pred_t * (1 - target_t)).sum().item()
                    fn_per_t[t] += ((1 - pred_t) * target_t).sum().item()

                # Temporal consistency: cosine similarity of consecutive frame changes
                if T >= 2:
                    for t in range(1, T):
                        diff_pred = pred_binary[:, t].reshape(pred_binary.shape[0], -1) - \
                                    pred_binary[:, t-1].reshape(pred_binary.shape[0], -1)
                        diff_target = target_binary[:, t].reshape(target_binary.shape[0], -1) - \
                                      target_binary[:, t-1].reshape(target_binary.shape[0], -1)
                        # Cosine similarity per sample
                        cos_sim = F.cosine_similarity(diff_pred, diff_target, dim=-1, eps=1e-6)
                        temporal_consistency_sum += cos_sim.sum().item()
                        temporal_consistency_count += cos_sim.numel()

            # Compute pose metrics
            if pred_poses_val is not None:
                # Position error (Euclidean distance in meters)
                pos_err = (pred_poses_val[..., :3] - future_poses[..., :3]).norm(dim=-1).mean().item()
                pos_errors.append(pos_err)

                # Orientation error (geodesic distance in degrees)
                from dataset.rotation_utils import rotation_6d_to_matrix, geodesic_loss as _geodesic_loss
                pred_rot6d = pred_poses_val[..., 3:9]
                target_rot6d = future_poses[..., 3:9]
                pred_mat = rotation_6d_to_matrix(pred_rot6d)
                target_mat = rotation_6d_to_matrix(target_rot6d)
                angle_rad = _geodesic_loss(pred_mat, target_mat)
                orient_errors.append(angle_rad.mean().item() * 180 / 3.14159)

                # Collision checking: does predicted ego position intersect predicted occupancy?
                if pred_binary.ndim >= 5:
                    T = min(pred_poses_val.shape[1], pred_binary.shape[1])
                    for t in range(T):
                        pred_pos_t = pred_poses_val[:, t, :3]  # [B, 3]
                        # Convert position to voxel coordinates
                        # Use default ranges; these match the standard grid
                        _pcr = point_cloud_range or [-40.0, -40.0, -10.0, 40.0, 40.0, 50.0]
                        _vs = voxel_size_cfg or [0.4, 0.4, 0.5]
                        pc_range_min = torch.tensor(_pcr[:3], device=pred_pos_t.device)
                        voxel_size = torch.tensor(_vs, device=pred_pos_t.device)
                        grid_size = pred_binary[:, t].shape[-3:]  # (X, Y, Z)

                        voxel_coords = ((pred_pos_t - pc_range_min) / voxel_size).long()

                        # Check bounds and occupancy
                        in_bounds = (
                            (voxel_coords[:, 0] >= 0) & (voxel_coords[:, 0] < grid_size[0]) &
                            (voxel_coords[:, 1] >= 0) & (voxel_coords[:, 1] < grid_size[1]) &
                            (voxel_coords[:, 2] >= 0) & (voxel_coords[:, 2] < grid_size[2])
                        )

                        # Check collision with safety radius (3x3x3 neighborhood)
                        collisions = torch.zeros(pred_pos_t.shape[0], device=pred_pos_t.device)
                        for b in range(pred_pos_t.shape[0]):
                            if not in_bounds[b]:
                                continue
                            cx, cy, cz = voxel_coords[b].tolist()
                            # Check 3x3x3 neighborhood
                            x_lo = max(0, cx - 1)
                            x_hi = min(grid_size[0], cx + 2)
                            y_lo = max(0, cy - 1)
                            y_hi = min(grid_size[1], cy + 2)
                            z_lo = max(0, cz - 1)
                            z_hi = min(grid_size[2], cz + 2)
                            neighborhood = pred_binary[b, t, x_lo:x_hi, y_lo:y_hi, z_lo:z_hi]
                            if neighborhood.sum() > 0:
                                collisions[b] = 1.0

                        collision_counts[t] += collisions.sum().item()
                        collision_totals[t] += collisions.numel()

    # Compute final metrics
    metrics = {}
    if num_batches > 0:
        metrics['loss'] = total_loss / num_batches
        eps = 1e-8
        precision = tp_sum / (tp_sum + fp_sum + eps)
        recall = tp_sum / (tp_sum + fn_sum + eps)
        iou = tp_sum / (tp_sum + fp_sum + fn_sum + eps)
        f1 = 2 * precision * recall / (precision + recall + eps)
        metrics['iou'] = iou
        metrics['precision'] = precision
        metrics['recall'] = recall
        metrics['f1'] = f1

        # Per-timestep IoU
        if has_temporal:
            for t in range(MAX_T):
                if tp_per_t[t] + fp_per_t[t] + fn_per_t[t] > 0:
                    metrics[f'iou_t{t}'] = tp_per_t[t] / (tp_per_t[t] + fp_per_t[t] + fn_per_t[t] + eps)

            # Also add time-based metric aliases
            for t in range(MAX_T):
                iou_key = f'iou_t{t}'
                if iou_key in metrics:
                    time_s = (t + 1) * seconds_per_step
                    metrics[f'iou_{time_s:.1f}s'] = metrics[iou_key]

            # Collision rates
            for t in range(MAX_T):
                if collision_totals[t] > 0:
                    metrics[f'collision_rate_t{t}'] = collision_counts[t] / collision_totals[t]

            # Temporal consistency
            if temporal_consistency_count > 0:
                metrics['temporal_consistency'] = temporal_consistency_sum / temporal_consistency_count

        if pos_errors:
            metrics['pos_error_m'] = sum(pos_errors) / len(pos_errors)
        if orient_errors:
            metrics['orient_error_deg'] = sum(orient_errors) / len(orient_errors)
    else:
        metrics['loss'] = float('inf')

    return metrics

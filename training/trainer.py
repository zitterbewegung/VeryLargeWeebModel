"""Training loop for occupancy world model."""

import contextlib

import torch
import torch.nn.functional as F

# Optional wandb integration
try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False


def build_6dof_targets(history_poses: torch.Tensor, future_occ: torch.Tensor, future_poses: torch.Tensor) -> dict:
    """Build 6DoF targets with sequence-local global pose translation."""
    global_pose_target = history_poses[:, -1, :9].clone()
    if history_poses.shape[1] > 0:
        # Keep relocalization target translation local to avoid large absolute
        # coordinate scales dominating total loss.
        global_pose_target[:, :3] = global_pose_target[:, :3] - history_poses[:, 0, :3]
    return {
        'future_occupancy': future_occ.float(),
        'future_poses': future_poses,
        'global_pose': global_pose_target,
    }


def train_epoch(model, dataloader, optimizer, criterion, device, epoch, writer, use_wandb=False, is_6dof=False, dataset_type='unknown', scaler=None, debug_freq=500, amp_dtype=None, grad_accum_steps=1, grad_clip_norm=10):
    """Train for one epoch with optional mixed precision and gradient accumulation."""
    model.train()
    total_loss = 0
    num_batches = 0
    valid_step_count = 0  # Counts valid (non-skipped) batches for gradient accumulation

    # Occupancy rate tracking
    epoch_pred_occ_sum = 0.0
    epoch_target_occ_sum = 0.0
    epoch_voxel_count = 0

    # Loss spike detection (EMA-based)
    loss_ema = None
    loss_ema_alpha = 0.02  # Smoothing factor — slow EMA for stable baseline
    spike_threshold = 5.0  # Alert when loss > 5x the running average

    for batch_idx, batch in enumerate(dataloader):
        # Validate batch has required keys
        required_keys = ['history_occupancy', 'future_occupancy', 'history_poses', 'future_poses']
        missing = [k for k in required_keys if k not in batch]
        if missing:
            print(f"  [WARN] Batch {batch_idx} missing keys: {missing}, skipping")
            continue

        # Move to device
        history_occ = batch['history_occupancy'].to(device)
        future_occ = batch['future_occupancy'].to(device)
        history_poses = batch['history_poses'].to(device)
        future_poses = batch['future_poses'].to(device)

        # Validate tensor shapes
        if history_occ.ndim < 3 or future_occ.ndim < 3:
            print(f"  [WARN] Batch {batch_idx} bad occupancy ndim: "
                  f"history={history_occ.ndim}, future={future_occ.ndim}, skipping")
            continue
        if history_poses.ndim < 2 or history_poses.shape[-1] < 9:
            print(f"  [WARN] Batch {batch_idx} bad pose shape: "
                  f"history_poses={list(history_poses.shape)}, need [..., >=9], skipping")
            continue
        if future_poses.ndim < 2 or future_poses.shape[-1] < 9:
            print(f"  [WARN] Batch {batch_idx} bad pose shape: "
                  f"future_poses={list(future_poses.shape)}, need [..., >=9], skipping")
            continue

        # Skip batches with all-zero future occupancy (would train model to predict nothing)
        if future_occ.sum() == 0:
            if batch_idx % debug_freq == 0:
                print(f"  [WARN] Batch {batch_idx} has all-zero future occupancy, skipping")
            continue

        # Zero gradients at accumulation boundaries (based on valid batches, not batch_idx)
        if valid_step_count % grad_accum_steps == 0:
            optimizer.zero_grad()

        # Use autocast for mixed precision
        use_amp = scaler is not None or amp_dtype is not None
        if use_amp and torch.cuda.is_available():
            amp_context = torch.amp.autocast('cuda', dtype=amp_dtype)
        else:
            amp_context = contextlib.nullcontext()

        with amp_context:
            if is_6dof:
                # 6DoF model returns dict of outputs
                outputs = model(history_occ, history_poses, future_poses)
                pred_occ = outputs['future_occupancy']

                # 6DoF loss expects outputs and targets dicts
                targets = build_6dof_targets(history_poses, future_occ, future_poses)
                losses = criterion(outputs, targets)
                loss = losses['total']

                # Get debug metrics from loss function
                debug_metrics = criterion.get_debug_metrics()
            else:
                # Simple model - can return dict or tensor depending on pose availability
                output = model(history_occ, history_poses, future_poses)

                if isinstance(output, dict):
                    # Model returned occupancy and poses
                    pred_occ = output['future_occupancy']
                    pred_poses = output.get('future_poses')

                    # Occupancy loss
                    occ_loss = criterion(pred_occ, future_occ.float())

                    # Add pose loss if poses predicted
                    if pred_poses is not None:
                        pose_loss = F.smooth_l1_loss(pred_poses, future_poses)
                        loss = occ_loss + 0.1 * pose_loss
                    else:
                        loss = occ_loss
                else:
                    # Legacy: model returned just occupancy tensor
                    pred_occ = output
                    loss = criterion(pred_occ, future_occ.float())

                debug_metrics = {}

        # Debug: Check occupancy rate and prediction distribution
        # Log at start and every debug_freq batches to track potential collapse
        if batch_idx % debug_freq == 0:
            occ_rate = (future_occ > 0).float().mean().item() * 100
            if occ_rate < 0.01:
                print(f"  [WARN] Batch {batch_idx} has {occ_rate:.4f}% occupancy — "
                      f"nearly empty grid may indicate data loading or transform issue")
            pred_mean = pred_occ.mean().item()
            pred_max = pred_occ.max().item()
            pred_min = pred_occ.min().item()
            print(f"  DEBUG [{batch_idx}] [{dataset_type}]: Occ: {occ_rate:.2f}%, Pred mean: {pred_mean:.4f}, min: {pred_min:.4f}, max: {pred_max:.4f}")
            # Check if pred and target accidentally share memory
            print(f"  DEBUG [{batch_idx}]: pred_occ.data_ptr={pred_occ.data_ptr()}, future_occ.data_ptr={future_occ.data_ptr()}")
            # Check if predictions are accidentally equal to targets
            target_float = future_occ.float()
            match_rate = (torch.abs(pred_occ - target_float) < 0.01).float().mean().item()
            exact_match = torch.allclose(pred_occ, target_float)
            print(f"  DEBUG [{batch_idx}]: match_rate (<0.01 diff): {match_rate*100:.2f}%, exact_match: {exact_match}")
            # Check if history and future occupancy are identical (static scene issue)
            hist_mean = history_occ.float().mean().item()
            fut_mean = future_occ.float().mean().item()
            hist_fut_match = torch.allclose(history_occ[:, -1].float(), future_occ[:, 0].float())
            print(f"  DEBUG [{batch_idx}]: hist_mean={hist_mean:.4f}, fut_mean={fut_mean:.4f}, last_hist==first_fut: {hist_fut_match}")

            # 6DoF specific debug info
            if is_6dof and debug_metrics:
                print(f"    6DoF: pose_std={debug_metrics.get('pose_pos_std', 0):.4f}, "
                      f"unc_mean={debug_metrics.get('uncertainty_mean', 0):.4f}, "
                      f"unc_min={debug_metrics.get('uncertainty_min', 0):.4f}, "
                      f"unc_max={debug_metrics.get('uncertainty_max', 0):.4f}, "
                      f"emb_std={debug_metrics.get('embedding_std', 0):.4f}")

            # Log prediction stats to wandb
            if use_wandb:
                log_dict = {
                    'debug/pred_mean': pred_mean,
                    'debug/pred_min': pred_min,
                    'debug/pred_max': pred_max,
                    'debug/occupancy_rate': occ_rate,
                    'debug/match_rate': match_rate,
                    'debug/exact_match': 1.0 if exact_match else 0.0,
                    'debug/hist_mean': hist_mean,
                    'debug/fut_mean': fut_mean,
                    'debug/hist_fut_match': 1.0 if hist_fut_match else 0.0,
                }
                # Add loss components from criterion
                if hasattr(criterion, 'get_loss_components'):
                    loss_components = criterion.get_loss_components()
                    for k, v in loss_components.items():
                        log_dict[f'loss_components/{k}'] = v
                # Add 6DoF metrics
                if is_6dof:
                    for k, v in debug_metrics.items():
                        log_dict[f'6dof/{k}'] = v
                    # Log individual loss components
                    for k, v in losses.items():
                        if k != 'total':
                            log_dict[f'loss/{k}'] = v.item()

                wandb.log(log_dict, commit=False)

        # Check for NaN/Inf BEFORE backward to prevent corrupting model weights
        if not torch.isfinite(loss):
            print(f"  [WARN] Non-finite loss at batch {batch_idx}: {loss.item()}, skipping backward")
            continue

        # Scale loss for gradient accumulation
        scaled_loss = loss / grad_accum_steps

        # Backward pass with optional mixed precision scaling
        if scaler is not None:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        # Debug: Check if gradients exist and are non-zero
        if batch_idx % debug_freq == 0:
            total_grad_norm = 0
            num_params_with_grad = 0
            for p in model.parameters():
                if p.grad is not None:
                    total_grad_norm += p.grad.norm().item() ** 2
                    num_params_with_grad += 1
            total_grad_norm = total_grad_norm ** 0.5
            print(f"  DEBUG [{batch_idx}]: grad_norm={total_grad_norm:.6f}, params_with_grad={num_params_with_grad}")
            print(f"  DEBUG [{batch_idx}]: loss.requires_grad={loss.requires_grad}, loss.grad_fn={loss.grad_fn}")

            # Log gradient info to wandb
            if use_wandb:
                wandb.log({
                    'debug/grad_norm': total_grad_norm,
                    'debug/params_with_grad': num_params_with_grad,
                }, commit=False)

        valid_step_count += 1

        # Only step optimizer at accumulation boundaries (based on valid batches)
        if valid_step_count % grad_accum_steps == 0:
            if scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        # Track occupancy rates for epoch summary
        with torch.no_grad():
            epoch_pred_occ_sum += (pred_occ > 0.5).float().sum().item()
            epoch_target_occ_sum += (future_occ > 0).float().sum().item()
            epoch_voxel_count += future_occ.numel()

        # Log
        if batch_idx % 10 == 0:
            loss_val = loss.item()
            loss_str = f"Loss: {loss_val:.6f}"  # More precision to see small losses
            if is_6dof:
                components = []
                for key in ('occ', 'pose', 'uncertainty', 'reloc', 'place'):
                    if key in losses:
                        components.append(f"{key}={losses[key].item():.3f}")
                if components:
                    loss_str += f" ({', '.join(components)})"
            print(f"  Epoch {epoch} [{batch_idx}/{len(dataloader)}] {loss_str}")

        # --- Loss spike detection ---
        loss_val_for_ema = loss.item()
        if loss_ema is None:
            loss_ema = loss_val_for_ema
        else:
            # Detect spike BEFORE updating EMA so the threshold is against the prior baseline
            if loss_ema > 0 and loss_val_for_ema > spike_threshold * loss_ema:
                ratio = loss_val_for_ema / loss_ema
                print(f"  [SPIKE] Epoch {epoch} batch {batch_idx}: loss {loss_val_for_ema:.4f} "
                      f"is {ratio:.1f}x running avg ({loss_ema:.4f})")

                # Identify dominant loss component
                if is_6dof:
                    component_vals = {k: v.item() for k, v in losses.items() if k != 'total'}
                    if component_vals:
                        dominant = max(component_vals, key=component_vals.get)
                        pct = component_vals[dominant] / max(loss_val_for_ema, 1e-8) * 100
                        print(f"  [SPIKE]   Dominant component: {dominant}={component_vals[dominant]:.4f} "
                              f"({pct:.1f}% of total)")
                        # Show all components sorted by magnitude
                        sorted_comps = sorted(component_vals.items(), key=lambda x: -x[1])
                        comp_str = ', '.join(f"{k}={v:.4f}" for k, v in sorted_comps)
                        print(f"  [SPIKE]   All components: {comp_str}")

                # Batch diagnostics: pose stats, occupancy, scene info
                with torch.no_grad():
                    occ_rate = (future_occ > 0).float().mean().item() * 100
                    pos_mag = future_poses[:, :, :3].norm(dim=-1)
                    vel_mag = future_poses[:, :, 9:12].norm(dim=-1) if future_poses.shape[-1] >= 12 else None
                    print(f"  [SPIKE]   Occ rate: {occ_rate:.3f}%, "
                          f"pose_pos: min={pos_mag.min().item():.2f} max={pos_mag.max().item():.2f}"
                          + (f", vel: max={vel_mag.max().item():.2f}" if vel_mag is not None else ""))

                # Scene names if available
                if 'scene' in batch:
                    scenes = batch['scene'] if isinstance(batch['scene'], (list, tuple)) else [batch['scene']]
                    print(f"  [SPIKE]   Scenes: {list(set(scenes))}")

            # Update EMA
            loss_ema = loss_ema_alpha * loss_val_for_ema + (1 - loss_ema_alpha) * loss_ema

        # TensorBoard
        global_step = epoch * len(dataloader) + batch_idx
        writer.add_scalar('Train/Loss', loss.item(), global_step)
        if is_6dof:
            for k, v in losses.items():
                if k != 'total':
                    writer.add_scalar(f'Train/Loss_{k}', v.item(), global_step)

        # Weights & Biases
        if use_wandb:
            wandb.log({
                'train/loss': loss.item(),
                'train/global_step': global_step,
            }, commit=False)

    # Step any remaining accumulated gradients at epoch end
    if valid_step_count > 0 and valid_step_count % grad_accum_steps != 0:
        if scaler is not None:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
            optimizer.step()

    if num_batches == 0:
        print(f"  [ERROR] All batches were skipped! Check data loading.")
        return float('inf')

    # Epoch occupancy rate summary
    if epoch_voxel_count > 0:
        pred_occ_rate = epoch_pred_occ_sum / epoch_voxel_count * 100
        target_occ_rate = epoch_target_occ_sum / epoch_voxel_count * 100
        print(f"  [EPOCH {epoch}] Occupancy rates: pred={pred_occ_rate:.4f}%, target={target_occ_rate:.4f}%")
        writer.add_scalar('Train/PredOccRate', pred_occ_rate, epoch)
        writer.add_scalar('Train/TargetOccRate', target_occ_rate, epoch)
        if use_wandb:
            wandb.log({
                'epoch/pred_occ_rate': pred_occ_rate,
                'epoch/target_occ_rate': target_occ_rate,
            }, commit=False)

    return total_loss / num_batches

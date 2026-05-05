"""Checkpoint management and graceful shutdown for training."""

import signal
from pathlib import Path

import torch


class TrainingState:
    """Global training state for graceful shutdown."""
    model = None
    optimizer = None
    scheduler = None
    epoch = 0
    work_dir = None
    best_val_loss = float('inf')
    should_stop = False

    @classmethod
    def save_emergency_checkpoint(cls, signum=None, frame=None):
        """Save checkpoint on SIGTERM/SIGINT for graceful shutdown."""
        sig_name = signal.Signals(signum).name if signum else 'unknown'
        print(f"\n  [SIGNAL] Received {sig_name}, saving emergency checkpoint...")
        if cls.model is not None and cls.work_dir is not None:
            ckpt_path = Path(cls.work_dir) / 'checkpoints' / 'emergency.pth'
            try:
                raw_sd = cls.model.state_dict()
                clean_sd = {}
                for k, v in raw_sd.items():
                    k = k.replace('_orig_mod.', '').replace('module.', '', 1)
                    clean_sd[k] = v
                tmp_path = ckpt_path.with_suffix('.pth.tmp')
                torch.save({
                    'epoch': cls.epoch,
                    'state_dict': clean_sd,
                    'optimizer': cls.optimizer.state_dict() if cls.optimizer else None,
                    'scheduler': cls.scheduler.state_dict() if cls.scheduler else None,
                }, tmp_path)
                tmp_path.replace(ckpt_path)
                print(f"  [SIGNAL] Emergency checkpoint saved: {ckpt_path}")
            except Exception as e:
                print(f"  [SIGNAL] Failed to save emergency checkpoint: {e}")
        cls.should_stop = True


def cleanup_old_checkpoints(ckpt_dir: Path, max_keep: int):
    """Delete old epoch checkpoints, keeping the N most recent + best.pth."""
    if max_keep < 0:
        return  # -1 = keep all
    epoch_ckpts = sorted(ckpt_dir.glob('epoch_*.pth'), key=lambda p: p.stat().st_mtime)
    # Always keep best.pth and emergency.pth
    to_delete = epoch_ckpts if max_keep == 0 else (epoch_ckpts[:-max_keep] if len(epoch_ckpts) > max_keep else [])
    for ckpt in to_delete:
        ckpt.unlink()
        print(f"  Cleaned up old checkpoint: {ckpt.name}")

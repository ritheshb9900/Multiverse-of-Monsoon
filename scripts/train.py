"""Deep Learning Training Pipeline for Spatiotemporal Residual U-Net.

Trains from random initialization on real historical climate observations (2005-2018).
Evaluates generalization on validation split (2019-2020).
Saves best model checkpoint, metadata, and full training history.
"""
from __future__ import annotations
import argparse
import datetime as dt
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from monsoon_r1.contract import CHANNELS, NC, NLAT, NLON, lat_weights
from src.dataset import ClimateSequenceDataset, get_dataloader
from src.model import SpatiotemporalResUNet
from src.normalization import ChannelNormalizer

CHECKPOINTS_DIR = ROOT / "artifacts" / "checkpoints"
HISTORY_FILE = ROOT / "artifacts" / "training_history.json"
CONFIG_FILE = ROOT / "artifacts" / "model_config.json"


def set_seed(seed: int = 42):
    """Set deterministic random seeds for full reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class LatitudeWeightedMSELoss(nn.Module):
    """Latitude-weighted multi-channel MSE loss on normalized variables."""

    def __init__(self, device: torch.device = torch.device("cpu")):
        super().__init__()
        w = lat_weights()[:, None]  # (32, 1)
        self.register_buffer("w_lat", torch.from_numpy(w).float().view(1, 1, NLAT, 1).to(device))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute weighted mean squared error."""
        se = (pred - target) ** 2  # (B, 6, 32, 36)
        w_se = se * self.w_lat     # (B, 6, 32, 36)
        return w_se.mean()


def train_one_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Train model for one epoch."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        # Predict next state: Z_{t+1} = Z_t + Delta Z
        pred_y = model.predict_next_state(x_batch)

        loss = criterion(pred_y, y_batch)
        loss.backward()

        # Gradient clipping for numerical stability
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += float(loss.item())
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, dict[str, float]]:
    """Evaluate model on validation split."""
    model.eval()
    total_loss = 0.0
    channel_ses = [0.0] * NC
    n_samples = 0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)
        b = x_batch.size(0)

        pred_y = model.predict_next_state(x_batch)
        loss = criterion(pred_y, y_batch)
        total_loss += float(loss.item()) * b

        # Per-channel MSE
        se = (pred_y - y_batch) ** 2
        for c in range(NC):
            channel_ses[c] += float(se[:, c].mean().item()) * b

        n_samples += b

    mean_loss = total_loss / max(n_samples, 1)
    channel_rmse = {CHANNELS[c]: float(np.sqrt(channel_ses[c] / max(n_samples, 1))) for c in range(NC)}
    return mean_loss, channel_rmse


def main():
    parser = argparse.ArgumentParser(description="Train Spatiotemporal Res-UNet on climate dataset.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Peak learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--base-channels", type=int, default=32, help="Base feature channels")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--num-threads", type=int, default=4, help="PyTorch CPU threads")
    parser.add_argument("--resume", action="store_true", help="Resume from best_model.pt if available")
    args = parser.parse_args()

    set_seed(args.seed)
    torch.set_num_threads(args.num_threads)
    device = torch.device("cpu")

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("PHASE 4: SPATIOTEMPORAL RES-UNET TRAINING PIPELINE")
    print("=" * 80)
    print(f"Device: {device} (CPU threads: {torch.get_num_threads()})")
    print(f"Epochs: {args.epochs} | Batch size: {args.batch_size} | LR: {args.lr}")

    # 1. Prepare DataLoaders
    print("\n1. Initializing PyTorch DataLoaders...")
    train_loader = get_dataloader(
        split="train",
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
    )
    val_loader = get_dataloader(
        split="val",
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )
    print(f"  Train samples: {len(train_loader.dataset)} ({len(train_loader)} batches/epoch)")
    print(f"  Val samples:   {len(val_loader.dataset)} ({len(val_loader)} batches)")

    # 2. Build Model
    print("\n2. Initializing Spatiotemporal Res-UNet architecture from scratch...")
    model = SpatiotemporalResUNet(
        in_channels=22,
        out_channels=6,
        base_channels=args.base_channels,
    ).to(device)

    param_count = model.count_parameters()
    model_size_mb = (param_count * 4) / (1024 * 1024)
    print(f"  Trainable parameters: {param_count:,} ({model_size_mb:.2f} MB float32)")

    # 3. Setup Optimizer, Loss, and Scheduler
    criterion = LatitudeWeightedMSELoss(device=device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    # 4. Training Loop
    print("\n3. Starting Training Loop...")
    history = {
        "train_loss": [],
        "val_loss": [],
        "val_channel_rmse": [],
        "epoch_durations_s": [],
        "learning_rates": [],
    }

    best_val_loss = float("inf")
    best_epoch = -1
    start_epoch = 1

    if args.resume and (CHECKPOINTS_DIR / "best_model.pt").is_file():
        ckpt = torch.load(CHECKPOINTS_DIR / "best_model.pt", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except Exception:
                pass
        best_val_loss = ckpt.get("val_loss", float("inf"))
        best_epoch = ckpt.get("epoch", 1)
        start_epoch = best_epoch + 1
        print(f"  Resumed from epoch {best_epoch} with val_loss={best_val_loss:.5f}")

    t0_train = time.perf_counter()

    for epoch in range(start_epoch, args.epochs + 1):
        t_epoch_start = time.perf_counter()
        curr_lr = optimizer.param_groups[0]["lr"]

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_channel_rmse = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        epoch_duration = time.perf_counter() - t_epoch_start

        # Record history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_channel_rmse"].append(val_channel_rmse)
        history["epoch_durations_s"].append(epoch_duration)
        history["learning_rates"].append(curr_lr)

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            best_epoch = epoch
            # Save best checkpoint
            best_path = CHECKPOINTS_DIR / "best_model.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": val_loss,
                    "val_channel_rmse": val_channel_rmse,
                    "base_channels": args.base_channels,
                    "param_count": param_count,
                },
                best_path,
            )

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} [{epoch_duration:5.1f}s] | "
            f"Train Loss: {train_loss:.5f} | Val Loss: {val_loss:.5f} | "
            f"LR: {curr_lr:.2e} {'*BEST*' if is_best else ''}"
        )

    total_train_time = time.perf_counter() - t0_train
    print(f"\nTraining Complete in {total_train_time:.1f}s ({total_train_time/60:.2f} mins).")
    print(f"Best Epoch: {best_epoch} with Val Loss: {best_val_loss:.5f}")

    # 5. Save latest checkpoint, history, and config
    latest_path = CHECKPOINTS_DIR / "latest_model.pt"
    torch.save(
        {
            "epoch": args.epochs,
            "model_state_dict": model.state_dict(),
            "val_loss": val_loss,
            "base_channels": args.base_channels,
            "param_count": param_count,
        },
        latest_path,
    )

    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    config = {
        "architecture": "SpatiotemporalResUNet",
        "in_channels": 22,
        "out_channels": 6,
        "base_channels": args.base_channels,
        "param_count": param_count,
        "model_size_mb": round(model_size_mb, 2),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "total_train_time_s": round(total_train_time, 2),
        "train_samples": len(train_loader.dataset),
        "val_samples": len(val_loader.dataset),
        "date_trained": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    with open(CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(f"Artifacts saved:\n  - {CHECKPOINTS_DIR / 'best_model.pt'}\n  - {HISTORY_FILE}\n  - {CONFIG_FILE}")


if __name__ == "__main__":
    main()

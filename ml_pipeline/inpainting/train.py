"""Train the PConv U-Net on synthetic ``(degraded, mask, clean)`` triplets.

Built for Kaggle / Colab sessions:

* ``--resume auto`` continues from ``<out-dir>/last.pth`` (or pass an explicit checkpoint path,
  e.g. the previous notebook version's output under ``/kaggle/input/...``).
* ``--time-limit-hours`` saves and exits cleanly before the session is killed.
* Mixed precision on CUDA, ``DataParallel`` when 2 GPUs are present (Kaggle "T4 x2").
* Two-stage schedule from the PConv paper: ``--lr`` until ``--finetune-epoch``, then encoder
  BatchNorm frozen and ``--finetune-lr``.

Outputs in ``--out-dir``: ``last.pth`` (full resumable state), ``pconv_unet_best.pth``
(weights + config, best validation PSNR), ``history.csv``, ``previews/epoch_NNN.png``.

Example::

    python ml_pipeline/inpainting/train.py --data-dir data/processed --epochs 50 --batch-size 16
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml_pipeline.inpainting.dataset import InpaintingDataset  # noqa: E402
from ml_pipeline.inpainting.losses import InpaintingLoss  # noqa: E402
from ml_pipeline.inpainting.metrics import composite, hole_ink_f1, psnr, ssim  # noqa: E402
from ml_pipeline.inpainting.pconv_unet import PConvConfig, PConvUNet, build_model, config_dict  # noqa: E402

BEST_NAME = "pconv_unet_best.pth"
LAST_NAME = "last.pth"
HISTORY_FIELDS = ["epoch", "lr", "train_loss", "val_loss", "val_psnr", "val_ssim", "val_hole_f1", "seconds"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the Miras-AI PConv U-Net.")
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("checkpoints"))
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--finetune-epoch", type=int, default=40, help="Epoch (0-based) to freeze encoder BN")
    p.add_argument("--finetune-lr", type=float, default=5e-5)
    p.add_argument("--val-fraction", type=float, default=0.05)
    p.add_argument("--max-samples", type=int, default=None, help="Cap training samples (smoke tests)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--base-channels", type=int, default=64)
    p.add_argument("--levels", type=int, default=6)
    p.add_argument("--resume", type=str, default=None, help="'auto' or a checkpoint path")
    p.add_argument("--time-limit-hours", type=float, default=None)
    p.add_argument("--no-vgg", action="store_true", help="Skip perceptual/style loss (CPU smoke tests)")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args(argv)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def unwrap(model: nn.Module) -> PConvUNet:
    return model.module if isinstance(model, nn.DataParallel) else model  # type: ignore[return-value]


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def save_preview(path: Path, batch: dict, output: torch.Tensor, limit: int = 4) -> None:
    rows = []
    for i in range(min(limit, output.shape[0])):
        hole = batch["hole"][i, 0].numpy()
        target = batch["target"][i, 0].numpy()
        out = output[i, 0].float().cpu().numpy()
        damaged_input = batch["input"][i, 0].numpy() * (1 - hole) + 0.5 * hole  # gray = hole
        comp = hole * out + (1 - hole) * target
        rows.append(np.concatenate([damaged_input, hole, out, comp, target], axis=1))
    grid = (np.concatenate(rows, axis=0) * 255).clip(0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), grid)  # columns: input | hole | raw output | composite | ground truth


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion: InpaintingLoss, device: torch.device, amp: bool):
    model.eval()
    totals = {"loss": 0.0, "psnr": 0.0, "ssim": 0.0, "f1": 0.0}
    batches, first = 0, None
    for batch in loader:
        x, hole, target = (batch[k].to(device, non_blocking=True) for k in ("input", "hole", "target"))
        with torch.autocast(device_type=device.type, enabled=amp):
            output = model(x, hole)
        output = output.float()
        comp = composite(output, target, hole)
        totals["loss"] += criterion(output, target, hole)["total"].item()
        totals["psnr"] += psnr(comp, target).item()
        totals["ssim"] += ssim(comp, target).item()
        totals["f1"] += hole_ink_f1(output, target, hole).item()
        batches += 1
        if first is None:
            first = (batch, output.cpu())
    return {k: v / max(1, batches) for k, v in totals.items()}, first


def load_checkpoint(path: Path, device: torch.device) -> dict:
    return torch.load(path, map_location=device, weights_only=False)


def train(args: argparse.Namespace) -> dict:
    seed_everything(args.seed)
    device = torch.device(args.device)
    amp = device.type == "cuda" and not args.no_amp
    torch.backends.cudnn.benchmark = device.type == "cuda"
    started = time.time()
    deadline = started + args.time_limit_hours * 3600 if args.time_limit_hours else math.inf
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_set = InpaintingDataset(args.data_dir, "train", args.val_fraction, args.max_samples)
    val_cap = max(16, args.max_samples // 10) if args.max_samples else None
    val_set = InpaintingDataset(args.data_dir, "val", args.val_fraction, val_cap)
    if len(val_set) == 0:
        val_set = InpaintingDataset(args.data_dir, "all", max_samples=min(16, len(train_set)))
    loader_kw = {
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(
        train_set, args.batch_size, shuffle=True, drop_last=len(train_set) > args.batch_size, **loader_kw
    )
    val_loader = DataLoader(val_set, args.batch_size, shuffle=False, **loader_kw)
    print(f"device={device} amp={amp} train={len(train_set)} val={len(val_set)} gpus={torch.cuda.device_count()}")

    resume_path = None
    if args.resume == "auto":
        resume_path = args.out_dir / LAST_NAME if (args.out_dir / LAST_NAME).is_file() else None
    elif args.resume:
        resume_path = Path(args.resume)
    state = load_checkpoint(resume_path, device) if resume_path else None

    config = (
        PConvConfig(**state["config"]) if state else PConvConfig(base_channels=args.base_channels, levels=args.levels)
    )
    model = build_model(config).to(device)
    criterion = InpaintingLoss(use_vgg=not args.no_vgg).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start_epoch, best_psnr, history = 0, -math.inf, []
    if state:
        model.load_state_dict(state["model"])
        if "optimizer" in state:
            optimizer.load_state_dict(state["optimizer"])
        if state.get("scaler") and amp:
            scaler.load_state_dict(state["scaler"])
        start_epoch = state.get("epoch", -1) + 1
        best_psnr = state.get("best_psnr", -math.inf)
        history = state.get("history", [])
        print(f"Resumed from {resume_path} at epoch {start_epoch} (best PSNR {best_psnr:.2f})")
    if device.type == "cuda" and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)

    def checkpoint(epoch: int) -> None:
        torch.save(
            {
                "model": unwrap(model).state_dict(),
                "config": config_dict(unwrap(model)),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if amp else None,
                "epoch": epoch,
                "best_psnr": best_psnr,
                "history": history,
                "args": {k: str(v) for k, v in vars(args).items()},
            },
            args.out_dir / LAST_NAME,
        )

    stopped_early = False
    for epoch in range(start_epoch, args.epochs):
        finetune = epoch >= args.finetune_epoch
        unwrap(model).freeze_encoder_bn(finetune)
        lr = args.finetune_lr if finetune else args.lr
        set_lr(optimizer, lr)
        model.train()
        epoch_start, running, steps, skipped = time.time(), 0.0, 0, 0

        for step, batch in enumerate(train_loader, 1):
            x, hole, target = (batch[k].to(device, non_blocking=True) for k in ("input", "hole", "target"))
            with torch.autocast(device_type=device.type, enabled=amp):
                output = model(x, hole)
                losses = criterion(output, target, hole)
            if not torch.isfinite(losses["total"]):
                # A non-finite loss makes the grad scaler skip the step silently; never let a whole run do that.
                skipped += 1
                bad = ", ".join(f"{k}={v.item():.3g}" for k, v in losses.items() if not torch.isfinite(v))
                print(f"epoch {epoch} step {step}: non-finite loss ({bad}), batch skipped", flush=True)
                if skipped > max(10, len(train_loader) // 50):
                    raise SystemExit(f"{skipped} non-finite losses in epoch {epoch}: stopping instead of not training")
                continue
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(losses["total"]).backward()
            scaler.step(optimizer)
            scaler.update()
            running += losses["total"].item()
            steps += 1
            if step % args.log_every == 0:
                rate = step / (time.time() - epoch_start)
                print(f"epoch {epoch} step {step}/{len(train_loader)} loss {running / steps:.4f} ({rate:.1f} it/s)")
            if time.time() > deadline:
                stopped_early = True
                break

        if stopped_early:
            checkpoint(epoch - 1)  # epoch incomplete: resume restarts it
            print(f"Time limit reached during epoch {epoch}; saved {args.out_dir / LAST_NAME}. Resume with --resume.")
            break

        metrics, first = evaluate(model, val_loader, criterion, device, amp)
        row = {
            "epoch": epoch,
            "lr": lr,
            "train_loss": running / max(1, steps),
            "val_loss": metrics["loss"],
            "val_psnr": metrics["psnr"],
            "val_ssim": metrics["ssim"],
            "val_hole_f1": metrics["f1"],
            "seconds": time.time() - epoch_start,
        }
        history.append(row)
        print(
            f"epoch {epoch} done: train {row['train_loss']:.4f} val {row['val_loss']:.4f} "
            f"PSNR {row['val_psnr']:.2f} SSIM {row['val_ssim']:.4f} hole-ink F1 {row['val_hole_f1']:.4f} "
            f"({row['seconds']:.0f}s)"
        )
        if first is not None:
            save_preview(args.out_dir / "previews" / f"epoch_{epoch:03d}.png", first[0], first[1])
        if metrics["psnr"] > best_psnr:
            best_psnr = metrics["psnr"]
            torch.save(
                {
                    "model": unwrap(model).state_dict(),
                    "config": config_dict(unwrap(model)),
                    "epoch": epoch,
                    "metrics": row,
                },
                args.out_dir / BEST_NAME,
            )
            print(f"  new best -> {args.out_dir / BEST_NAME}")
        checkpoint(epoch)
        with open(args.out_dir / "history.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS)
            writer.writeheader()
            writer.writerows(history)
        if time.time() > deadline:
            stopped_early = True
            print("Time limit reached; resume with --resume.")
            break

    return {"best_psnr": best_psnr, "history": history, "stopped_early": stopped_early}


def main() -> None:
    result = train(parse_args())
    print(f"Finished. Best val PSNR {result['best_psnr']:.2f}")


if __name__ == "__main__":
    main()

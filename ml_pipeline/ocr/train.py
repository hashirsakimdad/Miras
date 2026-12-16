"""Train the CRNN handwritten-Urdu line recogniser with CTC loss.

Built like ``inpainting/train.py`` for Kaggle / Colab sessions: ``--resume auto`` continues from
``<out-dir>/ocr_last.pth``, ``--time-limit-hours`` saves and stops before the session is killed, mixed
precision on CUDA, ``DataParallel`` on 2 GPUs.

Outputs in ``--out-dir``: ``ocr_crnn_best.pth`` (weights + charset + config, lowest validation CER),
``ocr_last.pth``, ``ocr_history.csv`` and ``ocr_eval.json`` (CER/WER per dataset on the held-out writers).

Example::

    python -m ml_pipeline.ocr.train --data-roots /kaggle/input --epochs 40 --batch-size 32
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
import warnings
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from ml_pipeline.evaluation.benchmark_ocr import cer, wer  # noqa: E402
from ml_pipeline.ocr.charset import Charset  # noqa: E402
from ml_pipeline.ocr.dataset import LineDataset, collate, collect_samples, split_samples  # noqa: E402
from ml_pipeline.ocr.model import CRNN, CRNNConfig, config_dict  # noqa: E402

BEST_NAME = "ocr_crnn_best.pth"
LAST_NAME = "ocr_last.pth"
FIELDS = ["epoch", "lr", "train_loss", "train_cer", "val_loss", "val_cer", "val_wer", "seconds"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the Miras-AI handwritten Urdu CRNN.")
    p.add_argument("--data-roots", type=Path, nargs="+", required=True)
    p.add_argument("--sample-cache", type=Path, default=None, help="JSON list of labelled lines (reused if present)")
    p.add_argument("--out-dir", type=Path, default=Path("checkpoints"))
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-samples", type=int, default=None, help="Cap training lines (smoke tests)")
    p.add_argument("--max-val", type=int, default=1500, help="Validation lines scored per epoch")
    p.add_argument("--time-limit-hours", type=float, default=None)
    p.add_argument("--resume", default=None, help="'auto' or a checkpoint path")
    p.add_argument(
        "--init-weights",
        type=Path,
        default=None,
        help="Fine-tune: start from this checkpoint's weights (fresh optimizer and schedule). Characters are matched "
        "by name, so new ones (e.g. from register cells) get new output rows.",
    )
    p.add_argument("--seed", type=int, default=0)
    # Against overfitting (a model that learns the training writers instead of reading handwriting):
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--weight-decay", type=float, default=0.01, help="AdamW decoupled weight decay")
    p.add_argument("--patience", type=int, default=8, help="Stop after this many epochs without a better val CER")
    p.add_argument("--train-eval", type=int, default=1000, help="Training lines scored per epoch (overfit gap)")
    return p.parse_args(argv)


def unwrap(model: nn.Module) -> CRNN:
    return model.module if isinstance(model, nn.DataParallel) else model


def load_matching(model: CRNN, charset: Charset, ckpt: dict) -> None:
    """Copy a checkpoint's weights into ``model``. Output rows are matched by character (index 0, the CTC blank,
    to index 0); characters the checkpoint never had keep their fresh initialisation."""
    own = model.state_dict()
    for k, v in ckpt["model"].items():
        if not k.startswith("head.") and k in own and own[k].shape == v.shape:
            own[k] = v
    old_index = {c: i + 1 for i, c in enumerate(ckpt["charset"])}
    old_w, old_b = ckpt["model"]["head.weight"], ckpt["model"]["head.bias"]
    pairs = [(0, 0)] + [(i, old_index[c]) for i, c in enumerate(charset.chars) if i and c in old_index]
    for new_i, old_i in pairs:
        own["head.weight"][new_i] = old_w[old_i]
        own["head.bias"][new_i] = old_b[old_i]
    model.load_state_dict(own)
    print(f"  copied {len(pairs)} of {len(charset)} output rows from the checkpoint", flush=True)


def save(path: Path, model: nn.Module, charset: Charset, extra: dict | None = None) -> None:
    m = unwrap(model)
    torch.save(
        {
            "model": m.state_dict(),
            "config": config_dict(m.cfg),
            "charset": charset.chars[1:],
            "number_order": charset.number_order,
            **(extra or {}),
        },
        path,
    )


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, charset: Charset, device: str, ctc: nn.CTCLoss) -> dict:
    model.eval()
    losses, rows = [], []
    for b in loader:
        logp = model(b["images"].to(device)).float().transpose(0, 1)
        lens = CRNN.output_lengths(b["widths"]).to(device)
        losses.append(ctc(logp, b["targets"].to(device), lens, b["target_lengths"].to(device)).item())
        idx = logp.argmax(-1).cpu()
        for k, truth in enumerate(b["texts"]):
            pred = charset.decode_greedy(idx[: int(lens[k]), k].tolist())
            rows.append((pred, truth))
    return {
        "loss": sum(losses) / max(len(losses), 1),
        "cer": sum(cer(p, t) for p, t in rows) / max(len(rows), 1),
        "wer": sum(wer(p, t) for p, t in rows) / max(len(rows), 1),
        "examples": rows[:5],
    }


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()

    samples = collect_samples(args.data_roots, cache=args.sample_cache)
    by_source = defaultdict(int)
    for s in samples:
        by_source[s.source] += 1
    print("labelled lines:", dict(by_source), flush=True)
    if not samples:
        raise SystemExit("No labelled line images found under " + " ".join(map(str, args.data_roots)))
    train_s, val_s, test_s = split_samples(samples)
    rng = random.Random(args.seed)
    rng.shuffle(train_s)
    if args.max_samples:
        train_s = train_s[: args.max_samples]
    val_s = random.Random(1).sample(val_s, min(len(val_s), args.max_val))
    print(f"split: {len(train_s)} train / {len(val_s)} val / {len(test_s)} test (writers kept apart)", flush=True)

    resume_path = None
    if args.resume == "auto" and (args.out_dir / LAST_NAME).exists():
        resume_path = args.out_dir / LAST_NAME
    elif args.resume and args.resume != "auto":
        resume_path = Path(args.resume)
    state = torch.load(resume_path, map_location="cpu", weights_only=False) if resume_path else None
    charset = (
        Charset(state["charset"], state.get("number_order", "logical"))
        if state
        else Charset.from_texts(s.text for s in train_s)
    )
    print("charset:", len(charset) - 1, "characters", flush=True)

    loader_kw = {"batch_size": args.batch_size, "num_workers": args.workers, "collate_fn": collate}
    train_dl = DataLoader(LineDataset(train_s, charset, train=True), shuffle=True, drop_last=True, **loader_kw)
    val_dl = DataLoader(LineDataset(val_s, charset), **loader_kw)

    init = None
    if args.init_weights and not state:
        init = torch.load(args.init_weights, map_location="cpu", weights_only=False)
        charset = Charset([*init["charset"], *charset.chars[1:]], number_order="reading")
        print(f"fine-tuning from {args.init_weights}; charset now {len(charset) - 1} characters", flush=True)
    model: nn.Module = CRNN(CRNNConfig(num_classes=len(charset), dropout=args.dropout)).to(device)
    if init is not None:
        load_matching(unwrap(model), charset, init)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = max(args.epochs * max(len(train_dl), 1), 20)  # OneCycle needs a few steps per phase
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")
    first_epoch, best_cer, bad_epochs = 0, math.inf, 0
    # The same training lines every epoch, read without augmentation: their CER next to the validation CER shows
    # how far the model fits its training writers better than new ones.
    train_eval_dl = DataLoader(
        LineDataset(random.Random(2).sample(train_s, min(len(train_s), args.train_eval)), charset), **loader_kw
    )
    if state:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        first_epoch, best_cer = state["epoch"] + 1, state["best_cer"]
        bad_epochs = state.get("bad_epochs", 0)
        # Rebuild the schedule for the (possibly longer) new run and fast-forward it, rather than
        # loading the old one, whose total step count would end the run early.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for _ in range(min(first_epoch * len(train_dl), steps - 1)):
                sched.step()
        print(f"resumed from {resume_path} at epoch {first_epoch}, best CER {best_cer:.4f}", flush=True)
    if device == "cuda" and torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)

    hist_path = args.out_dir / "ocr_history.csv"
    if not hist_path.exists():
        with open(hist_path, "w", newline="") as fh:
            csv.writer(fh).writerow(FIELDS)

    for epoch in range(first_epoch, args.epochs):
        t0 = time.time()
        model.train()
        total, n = 0.0, 0
        for b in train_dl:
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                logp = model(b["images"].to(device, non_blocking=True)).transpose(0, 1)
            lens = CRNN.output_lengths(b["widths"]).to(device)
            loss = ctc(logp.float(), b["targets"].to(device), lens, b["target_lengths"].to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total, n = total + loss.item(), n + 1
        val = evaluate(model, val_dl, charset, device, ctc)
        fit = evaluate(model, train_eval_dl, charset, device, ctc)
        row = [
            epoch,
            sched.get_last_lr()[0],
            total / max(n, 1),
            fit["cer"],
            val["loss"],
            val["cer"],
            val["wer"],
            time.time() - t0,
        ]
        with open(hist_path, "a", newline="") as fh:
            csv.writer(fh).writerow(row)
        print(
            f"epoch {epoch}: train loss {row[2]:.3f} CER {fit['cer']:.3%} | val loss {val['loss']:.3f} "
            f"CER {val['cer']:.3%} "
            f"WER {val['wer']:.3%} | {row[-1]:.0f}s",
            flush=True,
        )
        for pred, truth in val["examples"][:2]:
            print("   truth:", truth, "\n   pred: ", pred, flush=True)
        if val["cer"] < best_cer:
            best_cer, bad_epochs = val["cer"], 0
            save(
                args.out_dir / BEST_NAME,
                model,
                charset,
                {"epoch": epoch, "val_cer": best_cer, "train_cer": fit["cer"], "data": "real handwriting only"},
            )
        else:
            bad_epochs += 1
        save(
            args.out_dir / LAST_NAME,
            model,
            charset,
            {"optimizer": opt.state_dict(), "epoch": epoch, "best_cer": best_cer, "bad_epochs": bad_epochs},
        )
        if bad_epochs >= args.patience:
            print(f"early stop: no better val CER for {bad_epochs} epochs (best {best_cer:.3%})", flush=True)
            break
        if args.time_limit_hours and (time.time() - start) / 3600 > args.time_limit_hours - 1.2 * row[-1] / 3600:
            print("time limit near: saved ocr_last.pth, stopping (rerun with --resume auto)", flush=True)
            return

    # Final report on held-out writers, per dataset, with the best weights.
    best = torch.load(args.out_dir / BEST_NAME, map_location=device, weights_only=False)
    unwrap(model).load_state_dict(best["model"])
    report = {"val_cer_best": best["val_cer"], "per_source": {}}
    for source in sorted({s.source for s in test_s}):
        subset = [s for s in test_s if s.source == source][:2000]
        dl = DataLoader(LineDataset(subset, charset), **loader_kw)
        r = evaluate(model, dl, charset, device, ctc)
        report["per_source"][source] = {"lines": len(subset), "cer": r["cer"], "wer": r["wer"]}
    (args.out_dir / "ocr_eval.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

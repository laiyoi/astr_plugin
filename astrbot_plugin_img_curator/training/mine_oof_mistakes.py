#!/usr/bin/env python3
"""2-fold Out-of-Fold (OOF) SigLIP-B/16 mistake mining strictly inside dataset_bench/train.

Groups video frames by source stem so frames from the same video never leak across folds.
Outputs all genuine OOF FP & FN mistakes directly to runs/taste_siglip_v2_1/attn_box_queue.json
for brush annotation in box_annotator_webui.py (zero val/test leakage).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

TRAINING_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TRAINING_DIR))

from benchmark_models import (  # noqa: E402
    BENCH_DIR,
    BenchDataset,
    FlexibleClassifier,
    build_transforms,
    compute_auc_pr,
    compute_binary_metrics,
    load_split_samples,
    predict_probs,
    seed_everything,
    set_trainable_flexible,
)

DEFAULT_RUN_DIR = TRAINING_DIR / "runs" / "taste_siglip_v2_1"


def base_source_stem(path: Path) -> str:
    m = re.match(r"^(.+)_v\d{2}$", path.stem)
    return m.group(1) if m else path.stem


def stratified_group_2fold(
    samples: list[tuple[Path, int]],
    seed: int = 42,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]]]:
    """Split samples into 2 balanced folds without splitting video frames across folds."""
    rng = random.Random(seed)
    by_label_group: dict[int, dict[str, list[tuple[Path, int]]]] = {0: defaultdict(list), 1: defaultdict(list)}
    for p, y in samples:
        by_label_group[y][base_source_stem(p)].append((p, y))

    fold0: list[tuple[Path, int]] = []
    fold1: list[tuple[Path, int]] = []
    for y in (0, 1):
        keys = sorted(by_label_group[y].keys())
        rng.shuffle(keys)
        mid = len(keys) // 2
        for k in keys[:mid]:
            fold0.extend(by_label_group[y][k])
        for k in keys[mid:]:
            fold1.extend(by_label_group[y][k])
    return fold0, fold1


def train_and_score_fold(
    fold_idx: int,
    tr_samples: list[tuple[Path, int]],
    ev_samples: list[tuple[Path, int]],
    device: torch.device,
    epochs: int = 5,
    batch_size: int = 32,
) -> np.ndarray:
    print(f"\n[OOF Fold {fold_idx}] train={len(tr_samples)}, holdout={len(ev_samples)}", flush=True)
    seed_everything(42 + fold_idx)
    t0 = time.time()

    model = FlexibleClassifier("vit_base_patch16_siglip_224", num_classes=2, img_size=224).to(device)
    set_trainable_flexible(model, unfreeze_last=4)
    if hasattr(model.backbone, "attn_pool"):
        for p in model.backbone.attn_pool.parameters():
            p.requires_grad = True

    mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    train_tf, eval_tf = build_transforms("letterbox", 224, mean, std)
    tr_loader = DataLoader(BenchDataset(tr_samples, train_tf), batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)
    ev_loader = DataLoader(BenchDataset(ev_samples, eval_tf), batch_size=batch_size * 2, shuffle=False, num_workers=2, pin_memory=True)

    counts = np.bincount([y for _, y in tr_samples], minlength=2).astype(np.float32)
    weights = counts.sum() / np.maximum(1.0, 2.0 * counts)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device), label_smoothing=0.05)

    head_params = [p for p in model.head.parameters() if p.requires_grad]
    bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": head_params, "lr": 5e-4}, {"params": bb_params, "lr": 1.5e-5}],
        weight_decay=0.05,
    )
    total_steps = epochs * len(tr_loader)
    warmup_steps = max(1, len(tr_loader))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum, n_seen = 0.0, 0
        for x, y, _ in tr_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = criterion(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.item()) * len(y)
            n_seen += len(y)
        print(f"    fold {fold_idx} ep {ep}/{epochs} | loss={loss_sum/max(1,n_seen):.4f}", flush=True)

    ev_y, ev_p = predict_probs(model, ev_loader, device, pos_idx=1)
    roc, pr = compute_auc_pr(ev_y, ev_p)
    print(f"[OOF Fold {fold_idx}] done in {time.time()-t0:.1f}s | holdout PR-AUC={pr:.4f} ROC-AUC={roc:.4f}", flush=True)
    del model
    torch.cuda.empty_cache()
    return ev_p


def main() -> int:
    parser = argparse.ArgumentParser(description="2-fold OOF mistake mining on dataset_bench/train")
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--bench-dir", type=Path, default=BENCH_DIR)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--boundary-n", type=int, default=40)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mcfg = json.loads((args.run_dir / "model_config.json").read_text(encoding="utf-8"))
    threshold = float(mcfg["threshold"])

    train_samples = load_split_samples(args.bench_dir, "train", ("skip", "collect"))
    fold0, fold1 = stratified_group_2fold(train_samples, seed=42)

    p_fold0 = train_and_score_fold(0, fold1, fold0, device, epochs=args.epochs)
    p_fold1 = train_and_score_fold(1, fold0, fold1, device, epochs=args.epochs)

    all_samples = fold0 + fold1
    all_probs = np.concatenate([p_fold0, p_fold1])
    all_y = np.asarray([y for _, y in all_samples], dtype=np.int64)

    oof_roc, oof_pr = compute_auc_pr(all_y, all_probs)
    oof_m = compute_binary_metrics(all_y, all_probs, threshold)
    print(
        f"\n[OOF SUMMARY] n={len(all_samples)} | PR-AUC={oof_pr:.4f} ROC-AUC={oof_roc:.4f} | "
        f"at t={threshold:.4f}: P={oof_m['precision']:.4f} R={oof_m['recall']:.4f} F1={oof_m['f1']:.4f} "
        f"(FP={oof_m['fp']} FN={oof_m['fn']})",
        flush=True,
    )

    records: list[dict[str, Any]] = []
    for (p, y), prob in zip(all_samples, all_probs.tolist()):
        pred = 1 if prob >= threshold else 0
        records.append(
            {
                "stem": p.stem,
                "path": str(p),
                "true_label": "collect" if y == 1 else "skip",
                "pred_label": "collect" if pred == 1 else "skip",
                "score": round(float(prob), 4),
                "dist": abs(float(prob) - threshold),
            }
        )

    queue: list[dict[str, Any]] = []
    used: set[str] = set()
    fps = sorted([r for r in records if r["true_label"] == "skip" and r["pred_label"] == "collect"], key=lambda r: -r["score"])
    fns = sorted([r for r in records if r["true_label"] == "collect" and r["pred_label"] == "skip"], key=lambda r: r["score"])
    for r in fps:
        r["bucket"] = "FP"
        queue.append(r)
        used.add(r["stem"])
    for r in fns:
        r["bucket"] = "FN"
        queue.append(r)
        used.add(r["stem"])

    boundary = sorted([r for r in records if r["stem"] not in used], key=lambda r: r["dist"])[: args.boundary_n]
    for r in boundary:
        r["bucket"] = "boundary"
        queue.append(r)
        used.add(r["stem"])

    queue_path = args.run_dir / "attn_box_queue.json"
    queue_path.write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8")

    report = {
        "n_train": len(all_samples),
        "threshold": threshold,
        "oof_pr_auc": oof_pr,
        "oof_roc_auc": oof_roc,
        "oof_metrics": oof_m,
        "queue_counts": {"FP": len(fps), "FN": len(fns), "boundary": len(boundary), "total": len(queue)},
    }
    (args.run_dir / "oof_mistakes_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVED] OOF queue ({len(queue)} items: FP={len(fps)}, FN={len(fns)}, boundary={len(boundary)}) -> {queue_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

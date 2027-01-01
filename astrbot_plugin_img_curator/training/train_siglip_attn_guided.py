#!/usr/bin/env python3
"""Attention-guided SigLIP-B/16 fine-tuning using user-drawn green Focus boxes.

Directly supervises SigLIP's AttentionPoolLatent spatial weights (14x14) so the
classifier's actual pooled representation focuses inside the user's Focus boxes:
  L = L_cls + lambda_attn * (-log(sum(w_pool * M_focus) + eps))

Zero extra inference parameters, identical ONNX architecture & latency to v2.1.0.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFile
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True

TRAINING_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TRAINING_DIR))

from benchmark_models import (  # noqa: E402
    BENCH_DIR,
    BenchDataset,
    FlexibleClassifier,
    build_transforms,
    calibrate_thresholds,
    compute_auc_pr,
    compute_binary_metrics,
    load_split_samples,
    predict_probs,
    seed_everything,
    set_trainable_flexible,
)
from train_siglip_release import evaluate_onnx_end_to_end, export_and_verify_onnx  # noqa: E402

DEFAULT_INIT_RUN = TRAINING_DIR / "runs" / "taste_siglip_v2_1"
DEFAULT_OUT_RUN = TRAINING_DIR / "runs" / "taste_siglip_v2_2_attn"
DEFAULT_BOXES_PATH = BENCH_DIR / "attention_boxes.json"


def annotations_to_patch_mask(
    boxes_px: list[tuple[float, float, float, float]],
    strokes_px: list[tuple[float, list[tuple[float, float]]]],
    size: int = 224,
    grid: int = 14,
) -> np.ndarray:
    """Rasterize pixel boxes + brush strokes onto a size x size canvas and pool to grid x grid [0..1]."""
    if not boxes_px and not strokes_px:
        return np.zeros(grid * grid, dtype=np.float32)
    mask_im = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask_im)
    for x1, y1, x2, y2 in boxes_px:
        ix1, iy1 = max(0, min(size, int(round(x1)))), max(0, min(size, int(round(y1))))
        ix2, iy2 = max(0, min(size, int(round(x2)))), max(0, min(size, int(round(y2))))
        if ix2 > ix1 and iy2 > iy1:
            draw.rectangle([ix1, iy1, ix2, iy2], fill=255)
    for rad, pts in strokes_px:
        if not pts:
            continue
        r = max(1.0, float(rad))
        if len(pts) == 1:
            cx, cy = pts[0]
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
        else:
            draw.line(pts, fill=255, width=max(2, int(round(r * 2))), joint="curve")
            for cx, cy in pts:
                draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=255)
    arr = (np.asarray(mask_im, dtype=np.float32) > 127.0).astype(np.float32)
    patch = size // grid
    pooled = arr.reshape(grid, patch, grid, patch).mean(axis=(1, 3))
    return pooled.reshape(grid * grid).astype(np.float32)


class JointAttnDataset(Dataset):
    """Synchronized RandomLetterboxAug + HorizontalFlip for image and Focus boxes."""

    def __init__(
        self,
        samples: list[tuple[Path, int]],
        ann_by_stem: dict[str, dict[str, Any]],
        *,
        image_size: int = 224,
        grid: int = 14,
        mean: tuple[float, float, float] = (0.5, 0.5, 0.5),
        std: tuple[float, float, float] = (0.5, 0.5, 0.5),
        fill: tuple[int, int, int] = (124, 116, 104),
    ) -> None:
        self.samples = samples
        self.ann_by_stem = ann_by_stem
        self.size = image_size
        self.grid = grid
        self.fill = fill
        self.color_tf = transforms.Compose(
            [
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, torch.Tensor, float]:
        path, label = self.samples[idx]
        ann = self.ann_by_stem.get(path.stem)
        norm_boxes = (ann.get("boxes") or []) if ann else []
        norm_strokes = (ann.get("strokes") or []) if ann else []

        with Image.open(path) as im:
            im = im.convert("RGB")
            w, h = im.size
            jitter = random.uniform(0.88, 1.04)
            scale = (self.size / max(1, max(w, h))) * jitter
            nw = max(1, int(round(w * scale)))
            nh = max(1, int(round(h * scale)))
            resized = im.resize((nw, nh), Image.Resampling.BICUBIC)
            canvas = Image.new("RGB", (self.size, self.size), self.fill)
            max_dx = max(0, self.size - nw)
            max_dy = max(0, self.size - nh)
            px = random.randint(0, max_dx) if max_dx > 0 else (self.size - nw) // 2
            py = random.randint(0, max_dy) if max_dy > 0 else (self.size - nh) // 2
            canvas.paste(resized, (px, py))

            do_flip = random.random() < 0.5
            if do_flip:
                canvas = canvas.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            x = self.color_tf(canvas)

        if norm_boxes or norm_strokes:
            mapped_boxes: list[tuple[float, float, float, float]] = []
            for bx1, by1, bx2, by2 in norm_boxes:
                rx1 = px + bx1 * nw
                ry1 = py + by1 * nh
                rx2 = px + bx2 * nw
                ry2 = py + by2 * nh
                if do_flip:
                    rx1, rx2 = self.size - rx2, self.size - rx1
                mapped_boxes.append((rx1, ry1, rx2, ry2))

            mapped_strokes: list[tuple[float, list[tuple[float, float]]]] = []
            min_side = float(min(nw, nh))
            for st in norm_strokes:
                rad = float(st.get("r", 0.05)) * min_side
                pts_px: list[tuple[float, float]] = []
                for nx, ny in st.get("pts") or []:
                    rx = px + float(nx) * nw
                    ry = py + float(ny) * nh
                    if do_flip:
                        rx = self.size - rx
                    pts_px.append((rx, ry))
                if pts_px:
                    mapped_strokes.append((rad, pts_px))

            pmask = annotations_to_patch_mask(mapped_boxes, mapped_strokes, size=self.size, grid=self.grid)
            has_box = 1.0 if float(pmask.sum()) >= 0.5 else 0.0
        else:
            pmask = np.zeros(self.grid * self.grid, dtype=np.float32)
            has_box = 0.0

        return x, label, torch.from_numpy(pmask), has_box


def forward_with_attn_pool_weights(
    model: FlexibleClassifier,
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable forward pass returning (logits [B,2], attn_pool_weights [B,N])."""
    tokens = model.backbone.forward_features(x)  # [B, N, C]
    attn_pool = model.backbone.attn_pool
    B, N, _ = tokens.shape
    q_latent = attn_pool.latent.expand(B, -1, -1)
    q = attn_pool.q(q_latent).reshape(B, attn_pool.latent_len, attn_pool.num_heads, attn_pool.head_dim).transpose(1, 2)
    kv = attn_pool.kv(tokens).reshape(B, N, 2, attn_pool.num_heads, attn_pool.head_dim).permute(2, 0, 3, 1, 4)
    k, v = kv[0], kv[1]
    q, k = attn_pool.q_norm(q), attn_pool.k_norm(k)
    attn = (q * attn_pool.scale) @ k.transpose(-2, -1)
    attn = attn.softmax(dim=-1)  # [B, heads, latent_len, N]
    w_pool = attn.mean(dim=(1, 2))  # [B, N], sums to 1

    # Complete exact AttentionPoolLatent output
    out = (attn @ v).transpose(1, 2).reshape(B, attn_pool.latent_len, -1)
    out = attn_pool.proj(out)
    out = attn_pool.proj_drop(out)
    out = out + attn_pool.mlp(attn_pool.norm(out))
    feat = out[:, 0]
    logits = model.head(feat)
    return logits, w_pool


def main() -> int:
    parser = argparse.ArgumentParser(description="Attention-guided SigLIP-B/16 fine-tuning with Focus boxes")
    parser.add_argument("--init-run", type=Path, default=DEFAULT_INIT_RUN)
    parser.add_argument("--out-run", type=Path, default=DEFAULT_OUT_RUN)
    parser.add_argument("--boxes-path", type=Path, default=DEFAULT_BOXES_PATH)
    parser.add_argument("--bench-dir", type=Path, default=BENCH_DIR)
    parser.add_argument("--version", type=str, default="2.2.0")
    parser.add_argument("--lambda-attn", type=float, default=0.25)
    parser.add_argument("--box-oversample", type=int, default=4, help="Repeat boxed train images N times per epoch")
    parser.add_argument("--max-epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--lr-backbone", type=float, default=1.0e-5)
    parser.add_argument("--lr-head", type=float, default=2.0e-4)
    parser.add_argument(
        "--pos-weight-mult",
        type=float,
        default=1.0,
        help="Extra multiplier on positive (collect) class weight to penalize FN more heavily",
    )
    args = parser.parse_args()

    if not args.boxes_path.is_file():
        raise SystemExit(f"Boxes file not found: {args.boxes_path}. Run box_annotator_webui.py first.")

    raw_boxes = json.loads(args.boxes_path.read_text(encoding="utf-8"))
    ann_by_stem = {
        stem: {"boxes": rec.get("boxes") or [], "strokes": rec.get("strokes") or []}
        for stem, rec in raw_boxes.items()
        if rec.get("status") != "ok" and (rec.get("boxes") or rec.get("strokes"))
    }
    if not ann_by_stem:
        raise SystemExit("No painted/boxed samples found in attention_boxes.json yet!")
    print(f"[DATA] Loaded {len(ann_by_stem)} annotated train images from {args.boxes_path}", flush=True)

    seed_everything(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    init_ckpt = torch.load(args.init_run / "ckpt" / "best.pt", map_location="cpu", weights_only=False)
    ecfg = init_ckpt["exp"]
    mean = tuple(float(x) for x in init_ckpt["mean"])
    std = tuple(float(x) for x in init_ckpt["std"])

    model = FlexibleClassifier(
        ecfg["backbone"],
        num_classes=int(ecfg["num_classes"]),
        img_size=int(ecfg["image_size"]),
        pool_mode=str(ecfg.get("pool_mode", "default")),
    ).to(device)
    model.load_state_dict(init_ckpt["model"])
    set_trainable_flexible(model, unfreeze_last=4)
    # Ensure attn_pool is trainable!
    if hasattr(model.backbone, "attn_pool"):
        for p in model.backbone.attn_pool.parameters():
            p.requires_grad = True

    train_base = load_split_samples(args.bench_dir, "train", ("skip", "collect"))
    val_samples = load_split_samples(args.bench_dir, "val", ("skip", "collect"))
    test_samples = load_split_samples(args.bench_dir, "test", ("skip", "collect"))

    # Oversample annotated train items so every batch gets attention supervision
    train_expanded = list(train_base)
    boxed_items = [s for s in train_base if s[0].stem in ann_by_stem]
    for _ in range(max(0, args.box_oversample - 1)):
        train_expanded.extend(boxed_items)
    print(f"[DATA] Train samples: base={len(train_base)}, annotated={len(boxed_items)}, expanded={len(train_expanded)}", flush=True)

    _, eval_tf = build_transforms("letterbox", int(ecfg["image_size"]), mean, std)
    train_ds = JointAttnDataset(train_expanded, ann_by_stem, image_size=int(ecfg["image_size"]), mean=mean, std=std)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True)
    val_loader = DataLoader(BenchDataset(val_samples, eval_tf), batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
    test_loader = DataLoader(BenchDataset(test_samples, eval_tf), batch_size=64, shuffle=False, num_workers=2, pin_memory=True)

    counts = np.bincount([y for _, y in train_base], minlength=2).astype(np.float32)
    weights = counts.sum() / np.maximum(1.0, 2.0 * counts)
    weights[1] *= float(args.pos_weight_mult)
    print(f"[LOSS] class_weights={weights.tolist()} (pos_weight_mult={args.pos_weight_mult})", flush=True)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, device=device), label_smoothing=0.05)

    head_params = [p for p in model.head.parameters() if p.requires_grad]
    bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": head_params, "lr": args.lr_head}, {"params": bb_params, "lr": args.lr_backbone}],
        weight_decay=0.05,
    )
    total_steps = args.max_epochs * len(train_loader)
    warmup_steps = max(1, len(train_loader) // 2)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Baseline val check before fine-tuning
    va_y, va_p0 = predict_probs(model, val_loader, device, pos_idx=1)
    va_roc0, va_pr0 = compute_auc_pr(va_y, va_p0)
    print(f"[INIT v2.1.0] val PR-AUC={va_pr0:.4f} ROC-AUC={va_roc0:.4f}", flush=True)

    best_score = -1.0
    best_state = None
    best_epoch = 0
    bad_epochs = 0
    t0 = time.time()

    for epoch in range(1, args.max_epochs + 1):
        model.train()
        cls_sum, attn_sum, mass_sum, n_seen, n_boxed = 0.0, 0.0, 0.0, 0, 0
        for x, y, pmask, has_box in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            pmask = pmask.to(device, non_blocking=True)
            has_box = has_box.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits, w_pool = forward_with_attn_pool_weights(model, x)
                loss_cls = criterion(logits, y)
                box_mask = has_box > 0.5
                if box_mask.any():
                    mass_in = (w_pool[box_mask].float() * pmask[box_mask].float()).sum(dim=-1)
                    loss_attn = (-torch.log(mass_in.clamp(min=1e-4, max=1.0))).mean()
                    loss = loss_cls + args.lambda_attn * loss_attn
                    attn_sum += float(loss_attn.item()) * int(box_mask.sum().item())
                    mass_sum += float(mass_in.mean().item()) * int(box_mask.sum().item())
                    n_boxed += int(box_mask.sum().item())
                else:
                    loss = loss_cls
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            cls_sum += float(loss_cls.item()) * len(y)
            n_seen += len(y)

        va_y, va_p = predict_probs(model, val_loader, device, pos_idx=1)
        va_roc, va_pr = compute_auc_pr(va_y, va_p)
        va_t = calibrate_thresholds(va_y, va_p)
        va_r95 = compute_binary_metrics(va_y, va_p, va_t["p95"])["recall"]
        avg_mass = mass_sum / max(1, n_boxed)
        print(
            f"    ep {epoch:02d} | L_cls={cls_sum/max(1,n_seen):.4f} L_attn={attn_sum/max(1,n_boxed):.4f} "
            f"focus_mass={avg_mass*100:4.1f}% | val PR-AUC={va_pr:.4f} ROC={va_roc:.4f} R@P95={va_r95:.4f}",
            flush=True,
        )
        if va_pr > best_score + 1e-4:
            best_score = va_pr
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"    Early stop at epoch {epoch} (best epoch={best_epoch}, val PR-AUC={best_score:.4f})", flush=True)
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    va_y, va_p = predict_probs(model, val_loader, device, pos_idx=1)
    thresholds = calibrate_thresholds(va_y, va_p)
    te_y, te_p = predict_probs(model, test_loader, device, pos_idx=1)
    te_roc, te_pr = compute_auc_pr(te_y, te_p)
    m_p95 = compute_binary_metrics(te_y, te_p, thresholds["p95"])

    out_run: Path = args.out_run
    (out_run / "ckpt").mkdir(parents=True, exist_ok=True)
    (out_run / "deploy").mkdir(parents=True, exist_ok=True)
    best_pt = out_run / "ckpt" / "best.pt"
    torch.save(
        {
            "model": best_state,
            "exp": ecfg,
            "class_names": ["skip", "collect"],
            "mean": list(mean),
            "std": list(std),
            "thresholds": thresholds,
            "best_epoch": best_epoch,
            "boxed_train_count": len(boxed_items),
            "lambda_attn": args.lambda_attn,
        },
        best_pt,
    )

    sel_t = float(thresholds["p95"])
    model_config = {
        "model_name": "siglip_b16_v2_2_attn",
        "schema_version": 2,
        "backbone": ecfg["backbone"],
        "version": args.version,
        "input_size": [int(ecfg["image_size"]), int(ecfg["image_size"])],
        "resize_size": int(ecfg["image_size"]),
        "preprocess_mode": "letterbox",
        "letterbox_fill": [124, 116, 104],
        "mean": list(mean),
        "std": list(std),
        "class_names": ["skip", "collect"],
        "positive_class_index": 1,
        "threshold": round(sel_t, 4),
        "threshold_source": "val_p95",
        "history_band": 0.08,
        "suspicious_policy": {"save_at_saved_count": 5, "cache_below_saved_count": 3},
        "preprocess": (
            "convert to RGB; letterbox aspect-preserving resize to 224x224 "
            "(bicubic, fill=[124,116,104]); scale to [0,1]; "
            "normalize with mean/std [0.5,0.5,0.5]; NCHW float32"
        ),
        "onnx": {"input_name": "input", "output_name": "logits", "opset": 17},
        "training": {
            "best_epoch": best_epoch,
            "train_sec": round(time.time() - t0, 1),
            "boxed_train_count": len(boxed_items),
            "lambda_attn": args.lambda_attn,
            "val_pr_auc": round(best_score, 4),
            "test_pr_auc": te_pr,
            "test_roc_auc": te_roc,
            "thresholds": thresholds,
        },
    }
    mc_path = out_run / "model_config.json"
    mc_path.write_text(json.dumps(model_config, ensure_ascii=False, indent=2), encoding="utf-8")

    onnx_path = out_run / "deploy" / "taste_classifier.onnx"
    parity_path = out_run / "deploy" / "onnx_parity.json"
    parity = export_and_verify_onnx(best_pt, mc_path, onnx_path, parity_path, test_samples, device)
    if not parity["allclose"]:
        raise SystemExit("ONNX parity failed!")

    eval_report = evaluate_onnx_end_to_end(onnx_path, mc_path, test_samples, args.version, ecfg["backbone"], sel_t)
    (out_run / "evaluation_test.json").write_text(json.dumps(eval_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[DONE] v{args.version} | Test PR-AUC={eval_report['pr_auc']:.4f} ROC={eval_report['roc_auc']:.4f} | "
        f"@P95 (t={sel_t:.4f}): P={eval_report['metrics']['precision']:.4f} R={eval_report['metrics']['recall']:.4f} "
        f"F1={eval_report['metrics']['f1']:.4f} (FP={eval_report['metrics']['fp']} FN={eval_report['metrics']['fn']})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

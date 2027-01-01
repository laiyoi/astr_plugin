from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image, ImageFile, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ImageFile.LOAD_TRUNCATED_IMAGES = True

TRAINING_DIR = Path(__file__).resolve().parent
BENCH_DIR = TRAINING_DIR / "dataset_bench"
RUNS_DIR = TRAINING_DIR / "runs" / "bench_v2"


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class LetterboxResize:
    """Aspect-preserving resize + pad to square (size x size). Keeps full UI/borders/text."""

    def __init__(self, size: int, fill: tuple[int, int, int] = (124, 116, 104)) -> None:
        self.size = size
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w <= 0 or h <= 0:
            return Image.new("RGB", (self.size, self.size), self.fill)
        scale = self.size / max(w, h)
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        resized = img.resize((nw, nh), Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", (self.size, self.size), self.fill)
        canvas.paste(resized, ((self.size - nw) // 2, (self.size - nh) // 2))
        return canvas


class RandomLetterboxAug:
    """Training augmentation for full-frame models: keeps borders/text visible while adding scale/shift jitter."""

    def __init__(self, size: int, fill: tuple[int, int, int] = (124, 116, 104)) -> None:
        self.size = size
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w <= 0 or h <= 0:
            return Image.new("RGB", (self.size, self.size), self.fill)
        # Mild random zoom-in/out (0.88..1.05) so full image & edges stay mostly intact
        jitter = random.uniform(0.88, 1.04)
        scale = (self.size / max(w, h)) * jitter
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        resized = img.resize((nw, nh), Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", (self.size, self.size), self.fill)
        max_dx = max(0, self.size - nw)
        max_dy = max(0, self.size - nh)
        px = random.randint(0, max_dx) if max_dx > 0 else (self.size - nw) // 2
        py = random.randint(0, max_dy) if max_dy > 0 else (self.size - nh) // 2
        canvas.paste(resized, (px, py))
        return canvas


def build_transforms(
    mode: str,
    image_size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
) -> tuple[transforms.Compose, transforms.Compose]:
    if mode == "center_crop":
        resize_size = int(round(image_size * 256 / 224))
        tr = transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.72, 1.0), ratio=(0.75, 1.33)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
        ev = transforms.Compose(
            [
                transforms.Resize(resize_size, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
    elif mode == "letterbox":
        tr = transforms.Compose(
            [
                RandomLetterboxAug(image_size),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
        ev = transforms.Compose(
            [
                LetterboxResize(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean, std),
            ]
        )
    else:
        raise ValueError(f"Unknown preprocess mode: {mode}")
    return tr, ev


class BenchDataset(Dataset):
    def __init__(self, samples: list[tuple[Path, int]], transform: transforms.Compose) -> None:
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        path, label = self.samples[idx]
        with Image.open(path) as im:
            im = im.convert("RGB")
            x = self.transform(im)
        return x, label, str(path)


def load_split_samples(bench_dir: Path, split: str, class_names: tuple[str, ...]) -> list[tuple[Path, int]]:
    samples: list[tuple[Path, int]] = []
    for idx, cname in enumerate(class_names):
        d = bench_dir / split / cname
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.jpg")):
            samples.append((p, idx))
    return samples


class FlexibleClassifier(nn.Module):
    def __init__(
        self,
        backbone_name: str,
        num_classes: int,
        img_size: int = 224,
        dropout: float = 0.2,
        pool_mode: str = "default",
    ) -> None:
        super().__init__()
        kwargs: dict[str, Any] = {"pretrained": True, "num_classes": 0}
        # Only pass img_size/dynamic_img_size to ViT-like models that accept it
        try:
            self.backbone = timm.create_model(backbone_name, img_size=img_size, dynamic_img_size=True, **kwargs)
        except TypeError:
            self.backbone = timm.create_model(backbone_name, **kwargs)
        self.pool_mode = pool_mode
        feat_dim = int(getattr(self.backbone, "num_features", 384))
        in_dim = feat_dim * 2 if pool_mode == "cls_mean" else feat_dim
        self.head = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(dropout),
            nn.Linear(in_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pool_mode == "cls_mean" and hasattr(self.backbone, "forward_features"):
            tokens = self.backbone.forward_features(x)
            if tokens.ndim == 3 and tokens.shape[1] > 1:
                num_prefix = int(getattr(self.backbone, "num_prefix_tokens", 1))
                cls_tok = tokens[:, 0]
                patch_mean = tokens[:, num_prefix:].mean(dim=1)
                feats = torch.cat([cls_tok, patch_mean], dim=-1)
                return self.head(feats)
        feats = self.backbone(x)
        if feats.ndim == 3:
            feats = feats[:, 0]
        return self.head(feats)


def set_trainable_flexible(model: FlexibleClassifier, unfreeze_last: int) -> tuple[int, int]:
    for p in model.parameters():
        p.requires_grad = False
    for p in model.head.parameters():
        p.requires_grad = True

    if unfreeze_last < 0:
        for p in model.backbone.parameters():
            p.requires_grad = True
    elif unfreeze_last > 0:
        if hasattr(model.backbone, "blocks"):
            blocks = list(model.backbone.blocks)
            for b in blocks[-unfreeze_last:]:
                for p in b.parameters():
                    p.requires_grad = True
            for attr in ("norm", "fc_norm"):
                mod = getattr(model.backbone, attr, None)
                if mod is not None:
                    for p in mod.parameters():
                        p.requires_grad = True
        elif hasattr(model.backbone, "stages"):
            stages = list(model.backbone.stages)
            for st in stages[-unfreeze_last:]:
                for p in st.parameters():
                    p.requires_grad = True
            for attr in ("norm_pre", "head", "norm"):
                mod = getattr(model.backbone, attr, None)
                if mod is not None:
                    for p in mod.parameters():
                        p.requires_grad = True
        else:
            # Fallback: unfreeze entire backbone
            for p in model.backbone.parameters():
                p.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def compute_binary_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = (probs >= threshold).astype(np.int64)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    acc = (tp + tn) / max(1, len(y_true))
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def compute_auc_pr(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    order = np.argsort(-probs)
    y = y_true[order]
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0, 0.0
    tps = np.cumsum(y)
    fps = np.cumsum(1 - y)
    # ROC-AUC
    tpr = np.concatenate([[0.0], tps / n_pos])
    fpr = np.concatenate([[0.0], fps / n_neg])
    roc_auc = float(np.trapezoid(tpr, fpr))
    # PR-AUC (average precision)
    prec = tps / np.maximum(1, tps + fps)
    rec = tps / n_pos
    rec_prev = np.concatenate([[0.0], rec[:-1]])
    pr_auc = float(np.sum((rec - rec_prev) * prec))
    return round(roc_auc, 4), round(pr_auc, 4)


def calibrate_thresholds(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    cands = np.unique(np.round(probs, 4))
    best_p95_t, best_p95_r = 0.5, -1.0
    best_p90_t, best_p90_r = 0.5, -1.0
    best_f1_t, best_f1_val = 0.5, -1.0
    for t in cands:
        m = compute_binary_metrics(y_true, probs, float(t))
        if m["f1"] > best_f1_val:
            best_f1_val = m["f1"]
            best_f1_t = float(t)
        if m["precision"] >= 0.95 and m["recall"] > best_p95_r:
            best_p95_r = m["recall"]
            best_p95_t = float(t)
        if m["precision"] >= 0.90 and m["recall"] > best_p90_r:
            best_p90_r = m["recall"]
            best_p90_t = float(t)
    return {"p95": best_p95_t, "p90": best_p90_t, "best_f1": best_f1_t}


@torch.no_grad()
def predict_probs(model: nn.Module, loader: DataLoader, device: torch.device, pos_idx: int) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_y: list[np.ndarray] = []
    all_p: list[np.ndarray] = []
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            logits = model(x)
            probs = torch.softmax(logits.float(), dim=-1)[:, pos_idx]
        all_y.append(y.numpy())
        all_p.append(probs.cpu().numpy())
    return np.concatenate(all_y), np.concatenate(all_p)


@dataclass
class ExpConfig:
    name: str
    backbone: str
    num_classes: int = 2
    preprocess: str = "letterbox"
    image_size: int = 224
    unfreeze_last: int = 4
    pool_mode: str = "default"
    batch_size: int = 32
    max_epochs: int = 16
    patience: int = 4
    lr_head: float = 1e-3
    lr_backbone: float = 5e-5
    weight_decay: float = 0.05
    label_smoothing: float = 0.03


EXPERIMENTS: list[ExpConfig] = [
    ExpConfig(
        name="B0_dinov2_s_3cls_frozen_crop",
        backbone="vit_small_patch14_dinov2.lvd142m",
        num_classes=3,
        preprocess="center_crop",
        image_size=224,
        unfreeze_last=0,
        batch_size=64,
    ),
    ExpConfig(
        name="B1_dinov2_s_2cls_frozen_crop",
        backbone="vit_small_patch14_dinov2.lvd142m",
        num_classes=2,
        preprocess="center_crop",
        image_size=224,
        unfreeze_last=0,
        batch_size=64,
    ),
    ExpConfig(
        name="B2_dinov2_s_2cls_uf4_crop",
        backbone="vit_small_patch14_dinov2.lvd142m",
        num_classes=2,
        preprocess="center_crop",
        image_size=224,
        unfreeze_last=4,
        batch_size=48,
    ),
    ExpConfig(
        name="B3_dinov2_s_2cls_uf4_lb224",
        backbone="vit_small_patch14_dinov2.lvd142m",
        num_classes=2,
        preprocess="letterbox",
        image_size=224,
        unfreeze_last=4,
        batch_size=48,
    ),
    ExpConfig(
        name="B4_dinov2_s_reg4_uf4_clsmean_lb224",
        backbone="vit_small_patch14_reg4_dinov2.lvd142m",
        num_classes=2,
        preprocess="letterbox",
        image_size=224,
        unfreeze_last=4,
        pool_mode="cls_mean",
        batch_size=48,
    ),
    ExpConfig(
        name="B5_dinov2_b_reg4_uf4_lb224",
        backbone="vit_base_patch14_reg4_dinov2.lvd142m",
        num_classes=2,
        preprocess="letterbox",
        image_size=224,
        unfreeze_last=4,
        batch_size=32,
    ),
    ExpConfig(
        name="B6_siglip_b16_uf4_lb224",
        backbone="vit_base_patch16_siglip_224",
        num_classes=2,
        preprocess="letterbox",
        image_size=224,
        unfreeze_last=4,
        batch_size=32,
    ),
    ExpConfig(
        name="B7_convnext_small_uf2_lb288",
        backbone="convnext_small.fb_in22k_ft_in1k_384",
        num_classes=2,
        preprocess="letterbox",
        image_size=288,
        unfreeze_last=2,
        batch_size=32,
        lr_backbone=8e-5,
    ),
]


def run_experiment(exp: ExpConfig, bench_dir: Path, runs_dir: Path, device: torch.device) -> dict[str, Any]:
    print(f"\n{'='*70}\n[EXP] {exp.name}\n{'='*70}", flush=True)
    seed_everything(42)
    t0 = time.time()

    model = FlexibleClassifier(
        exp.backbone,
        num_classes=exp.num_classes,
        img_size=exp.image_size,
        pool_mode=exp.pool_mode,
    ).to(device)
    data_cfg = timm.data.resolve_model_data_config(model.backbone)
    mean = tuple(float(x) for x in data_cfg["mean"])
    std = tuple(float(x) for x in data_cfg["std"])

    trainable_params, total_params = set_trainable_flexible(model, exp.unfreeze_last)
    print(f"    Params: trainable={trainable_params/1e6:.2f}M / total={total_params/1e6:.2f}M | mean={mean} std={std}", flush=True)

    train_tf, eval_tf = build_transforms(exp.preprocess, exp.image_size, mean, std)

    train_classes = ("skip", "suspicious", "collect") if exp.num_classes == 3 else ("skip", "collect")
    pos_idx = train_classes.index("collect")

    train_samples = load_split_samples(bench_dir, "train", train_classes)
    # Binary evaluation ALWAYS on exact same val/test {skip, collect} for apples-to-apples comparison!
    val_bin_samples = load_split_samples(bench_dir, "val", ("skip", "collect"))
    test_bin_samples = load_split_samples(bench_dir, "test", ("skip", "collect"))
    susp_test_samples = load_split_samples(bench_dir, "test", ("suspicious",))

    train_loader = DataLoader(BenchDataset(train_samples, train_tf), batch_size=exp.batch_size, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    val_loader = DataLoader(BenchDataset(val_bin_samples, eval_tf), batch_size=exp.batch_size * 2, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    test_loader = DataLoader(BenchDataset(test_bin_samples, eval_tf), batch_size=exp.batch_size * 2, shuffle=False, num_workers=2, pin_memory=True)
    susp_loader = DataLoader(BenchDataset(susp_test_samples, eval_tf), batch_size=exp.batch_size * 2, shuffle=False, num_workers=2, pin_memory=True)

    # Class weights for balanced CE
    counts = np.bincount([y for _, y in train_samples], minlength=exp.num_classes).astype(np.float32)
    weights = counts.sum() / np.maximum(1.0, exp.num_classes * counts)
    criterion = nn.CrossEntropyLoss(
        weight=torch.tensor(weights, device=device),
        label_smoothing=exp.label_smoothing,
    )

    head_params = [p for p in model.head.parameters() if p.requires_grad]
    bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
    param_groups = [{"params": head_params, "lr": exp.lr_head}]
    if bb_params:
        param_groups.append({"params": bb_params, "lr": exp.lr_backbone})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=exp.weight_decay)

    total_steps = exp.max_epochs * len(train_loader)
    warmup_steps = max(1, len(train_loader))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_score = -1.0
    best_state = None
    best_epoch = 0
    bad_epochs = 0

    for epoch in range(1, exp.max_epochs + 1):
        model.train()
        loss_sum = 0.0
        n_seen = 0
        for x, y, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.item()) * len(y)
            n_seen += len(y)

        val_y, val_p = predict_probs(model, val_loader, device, pos_idx)
        val_roc, val_pr = compute_auc_pr(val_y, val_p)
        val_t = calibrate_thresholds(val_y, val_p)
        val_f1 = compute_binary_metrics(val_y, val_p, val_t["best_f1"])["f1"]
        val_r95 = compute_binary_metrics(val_y, val_p, val_t["p95"])["recall"]
        print(
            f"    ep {epoch:02d} | loss={loss_sum/max(1,n_seen):.4f} | val PR-AUC={val_pr:.4f} ROC={val_roc:.4f} F1={val_f1:.4f} R@P95={val_r95:.4f}",
            flush=True,
        )
        # Model selection strictly on val PR-AUC
        if val_pr > best_score + 1e-4:
            best_score = val_pr
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= exp.patience:
                print(f"    Early stop at epoch {epoch} (best epoch={best_epoch}, val PR-AUC={best_score:.4f})", flush=True)
                break

    assert best_state is not None
    model.load_state_dict(best_state)

    # Calibrate on val, evaluate once on test
    val_y, val_p = predict_probs(model, val_loader, device, pos_idx)
    thresholds = calibrate_thresholds(val_y, val_p)

    test_y, test_p = predict_probs(model, test_loader, device, pos_idx)
    test_roc, test_pr = compute_auc_pr(test_y, test_p)
    m_p95 = compute_binary_metrics(test_y, test_p, thresholds["p95"])
    m_p90 = compute_binary_metrics(test_y, test_p, thresholds["p90"])
    m_f1 = compute_binary_metrics(test_y, test_p, thresholds["best_f1"])

    # Diagnostic on suspicious test samples
    _, susp_p = predict_probs(model, susp_loader, device, pos_idx)
    susp_stats = {
        "count": int(len(susp_p)),
        "mean_p": round(float(np.mean(susp_p)), 4) if len(susp_p) else 0.0,
        "median_p": round(float(np.median(susp_p)), 4) if len(susp_p) else 0.0,
        "frac_middle_0.2_0.8": round(float(np.mean((susp_p >= 0.2) & (susp_p <= 0.8))), 4) if len(susp_p) else 0.0,
    }

    exp_dir = runs_dir / exp.name
    exp_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": best_state,
            "exp": asdict(exp),
            "class_names": list(train_classes),
            "mean": list(mean),
            "std": list(std),
            "thresholds": thresholds,
            "best_epoch": best_epoch,
        },
        exp_dir / "best.pt",
    )

    result = {
        "name": exp.name,
        "config": asdict(exp),
        "trainable_params_m": round(trainable_params / 1e6, 2),
        "total_params_m": round(total_params / 1e6, 2),
        "best_epoch": best_epoch,
        "train_sec": round(time.time() - t0, 1),
        "val_pr_auc": round(best_score, 4),
        "test_roc_auc": test_roc,
        "test_pr_auc": test_pr,
        "test_at_val_p95": m_p95,
        "test_at_val_p90": m_p90,
        "test_at_val_best_f1": m_f1,
        "suspicious_diag": susp_stats,
    }
    (exp_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"    [TEST] PR-AUC={test_pr:.4f} | ROC-AUC={test_roc:.4f} | "
        f"F1={m_f1['f1']:.4f} (P={m_f1['precision']:.3f} R={m_f1['recall']:.3f}) | "
        f"At val-P95 (t={thresholds['p95']:.3f}): P={m_p95['precision']:.3f} R={m_p95['recall']:.3f} FP={m_p95['fp']} FN={m_p95['fn']}",
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-scheme model benchmark on dataset_bench")
    parser.add_argument("--bench-dir", type=Path, default=BENCH_DIR)
    parser.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
    parser.add_argument("--only", nargs="*", default=None, help="Run only specific experiment names")
    parser.add_argument("--force", action="store_true", help="Re-run even if already in bench_summary.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.runs_dir / "bench_summary.json"
    all_results: dict[str, Any] = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}

    exps = [e for e in EXPERIMENTS if not args.only or e.name in args.only]
    for exp in exps:
        if not args.force and exp.name in all_results and "error" not in all_results[exp.name]:
            print(f"[SKIP] {exp.name} already completed.", flush=True)
            continue
        try:
            res = run_experiment(exp, args.bench_dir, args.runs_dir, device)
            all_results[exp.name] = res
            summary_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            print(f"[ERROR] {exp.name} failed: {exc}", flush=True)
            all_results[exp.name] = {"name": exp.name, "error": str(exc)}
            summary_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== BENCHMARK COMPLETE ===")
    for name, r in all_results.items():
        if "error" in r:
            print(f"  {name}: ERROR {r['error']}")
            continue
        m95 = r["test_at_val_p95"]
        mf1 = r["test_at_val_best_f1"]
        print(
            f"  {name:36s} | PR-AUC={r['test_pr_auc']:.4f} | ROC={r['test_roc_auc']:.4f} | "
            f"F1={mf1['f1']:.4f} | @P95: P={m95['precision']:.3f} R={m95['recall']:.3f} (FP={m95['fp']} FN={m95['fn']})"
        )


if __name__ == "__main__":
    main()

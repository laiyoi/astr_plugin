"""Scheme A: Shared SigLIP-B/16 backbone + Dual-Head (Coarse style filter + Fine hard-negative discriminator).

- Backbone runs ONCE (zero extra CPU latency vs v2!).
- Head 1 (coarse): easy_junk (0) vs style_relevant [collect + hard_neg] (1)
- Head 2 (fine):   hard_neg (0) vs collect (1)  [easy_junk masked out from L_fine!]
- Combined score:  p_final = p_coarse * p_fine
"""

from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import timm
import torch
import torch.nn as nn
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset

ImageFile.LOAD_TRUNCATED_IMAGES = True

TRAINING_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TRAINING_DIR))

from benchmark_models import (
    BENCH_DIR,
    FlexibleClassifier,
    build_transforms,
    calibrate_thresholds,
    compute_auc_pr,
    compute_binary_metrics,
    load_split_samples,
    seed_everything,
)

CLEAN_MANIFEST = TRAINING_DIR / "dataset_clean" / "manifest.jsonl"
V2_RUN = TRAINING_DIR / "runs" / "taste_siglip_v2"
OUT_DIR = TRAINING_DIR / "runs" / "siglip_v2_dual_head"


@torch.no_grad()
def mine_hard_neg_paths_with_v2(
    train_raw: list[tuple[Path, int]],
    device: torch.device,
    hard_quantile: float = 0.70,
) -> set[str]:
    """Score train/skip with v2 SigLIP; top (1 - hard_quantile) hardest skip images become hard_neg."""
    ckpt = torch.load(V2_RUN / "ckpt" / "best.pt", map_location="cpu", weights_only=False)
    ecfg = ckpt["exp"]
    v2 = FlexibleClassifier(
        ecfg["backbone"], num_classes=ecfg["num_classes"], img_size=ecfg["image_size"], pool_mode=ecfg.get("pool_mode", "default")
    ).to(device)
    v2.load_state_dict(ckpt["model"])
    v2.eval()
    _, eval_tf = build_transforms("letterbox", 224, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    skip_rows = [(p, 0, 0, 0, 0) for p, y in train_raw if y == 0]
    loader = DataLoader(DualHeadDataset(skip_rows, eval_tf), batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
    scores, paths = [], []
    for x, _, _, _, _, pstr in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            p = torch.softmax(v2(x).float(), dim=-1)[:, 1].cpu().numpy()
        scores.append(p)
        paths.extend(pstr)
    s_arr = np.concatenate(scores)
    cut = float(np.quantile(s_arr, hard_quantile))
    hard_set = {p for p, s in zip(paths, s_arr.tolist()) if s >= cut}
    print(f"[hard-neg] v2 quantile {hard_quantile:.2f} cutoff={cut:.4f} -> {len(hard_set)}/{len(paths)} train/skip marked hard_neg", flush=True)
    del v2
    torch.cuda.empty_cache()
    return hard_set


class DualHeadDataset(Dataset):
    """Returns (image_tensor, y_coarse, y_fine, has_fine_mask, y_binary, path_str)."""

    def __init__(self, rows: list[tuple[Path, int, int, int, int]], transform) -> None:
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        p, y_coarse, y_fine, has_fine, y_bin = self.rows[idx]
        with Image.open(p) as im:
            x = self.transform(im.convert("RGB"))
        return x, y_coarse, y_fine, has_fine, y_bin, str(p)


class DualHeadSigLIP(nn.Module):
    def __init__(
        self,
        backbone_name: str = "vit_base_patch16_siglip_224",
        img_size: int = 224,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.backbone = timm.create_model(
            backbone_name,
            pretrained=True,
            num_classes=0,
            img_size=img_size,
            dynamic_img_size=True,
        )
        dim = int(getattr(self.backbone, "num_features", 768))
        self.head_coarse = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Dropout(dropout),
            nn.Linear(dim, 2),
        )
        self.head_fine = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Dropout(dropout),
            nn.Linear(dim, 2),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(x)
        if feat.ndim == 3:
            feat = feat[:, 0]
        return self.head_coarse(feat), self.head_fine(feat)


def set_trainable_dual(model: DualHeadSigLIP, unfreeze_last: int = 4) -> None:
    for p in model.parameters():
        p.requires_grad = False
    for p in model.head_coarse.parameters():
        p.requires_grad = True
    for p in model.head_fine.parameters():
        p.requires_grad = True
    if unfreeze_last > 0 and hasattr(model.backbone, "blocks"):
        for b in list(model.backbone.blocks)[-unfreeze_last:]:
            for p in b.parameters():
                p.requires_grad = True
        for attr in ("norm", "fc_norm", "attn_pool"):
            mod = getattr(model.backbone, attr, None)
            if mod is not None:
                for p in mod.parameters():
                    p.requires_grad = True


@torch.no_grad()
def eval_dual(model: DualHeadSigLIP, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    model.eval()
    ys, pcs, pfs, pcomb, paths = [], [], [], [], []
    for x, _, _, _, y_bin, pstr in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            lc, lf = model(x)
            pc = torch.softmax(lc.float(), dim=-1)[:, 1]
            pf = torch.softmax(lf.float(), dim=-1)[:, 1]
            p = pc * pf
        ys.append(y_bin.numpy())
        pcs.append(pc.cpu().numpy())
        pfs.append(pf.cpu().numpy())
        pcomb.append(p.cpu().numpy())
        paths.extend(pstr)
    return (
        np.concatenate(ys),
        np.concatenate(pcs),
        np.concatenate(pfs),
        np.concatenate(pcomb),
        paths,
    )


def main() -> None:
    seed_everything(42)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_raw = load_split_samples(BENCH_DIR, "train", ("skip", "collect"))
    val_raw = load_split_samples(BENCH_DIR, "val", ("skip", "collect"))
    test_raw = load_split_samples(BENCH_DIR, "test", ("skip", "collect"))

    hard_paths = mine_hard_neg_paths_with_v2(train_raw, device, hard_quantile=0.70)

    # Build dual-head targets for train:
    #   collect (y=1)  -> y_coarse=1, y_fine=1, has_fine=1
    #   hard_neg (y=0) -> y_coarse=1, y_fine=0, has_fine=1
    #   easy_neg (y=0) -> y_coarse=0, y_fine=0, has_fine=0
    def make_rows(raw_list: list[tuple[Path, int]]):
        rows = []
        n_col, n_hard, n_easy = 0, 0, 0
        for p, y in raw_list:
            if y == 1:
                rows.append((p, 1, 1, 1, 1))
                n_col += 1
            elif str(p) in hard_paths:
                rows.append((p, 1, 0, 1, 0))
                n_hard += 1
            else:
                rows.append((p, 0, 0, 0, 0))
                n_easy += 1
        return rows, (n_col, n_hard, n_easy)

    train_rows, tr_counts = make_rows(train_raw)
    val_rows, va_counts = make_rows(val_raw)
    test_rows, te_counts = make_rows(test_raw)
    print(f"[split] train (collect/hard_neg/easy_neg) = {tr_counts}", flush=True)

    model = DualHeadSigLIP().to(device)
    set_trainable_dual(model, unfreeze_last=4)
    mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    train_tf, eval_tf = build_transforms("letterbox", 224, mean, std)

    train_loader = DataLoader(
        DualHeadDataset(train_rows, train_tf),
        batch_size=32, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=4,
    )
    val_loader = DataLoader(
        DualHeadDataset(val_rows, eval_tf),
        batch_size=64, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True, prefetch_factor=4,
    )
    test_loader = DataLoader(
        DualHeadDataset(test_rows, eval_tf),
        batch_size=64, shuffle=False, num_workers=2, pin_memory=True,
    )

    # Class weights for coarse and fine heads
    n_col, n_hard, n_easy = tr_counts
    w_coarse = torch.tensor(
        [(n_col + n_hard + n_easy) / max(1, 2 * n_easy), (n_col + n_hard + n_easy) / max(1, 2 * (n_col + n_hard))],
        dtype=torch.float32, device=device,
    )
    w_fine = torch.tensor(
        [(n_col + n_hard) / max(1, 2 * n_hard), (n_col + n_hard) / max(1, 2 * n_col)],
        dtype=torch.float32, device=device,
    )
    ce_coarse = nn.CrossEntropyLoss(weight=w_coarse, label_smoothing=0.04)
    ce_fine = nn.CrossEntropyLoss(weight=w_fine, label_smoothing=0.04, reduction="none")

    head_params = list(model.head_coarse.parameters()) + list(model.head_fine.parameters())
    bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [{"params": head_params, "lr": 5e-4}, {"params": bb_params, "lr": 1.5e-5}],
        weight_decay=0.05,
    )
    max_epochs = 12
    patience = 4
    total_steps = max_epochs * len(train_loader)
    warmup_steps = max(1, len(train_loader))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val_pr = -1.0
    best_state = None
    best_epoch = 0
    bad = 0
    t0 = time.time()

    for epoch in range(1, max_epochs + 1):
        model.train()
        ls_sum, n_seen = 0.0, 0
        for x, yc, yf, mask_f, _, _ in train_loader:
            x = x.to(device, non_blocking=True)
            yc = yc.to(device, non_blocking=True)
            yf = yf.to(device, non_blocking=True)
            mask_f = mask_f.to(device, non_blocking=True).float()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lc, lf = model(x)
                loss_c = ce_coarse(lc, yc)
                raw_f = ce_fine(lf, yf)
                loss_f = (raw_f * mask_f).sum() / torch.clamp(mask_f.sum(), min=1.0)
                loss = 0.7 * loss_c + 1.5 * loss_f
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()
            ls_sum += float(loss.item()) * len(yc)
            n_seen += len(yc)

        vy, vpc, vpf, vp, _ = eval_dual(model, val_loader, device)
        v_roc, v_pr = compute_auc_pr(vy, vp)
        vt = calibrate_thresholds(vy, vp)
        vf1 = compute_binary_metrics(vy, vp, vt["best_f1"])["f1"]
        vr95 = compute_binary_metrics(vy, vp, vt["p95"])["recall"]
        print(
            f"    ep {epoch:02d} | loss={ls_sum/max(1,n_seen):.4f} | val PR-AUC={v_pr:.4f} ROC={v_roc:.4f} F1={vf1:.4f} R@P95={vr95:.4f}",
            flush=True,
        )
        if v_pr > best_val_pr + 1e-4:
            best_val_pr = v_pr
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                print(f"    Early stop at epoch {epoch} (best={best_epoch}, val PR-AUC={best_val_pr:.4f})", flush=True)
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    vy, _, _, vp, _ = eval_dual(model, val_loader, device)
    thresholds = calibrate_thresholds(vy, vp)

    ty, tpc, tpf, tp, tpaths = eval_dual(model, test_loader, device)
    t_roc, t_pr = compute_auc_pr(ty, tp)
    m_f1 = compute_binary_metrics(ty, tp, thresholds["best_f1"])
    m_p95 = compute_binary_metrics(ty, tp, thresholds["p95"])

    torch.save(
        {
            "model": best_state,
            "thresholds": thresholds,
            "best_epoch": best_epoch,
            "train_counts": tr_counts,
        },
        OUT_DIR / "best.pt",
    )

    result = {
        "best_epoch": best_epoch,
        "train_sec": round(time.time() - t0, 1),
        "val_pr_auc": round(best_val_pr, 4),
        "test_pr_auc": t_pr,
        "test_roc_auc": t_roc,
        "thresholds": thresholds,
        "test_at_val_best_f1": m_f1,
        "test_at_val_p95": m_p95,
    }
    (OUT_DIR / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== SCHEME A (DUAL-HEAD SIGLIP) RESULT ===")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)

    # Now scan ALL splits (train + val + test) to surface ALL misclassified images for human review!
    print("\n[scan] Scanning full dataset (train + val + test) for misclassifications...", flush=True)
    all_rows = (
        [(p, "train", y) for p, y in train_raw]
        + [(p, "val", y) for p, y in val_raw]
        + [(p, "test", y) for p, y in test_raw]
    )
    all_ds_rows = [(p, 0, 0, 0, y) for p, _, y in all_rows]
    all_loader = DataLoader(DualHeadDataset(all_ds_rows, eval_tf), batch_size=64, shuffle=False, num_workers=2, pin_memory=True)
    ay, apc, apf, ap, apaths = eval_dual(model, all_loader, device)
    thresh = thresholds["best_f1"]

    mistakes: list[dict[str, Any]] = []
    for (p, split, y), pc, pf, prob in zip(all_rows, apc.tolist(), apf.tolist(), ap.tolist()):
        pred = 1 if prob >= thresh else 0
        if pred != y:
            mistakes.append(
                {
                    "id": f"{split}:{p.stem}",
                    "split": split,
                    "path": str(p),
                    "file": p.name,
                    "true_label": "collect" if y == 1 else "skip",
                    "pred_label": "collect" if pred == 1 else "skip",
                    "kind": "FP" if (y == 0 and pred == 1) else "FN",
                    "p_coarse": round(pc, 4),
                    "p_fine": round(pf, 4),
                    "p_final": round(prob, 4),
                    "confidence_gap": round(abs(prob - thresh), 4),
                }
            )
    # Sort most confident disagreements first (most likely mislabels or hardest bugs!)
    mistakes.sort(key=lambda m: (-m["confidence_gap"], m["split"] != "test"))
    (OUT_DIR / "mistakes.json").write_text(
        json.dumps({"threshold": thresh, "total_scanned": len(all_rows), "total_mistakes": len(mistakes), "items": mistakes}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[scan] Found {len(mistakes)} misclassified items out of {len(all_rows)} total (saved to {OUT_DIR / 'mistakes.json'})", flush=True)


if __name__ == "__main__":
    main()

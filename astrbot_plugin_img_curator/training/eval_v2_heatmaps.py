"""Evaluate SigLIP-B/16 v2 on test set and export attention + occlusion heatmaps.

For SigLIP (no CLS token, 14x14=196 patches + AttentionPoolLatent):
  Panel 1: Letterbox 224x224 input (exact image seen by model)
  Panel 2: AttnPool spatial weights (exact attention pooling weights feeding the head)
  Panel 3: Last-4 blocks attention rollout projected through AttnPool
  Panel 4: 14x14 patch occlusion sensitivity (bright = region driving the predicted class)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

TRAINING_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TRAINING_DIR))

from attention import capture_attention, overlay_heatmap
from benchmark_models import BENCH_DIR, FlexibleClassifier, LetterboxResize, load_split_samples


def compose_panel(tiles: list[tuple[str, Image.Image]], footer: str = "") -> Image.Image:
    gap = 8
    header_h = 24
    footer_h = 24 if footer else 0
    w, h = tiles[0][1].size
    total_w = len(tiles) * w + (len(tiles) + 1) * gap
    total_h = header_h + h + footer_h + 2 * gap
    canvas = Image.new("RGB", (total_w, total_h), (18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, img) in enumerate(tiles):
        x = gap + idx * (w + gap)
        draw.text((x + 4, gap + 4), label, fill=(230, 237, 243))
        canvas.paste(img, (x, gap + header_h))
    if footer:
        draw.text((gap + 4, gap + header_h + h + 6), footer, fill=(155, 168, 184))
    return canvas


def _norm_grid(vals: np.ndarray, grid: int, clip_pct: float | None = None) -> np.ndarray:
    cam = np.asarray(vals, dtype=np.float32).reshape(grid, grid)
    cam = cam - cam.min()
    if clip_pct is not None and 0.0 < clip_pct < 100.0:
        hi = float(np.percentile(cam, clip_pct))
        if hi > 0:
            cam = np.clip(cam, 0.0, hi) / hi
            return cam
    mx = float(cam.max())
    if mx > 0:
        cam = cam / mx
    return cam


def extract_siglip_maps(
    model: FlexibleClassifier,
    tensor: torch.Tensor,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (attn_pool_14x14, last4_rollout_14x14) for a single image tensor [1,3,224,224]."""
    model.eval()
    pool_weights: list[np.ndarray] = []

    attn_pool = getattr(model.backbone, "attn_pool", None)
    pool_handle = None

    if attn_pool is not None:
        # Compute exact cross-attention weights of AttentionPoolLatent
        def _pool_pre_hook(mod, inputs):
            x = inputs[0]  # [B, N, C]
            B, N, C = x.shape
            q_latent = mod.latent.expand(B, -1, -1)
            q = mod.q(q_latent).reshape(B, mod.latent_len, mod.num_heads, mod.head_dim).transpose(1, 2)
            kv = mod.kv(x).reshape(B, N, 2, mod.num_heads, mod.head_dim).permute(2, 0, 3, 1, 4)
            k = kv[0]
            q, k = mod.q_norm(q), mod.k_norm(k)
            attn = (q * mod.scale) @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)  # [B, heads, latent_len, N]
            w = attn[0].mean(dim=(0, 1)).detach().float().cpu().numpy()  # [N]
            pool_weights.append(w)

        pool_handle = attn_pool.register_forward_pre_hook(_pool_pre_hook)

    try:
        with torch.no_grad(), capture_attention(model) as captured:
            model(tensor.to(device))
    finally:
        if pool_handle is not None:
            pool_handle.remove()

    layers = [a[0].float().cpu().numpy() for a in captured]  # [heads, N, N]
    N = layers[0].shape[-1]
    grid = int(round(math.sqrt(N)))
    w_pool = pool_weights[0] if pool_weights else np.ones(N, dtype=np.float32) / N

    # Last-4 rollout projected by attn_pool weights
    ident = np.eye(N, dtype=np.float32)
    roll = ident.copy()
    for a in layers[-4:]:
        m = a.mean(axis=0) + ident
        m = m / m.sum(axis=-1, keepdims=True)
        roll = m @ roll
    roll_map = w_pool @ roll  # [N]
    return _norm_grid(w_pool, grid, clip_pct=95.0), _norm_grid(roll_map, grid, clip_pct=95.0)


@torch.no_grad()
def occlusion_map_grid(
    model: FlexibleClassifier,
    tensor: torch.Tensor,
    device: torch.device,
    *,
    fill_tensor: torch.Tensor,
    grid: int = 14,
    target_class: int = 1,
    batch_size: int = 64,
) -> np.ndarray:
    """14x14 occlusion sensitivity: drop in logit margin when each 16x16 patch is masked with Letterbox fill."""
    model.eval()
    base_x = tensor.to(device)
    base_logits = model(base_x).float()
    other_class = 1 - target_class
    base_margin = float((base_logits[0, target_class] - base_logits[0, other_class]).item())
    _, _, H, W = base_x.shape
    ph, pw = H // grid, W // grid
    fill_val = fill_tensor.to(device).view(1, 3, 1, 1)

    patches = []
    for r in range(grid):
        for c in range(grid):
            occ = base_x.clone()
            occ[:, :, r * ph : (r + 1) * ph, c * pw : (c + 1) * pw] = fill_val
            patches.append(occ)
    all_occ = torch.cat(patches, dim=0)
    margins = []
    for i in range(0, len(all_occ), batch_size):
        logits = model(all_occ[i : i + batch_size]).float()
        m = (logits[:, target_class] - logits[:, other_class]).cpu().numpy()
        margins.append(m)
    occ_margin = np.concatenate(margins)
    drops = np.maximum(0.0, base_margin - occ_margin)
    return _norm_grid(drops, grid)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=TRAINING_DIR / "runs" / "taste_siglip_v2_1")
    parser.add_argument("--per-group", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=0.45)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.run_dir / "ckpt" / "best.pt", map_location="cpu", weights_only=False)
    mcfg = json.loads((args.run_dir / "model_config.json").read_text(encoding="utf-8"))
    ecfg = ckpt["exp"]
    threshold = float(mcfg["threshold"])
    version = str(mcfg.get("version", "2.1.0"))
    fill_rgb = tuple(int(c) for c in mcfg.get("letterbox_fill", [124, 116, 104]))

    model = FlexibleClassifier(
        ecfg["backbone"],
        num_classes=ecfg["num_classes"],
        img_size=ecfg["image_size"],
        pool_mode=ecfg.get("pool_mode", "default"),
    ).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    lb = LetterboxResize(ecfg["image_size"], fill=fill_rgb)
    mean = np.array(mcfg["mean"], dtype=np.float32).reshape(3, 1, 1)
    std = np.array(mcfg["std"], dtype=np.float32).reshape(3, 1, 1)
    fill_norm = ((np.array(fill_rgb, dtype=np.float32) / 255.0).reshape(3, 1, 1) - mean) / std
    fill_tensor = torch.from_numpy(fill_norm.reshape(3))

    def to_tensor(pil_lb: Image.Image) -> torch.Tensor:
        arr = np.asarray(pil_lb, dtype=np.float32).transpose(2, 0, 1) / 255.0
        arr = (arr - mean) / std
        return torch.from_numpy(arr[None, ...])

    # Score all test images
    samples = load_split_samples(BENCH_DIR, "test", ("skip", "collect"))
    records: list[dict[str, Any]] = []
    with torch.no_grad():
        for i in range(0, len(samples), 64):
            batch = samples[i : i + 64]
            xs = []
            for p, _ in batch:
                with Image.open(p) as im:
                    xs.append(to_tensor(lb(im.convert("RGB"))))
            x = torch.cat(xs, dim=0).to(device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                probs = torch.softmax(model(x).float(), dim=-1)[:, 1].cpu().numpy()
            for (p, y), prob in zip(batch, probs.tolist()):
                pred = 1 if prob >= threshold else 0
                records.append({"path": p, "true": y, "pred": pred, "score": float(prob)})

    groups = {
        "collect_ok": sorted([r for r in records if r["true"] == 1 and r["pred"] == 1], key=lambda r: -r["score"]),
        "skip_ok": sorted([r for r in records if r["true"] == 0 and r["pred"] == 0], key=lambda r: r["score"]),
        "skip_to_collect": sorted([r for r in records if r["true"] == 0 and r["pred"] == 1], key=lambda r: -r["score"]),
        "collect_to_skip": sorted([r for r in records if r["true"] == 1 and r["pred"] == 0], key=lambda r: r["score"]),
    }

    out_dir = args.run_dir / "heatmaps"
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()

    manifest = []
    for gname, rows in groups.items():
        chosen = rows[: args.per_group]
        for idx, rec in enumerate(chosen, 1):
            with Image.open(rec["path"]) as im:
                pil_lb = lb(im.convert("RGB"))
            tensor = to_tensor(pil_lb)
            pool_cam, roll_cam = extract_siglip_maps(model, tensor, device)
            # Occlusion for predicted class (1=collect for collect predictions, 0=skip for skip predictions)
            target_cls = rec["pred"]
            occ_cam = occlusion_map_grid(
                model,
                tensor,
                device,
                fill_tensor=fill_tensor,
                grid=14,
                target_class=target_cls,
            )

            # Upscale to 336x336 for crisp panel viewing
            view_img = pil_lb.resize((336, 336), Image.Resampling.BICUBIC)
            p_pool = overlay_heatmap(view_img, pool_cam, alpha=args.alpha)
            p_roll = overlay_heatmap(view_img, roll_cam, alpha=args.alpha)
            p_occ = overlay_heatmap(view_img, occ_cam, alpha=args.alpha)

            occ_label = "occlusion -> collect" if target_cls == 1 else "occlusion -> skip"
            panel = compose_panel(
                [
                    ("input (letterbox)", view_img),
                    ("attn_pool (exact)", p_pool),
                    ("last4 rollout", p_roll),
                    (occ_label, p_occ),
                ],
                footer=f"{gname} | true={'collect' if rec['true'] else 'skip'} | pred={'collect' if rec['pred'] else 'skip'} | P(collect)={rec['score']:.4f} (t={threshold:.4f}) | {rec['path'].name}",
            )
            fname = f"{gname}_{idx:02d}_{rec['path'].stem}__panel.png"
            panel.save(out_dir / fname)
            manifest.append(
                {
                    "group": gname,
                    "file": fname,
                    "true": "collect" if rec["true"] else "skip",
                    "pred": "collect" if rec["pred"] else "skip",
                    "score": round(rec["score"], 4),
                    "source": rec["path"].name,
                }
            )
            print(f"[saved] {fname} (P={rec['score']:.4f})", flush=True)

    # Write a clean HTML gallery for instant browser viewing
    cards_html = []
    for gname, title in (
        ("collect_ok", "正确收藏 (collect → collect)"),
        ("skip_ok", "正确跳过 (skip → skip，含文字/截图拒收证据)"),
        ("skip_to_collect", "误判 FP (skip → collect)"),
        ("collect_to_skip", "漏判 FN (collect → skip)"),
    ):
        gitems = [m for m in manifest if m["group"] == gname]
        cards_html.append(f"<h2>{title} ({len(gitems)} 张)</h2>")
        for m in gitems:
            cards_html.append(
                f"<div class='card'><div class='cap'>{m['source']} · true=<b>{m['true']}</b> · pred=<b>{m['pred']}</b> · P(collect)=<b>{m['score']}</b></div>"
                f"<img src='{m['file']}'></div>"
            )
    html = (
        f"<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'><title>SigLIP-B/16 v{version} 注意力与遮挡热力图</title>"
        "<style>body{margin:20px;background:#0d1117;color:#e6edf3;font:14px/1.5 system-ui}h1{font-size:20px}h2{margin-top:28px;border-bottom:1px solid #30363d;padding-bottom:6px;font-size:16px}"
        ".card{margin:14px 0;background:#161b22;border:1px solid #30363d;border-radius:10px;padding:10px}"
        ".cap{margin-bottom:8px;color:#8b949e;font-size:13px}.cap b{color:#e6edf3}img{max-width:100%;height:auto;border-radius:6px}</style></head><body>"
        f"<h1>SigLIP-B/16 v{version} 注意力分布与 14×14 遮挡敏感性报告（threshold={threshold:.4f}）</h1>"
        "<p style='color:#8b949e'>从左到右：1. Letterbox 原图 ｜ 2. AttnPool 精确池化权重（95分位截断） ｜ 3. 后4层 Rollout（95分位截断） ｜ 4. 14×14 遮挡 Logit Margin 跌幅（亮 = 驱动该预测类别的关键区域，遮挡色对齐 Letterbox fill）</p>"
        + "\n".join(cards_html)
        + "</body></html>"
    )
    (out_dir / "index.html").write_text(html, encoding="utf-8")
    (out_dir / "heatmaps_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDone! Generated {len(manifest)} panels + gallery at {out_dir / 'index.html'}")


if __name__ == "__main__":
    main()

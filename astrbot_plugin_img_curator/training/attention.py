"""Attention visualisations for the DINOv2 three-class classifier.

The backbone is `vit_small_patch14_dinov2.lvd142m` with `num_classes=0`,
`global_pool='token'` and `fc_norm=Identity`, so `backbone(x)` is the **normalised
CLS token** (384-d) and the classifier head is LayerNorm -> Dropout -> Linear(384, 3)
on top of it. CLS-row attention therefore sits on the same path as the features that
reach the classifier - but it is still not a class-contribution map.

Modes:

- ``last``   - last block, mean over heads, CLS row (cheap baseline)
- ``last4``  - attention rollout over blocks 9..12 (recommended default)
- ``full``   - attention rollout over all 12 blocks (global information flow)
- ``heads``  - last block, one map per attention head (montage)
- ``bands``  - rollout over blocks 1-4 / 5-8 / 9-12 (montage)

`last` and the rollouts are read from the CLS row; `heads` shows how individual
heads split the image.

timm 1.x uses `F.scaled_dot_product_attention` when `fused_attn` is on, which never
materialises the attention matrix, so `capture_attention()` temporarily switches each
block to the unfused path and hooks `attn_drop` (post-softmax attention). The original
setting is restored on exit. This only runs for the sampled images, after the metrics.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps

MODES = ("last", "last4", "full", "heads", "bands")
DEFAULT_MODES = ("last", "last4", "full")
BAND_SLICES = ((0, 4), (4, 8), (8, 12))


@contextmanager
def capture_attention(model: torch.nn.Module) -> Iterator[list[torch.Tensor]]:
    """Collect per-block attention matrices [B, heads, N, N] during one forward pass."""
    blocks = list(getattr(model.backbone, "blocks", []))
    if not blocks:
        raise RuntimeError("backbone has no .blocks; not a ViT-style model")

    captured: list[torch.Tensor] = []
    handles = []
    saved: list[bool] = []

    def hook(_module, _inputs, output):
        captured.append(output.detach())

    try:
        for block in blocks:
            attn = block.attn
            saved.append(bool(getattr(attn, "fused_attn", False)))
            if hasattr(attn, "fused_attn"):
                attn.fused_attn = False
            handles.append(attn.attn_drop.register_forward_hook(hook))
        yield captured
    finally:
        for handle in handles:
            handle.remove()
        for block, flag in zip(blocks, saved):
            if hasattr(block.attn, "fused_attn"):
                block.attn.fused_attn = flag


@dataclass
class AttentionTrace:
    """Attention matrices for one image, plus the token layout."""

    layers: list[np.ndarray]  # each [heads, N, N] float32
    num_tokens: int
    num_patches: int
    prefix: int
    grid: int
    heads: int

    @property
    def depth(self) -> int:
        return len(self.layers)


def trace(model: torch.nn.Module, tensor: torch.Tensor) -> AttentionTrace:
    """Run one forward pass and keep the attention matrices as numpy arrays."""
    model.eval()
    with torch.no_grad(), capture_attention(model) as captured:
        model(tensor)
    if not captured:
        raise RuntimeError("no attention captured")

    layers = [attention[0].float().cpu().numpy() for attention in captured]
    num_tokens = int(layers[0].shape[-1])
    grid_guess = int(round(math.sqrt(num_tokens)))
    num_patches = int(getattr(model.backbone.patch_embed, "num_patches", grid_guess * grid_guess))
    prefix = num_tokens - num_patches
    if prefix < 0:
        raise RuntimeError(f"unexpected token count {num_tokens} for {num_patches} patches")
    grid = int(round(math.sqrt(num_patches)))
    return AttentionTrace(
        layers=layers,
        num_tokens=num_tokens,
        num_patches=num_patches,
        prefix=prefix,
        grid=grid,
        heads=int(layers[0].shape[0]),
    )


def _to_grid(values: np.ndarray, grid: int) -> np.ndarray:
    cam = np.asarray(values, dtype=np.float32).reshape(grid, grid)
    cam = cam - cam.min()
    peak = float(cam.max())
    if peak > 0:
        cam = cam / peak
    return cam


def cls_attention(trace_: AttentionTrace, layer: int = -1) -> np.ndarray:
    """Last-block style single-layer CLS attention (mean over heads)."""
    attention = trace_.layers[layer]
    row = attention.mean(axis=0)[0, trace_.prefix : trace_.prefix + trace_.num_patches]
    return _to_grid(row, trace_.grid)


def head_attention(trace_: AttentionTrace, layer: int = -1) -> list[np.ndarray]:
    """One map per head: CLS row of that head in the given block."""
    attention = trace_.layers[layer]
    maps = []
    for head in range(trace_.heads):
        row = attention[head, 0, trace_.prefix : trace_.prefix + trace_.num_patches]
        maps.append(_to_grid(row, trace_.grid))
    return maps


def rollout_attention(trace_: AttentionTrace, start: int = 0, stop: int | None = None) -> np.ndarray:
    """Attention rollout over `trace_.layers[start:stop]`, read out on the CLS row."""
    stop = trace_.depth if stop is None else stop
    start = max(0, start)
    stop = min(trace_.depth, stop)
    if stop <= start:
        raise ValueError(f"empty layer range [{start}, {stop})")

    size = trace_.num_tokens
    identity = np.eye(size, dtype=np.float32)
    rollout = identity.copy()
    for attention in trace_.layers[start:stop]:
        matrix = attention.mean(axis=0) + identity
        matrix = matrix / matrix.sum(axis=-1, keepdims=True)
        rollout = matrix @ rollout

    row = rollout[0, trace_.prefix : trace_.prefix + trace_.num_patches]
    return _to_grid(row, trace_.grid)


def _jet(values: np.ndarray) -> np.ndarray:
    """Classic jet colormap as uint8 RGB, no matplotlib needed."""
    x = np.clip(values, 0.0, 1.0)[..., None]
    red = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    green = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    blue = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return (np.concatenate([red, green, blue], axis=-1) * 255).astype(np.uint8)


def overlay_heatmap(image: Image.Image, cam: np.ndarray, alpha: float = 0.55) -> Image.Image:
    """Blend an upsampled attention map over the source image."""
    base = image.convert("RGB")
    small = Image.fromarray((cam * 255).astype(np.uint8), mode="L")
    upscaled = small.resize(base.size, Image.BICUBIC)
    heat = _jet(np.asarray(upscaled, dtype=np.float32) / 255.0)

    source = np.asarray(base, dtype=np.float32)
    blended = (1.0 - alpha) * source + alpha * heat
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")


def montage(image: Image.Image, cams: Sequence[np.ndarray], labels: Sequence[str], *, tile: int = 160, alpha: float = 0.55, cols: int = 3) -> Image.Image:
    """Grid of labelled overlays, used for per-head and per-band views."""
    tiles = []
    for cam, label in zip(cams, labels):
        patch = overlay_heatmap(image, cam, alpha=alpha).resize((tile, tile), Image.BICUBIC)
        draw = ImageDraw.Draw(patch)
        draw.rectangle((0, 0, len(label) * 6 + 6, 12), fill=(0, 0, 0))
        draw.text((3, 1), label, fill=(255, 255, 255))
        tiles.append(patch)

    if not tiles:
        raise ValueError("no tiles")
    cols = max(1, min(cols, len(tiles)))
    rows = int(math.ceil(len(tiles) / cols))
    canvas = Image.new("RGB", (cols * tile, rows * tile), (16, 16, 16))
    for index, patch in enumerate(tiles):
        canvas.paste(patch, ((index % cols) * tile, (index // cols) * tile))
    return canvas


def cams_for_modes(trace_: AttentionTrace, modes: Sequence[str]) -> dict[str, np.ndarray | list[np.ndarray]]:
    """Compute the requested CAMs; scalar modes give one map, montage modes give a list."""
    result: dict[str, np.ndarray | list[np.ndarray]] = {}
    for mode in modes:
        if mode == "last":
            result[mode] = cls_attention(trace_)
        elif mode == "last4":
            start = max(0, trace_.depth - 4)
            result[mode] = rollout_attention(trace_, start, trace_.depth)
        elif mode == "full":
            result[mode] = rollout_attention(trace_, 0, trace_.depth)
        elif mode == "heads":
            result[mode] = head_attention(trace_)
        elif mode == "bands":
            result[mode] = [
                rollout_attention(trace_, start, min(stop, trace_.depth))
                for start, stop in BAND_SLICES
                if min(stop, trace_.depth) > start
            ]
        else:
            raise ValueError(f"unknown heatmap mode: {mode} (choose from {', '.join(MODES)})")
    return result


def occlusion_attention(
    model: torch.nn.Module,
    tensor: torch.Tensor,
    *,
    grid: int = 16,
    target_index: int = 2,
    chunk: int = 64,
    fill: float = 0.0,
) -> np.ndarray:
    """遮挡敏感性：逐格挡住 16×16 里的一格，看 collect 概率掉多少。

    以 ImageNet 归一化后的 0（= 均值色）填充被挡区域，只统计**让 collect 概率下降**
    的那部分（clipped at 0），所以亮的地方 = 模型靠它判成 collect。
    """
    model.eval()
    if tensor.ndim != 4 or tensor.shape[0] != 1:
        raise ValueError("occlusion_attention expects a single-image tensor [1, 3, H, W]")
    _, _, height, width = tensor.shape
    cell_h = max(1, height // grid)
    cell_w = max(1, width // grid)

    with torch.no_grad():
        baseline = float(torch.softmax(model(tensor).float(), dim=-1)[0, target_index])

    cells = [(row, col) for row in range(grid) for col in range(grid)]
    drops = np.zeros(len(cells), dtype=np.float32)
    for start in range(0, len(cells), chunk):
        batch_cells = cells[start : start + chunk]
        batch = tensor.repeat(len(batch_cells), 1, 1, 1)
        for offset, (row, col) in enumerate(batch_cells):
            top, left = row * cell_h, col * cell_w
            batch[offset, :, top : top + cell_h, left : left + cell_w] = fill
        with torch.no_grad():
            probs = torch.softmax(model(batch).float(), dim=-1)[:, target_index]
        drops[start : start + len(batch_cells)] = baseline - probs.cpu().numpy()

    cam = np.clip(drops.reshape(grid, grid), 0.0, None)
    peak = float(cam.max())
    if peak > 0:
        cam = cam / peak
    return cam.astype(np.float32)


def _labelled_tile(picture: Image.Image, label: str, tile: int) -> Image.Image:
    patch = picture.convert("RGB").resize((tile, tile), Image.BICUBIC)
    draw = ImageDraw.Draw(patch)
    width = min(len(label) * 7 + 8, tile)
    draw.rectangle((0, 0, width, 13), fill=(0, 0, 0))
    draw.text((4, 1), label, fill=(255, 255, 255))
    return patch


def compose(tiles: Sequence[tuple[str, Image.Image]], *, tile: int = 192, cols: int = 4) -> Image.Image:
    """Lay labelled images out in a grid."""
    if not tiles:
        raise ValueError("no tiles")
    cols = max(1, min(cols, len(tiles)))
    rows = int(math.ceil(len(tiles) / cols))
    canvas = Image.new("RGB", (cols * tile, rows * tile), (16, 16, 16))
    for index, (label, picture) in enumerate(tiles):
        canvas.paste(_labelled_tile(picture, label, tile), ((index % cols) * tile, (index // cols) * tile))
    return canvas


def save_panel(
    model: torch.nn.Module,
    image_path: Path,
    out_dir: Path,
    stem: str,
    *,
    transform,
    device: torch.device | str = "cpu",
    alpha: float = 0.55,
    grid: int = 16,
    target_index: int = 2,
) -> Path:
    """One PNG with input / last layer / last4 rollout / occlusion, side by side."""
    with Image.open(image_path) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")

    tensor = transform(image).unsqueeze(0).to(device)
    trace_ = trace(model, tensor)
    last = cls_attention(trace_)
    last4 = rollout_attention(trace_, max(0, trace_.depth - 4), trace_.depth)
    occl = occlusion_attention(model, tensor, grid=grid, target_index=target_index)

    picture = compose(
        [
            ("input", image),
            ("last layer", overlay_heatmap(image, last, alpha=alpha)),
            ("last4 rollout", overlay_heatmap(image, last4, alpha=alpha)),
            (f"occlusion {grid}x{grid}", overlay_heatmap(image, occl, alpha=alpha)),
        ],
        tile=192,
        cols=4,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{stem}__panel.png"
    picture.save(target, format="PNG")
    return target


def save_heatmaps(
    model: torch.nn.Module,
    image_path: Path,
    out_dir: Path,
    stem: str,
    *,
    transform,
    device: torch.device | str = "cpu",
    modes: Sequence[str] = DEFAULT_MODES,
    alpha: float = 0.55,
) -> list[Path]:
    """Write one PNG per scalar mode plus montages for `heads` / `bands`."""
    with Image.open(image_path) as raw:
        image = ImageOps.exif_transpose(raw).convert("RGB")

    tensor = transform(image).unsqueeze(0).to(device)
    trace_ = trace(model, tensor)
    cams = cams_for_modes(trace_, modes)

    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for mode, cam in cams.items():
        if isinstance(cam, list):
            labels = (
                [f"head {i}" for i in range(len(cam))]
                if mode == "heads"
                else [f"L{start + 1}-{stop}" for start, stop in BAND_SLICES[: len(cam)]]
            )
            picture = montage(image, cam, labels, alpha=alpha, cols=3 if len(cam) != 3 else 3)
        else:
            picture = overlay_heatmap(image, cam, alpha=alpha)
        target = out_dir / f"{stem}__{mode}.png"
        picture.save(target, format="PNG")
        written.append(target)
    return written

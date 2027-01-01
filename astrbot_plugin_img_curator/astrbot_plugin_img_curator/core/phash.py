"""Lightweight perceptual hashing (64-bit dHash) using only Pillow + numpy."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image, ImageOps

_SIGN_BIT = 1 << 63
_U64_MASK = (1 << 64) - 1


def to_signed64(val: int) -> int:
    val &= _U64_MASK
    return val - (1 << 64) if val >= _SIGN_BIT else val


def hamming64(a: int, b: int) -> int:
    return ((a ^ b) & _U64_MASK).bit_count()


def compute_dhash_image(img: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash stored as signed int64 for SQLite."""
    n_frames = getattr(img, "n_frames", 1)
    if n_frames > 1:
        try:
            img.seek(n_frames // 2)
        except EOFError:
            img.seek(0)
    work = ImageOps.exif_transpose(img).convert("L").resize(
        (hash_size + 1, hash_size), getattr(Image, "Resampling", Image).LANCZOS
    )
    arr = np.asarray(work, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return to_signed64(bits)


def compute_dhash(path: Union[str, Path], hash_size: int = 8) -> int | None:
    try:
        with Image.open(path) as img:
            return compute_dhash_image(img, hash_size=hash_size)
    except Exception:
        return None

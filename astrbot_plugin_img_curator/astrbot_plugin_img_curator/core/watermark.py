"""Four-corner social/repost platform watermark detector with phone camera watermark exemption.

Design goals:
- Detect social/repost platform watermarks in the 4 corners (Xiaohongshu, Douyin, Weibo,
  Kuaishou, Bilibili, Twitter/X, Instagram, Lofter, Pixiv, Tieba, Zhihu, etc.).
- Strictly exempt bottom phone camera watermarks (Xiaomi/Leica, OPPO/Hasselblad, vivo/ZEISS,
  Huawei/XMAGE, OnePlus, HONOR, iQOO, iPhone, EXIF optical parameters, and full-width
  bottom white/black camera frames) so original selfies are never false-rejected.
- Single-pass 2x2 stitched corner OCR via rapidocr-onnxruntime (CPU-only, reuses onnxruntime),
  with graceful no-op degradation if rapidocr is not installed.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Keyword & regex tables
# ---------------------------------------------------------------------------

# Explicit phone camera brands / watermark phrases (checked BEFORE platform rules!)
CAMERA_BRAND_KEYWORDS: tuple[str, ...] = (
    "leica",
    "徕卡",
    "xiaomi",
    "小米",
    "redmi",
    "红米",
    "hasselblad",
    "哈苏",
    "oppo",
    "oneplus",
    "一加",
    "zeiss",
    "蔡司",
    "vivo",
    "iqoo",
    "xmage",
    "huawei",
    "华为",
    "honor",
    "荣耀",
    "realme",
    "真我",
    "meizu",
    "魅族",
    "nubia",
    "努比亚",
    "samsung",
    "galaxy",
    "iphone",
    "shot on",
    "ai camera",
    "dual camera",
    "triple camera",
    "quad camera",
    "ultra vision",
    "summilux",
    "master lens",
    "fujifilm",
    "canon",
    "nikon",
    "lumix",
    "ricoh",
    "gopro",
    "dji",
    "水印相机",
    "美图手机",
    "拍照手机",
)

CAMERA_SPEC_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b\d{1,3}\s*mm\b", re.IGNORECASE),
    re.compile(r"\bf\s*/\s*\d+(?:\.\d+)?\b", re.IGNORECASE),
    re.compile(r"\biso\s*\d{2,5}\b", re.IGNORECASE),
    re.compile(r"\b1\s*/\s*\d{2,5}\s*s?\b", re.IGNORECASE),
    re.compile(r"\b\d{4}[./-]\d{1,2}[./-]\d{1,2}\b"),
)

# Explicit social / repost platform keywords -> strong signal (default: skip)
PLATFORM_KEYWORDS: tuple[tuple[str, str], ...] = (
    ("小红书号", "xiaohongshu"),
    ("小红书", "xiaohongshu"),
    ("xhslink", "xiaohongshu"),
    ("rednote", "xiaohongshu"),
    ("抖音号", "douyin"),
    ("抖音", "douyin"),
    ("douyin", "douyin"),
    ("tiktok", "tiktok"),
    ("新浪微博", "weibo"),
    ("微博", "weibo"),
    ("weibo", "weibo"),
    ("快手号", "kuaishou"),
    ("快手", "kuaishou"),
    ("kuaishou", "kuaishou"),
    ("哔哩哔哩", "bilibili"),
    ("bilibili", "bilibili"),
    ("twitter", "twitter"),
    ("x.com/", "twitter"),
    ("instagram", "instagram"),
    ("lofter", "lofter"),
    ("pixiv", "pixiv"),
    ("百度贴吧", "tieba"),
    ("贴吧", "tieba"),
    ("堆糖", "duitang"),
    ("最右", "zuiyou"),
    ("知乎", "zhihu"),
    ("闲鱼", "xianyu"),
    ("得物", "dewu"),
    ("皮皮虾", "pipixia"),
    ("半次元", "bcy"),
    ("米游社", "miyoushe"),
    ("酷安", "coolapk"),
    ("今日头条", "toutiao"),
    ("西瓜视频", "xigua"),
    ("微视", "weishi"),
    ("美拍", "meipai"),
    ("花瓣", "huaban"),
    ("豆瓣", "douban"),
    ("虎扑", "hupu"),
)

# Weak signal: corner @handle (common on Weibo / Douyin / Twitter when logo is cropped)
AT_HANDLE_RE = re.compile(r"@[\w\u4e00-\u9fff.\-]{2,32}")

# Known camera EXIF Make prefixes
CAMERA_EXIF_MAKES: tuple[str, ...] = (
    "xiaomi",
    "redmi",
    "huawei",
    "honor",
    "oppo",
    "oneplus",
    "realme",
    "vivo",
    "iqoo",
    "apple",
    "samsung",
    "sony",
    "canon",
    "nikon",
    "fujifilm",
    "leica",
    "meizu",
    "nubia",
    "google",
)


@dataclass(frozen=True)
class WatermarkHit:
    corner: str  # "top_left" | "top_right" | "bottom_left" | "bottom_right"
    text: str
    score: float
    severity: str  # "strong" | "weak"
    platform: str  # e.g. "xiaohongshu", "douyin", "handle"


@dataclass(frozen=True)
class WatermarkResult:
    severity: str = "none"  # "none" | "weak" | "strong"
    platform: str = ""
    corner: str = ""
    matched_text: str = ""
    bottom_camera_bar: bool = False
    bottom_bar_ratio: float = 0.0
    camera_exempted: bool = False
    camera_exif_make: str = ""
    hits: tuple[WatermarkHit, ...] = ()
    exempted_texts: tuple[str, ...] = ()
    latency_ms: float = 0.0
    ocr_available: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "platform": self.platform,
            "corner": self.corner,
            "matched_text": self.matched_text,
            "bottom_camera_bar": self.bottom_camera_bar,
            "bottom_bar_ratio": round(self.bottom_bar_ratio, 4),
            "camera_exempted": self.camera_exempted,
            "camera_exif_make": self.camera_exif_make,
            "hits": [
                {
                    "corner": h.corner,
                    "text": h.text,
                    "score": round(h.score, 4),
                    "severity": h.severity,
                    "platform": h.platform,
                }
                for h in self.hits
            ],
            "exempted_texts": list(self.exempted_texts),
            "latency_ms": round(self.latency_ms, 1),
            "ocr_available": self.ocr_available,
        }


# ---------------------------------------------------------------------------
# Pure geometry & text classification helpers (easy to unit-test without OCR)
# ---------------------------------------------------------------------------


def detect_bottom_camera_bar(
    img: Image.Image,
    *,
    min_ratio: float = 0.035,
    max_ratio: float = 0.20,
    row_uniform_frac: float = 0.80,
) -> tuple[bool, float]:
    """Detect a full-width solid white/black phone camera watermark frame at the bottom.

    Xiaomi/Leica, OPPO/Hasselblad, vivo/ZEISS, Huawei/XMAGE, OnePlus, HONOR, iQOO camera
    watermarks append a solid white (or black) full-width bar at the bottom of the photo
    (typically 5%–15% of image height) with logo/EXIF text occupying 5%–18% of the strip.
    """
    w, h = img.size
    if w < 160 or h < 160:
        return False, 0.0

    # Downsample to width <= 320 for <1ms check
    scale = min(1.0, 320.0 / w)
    sw = max(64, int(round(w * scale)))
    sh = max(64, int(round(h * scale)))
    small = img.convert("RGB").resize((sw, sh), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.uint8)

    max_rows = max(4, int(round(sh * max_ratio)))
    min_rows = max(3, int(round(sh * min_ratio)))
    bottom = arr[sh - max_rows :, :, :]  # shape (max_rows, sw, 3)

    # Check both white camera bar (RGB >= 230) and black/dark camera bar (RGB <= 28)
    white_mask = (bottom[:, :, 0] >= 230) & (bottom[:, :, 1] >= 230) & (bottom[:, :, 2] >= 230)
    black_mask = (bottom[:, :, 0] <= 28) & (bottom[:, :, 1] <= 28) & (bottom[:, :, 2] <= 28)

    best_rows = 0
    for mask in (white_mask, black_mask):
        row_fracs = mask.mean(axis=1)  # top-to-bottom within bottom slice
        # Count contiguous rows from the very bottom edge upward
        run = 0
        for frac in row_fracs[::-1]:
            if frac >= row_uniform_frac:
                run += 1
            else:
                break
        if run > best_rows:
            best_rows = run

    if best_rows < min_rows:
        return False, 0.0
    # If the solid color extends all the way past max_ratio (e.g. a pure-white background image),
    # check if the row just above max_rows is ALSO solid — if so, it's a background, not a camera bar!
    if best_rows >= max_rows - 1 and sh > max_rows + 4:
        above = arr[sh - max_rows - 4 : sh - max_rows, :, :]
        above_white = ((above[:, :, 0] >= 230) & (above[:, :, 1] >= 230) & (above[:, :, 2] >= 230)).mean()
        above_black = ((above[:, :, 0] <= 28) & (above[:, :, 1] <= 28) & (above[:, :, 2] <= 28)).mean()
        if above_white >= row_uniform_frac or above_black >= row_uniform_frac:
            return False, 0.0

    return True, best_rows / float(sh)


def extract_camera_exif_make(img: Image.Image) -> str:
    """Return normalized phone/camera Make from EXIF if present, else empty string."""
    try:
        exif = img.getexif()
        if not exif:
            return ""
        # 271 = Make, 272 = Model
        make = str(exif.get(271, "") or "").strip()
        model = str(exif.get(272, "") or "").strip()
        combined = f"{make} {model}".strip().lower()
        for prefix in CAMERA_EXIF_MAKES:
            if prefix in combined:
                return make or model
    except Exception:
        return ""
    return ""


def is_camera_watermark_text(text: str) -> bool:
    """Return True if OCR text looks like a phone/camera brand or optical EXIF spec."""
    norm = text.strip().lower()
    if not norm:
        return False
    for kw in CAMERA_BRAND_KEYWORDS:
        if kw in norm:
            return True
    for pat in CAMERA_SPEC_PATTERNS:
        if pat.search(norm):
            return True
    return False


def match_platform_keyword(text: str) -> str:
    """Return matched platform slug if text contains an explicit social/repost platform keyword."""
    norm = text.strip().lower()
    if not norm:
        return ""
    for kw, slug in PLATFORM_KEYWORDS:
        if kw in norm:
            return slug
    return ""


def classify_corner_texts(
    corner_items: list[tuple[str, str, float]],
    *,
    bottom_camera_bar: bool = False,
    camera_exif_make: str = "",
    strong_min_score: float = 0.60,
    weak_min_score: float = 0.72,
) -> tuple[str, list[WatermarkHit], list[str], bool]:
    """Classify OCR detections from the 4 corners into (severity, hits, exempted_texts, camera_exempted).

    Rules:
    1. Camera brand / EXIF optical spec text is ALWAYS exempted.
    2. Explicit social/repost platform keywords (Xiaohongshu, Douyin, Weibo, Kuaishou, etc.)
       with score >= strong_min_score trigger severity='strong'.
    3. Corner @handle with score >= weak_min_score triggers severity='weak', EXCEPT when it
       falls inside a detected bottom phone camera bar (bottom_left / bottom_right) or camera text.
    """
    hits: list[WatermarkHit] = []
    exempted_texts: list[str] = []
    camera_exempted = False

    # First pass: check if bottom corners contain camera brand/spec text
    bottom_has_camera_text = False
    for corner, text, _score in corner_items:
        if corner in ("bottom_left", "bottom_right") and is_camera_watermark_text(text):
            bottom_has_camera_text = True
            break

    for corner, raw_text, score in corner_items:
        text = str(raw_text or "").strip()
        if not text:
            continue

        # 1. Explicit camera brand or optical spec -> exempt
        if is_camera_watermark_text(text):
            camera_exempted = True
            exempted_texts.append(f"{corner}:{text}")
            continue

        # 2. Explicit social platform keyword -> strong hit
        platform = match_platform_keyword(text)
        if platform and score >= strong_min_score:
            hits.append(
                WatermarkHit(
                    corner=corner,
                    text=text,
                    score=float(score),
                    severity="strong",
                    platform=platform,
                )
            )
            continue

        # 3. Weak @handle signal (exempt inside bottom camera bar or bottom camera-text region)
        if score >= weak_min_score and AT_HANDLE_RE.search(text):
            if corner in ("bottom_left", "bottom_right") and (bottom_camera_bar or bottom_has_camera_text):
                camera_exempted = True
                exempted_texts.append(f"{corner}:{text}")
                continue
            hits.append(
                WatermarkHit(
                    corner=corner,
                    text=text,
                    score=float(score),
                    severity="weak",
                    platform="handle",
                )
            )

    if any(h.severity == "strong" for h in hits):
        severity = "strong"
    elif hits:
        severity = "weak"
    else:
        severity = "none"
    return severity, hits, exempted_texts, camera_exempted


def build_corner_grid(
    img: Image.Image,
    *,
    width_ratio: float = 0.34,
    height_ratio: float = 0.16,
    tile_max_w: int = 320,
    gutter: int = 12,
) -> tuple[np.ndarray, dict[str, tuple[int, int, int, int]]]:
    """Crop the 4 corners and stitch them into a single 2x2 RGB numpy image for 1-pass OCR.

    Returns (grid_rgb_np, tile_boxes) where tile_boxes maps corner_name -> (x0, y0, x1, y1).
    """
    w, h = img.size
    cw = max(48, min(w, int(round(w * width_ratio))))
    ch = max(36, min(h, int(round(h * height_ratio))))

    crops = {
        "top_left": img.crop((0, 0, cw, ch)),
        "top_right": img.crop((w - cw, 0, w, ch)),
        "bottom_left": img.crop((0, h - ch, cw, h)),
        "bottom_right": img.crop((w - cw, h - ch, w, h)),
    }

    scale = min(1.0, tile_max_w / float(cw))
    tw = max(48, int(round(cw * scale)))
    th = max(36, int(round(ch * scale)))

    grid_w = tw * 2 + gutter
    grid_h = th * 2 + gutter
    canvas = Image.new("RGB", (grid_w, grid_h), (128, 128, 128))

    positions = {
        "top_left": (0, 0),
        "top_right": (tw + gutter, 0),
        "bottom_left": (0, th + gutter),
        "bottom_right": (tw + gutter, th + gutter),
    }
    tile_boxes: dict[str, tuple[int, int, int, int]] = {}
    for name, (ox, oy) in positions.items():
        tile = crops[name]
        if tile.size != (tw, th):
            tile = tile.resize((tw, th), Image.Resampling.BICUBIC)
        canvas.paste(tile, (ox, oy))
        tile_boxes[name] = (ox, oy, ox + tw, oy + th)

    return np.asarray(canvas, dtype=np.uint8), tile_boxes


def _map_point_to_corner(
    cx: float,
    cy: float,
    tile_boxes: dict[str, tuple[int, int, int, int]],
) -> str:
    for name, (x0, y0, x1, y1) in tile_boxes.items():
        if x0 <= cx <= x1 and y0 <= cy <= y1:
            return name
    # Fallback to nearest tile center
    best_name = "bottom_right"
    best_dist = float("inf")
    for name, (x0, y0, x1, y1) in tile_boxes.items():
        tx = 0.5 * (x0 + x1)
        ty = 0.5 * (y0 + y1)
        d = (cx - tx) ** 2 + (cy - ty) ** 2
        if d < best_dist:
            best_dist = d
            best_name = name
    return best_name


# ---------------------------------------------------------------------------
# Detector wrapper with lazy RapidOCR loading
# ---------------------------------------------------------------------------


class CornerWatermarkDetector:
    """Thread-safe lazy corner watermark detector backed by RapidOCR ONNX."""

    def __init__(
        self,
        *,
        ocr_fn: Callable[[np.ndarray], list[tuple[list[list[float]], str, float]]] | None = None,
    ) -> None:
        self._ocr_fn = ocr_fn
        self._engine: Any = None
        self._init_done = ocr_fn is not None
        self._available = ocr_fn is not None
        self._lock = threading.Lock()

    def _ensure_engine(self) -> bool:
        if self._init_done:
            return self._available
        with self._lock:
            if self._init_done:
                return self._available
            self._init_done = True
            try:
                from rapidocr_onnxruntime import RapidOCR

                self._engine = RapidOCR()
                self._available = True
                logger.info("四角水印检测已启用 (rapidocr_onnxruntime)")
            except ImportError:
                try:
                    from rapidocr import RapidOCR  # type: ignore[no-redef]

                    self._engine = RapidOCR()
                    self._available = True
                    logger.info("四角水印检测已启用 (rapidocr)")
                except ImportError:
                    self._available = False
                    logger.warning(
                        "未安装 rapidocr-onnxruntime，四角平台水印 OCR 检测已自动降级跳过"
                    )
            except Exception as exc:
                self._available = False
                logger.warning("RapidOCR 初始化失败，四角水印检测降级跳过: %s", exc)
            return self._available

    def _run_ocr(self, grid_rgb: np.ndarray) -> list[tuple[list[list[float]], str, float]]:
        if self._ocr_fn is not None:
            return self._ocr_fn(grid_rgb)
        if not self._ensure_engine() or self._engine is None:
            return []
        with self._lock:
            out = self._engine(grid_rgb)
        # rapidocr_onnxruntime returns (results, elapse); rapidocr v2+ may return an object with .boxes/.txts/.scores
        rows = out[0] if isinstance(out, tuple) else out
        parsed: list[tuple[list[list[float]], str, float]] = []
        if not rows:
            return parsed
        if hasattr(rows, "boxes") and hasattr(rows, "txts") and hasattr(rows, "scores"):
            for box, txt, sc in zip(rows.boxes or [], rows.txts or [], rows.scores or []):
                parsed.append((list(box), str(txt), float(sc)))
            return parsed
        for item in rows:
            if isinstance(item, (list, tuple)) and len(item) >= 3:
                box, txt, sc = item[0], item[1], item[2]
                try:
                    parsed.append((box, str(txt), float(sc)))
                except (TypeError, ValueError):
                    continue
        return parsed

    def detect_image(self, image: Image.Image) -> WatermarkResult:
        t0 = time.perf_counter()
        camera_make = extract_camera_exif_make(image)
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        w, h = rgb.size
        if w < 120 or h < 120:
            return WatermarkResult(
                camera_exif_make=camera_make,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                ocr_available=self._available or not self._init_done,
            )

        has_cam_bar, bar_ratio = detect_bottom_camera_bar(rgb)

        if not self._ensure_engine():
            return WatermarkResult(
                bottom_camera_bar=has_cam_bar,
                bottom_bar_ratio=bar_ratio,
                camera_exif_make=camera_make,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                ocr_available=False,
            )

        grid_rgb, tile_boxes = build_corner_grid(rgb)
        raw_ocr = self._run_ocr(grid_rgb)

        corner_items: list[tuple[str, str, float]] = []
        for box, txt, sc in raw_ocr:
            try:
                xs = [float(pt[0]) for pt in box]
                ys = [float(pt[1]) for pt in box]
                cx = sum(xs) / len(xs)
                cy = sum(ys) / len(ys)
            except Exception:
                continue
            corner = _map_point_to_corner(cx, cy, tile_boxes)
            corner_items.append((corner, txt, float(sc)))

        severity, hits, exempted_texts, camera_exempted = classify_corner_texts(
            corner_items,
            bottom_camera_bar=has_cam_bar,
            camera_exif_make=camera_make,
        )
        primary = next((h for h in hits if h.severity == "strong"), hits[0] if hits else None)
        return WatermarkResult(
            severity=severity,
            platform=primary.platform if primary else "",
            corner=primary.corner if primary else "",
            matched_text=primary.text if primary else "",
            bottom_camera_bar=has_cam_bar,
            bottom_bar_ratio=bar_ratio,
            camera_exempted=camera_exempted or has_cam_bar,
            camera_exif_make=camera_make,
            hits=tuple(hits),
            exempted_texts=tuple(exempted_texts),
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            ocr_available=True,
        )

    def detect_path(self, path: str | Path) -> WatermarkResult:
        with Image.open(path) as img:
            return self.detect_image(img)

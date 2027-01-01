from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

PLUGIN_PKG_PARENT = Path(__file__).resolve().parents[1]
if str(PLUGIN_PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_PKG_PARENT))

from astrbot_plugin_img_curator.core.config import PluginConfig  # noqa: E402
from astrbot_plugin_img_curator.core.decision import (  # noqa: E402
    DecisionOutcome,
    apply_watermark_override,
)
from astrbot_plugin_img_curator.core.watermark import (  # noqa: E402
    CornerWatermarkDetector,
    WatermarkResult,
    classify_corner_texts,
    detect_bottom_camera_bar,
    is_camera_watermark_text,
)


def _make_photo(w: int = 600, h: int = 800, bottom_bar_color: tuple[int, int, int] | None = None, bar_h: int = 80) -> Image.Image:
    rng = np.random.default_rng(42)
    arr = rng.integers(40, 190, size=(h, w, 3), dtype=np.uint8)
    if bottom_bar_color is not None and bar_h > 0:
        arr[h - bar_h :, :, :] = bottom_bar_color
    return Image.fromarray(arr, mode="RGB")


def test_detect_bottom_camera_bar_white_and_black() -> None:
    white_bar = _make_photo(600, 800, bottom_bar_color=(255, 255, 255), bar_h=80)
    has_bar, ratio = detect_bottom_camera_bar(white_bar)
    assert has_bar is True
    assert 0.08 <= ratio <= 0.12

    black_bar = _make_photo(600, 800, bottom_bar_color=(10, 10, 10), bar_h=64)
    has_bar, ratio = detect_bottom_camera_bar(black_bar)
    assert has_bar is True
    assert 0.06 <= ratio <= 0.10

    plain = _make_photo(600, 800, bottom_bar_color=None)
    has_bar, _ = detect_bottom_camera_bar(plain)
    assert has_bar is False

    # Pure white image should NOT be mistaken for a bottom camera bar
    all_white = Image.new("RGB", (600, 800), (255, 255, 255))
    has_bar, _ = detect_bottom_camera_bar(all_white)
    assert has_bar is False


def test_camera_watermark_exemptions() -> None:
    for sample in (
        "Xiaomi 14 Ultra",
        "LEICA VARIO-SUMMILUX",
        "Shot on OPPO Find X7 | HASSELBLAD",
        "vivo X100 Pro ZEISS",
        "HUAWEI Pura 70 XMAGE",
        "iQOO 12",
        "23mm f/1.8 1/100s ISO100",
        "2026.08.15",
        "水印相机",
    ):
        assert is_camera_watermark_text(sample) is True, f"Should exempt: {sample}"

    sev, hits, exempted, cam_ex = classify_corner_texts(
        [
            ("bottom_left", "Xiaomi 14 Ultra LEICA", 0.95),
            ("bottom_right", "23mm f/1.8 ISO100", 0.92),
        ],
        bottom_camera_bar=True,
    )
    assert sev == "none"
    assert hits == []
    assert cam_ex is True
    assert len(exempted) == 2


def test_platform_watermarks_strong_and_weak() -> None:
    sev, hits, _, _ = classify_corner_texts(
        [("bottom_right", "小红书号：95271234", 0.91)],
        bottom_camera_bar=False,
    )
    assert sev == "strong"
    assert hits[0].platform == "xiaohongshu"

    sev, hits, _, _ = classify_corner_texts(
        [("top_left", "抖音号: abc_123", 0.88)],
        bottom_camera_bar=False,
    )
    assert sev == "strong"
    assert hits[0].platform == "douyin"

    # Weak @handle outside camera bar
    sev, hits, _, _ = classify_corner_texts(
        [("bottom_right", "@可爱猫猫", 0.85)],
        bottom_camera_bar=False,
    )
    assert sev == "weak"
    assert hits[0].platform == "handle"

    # Weak @handle INSIDE bottom camera bar -> exempted!
    sev, hits, _, cam_ex = classify_corner_texts(
        [("bottom_right", "@my_camera_sig", 0.85)],
        bottom_camera_bar=True,
    )
    assert sev == "none"
    assert hits == []
    assert cam_ex is True

    # Explicit platform keyword even if bottom camera bar exists -> still caught!
    sev, hits, _, _ = classify_corner_texts(
        [("bottom_right", "小红书", 0.90)],
        bottom_camera_bar=True,
    )
    assert sev == "strong"
    assert hits[0].platform == "xiaohongshu"


def test_apply_watermark_override(tmp_path: Path) -> None:
    cfg = PluginConfig.load({}, tmp_path)
    base = DecisionOutcome("saved", "collect", "model_collect", {"visual_score": 0.95})

    strong_wm = WatermarkResult(severity="strong", platform="xiaohongshu", corner="bottom_right", matched_text="小红书")
    out_strong = apply_watermark_override(base, strong_wm, cfg)
    assert out_strong.status == "rejected"
    assert out_strong.decision == "watermark_skip"

    weak_wm = WatermarkResult(severity="weak", platform="handle", corner="bottom_right", matched_text="@someone")
    out_weak = apply_watermark_override(base, weak_wm, cfg)
    assert out_weak.status == "pending"
    assert out_weak.decision == "watermark_pending"

    clean_wm = WatermarkResult(severity="none", bottom_camera_bar=True, camera_exempted=True)
    out_clean = apply_watermark_override(base, clean_wm, cfg)
    assert out_clean.status == "saved"
    assert out_clean.decision == "model_collect"
    assert out_clean.detail["watermark"]["camera_exempted"] is True


def test_real_ocr_end_to_end_corner_vs_camera_bar() -> None:
    det = CornerWatermarkDetector()

    # 1. Image with 'weibo' watermark in bottom-right corner
    img_wm = _make_photo(800, 1000, bottom_bar_color=None)
    draw = ImageDraw.Draw(img_wm)
    draw.rectangle([580, 920, 790, 980], fill=(255, 255, 255))
    draw.text((600, 940), "weibo @repost", fill=(0, 0, 0))
    res_wm = det.detect_image(img_wm)
    assert res_wm.ocr_available is True
    assert res_wm.severity == "strong"
    assert res_wm.platform == "weibo"
    assert res_wm.corner == "bottom_right"

    # 2. Selfie with Xiaomi/Leica bottom white camera bar -> MUST be exempted!
    img_cam = _make_photo(800, 1000, bottom_bar_color=(255, 255, 255), bar_h=100)
    draw_c = ImageDraw.Draw(img_cam)
    draw_c.text((30, 935), "Xiaomi 14 LEICA", fill=(20, 20, 20))
    draw_c.text((590, 935), "23mm f/1.8 ISO100", fill=(20, 20, 20))
    res_cam = det.detect_image(img_cam)
    assert res_cam.bottom_camera_bar is True
    assert res_cam.severity == "none"
    assert res_cam.camera_exempted is True

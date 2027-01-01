from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

PLUGIN_PKG_PARENT = Path(__file__).resolve().parents[1]
if str(PLUGIN_PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PLUGIN_PKG_PARENT))

if "aiohttp" not in sys.modules:
    try:
        import aiohttp  # noqa: F401
    except ImportError:
        sys.modules["aiohttp"] = SimpleNamespace(ClientSession=object, ClientTimeout=object, ClientError=Exception)

from astrbot_plugin_img_curator.core.config import PluginConfig  # noqa: E402
from astrbot_plugin_img_curator.core.decision import evaluate_decision  # noqa: E402
from astrbot_plugin_img_curator.core.model import TasteResult  # noqa: E402
from astrbot_plugin_img_curator.core.pipeline import CuratorPipeline  # noqa: E402
from astrbot_plugin_img_curator.inference import TasteClassifier  # noqa: E402


def test_sender_history_monotonic_no_death_valley(tmp_path: Path) -> None:
    """Ensure 3-4 saved contributors go to pending instead of being dropped as history_skip."""
    cfg = PluginConfig.load({"history_band": 0.15, "suspicious_save_at": 5}, tmp_path)
    uncertain_res = TasteResult(
        label="collect",
        score=0.52,
        class_scores={"skip": 0.48, "collect": 0.52},
        inference_ms=20.0,
    )

    # 0 saves, score < threshold -> pending
    out0 = evaluate_decision(
        result=uncertain_res,
        threshold=0.55,
        sender_id="u1",
        sender_saved_count=0,
        cold_start_used=0,
        burst_scores=[],
        cfg=cfg,
    )
    assert out0.status == "pending" and out0.decision == "history_pending"

    # 1, 2, 3, 4 saves -> ALL go to pending (no death valley at 3-4!)
    for n_saved in (1, 2, 3, 4):
        out = evaluate_decision(
            result=uncertain_res,
            threshold=0.55,
            sender_id="u1",
            sender_saved_count=n_saved,
            cold_start_used=0,
            burst_scores=[],
            cfg=cfg,
        )
        assert out.status == "pending", f"n_saved={n_saved} should be pending, got {out}"
        assert out.decision == "history_pending"

    # 5+ saves -> saved directly
    out5 = evaluate_decision(
        result=uncertain_res,
        threshold=0.55,
        sender_id="u1",
        sender_saved_count=5,
        cold_start_used=0,
        burst_scores=[],
        cfg=cfg,
    )
    assert out5.status == "saved" and out5.decision == "history_save"


def test_pipeline_reads_classifier_threshold_and_version(tmp_path: Path) -> None:
    """Regression test for model.classifier (not _classifier) attribute lookup."""
    fake_clf = SimpleNamespace(threshold=0.55, version="2.2.0")
    fake_model = SimpleNamespace(classifier=fake_clf, key="fallback/key")
    pipe = object.__new__(CuratorPipeline)
    pipe.model = fake_model
    assert pipe._model_threshold() == 0.55
    assert pipe._model_version() == "2.2.0"


def test_inference_rejects_future_schema_and_unknown_preprocess(tmp_path: Path) -> None:
    dummy_onnx = tmp_path / "dummy.onnx"
    dummy_onnx.write_bytes(b"not-an-onnx")

    cfg_future = tmp_path / "future.json"
    cfg_future.write_text(
        json.dumps(
            {
                "schema_version": 99,
                "input_size": [224, 224],
                "preprocess_mode": "letterbox",
                "mean": [0.5, 0.5, 0.5],
                "std": [0.5, 0.5, 0.5],
                "class_names": ["skip", "collect"],
            }
        ),
        encoding="utf-8",
    )
    try:
        TasteClassifier(dummy_onnx, cfg_future)
        raise AssertionError("Should reject schema_version=99")
    except ValueError as exc:
        assert "schema_version" in str(exc)

    cfg_bad_mode = tmp_path / "bad_mode.json"
    cfg_bad_mode.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "input_size": [224, 224],
                "preprocess_mode": "magic_warp_v3",
                "mean": [0.5, 0.5, 0.5],
                "std": [0.5, 0.5, 0.5],
                "class_names": ["skip", "collect"],
            }
        ),
        encoding="utf-8",
    )
    try:
        TasteClassifier(dummy_onnx, cfg_bad_mode)
        raise AssertionError("Should reject unknown preprocess_mode")
    except ValueError as exc:
        assert "preprocess_mode" in str(exc)

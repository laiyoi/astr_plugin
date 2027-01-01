"""Context-aware decision engine (Layer 2) decoupled from the visual model (Layer 1).

Combines visual probability with:
- Upward-only burst context (same sender + group within short window / same forward)
- Publisher original-saved history (5/3 policy, excluding reposts, never penalizing shitposters)
- Cold-start seed (prevents n_saved=0 pending deadlock)
- Empty-sender guard
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import PluginConfig
from .model import TasteResult
from .watermark import WatermarkResult


@dataclass(frozen=True)
class DecisionOutcome:
    status: str  # "saved" | "pending" | "rejected"
    top_group: str  # "collect" | "suspicious" | "skip"
    decision: str
    detail: dict[str, Any]


def is_valid_sender(sender_id: str) -> bool:
    sid = str(sender_id or "").strip()
    return bool(sid) and sid != "1094950020"


def evaluate_decision(
    *,
    result: TasteResult,
    threshold: float,
    sender_id: str,
    sender_saved_count: int,
    cold_start_used: int,
    burst_scores: list[float],
    cfg: PluginConfig,
) -> DecisionOutcome:
    p = float(result.score)
    band = float(cfg.history_band)
    is_three_class = "suspicious" in result.class_scores and result.class_scores.get("suspicious", 0.0) > 0.0

    # 1. Upward-only burst boost (never suppresses a selfie after memes!)
    high_threshold = min(0.98, threshold + band)
    burst_high = sum(1 for s in burst_scores if s >= high_threshold)
    boost = float(cfg.burst_boost_delta) if (burst_high >= cfg.burst_min_high_count and cfg.burst_boost_delta > 0) else 0.0
    eff_p = min(1.0, p + boost)

    detail: dict[str, Any] = {
        "visual_score": round(p, 4),
        "effective_score": round(eff_p, 4),
        "threshold": round(threshold, 4),
        "band": round(band, 4),
        "burst_high_count": burst_high,
        "burst_boost": round(boost, 4),
        "sender_saved": int(sender_saved_count),
        "cold_start_used": int(cold_start_used),
        "model_label": result.label,
    }

    # 2. Visual classification zone
    in_uncertain_zone = False
    if is_three_class:
        if result.label == "collect":
            return DecisionOutcome("saved", "collect", "model_collect", detail)
        if result.label == "skip" and boost <= 0:
            return DecisionOutcome("rejected", "skip", "model_skip", detail)
        if result.label == "suspicious" or (result.label == "skip" and eff_p >= threshold - band):
            in_uncertain_zone = True
        else:
            return DecisionOutcome("rejected", "skip", "model_skip", detail)
    else:
        if eff_p >= threshold + band:
            dec = "burst_boost" if (boost > 0 and p < threshold + band) else "model_collect"
            return DecisionOutcome("saved", "collect", dec, detail)
        if eff_p <= threshold - band:
            return DecisionOutcome("rejected", "skip", "model_skip", detail)
        in_uncertain_zone = True

    # 3. Uncertain / history zone
    assert in_uncertain_zone
    if not is_valid_sender(sender_id):
        status = "pending" if (cfg.no_sender_action == "pending" and cfg.save_pending) else "rejected"
        return DecisionOutcome(status, "suspicious", "no_sender", detail)

    if sender_saved_count >= cfg.suspicious_save_at:
        return DecisionOutcome("saved", "suspicious", "history_save", detail)

    # Monotonic policy (< suspicious_save_at):
    # - Newcomers (0 saves) get cold-start seed when score >= threshold
    # - Contributors with 1..(save_at-1) saves go to pending (no "3-4 skip" death valley)
    if (
        sender_saved_count == 0
        and eff_p >= threshold
        and cold_start_used < cfg.cold_start_saves
    ):
        return DecisionOutcome("saved", "suspicious", "cold_start", detail)

    if cfg.save_pending:
        return DecisionOutcome("pending", "suspicious", "history_pending", detail)
    return DecisionOutcome("rejected", "suspicious", "history_skip", detail)


def apply_watermark_override(
    outcome: DecisionOutcome,
    wm: WatermarkResult,
    cfg: PluginConfig,
) -> DecisionOutcome:
    """Apply corner platform watermark decision override while preserving camera exemptions."""
    detail = dict(outcome.detail)
    detail["watermark"] = wm.to_dict()
    if wm.severity == "none" or outcome.status == "rejected":
        return DecisionOutcome(outcome.status, outcome.top_group, outcome.decision, detail)

    action = (
        cfg.watermark_strong_action
        if wm.severity == "strong"
        else cfg.watermark_weak_action
    )
    if action == "skip":
        return DecisionOutcome("rejected", "skip", "watermark_skip", detail)
    if action == "pending":
        if cfg.save_pending:
            return DecisionOutcome("pending", "suspicious", "watermark_pending", detail)
        return DecisionOutcome("rejected", "suspicious", "watermark_skip", detail)
    return DecisionOutcome(outcome.status, outcome.top_group, outcome.decision, detail)

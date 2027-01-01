from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

TRAINING_DIR = Path(__file__).resolve().parent
DEFAULT_REVIEWS = TRAINING_DIR / "runs" / "siglip_v2_dual_head" / "mistake_reviews.json"
DEFAULT_CLEAN_DIR = TRAINING_DIR / "dataset_clean"
DEFAULT_REPORT = TRAINING_DIR / "runs" / "siglip_v2_dual_head" / "applied_reviews_report.json"
VALID_LABELS = ("collect", "skip", "suspicious")


def index_clean_dataset(clean_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    by_stem: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    for lbl in VALID_LABELS:
        d = clean_dir / lbl
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.is_file():
                by_stem[p.stem[:20]].append((lbl, p))
    return by_stem


def count_clean_classes(clean_dir: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    for lbl in VALID_LABELS:
        d = clean_dir / lbl
        counts[lbl] = sum(1 for p in d.iterdir() if p.is_file()) if d.is_dir() else 0
    return counts


def extract_base_stem(path_str: str) -> str:
    stem = Path(path_str).stem
    m = re.match(r"^(.+)_v\d{2}$", stem)
    return m.group(1) if m else stem


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Apply mistake_reviews.json label corrections back to dataset_clean/"
    )
    parser.add_argument("--reviews", type=Path, default=DEFAULT_REVIEWS)
    parser.add_argument("--clean-dir", type=Path, default=DEFAULT_CLEAN_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--apply", action="store_true", help="Actually move files (default is dry-run)")
    args = parser.parse_args()

    reviews: dict[str, dict[str, Any]] = json.loads(args.reviews.read_text(encoding="utf-8"))
    by_stem = index_clean_dataset(args.clean_dir)
    before_counts = count_clean_classes(args.clean_dir)

    # Group all reviewed items by source base_stem (merges multiple frames of the same video)
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for key, item in reviews.items():
        action = str(item.get("action", "")).strip()
        if action not in VALID_LABELS:
            continue
        path_str = str(item.get("path", ""))
        orig_lbl = Path(path_str).parent.name
        base_stem = extract_base_stem(path_str)
        grouped[base_stem].append(
            {
                "key": key,
                "orig_label": orig_lbl,
                "action": action,
                "path": path_str,
            }
        )

    moves: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    missing: list[dict[str, Any]] = []
    ambiguous_clean: list[dict[str, Any]] = []
    transition_counts: Counter[str] = Counter()

    for base_stem, items in sorted(grouped.items()):
        actions = sorted({x["action"] for x in items})
        if len(actions) == 1:
            target_lbl = actions[0]
        else:
            # Mixed frame reviews on the same video -> route to suspicious so binary train/test stays clean
            target_lbl = "suspicious"
            conflicts.append(
                {
                    "base_stem": base_stem,
                    "resolved_to": target_lbl,
                    "frame_reviews": items,
                }
            )

        matches = by_stem.get(base_stem, [])
        if not matches:
            missing.append({"base_stem": base_stem, "target": target_lbl, "items": items})
            continue
        if len(matches) > 1:
            ambiguous_clean.append(
                {
                    "base_stem": base_stem,
                    "matches": [{"label": lbl, "path": str(p)} for lbl, p in matches],
                }
            )
            continue

        cur_lbl, src_path = matches[0]
        if cur_lbl == target_lbl:
            continue

        dst_dir = args.clean_dir / target_lbl
        dst_path = dst_dir / src_path.name
        transition_counts[f"{cur_lbl}->{target_lbl}"] += 1
        moves.append(
            {
                "base_stem": base_stem,
                "from_label": cur_lbl,
                "to_label": target_lbl,
                "src": str(src_path),
                "dst": str(dst_path),
                "review_keys": [x["key"] for x in items],
            }
        )

    if args.apply:
        for lbl in VALID_LABELS:
            (args.clean_dir / lbl).mkdir(parents=True, exist_ok=True)
        for mv in moves:
            src = Path(mv["src"])
            dst = Path(mv["dst"])
            if not src.is_file():
                raise FileNotFoundError(f"Expected source missing: {src}")
            if dst.exists():
                raise FileExistsError(f"Destination already exists: {dst}")
            shutil.move(str(src), str(dst))

    after_counts = count_clean_classes(args.clean_dir) if args.apply else None
    report = {
        "mode": "apply" if args.apply else "dry-run",
        "reviews_path": str(args.reviews),
        "clean_dir": str(args.clean_dir),
        "total_review_entries": len(reviews),
        "unique_reviewed_sources": len(grouped),
        "planned_or_applied_moves": len(moves),
        "transitions": dict(sorted(transition_counts.items())),
        "video_conflicts_resolved_to_suspicious": len(conflicts),
        "conflicts": conflicts,
        "missing_count": len(missing),
        "missing": missing,
        "ambiguous_clean_count": len(ambiguous_clean),
        "before_counts": before_counts,
        "after_counts": after_counts,
        "moves": moves,
    }

    if args.apply:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Mode: {report['mode']}")
    print(f"Total review entries: {report['total_review_entries']} ({report['unique_reviewed_sources']} unique sources)")
    print(f"Moves: {report['planned_or_applied_moves']} | Transitions: {report['transitions']}")
    print(f"Video conflicts (-> suspicious): {report['video_conflicts_resolved_to_suspicious']}")
    print(f"Missing: {report['missing_count']} | Ambiguous: {report['ambiguous_clean_count']}")
    print(f"Before counts: {before_counts}")
    if after_counts is not None:
        print(f"After counts:  {after_counts}")
        print(f"Report written: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Evaluate the trained DINOv2 classifier on the configured split.

All paths/settings come from training/config.json; run with no arguments.
The threshold must come from calibration on val; this script never changes it.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import config_utils  # noqa: E402
from dataset import TasteDataset, dedupe_records, discover_records, make_loader  # noqa: E402
from model import POSITIVE_INDEX, eval_transform, load_model_from_checkpoint  # noqa: E402
from utils import binary_metrics, load_json, multiclass_metrics, resolve_device, save_json  # noqa: E402


HEATMAP_GROUPS = (
    ("collect_ok", "正确的 collect"),
    ("skip_to_collect", "误判 skip → collect"),
    ("collect_to_skip", "漏判 collect → skip"),
)


def pick_heatmap_groups(
    paths: list[str],
    labels: list[int],
    scores: list[float],
    predictions: list[int],
    per_group: int,
) -> list[tuple[str, int, str, int, int, float]]:
    """每组挑 K 张：正确的 collect / skip→collect 误判 / collect→skip 漏判。

    返回 [(group, index, path, label, prediction, score)]，组内保持 split 原始顺序。
    """
    matchers = {
        "collect_ok": lambda label, pred: label == 2 and pred == 2,
        "skip_to_collect": lambda label, pred: label == 0 and pred == 2,
        "collect_to_skip": lambda label, pred: label == 2 and pred == 0,
    }

    picked: list[tuple[str, int, str, int, int, float]] = []
    for group, _title in HEATMAP_GROUPS:
        match = matchers[group]
        indexes = [i for i, (label, pred) in enumerate(zip(labels, predictions)) if match(label, pred)]
        for index in indexes[: max(0, int(per_group))]:
            picked.append((group, index, paths[index], labels[index], predictions[index], scores[index]))
    return picked


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate DINOv2 classifier")
    parser.add_argument("--ckpt", type=int, default=None, help="use ckpt/epoch_NNNN.pt")
    parser.add_argument(
        "--heatmaps",
        type=int,
        default=3,
        metavar="K",
        help="每组导出 K 张面板（正确 collect / skip→collect / collect→skip），默认 3；0 关闭",
    )
    parser.add_argument("--heatmap-dir", type=Path, default=None, help="heatmap output dir, default <run>/heatmaps")
    parser.add_argument("--heatmap-alpha", type=float, default=0.55, help="heatmap blend strength, default 0.55")
    parser.add_argument(
        "--extra-modes",
        nargs="+",
        default=[],
        choices=["last", "last4", "full", "heads", "bands"],
        help="除了 4 联面板，额外导出的图（heads/bands 是蒙太奇）",
    )
    cli = parser.parse_args()
    cfg = config_utils.section("evaluate")
    p = config_utils.paths()
    checkpoint_path = config_utils.checkpoint_path(cli.ckpt)
    tag = f"_epoch{cli.ckpt:04d}" if cli.ckpt is not None else ""
    device = resolve_device(str(cfg.device))
    threshold = float(load_json(p.model_config).get("threshold", 0.5))
    if cli.ckpt is not None:
        epoch_threshold = p.run_dir / f"threshold_epoch{cli.ckpt:04d}.json"
        if epoch_threshold.is_file():
            threshold = float(load_json(epoch_threshold)["threshold"])
        else:
            print(f"WARNING: {epoch_threshold.name} not found; using model_config threshold")
    split = str(cfg.split)

    records, report = dedupe_records(
        discover_records(p.data_root, max_image_pixels=int(cfg.max_image_pixels)),
        threshold=int(cfg.dedupe_threshold),
    )
    print("Dedupe kept:", report.kept)
    model, checkpoint = load_model_from_checkpoint(checkpoint_path, device=device)
    image_size = int(checkpoint.get("config", {}).get("image_size", 224))
    dataset = TasteDataset(records, split, eval_transform(image_size=image_size))
    loader = make_loader(
        dataset,
        batch_size=int(cfg.batch_size),
        shuffle=False,
        num_workers=int(cfg.num_workers),
    )

    labels: list[int] = []
    scores: list[float] = []
    predictions: list[int] = []
    paths: list[str] = []
    with torch.no_grad():
        for images, targets, batch_paths in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            probs = torch.softmax(logits.float(), dim=1)
            labels.extend(int(x) for x in targets.tolist())
            scores.extend(float(x) for x in probs[:, POSITIVE_INDEX].cpu().tolist())
            predictions.extend(int(x) for x in probs.argmax(dim=1).cpu().tolist())
            paths.extend(batch_paths)

    collect_labels = [1 if label == POSITIVE_INDEX else 0 for label in labels]
    class_names = list(checkpoint.get("class_names") or ["skip", "suspicious", "collect"])
    metrics = binary_metrics(collect_labels, scores, threshold)
    three_class = multiclass_metrics(labels, predictions, class_names)
    false_positives = [
        {"path": path, "score": score}
        for path, label, score in zip(paths, collect_labels, scores)
        if label == 0 and score >= threshold
    ]
    false_negatives = [
        {"path": path, "score": score}
        for path, label, score in zip(paths, collect_labels, scores)
        if label == 1 and score < threshold
    ]

    heatmaps: list[dict] = []
    if cli.heatmaps > 0:
        from attention import save_heatmaps, save_panel

        heatmap_dir = (cli.heatmap_dir or (p.run_dir / "heatmaps")).expanduser().resolve()
        transform = eval_transform(image_size=image_size)
        picked = pick_heatmap_groups(paths, labels, scores, predictions, cli.heatmaps)
        if not picked:
            print("WARNING: 没有任何一组图片可选，跳过热力图")
        for group, index, source, label, predicted, score in picked:
            label_name = class_names[label] if label < len(class_names) else str(label)
            pred_name = class_names[predicted] if predicted < len(class_names) else str(predicted)
            stem = f"{group}_{index:04d}_{Path(source).stem}"
            try:
                panel = save_panel(
                    model,
                    Path(source),
                    heatmap_dir,
                    stem,
                    transform=transform,
                    device=device,
                    alpha=float(cli.heatmap_alpha),
                    grid=16,
                    target_index=POSITIVE_INDEX,
                )
            except Exception as exc:  # 单张图失败不影响整体评估
                print(f"WARNING: heatmap failed for {source}: {exc}")
                continue
            heatmaps.append(
                {
                    "path": str(panel),
                    "source": source,
                    "group": group,
                    "layout": "input / last layer / last4 rollout / occlusion 16x16",
                    "label": label_name,
                    "prediction": pred_name,
                    "collect_score": score,
                }
            )
            print(f"panel: {panel}")

            if cli.extra_modes:
                try:
                    written = save_heatmaps(
                        model,
                        Path(source),
                        heatmap_dir,
                        stem,
                        transform=transform,
                        device=device,
                        modes=cli.extra_modes,
                        alpha=float(cli.heatmap_alpha),
                    )
                except Exception as exc:
                    print(f"WARNING: extra heatmaps failed for {source}: {exc}")
                    continue
                for target in written:
                    heatmaps.append(
                        {
                            "path": str(target),
                            "source": source,
                            "group": group,
                            "mode": target.stem.split("__")[-1],
                            "label": label_name,
                            "prediction": pred_name,
                            "collect_score": score,
                        }
                    )
                    print(f"heatmap: {target}")

    output = {
        "split": split,
        "checkpoint": str(checkpoint_path),
        "threshold": threshold,
        "collect_metrics": metrics,
        "metrics": metrics,
        "multiclass_metrics": three_class,
        "confusion_matrix": {
            "tn": metrics["tn"],
            "fp": metrics["fp"],
            "fn": metrics["fn"],
            "tp": metrics["tp"],
        },
        "multiclass_confusion_matrix": three_class["confusion_matrix"],
        "false_positives": false_positives,
        "false_negatives": false_negatives,
        "heatmaps": heatmaps,
        "dedupe": report.__dict__,
        "class_names": class_names,
    }
    out_path = p.run_dir / f"evaluation_{split}{tag}.json"
    save_json(out_path, output)

    csv_path = out_path.with_suffix(".csv")
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["path", "label", "prediction", "collect_score", "collect_threshold"],
            lineterminator="\n",
        )
        writer.writeheader()
        for path, label, predicted, score in zip(paths, labels, predictions, scores):
            writer.writerow(
                {
                    "path": path,
                    "label": class_names[label] if label < len(class_names) else str(label),
                    "prediction": class_names[predicted] if predicted < len(class_names) else str(predicted),
                    "collect_score": f"{score:.8f}",
                    "collect_threshold": f"{threshold:.8f}",
                }
            )

    print(f"split={split} threshold={threshold:.6f}")
    print(
        f"collect: TP={metrics['tp']} FP={metrics['fp']} TN={metrics['tn']} FN={metrics['fn']} | "
        f"precision={metrics['precision']:.4f} recall={metrics['recall']:.4f} f1={metrics['f1']:.4f}"
    )
    print(
        f"3-class: accuracy={three_class['accuracy']:.4f} "
        f"macro_f1={three_class['macro_f1']:.4f} | class_names={class_names}"
    )
    print(f"false positives: {len(false_positives)} (listed in {out_path})")
    print(f"false negatives: {len(false_negatives)} (listed in {out_path})")
    if cli.heatmaps > 0:
        print(f"heatmap panels: {len(heatmaps)} written to {heatmap_dir}")
    print(f"wrote {out_path} and {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

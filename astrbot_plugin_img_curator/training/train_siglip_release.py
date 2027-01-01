#!/usr/bin/env python3
"""Train SigLIP-B/16 binary Letterbox release model (T1 recipe), export FP32 ONNX,
verify PyTorch-vs-ONNX parity, and run end-to-end ONNXRuntime test evaluation.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image

TRAINING_DIR = Path(__file__).resolve().parent
PLUGIN_ROOT = TRAINING_DIR.parent
sys.path.insert(0, str(TRAINING_DIR))
sys.path.insert(0, str(PLUGIN_ROOT / "astrbot_plugin_img_curator"))

from benchmark_models import (  # noqa: E402
    BENCH_DIR,
    ExpConfig,
    FlexibleClassifier,
    LetterboxResize,
    compute_auc_pr,
    compute_binary_metrics,
    load_split_samples,
    run_experiment,
)
from inference import TasteClassifier  # noqa: E402


def export_and_verify_onnx(
    ckpt_path: Path,
    model_config_path: Path,
    onnx_path: Path,
    parity_path: Path,
    eval_samples: list[tuple[Path, int]],
    device: torch.device,
    opset: int = 17,
    n_parity_samples: int = 11,
) -> dict[str, Any]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    exp = ckpt["exp"]
    mean = np.asarray(ckpt["mean"], dtype=np.float32)
    std = np.asarray(ckpt["std"], dtype=np.float32)
    image_size = int(exp["image_size"])

    model = FlexibleClassifier(
        exp["backbone"],
        num_classes=int(exp["num_classes"]),
        img_size=image_size,
        pool_mode=str(exp.get("pool_mode", "default")),
    )
    model.load_state_dict(ckpt["model"])
    model.eval().to(device)

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, image_size, image_size, device=device)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_path),
        export_params=True,
        opset_version=opset,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes=None,
        dynamo=False,
    )
    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)
    print(f"[ONNX] Exported {onnx_path} ({onnx_path.stat().st_size / 1024 / 1024:.2f} MiB)", flush=True)

    # Parity check on CPU against TasteClassifier preprocessing
    model_cpu = model.cpu().eval()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    lb = LetterboxResize(image_size)
    rows: list[dict[str, Any]] = []
    max_abs_diff = 0.0
    all_ok = True

    for idx, (img_path, _) in enumerate(eval_samples[:n_parity_samples]):
        with Image.open(img_path) as im:
            im = lb(im.convert("RGB"))
            arr = np.asarray(im, dtype=np.float32) / 255.0
            arr = (arr - mean) / std
            x_np = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)
        with torch.no_grad():
            pt_logits = model_cpu(torch.from_numpy(x_np)).numpy()
        ort_logits = sess.run(["logits"], {"input": x_np})[0]
        diff = float(np.max(np.abs(pt_logits - ort_logits)))
        ok = bool(np.allclose(pt_logits, ort_logits, rtol=1e-4, atol=1e-4))
        max_abs_diff = max(max_abs_diff, diff)
        all_ok = all_ok and ok
        rows.append({"sample": idx, "max_abs_diff": diff, "allclose": ok})

    parity = {
        "onnx": onnx_path.name,
        "checkpoint": ckpt_path.name,
        "max_abs_diff": max_abs_diff,
        "allclose": all_ok,
        "rows": rows,
    }
    parity_path.write_text(json.dumps(parity, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[PARITY] allclose={all_ok}, max_abs_diff={max_abs_diff:.3e}", flush=True)
    return parity


def evaluate_onnx_end_to_end(
    onnx_path: Path,
    model_config_path: Path,
    test_samples: list[tuple[Path, int]],
    version: str,
    backbone: str,
    threshold: float,
) -> dict[str, Any]:
    clf = TasteClassifier(onnx_path, model_config_path, providers=["CPUExecutionProvider"])
    y_true: list[int] = []
    probs: list[float] = []
    t0 = time.time()
    for img_path, lbl in test_samples:
        res = clf.predict_path(img_path)
        y_true.append(lbl)
        probs.append(float(res["collect_score"]))
    elapsed = time.time() - t0

    y_arr = np.asarray(y_true, dtype=np.int64)
    p_arr = np.asarray(probs, dtype=np.float64)
    roc_auc, pr_auc = compute_auc_pr(y_arr, p_arr)
    metrics = compute_binary_metrics(y_arr, p_arr, threshold)
    ms_per_img = (elapsed / max(1, len(test_samples))) * 1000.0
    print(
        f"[ONNX TEST] n={len(test_samples)} | PR-AUC={pr_auc:.4f} ROC-AUC={roc_auc:.4f} | "
        f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} F1={metrics['f1']:.4f} "
        f"(FP={metrics['fp']} FN={metrics['fn']}) | {ms_per_img:.1f} ms/img CPU",
        flush=True,
    )
    return {
        "split": "test",
        "version": version,
        "backbone": backbone,
        "preprocess_mode": "letterbox",
        "num_samples": len(test_samples),
        "threshold": float(threshold),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "metrics": metrics,
        "cpu_ms_per_image": round(ms_per_img, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and export SigLIP-B/16 release model (T1 recipe)")
    parser.add_argument("--bench-dir", type=Path, default=BENCH_DIR)
    parser.add_argument("--run-dir", type=Path, default=TRAINING_DIR / "runs" / "taste_siglip_v2_1")
    parser.add_argument("--version", type=str, default="2.1.0")
    parser.add_argument("--model-name", type=str, default="siglip_b16_v2_1")
    parser.add_argument(
        "--threshold-key",
        type=str,
        default="p95",
        choices=("p95", "best_f1", "p90"),
        help="Validation-calibrated threshold to write into model_config.json",
    )
    parser.add_argument("--skip-train", action="store_true", help="Reuse existing ckpt/best.pt")
    parser.add_argument("--skip-export", action="store_true", help="Reuse existing deploy/taste_classifier.onnx")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir: Path = args.run_dir
    ckpt_dir = run_dir / "ckpt"
    deploy_dir = run_dir / "deploy"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    deploy_dir.mkdir(parents=True, exist_ok=True)

    exp = ExpConfig(
        name="T1_siglip_b16_uf4_lr15e6",
        backbone="vit_base_patch16_siglip_224",
        num_classes=2,
        preprocess="letterbox",
        image_size=224,
        unfreeze_last=4,
        pool_mode="default",
        batch_size=32,
        max_epochs=14,
        patience=4,
        lr_head=5e-4,
        lr_backbone=1.5e-5,
        weight_decay=0.05,
        label_smoothing=0.05,
    )

    best_pt = ckpt_dir / "best.pt"
    train_res_path = run_dir / "train_result.json"

    if not args.skip_train:
        train_res = run_experiment(exp, args.bench_dir, run_dir / "_exp", device)
        src_pt = run_dir / "_exp" / exp.name / "best.pt"
        shutil.copy2(src_pt, best_pt)
        train_res_path.write_text(json.dumps(train_res, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        train_res = json.loads(train_res_path.read_text(encoding="utf-8"))

    ckpt = torch.load(best_pt, map_location="cpu", weights_only=False)
    thresholds = ckpt["thresholds"]
    selected_thresh = float(thresholds[args.threshold_key])

    model_config = {
        "model_name": args.model_name,
        "schema_version": 2,
        "backbone": exp.backbone,
        "version": args.version,
        "input_size": [exp.image_size, exp.image_size],
        "resize_size": exp.image_size,
        "preprocess_mode": "letterbox",
        "letterbox_fill": [124, 116, 104],
        "mean": list(ckpt["mean"]),
        "std": list(ckpt["std"]),
        "class_names": list(ckpt["class_names"]),
        "positive_class_index": list(ckpt["class_names"]).index("collect"),
        "threshold": round(selected_thresh, 4),
        "threshold_source": f"val_{args.threshold_key}",
        "history_band": 0.08,
        "suspicious_policy": {
            "save_at_saved_count": 5,
            "cache_below_saved_count": 3,
        },
        "preprocess": (
            "convert to RGB; letterbox aspect-preserving resize to 224x224 "
            "(bicubic, fill=[124,116,104]); scale to [0,1]; "
            "normalize with mean/std [0.5,0.5,0.5]; NCHW float32"
        ),
        "onnx": {
            "input_name": "input",
            "output_name": "logits",
            "opset": 17,
        },
        "training": {
            "best_epoch": train_res["best_epoch"],
            "val_pr_auc": train_res["val_pr_auc"],
            "test_pr_auc": train_res["test_pr_auc"],
            "test_roc_auc": train_res["test_roc_auc"],
            "thresholds": thresholds,
            "suspicious_diag": train_res.get("suspicious_diag"),
        },
    }
    model_config_path = run_dir / "model_config.json"
    model_config_path.write_text(json.dumps(model_config, ensure_ascii=False, indent=2), encoding="utf-8")

    test_samples = load_split_samples(args.bench_dir, "test", ("skip", "collect"))
    onnx_path = deploy_dir / "taste_classifier.onnx"
    parity_path = deploy_dir / "onnx_parity.json"
    if not args.skip_export:
        parity = export_and_verify_onnx(
            ckpt_path=best_pt,
            model_config_path=model_config_path,
            onnx_path=onnx_path,
            parity_path=parity_path,
            eval_samples=test_samples,
            device=device,
        )
        if not parity["allclose"]:
            raise SystemExit("ONNX parity check failed!")

    eval_report = evaluate_onnx_end_to_end(
        onnx_path=onnx_path,
        model_config_path=model_config_path,
        test_samples=test_samples,
        version=args.version,
        backbone=exp.backbone,
        threshold=selected_thresh,
    )
    eval_path = run_dir / "evaluation_test.json"
    eval_path.write_text(json.dumps(eval_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Release artifacts ready in {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""一键发布 / 更新 Hugging Face 模型仓库。

把原来单独的 stage_hf_release.py 合并进来了：生成清洗过的发布目录 + 上传 + 远程校验，
一条命令搞定。仓库可见性**完全不动**，脚本从不调用任何修改可见性的接口。

用法:
    python publish_hf.py                 # 生成发布目录并上传（最常用）
    python publish_hf.py --dry-run       # 只生成发布目录，不上传
    python publish_hf.py --readme-only   # 只更新模型卡
    python publish_hf.py --export        # 先跑 export_onnx.py + test_onnx.py，再发布
    python publish_hf.py --skip-stage    # 直接复用已有发布目录上传

发布前的硬性检查：
    - deploy/taste_classifier.onnx 存在；
    - deploy/onnx_parity.json 的 allclose 为 true（没有这个文件会警告并中止，除非 --force）；
    - ONNX 不旧于 ckpt/best.pt（旧了说明忘了重新导出，中止，除非 --force）。

上传内容固定白名单，训练图片、dataset、QQ/群/昵称、内部交接文档都不会进去。
"""

from __future__ import annotations

import os

# 必须在 import huggingface_hub 之前设置：本机 Xet 后端会报 I/O error: 拒绝访问
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

TRAINING = Path(__file__).resolve().parent
PLUGIN_ROOT = TRAINING.parent
RUN = TRAINING / "runs" / "taste_siglip_v2_2_fn"
CKPT = RUN / "ckpt" / "best.pt"
DEPLOY = RUN / "deploy"
ONNX = DEPLOY / "taste_classifier.onnx"
PARITY = DEPLOY / "onnx_parity.json"
MODEL_CONFIG = RUN / "model_config.json"
INFERENCE = PLUGIN_ROOT / "astrbot_plugin_img_curator" / "inference.py"

DEFAULT_REPO = os.environ.get("HF_REPO_ID", "laiyoi/femboydetector")
DATASET_ROOT = str(TRAINING / "dataset")

MODEL_CARD = """---
license: other
library_name: pytorch
tags:
  - image-classification
  - siglip
  - onnx
  - astrbot
---

# femboydetector（AstrBot 图片筛选插件 · SigLIP v2.2 审美二分类模型）

仓库名纯属玩梗，本模型**不用于**检测任何性别、身份或个人特征。
它仅是 AstrBot 图片筛选插件（`astrbot_plugin_img_curator`）使用的个人审美二分类模型，用于判断群聊中的图片/视频帧是否值得收藏，严禁用于推断真实人物属性。

```text
0 skip       不收藏
1 collect    收藏
```

## 模型架构与训练

- **主干网络**：SigLIP ViT-B/16（`vit_base_patch16_siglip_224`），解冻最后 4 个 Transformer Block + `attn_pool` + `LayerNorm + Dropout(0.2) + Linear(768, 2)`；
- **全图 Letterbox 预处理**：完整保留纵横比、全身构图以及社交软件截图的上下文字/UI 边框；
- **v2.2.0 升级要点**：
  - 全量视觉去重数据（5,415 个去重源）+ 290 张全库误判人工复核清洗 + 同视频帧间 dHash 去重；
  - 2-fold 折外错题挖掘 + **262 张人工绿画笔 `attn_pool` 14×14 空间注意力引导** + **2× FN 惩罚**（零新增推理参数，ONNX 体积与延迟不变）。

## 输入输出与指标

- **输入**：`[1, 3, 224, 224]` float32，均值 `[0.5, 0.5, 0.5]`，标准差 `[0.5, 0.5, 0.5]`
- **输出**：`logits [1, 2]`（`class_names = ["skip", "collect"]`，`positive_class_index = 1`）
- **线上阈值策略**：`threshold = 0.55`、`history_band = 0.15`（`P >= 0.70` 直接收藏，精确率 95.8%；`0.40 <= P < 0.70` 走不确定带上下文规则）
- **盲测指标**（901 张独立测试集，端到端 FP32 ONNX 实测）：
  - **PR-AUC**：`0.9883` ｜ **ROC-AUC**：`0.9932`
  - **`@val-P95`**：Precision `95.79%` / Recall `98.27%` / F1 `0.9701`（FP=15, FN=6）
  - **不确定带下界 `0.40`**：Recall `99.1%`（直接硬漏 FN 仅 3 张）

## 预处理规范（需与 `inference.py` 严格一致）

```text
RGB（EXIF 方向校正）
-> Letterbox 等比缩放并填充至 224x224（bicubic，填充色 [124, 116, 104]）
-> 除以 255
-> 按 mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5] 归一化
-> NCHW float32
```

## 上下文不确定带决策

落在不确定带（`threshold - band < P(collect) < threshold + band`）内的图片，在视觉模型之外结合发送者原创历史收藏数、冷启动额度、同批连发正向提拉、跨群跨人疑似网图检测与四角平台水印检测（豁免底部手机相机水印）综合裁决。

## 仓库文件说明

- `best.pt` — PyTorch 训练权重（含类别名、阈值与训练配置，线上推理无需下载）
- `taste_classifier.onnx` — FP32 固定尺寸 ONNX（opset 17），用于 CPU 推理
- `model_config.json` — 预处理参数（`preprocess_mode: "letterbox"`）、类别顺序、阈值与策略配置
- `inference.py` — 纯 CPU `onnxruntime` 推理封装（`TasteClassifier`）
- `evaluation_test.json` — 盲测集评估指标
- `onnx_parity.json` — PyTorch 与 ONNX 数值一致性校验（`allclose: true`）

线上推理仅依赖 `onnxruntime`、`numpy`、`Pillow`，无需安装 PyTorch。

## 隐私声明

本仓库不包含任何训练图片、数据集文件、QQ 号、群号或昵称信息。
"""


# ---------------------------------------------------------------- staging


def sanitize_text(text: str) -> str:
    for prefix in (DATASET_ROOT, str(RUN), str(TRAINING)):
        text = text.replace(prefix + "\\\\", "").replace(prefix + "\\", "")
    return text.replace("K:\\astr_plugin\\", "")


def copy_sanitized_json(src: Path, dst: Path) -> None:
    def walk(node):
        if isinstance(node, dict):
            return {key: walk(value) for key, value in node.items()}
        if isinstance(node, list):
            return [walk(value) for value in node]
        if isinstance(node, str):
            return sanitize_text(node).replace("\\", "/")
        return node

    data = json.loads(src.read_text(encoding="utf-8"))
    dst.write_text(json.dumps(walk(data), ensure_ascii=False, indent=2), encoding="utf-8")


def copy_sanitized_csv(src: Path, dst: Path) -> None:
    # 训练产出的 CSV 带 UTF-8 BOM，用 utf-8-sig 读，否则 "path" 表头匹配不上
    with src.open("r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    if rows and rows[0] and rows[0][0] == "path":
        for row in rows[1:]:
            if row:
                row[0] = sanitize_text(row[0]).replace("\\", "/")
    with dst.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh).writerows(rows)


def check_artifacts(force: bool) -> bool:
    problems: list[str] = []
    for path in (CKPT, ONNX, MODEL_CONFIG, INFERENCE):
        if not path.is_file():
            problems.append(f"缺少文件: {path}")

    if PARITY.is_file():
        try:
            parity = json.loads(PARITY.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            parity = {}
        if not parity.get("allclose"):
            problems.append(f"onnx_parity.json 的 allclose 不是 true: {PARITY}")
    else:
        problems.append(f"缺少 {PARITY}（先跑 test_onnx.py）")

    if ONNX.is_file() and CKPT.is_file() and ONNX.stat().st_mtime < CKPT.stat().st_mtime:
        problems.append(
            "ONNX 比 best.pt 旧，说明换了权重但没重新导出，先跑 export_onnx.py"
        )

    if not problems:
        return True
    for problem in problems:
        print(f"[检查失败] {problem}")
    if force:
        print("已指定 --force，继续发布")
        return True
    return False


def stage(out_dir: Path) -> dict[str, Path]:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    shutil.copy2(CKPT, out_dir / "best.pt")
    shutil.copy2(ONNX, out_dir / "taste_classifier.onnx")
    copy_sanitized_json(MODEL_CONFIG, out_dir / "model_config.json")
    shutil.copy2(INFERENCE, out_dir / "inference.py")
    (out_dir / "README.md").write_text(MODEL_CARD, encoding="utf-8")

    for name in ("threshold.json", "threshold_epoch0020.json", "evaluation_test.json"):
        src = RUN / name
        if src.is_file():
            copy_sanitized_json(src, out_dir / name)

    if (RUN / "evaluation_test.csv").is_file():
        copy_sanitized_csv(RUN / "evaluation_test.csv", out_dir / "evaluation_test.csv")

    if PARITY.is_file():
        data = json.loads(PARITY.read_text(encoding="utf-8"))
        data["onnx"] = "taste_classifier.onnx"
        data["checkpoint"] = "best.pt"
        data["rows"] = [
            {"sample": index, "max_abs_diff": row.get("max_abs_diff"), "allclose": row.get("allclose")}
            for index, row in enumerate(data.get("rows") or [])
        ]
        (out_dir / "onnx_parity.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    files = {path.name: path for path in sorted(out_dir.iterdir()) if path.is_file()}
    print(f"发布目录: {out_dir}")
    for name, path in files.items():
        print(f"  {name:24s} {path.stat().st_size / 1024 / 1024:8.2f} MiB")

    leaks = []
    for name, path in files.items():
        if path.suffix.lower() in {".json", ".csv", ".md", ".py"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            if "astr_plugin" in text or "K:\\" in text:
                leaks.append(name)
    if leaks:
        raise SystemExit(f"发布目录仍有本机绝对路径，拒绝上传: {', '.join(leaks)}")
    print("路径清洗检查: 通过")
    return files


# ---------------------------------------------------------------- upload


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def upload(repo_id: str, folder: Path, message: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    info = None
    try:
        info = api.repo_info(repo_id, repo_type="model")
    except Exception:
        info = None

    if info is None:
        print(f"仓库不存在，新建公开仓库: {repo_id}")
        api.create_repo(repo_id, repo_type="model", private=False, exist_ok=True)

    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(folder),
        commit_message=message,
    )
    print(f"上传完成: https://huggingface.co/{repo_id}")


def upload_readme(repo_id: str, folder: Path, message: str) -> None:
    from huggingface_hub import HfApi

    readme = folder / "README.md"
    if not readme.is_file():
        raise SystemExit(f"找不到模型卡: {readme}（先跑一次不带 --skip-stage 的发布）")
    HfApi().upload_file(
        path_or_fileobj=str(readme),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="model",
        commit_message=message,
    )
    print(f"模型卡已更新: https://huggingface.co/{repo_id}")


def verify(repo_id: str, folder: Path) -> bool:
    from huggingface_hub import HfApi

    api = HfApi()
    info = api.repo_info(repo_id, repo_type="model")
    # 只读展示，脚本不修改可见性
    print(f"仓库可见性: {'private' if info.private else 'public'}（脚本不会修改）")

    remote_names = api.list_repo_files(repo_id, repo_type="model")
    entries = api.get_paths_info(repo_id, remote_names, repo_type="model") if remote_names else []
    remote = {entry.path: entry for entry in entries}

    ok = True
    for path in sorted(folder.iterdir()):
        if not path.is_file():
            continue
        entry = remote.get(path.name)
        if entry is None:
            print(f"  缺失 {path.name}")
            ok = False
        elif entry.size != path.stat().st_size:
            print(f"  大小不一致 {path.name}: 本地 {path.stat().st_size} / 远程 {entry.size}")
            ok = False
        else:
            print(f"  ok {path.name} ({entry.size} bytes)")
    print("远程校验: 通过" if ok else "远程校验: 失败")
    return ok


# ---------------------------------------------------------------- main


def run(cmd: list[str]) -> None:
    print(f"$ {' '.join(cmd)}")
    result = subprocess.run(cmd, cwd=TRAINING)
    if result.returncode != 0:
        raise SystemExit(f"命令失败: {' '.join(cmd)}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="一键生成清洗后的发布目录并上传到 Hugging Face（不改仓库可见性）。"
    )
    parser.add_argument("--repo", default=DEFAULT_REPO, help=f"模型仓库 ID，默认 {DEFAULT_REPO}")
    parser.add_argument("--out", type=Path, default=TRAINING / "hf_release", help="发布目录，默认 training/hf_release")
    parser.add_argument("--dry-run", action="store_true", help="只生成发布目录，不上传")
    parser.add_argument("--skip-stage", action="store_true", help="复用已有发布目录，只上传")
    parser.add_argument("--readme-only", action="store_true", help="只上传模型卡")
    parser.add_argument("--export", action="store_true", help="上传前先跑 export_onnx.py 和 test_onnx.py")
    parser.add_argument("--force", action="store_true", help="忽略产物检查失败，强制发布")
    parser.add_argument("--message", default=None, help="commit message")
    args = parser.parse_args()

    out_dir = args.out.expanduser().resolve()

    if not args.skip_stage and not args.readme_only:
        check_artifacts(args.force) or sys.exit(1)
        if args.export:
            run([sys.executable, "export_onnx.py"])
            run([sys.executable, "test_onnx.py"])
            check_artifacts(args.force) or sys.exit(1)
        stage(out_dir)

    if args.dry_run:
        print("--dry-run: 不上传")
        return 0

    message = args.message or "Update model artifacts"
    if args.readme_only:
        upload_readme(args.repo, out_dir, message)
        return 0

    upload(args.repo, out_dir, message)
    return 0 if verify(args.repo, out_dir) else 1


if __name__ == "__main__":
    sys.exit(main())

# 模型 V2 精度优化实验记录与选型计划

> 记录日期：2027-01-01  
> 实验环境：Windows + RTX 5070 12GB (`torch 2.11.0+cu128`, `timm 1.0.30`)  
> 原始实验数据：[runs/bench_v2/bench_summary.json](runs/bench_v2/bench_summary.json)

---

## 1. 数据集构成（干净零冲突全量基准）

- 来源：线上生产库 `state.sqlite3`（按 Web 显示标注 `COALESCE(review_label, top_group)` 导出 5,823 项）+ 本地旧 `dataset_raw`（1,518 项），合计 **7,341** 项。
- 视觉去重（`training/visual_dedupe.py`：`SHA-256` + `dHash ≤ 5` + `DINOv2-S 特征余弦 ≥ 0.94`）：
  - 自动去重同标注副本 **1,574** 项；
  - 人工在 `conflict_webui.py` 解决全部 **201** 组跨标注冲突；
  - 最终干净数据 **5,415** 项：`collect` 2,246 / `skip` 2,748 / `suspicious` 421。
- 统一预处理与切分（`training/prepare_bench_dataset.py`，`seed=42`，按源分层 70/15/15，同视频不跨 split，保留完整纵横比最长边 448px，视频最多 4 帧，GIF 取中段帧）：
  - `train`：`skip` 2,624 / `collect` 1,761（`suspicious` 428 仅用于 B0 三分类对照）
  - `val`：`skip` 571 / `collect` 376（共 947，用于早停与阈值校准）
  - `test`：`skip` 562 / `collect` 376（共 938，全程盲测），另保留 87 张 `suspicious` 做中间分诊断。

---

## 2. B0–B7 多方案对比结果（同一 test 集 938 张）

| 方案 | 架构与策略 | Test PR-AUC | Test ROC-AUC | Best F1 | @val-P95 (P / R / FP / FN) | ONNX 体积 | 4 线程 CPU 耗时比 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *(旧版 v1)* | 旧数据 3 分类 DINOv2-S 冻结 CenterCrop | — | — | 0.7524 | 95.2% / **62.2%** | 82.6 MB | 1.00× |
| **B0** | 3 分类 DINOv2-S 冻结 CenterCrop 224 | 0.9442 | 0.9569 | 0.8868 | 92.5% / 75.3% (23 / 93) | 82.6 MB | 1.00× |
| **B1** | **2 分类** DINOv2-S 冻结 CenterCrop 224 | 0.9482 | 0.9616 | 0.8968 | 93.4% / 79.0% (21 / 79) | 82.6 MB | 1.00× |
| **B2** | 2 分类 + **解冻后 4 层** CenterCrop 224 | 0.9537 | 0.9687 | 0.9105 | 93.3% / 81.7% (22 / 69) | 82.6 MB | 1.00× |
| **B3** | 2 分类 + 解冻 4 层 + **Letterbox 全图 224** | 0.9585 | 0.9719 | 0.9136 | **95.5%** / **85.1%** (15 / 56) | 82.6 MB | 1.00× |
| **B4** | **DINOv2-S-reg4** + CLS+Patch均值 + Letterbox 224 | 0.9603 | 0.9657 | 0.9206 | **96.0%** / 82.5% (**13** / 66) | 82.6 MB | **1.03×** |
| **B5** | **DINOv2-B-reg4** + Letterbox 224 | 0.9705 | 0.9739 | 0.9162 | 94.1% / 88.8% (21 / 42) | 327.2 MB | 3.26× |
| **B6 🏆** | **SigLIP ViT-B/16** + Letterbox 224 | **0.9716** | **0.9745** | **0.9284** | 92.6% / **93.1%** (28 / **26**) | 354.5 MB | **2.36×** |
| **B7** | ConvNeXt-Small + Letterbox 288 | 0.9549 | 0.9622 | 0.8985 | 91.6% / 87.2% (30 / 48) | — | — |

---

## 3. 核心消融结论

1. **去掉 `suspicious` 改二分类（B0 → B1）**：直接提升 Recall@P95 +3.7%，且 87 张 `suspicious` 诊断图在二分类模型里自然落在中间分（中位数 0.519），印证了「视觉二分类 + 概率不确定带触发历史规则」的设计。
2. **解冻后 4 层（B1 → B2）**：F1 提升 +1.4%，解决线性头无法同时切分二次元与写实子空间的问题。
3. **CenterCrop → Letterbox 全图（B2 → B3）**：零参数增量下 Precision +2.2%（FP 22→15）且 Recall +3.4%（FN 69→56），保留竖屏社交软件截图上下文字/UI 边框与完整人像画面。
4. **SigLIP ViT-B/16（B6）综合最优**：图文预训练对文字截图与跨画风极具优势，准确率 **94.24%**、漏收砍到 **26 张**，且 patch16（196 tokens）比 DINOv2-B/14（256 tokens）快 28%；ONNX 导出 parity `max_diff=3.58e-7`。
5. **DINOv2-S-reg4（B4）为轻量备选**：与旧版体积/速度一致（82.6 MB，1.03×），精确率达 96.0%（FP 仅 13）。

---

## 4. 后续模型优化待办（待数据库与线上去重完成后执行）

1. **SigLIP-B/16 精调**：B6 在第 1 epoch 即达峰值（`lr_backbone=5e-5` 偏高），下调 `lr_backbone` 至 `1e-5 ~ 2e-5` + 尝试解冻 4–6 层 + 测试 `vit_base_patch16_siglip_384` 分辨率收益。
2. **ONNX INT8 动态量化评估**：验证 `SigLIP-B/16` INT8 量化后的体积（预期 354MB → ~95MB）、4 核 CPU 延迟（预期 ~1.2× 旧版）及 test 精度损失。
3. **推理契约升级（`inference.py` & `model_config.json`）**：
   - 新增 `preprocess_mode: "letterbox"`（兼容旧 `center_crop`）与动态 `mean/std`（SigLIP 为 `0.5/0.5`）；
   - `class_names: ["skip", "collect"]`，`positive_class_index: 1`；
   - 同步更新 `training/export_onnx.py`、`training/test_onnx.py`、`training/publish_hf.py`。
4. **视觉去重脚本改进**：`visual_dedupe.py` 对 GIF 改取中段非空白帧（避免黑屏/白屏首帧导致不同 GIF 被误聚到一组）。

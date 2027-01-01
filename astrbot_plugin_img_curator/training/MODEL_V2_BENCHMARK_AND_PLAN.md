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

## 4. 后续模型优化待办

1. **已验证完成（v2.2.0 已发布至 `laiyoi/femboydetector`）**：
   - **v2.2.0**（基于 v2.1.0 + 2-fold OOF 错题挖掘 + 262 张手涂绿画笔 `attn_pool` 注意力引导 + 2× FN 惩罚，`threshold=0.55, history_band=0.15`）：端到端 FP32 ONNX 盲测（901 张）**PR-AUC 0.9883 / ROC-AUC 0.9932 / `@val-P95` Precision 95.79% / Recall 98.27% / F1 0.9701**（FP=15, FN=6；下界 `0.40` 处硬 FN 仅 3 / Recall 99.1%），parity `4.29e-6`，CPU 40.3 ms/张；
   - *(历史基线 v2.1.0)* 复核清洗 + 同视频帧间 dHash 去重：盲测（901 张）**PR-AUC 0.9800 / ROC-AUC 0.9917 / P 95.52% / R 98.27% / F1 0.9688**（FP=16, FN=6）；
   - *(历史基线 v2.0.0)* `T1_siglip_b16_uf4_lr15e6`（未应用复核清洗与视频帧去重）：端到端 FP32 ONNX 测试（938 张）**PR-AUC 0.9762 / ROC-AUC 0.9784 / Precision 95.12% / Recall 93.35% / F1 0.9423**（FP=18, FN=25），4 线程 CPU 67.6 ms/张；
   - INT8 动态量化实测掉点严重（PR-AUC 0.7702），已放弃，线上保持 FP32；
   - **方案 A（单主干双头）实测结论**：共享后 4 层主干时，粗筛头与细分头在难负样本上梯度方向相反，盲测 F1 0.9227 低于单头 v2（0.9423），已放弃。
2. **四角平台水印检测（✅ 已实现 `core/watermark.py`）**：
   - 采用四角 2×2 拼接单次 `rapidocr-onnxruntime` OCR（仅对视觉模型未拒收的候选图触发）；明确平台名直接 `watermark_skip`，弱信号角落 `@ID` 转 `watermark_pending` 人工确认；
   - **白名单豁免**：底部全宽白/黑手机相机条几何检测 + 品牌/光学参数白名单（小米/徕卡、OPPO/哈苏、vivo/蔡司、华为/XMAGE、iQOO 等）；240 张真实抽检 0 误杀自拍、成功豁免 8 张相机水印。
3. **预处理与去重改进**：
   - ~~`prepare_bench_dataset.py` 增加**同视频内帧间 dHash 去重**~~（✅ 已完成，默认 `dhash <= 4`，v2.1 重建跳过 943 张重复帧）；
   - ~~`visual_dedupe.py` 对 GIF 改取中段非空白帧~~（✅ 已完成，`pick_gif_nonblank_frame()`）。
4. **注意力引导微调（✅ 已落地 v2.2.0）**：
   - 通过 `box_annotator_webui.py`（绿画笔 Focus 标注）+ `mine_oof_mistakes.py`（2-fold OOF 错题挖掘）+ `train_siglip_attn_guided.py`（直接监督 SigLIP `attn_pool` 14×14 空间权重 + 2× FN 惩罚），零新增推理参数下将盲测 PR-AUC 提升至 **0.9883** / ROC-AUC **0.9932** / `@val-P95` F1 **0.9701**。

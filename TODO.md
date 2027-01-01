# AstrBot Img Curator V2 — 下一步 TODO 与交接清单

> 更新日期：2027-01-01  
> 用途：开新对话时直接让助手先读本文件 + `astrbot_plugin_img_curator/training/MODEL_V2_BENCHMARK_AND_PLAN.md`，即可无缝接手。

---

## 当前已完成基线（已上线并验证）

- **代码仓库**：本地 `k:\astr_plugin` 与 `192.168.1.151:/home/laiyoi/astr_plugin` 及 GitHub `origin/main` 已同步（Docker 容器 `astrbot` 已重启并健康运行）。
- **线上模型 v2.0.0**（https://huggingface.co/laiyoi/femboydetector）：
  - `vit_base_patch16_siglip_224` 二分类（`skip / collect`）+ 解冻后 4 层 + **Letterbox 224 全图预处理**（FP32 ONNX，354.5 MB，parity `5.13e-6`）；
  - 938 张盲测 test：**PR-AUC 0.9762 / ROC-AUC 0.9784 / Precision 95.12% / Recall 93.35% / F1 0.9423**（较旧版 v1 Recall 62.2% 提升 +31.1%）；横图 P=96.0% / R=96.7%。
- **线上数据库 V2 迁移 & 存量去重**（`192.168.1.151`）：
  - 已备份 `state.sqlite3.bak-v2dedupe-20270101-160525`；
  - 新增 `image_events`、`export_batches` 与 `images.{dhash,decision,decision_detail,model_version,distinct_senders,distinct_groups,is_repost,exported_batch_id,exported_at}`；
  - 已清理 **529** 条重复记录（583 个文件/海报移入 `_dedupe_trash/`，未硬删），5,296 张图回填 `dhash`，检出 **109** 张跨群跨人疑似网图。
- **上下文决策引擎 + Web 界面 V2**：
  - 实时 `SHA-256 + dHash` 去重、跨群跨人网图检测（“对图不对人”，绝不因爱搬屎扣发送者信用）、二分类不确定带、冷启动额度、pending 淘汰/TTL/自动重评、同批（Burst）仅正向提拉；
  - Web 新增快捷审核队列（待人工确认 / 错题 / 疑似网图 / 未打包）、最不确定优先排序、**排行榜与图片页一键下载发送者图片 ZIP**、增量数据集打包（默认仅人工真值 + 批次记录 + `manifest.jsonl`）。

---

## 待办事项（按优先级排序）

### P0：应用 290 张全库误判复核结果 → 训练并发布 `SigLIP-B/16 v2.1`
- **背景**：用户已全部复核完 `training/runs/siglip_v2_dual_head/mistake_reviews.json`（290/290），抓出 **118 张脏标签/模糊图**（`collect→skip` 55、`collect→suspicious` 37、`skip→suspicious` 25、`skip→collect` 1）。
- **任务**：
  1. 写脚本把 `mistake_reviews.json` 中的 118 条改判同步应用到 `training/dataset_clean/`（以及可选同步回生产库 `state.sqlite3`）；
  2. 在 `training/prepare_bench_dataset.py` 增加**同视频内帧间 dHash 去重**（`dhash <= 4` 跳过），避免静止视频重复抽 4 张完全一样的帧；
  3. 重跑预处理 + 重训 `SigLIP-B/16`（沿用 `T1` 配方：`unfreeze_last=4, lr_backbone=1.5e-5, Letterbox 224`），验证 test 精度提升并发布 `v2.1.0` 至 Hugging Face。

### P1：评估「方案 B：两阶段高低分辨率串联」（专治同穿搭难负样本）
- **背景**：方案 A（单主干双头）实测因粗筛头与细分头在难负样本上梯度方向相反，盲测 F1（0.9227）低于单头 v2（0.9423）。
- **任务**：
  1. Stage 1：轻量高速粗筛（如 `DINOv2-S-reg4 @ 224`，18ms，保 99%+ Recall，筛掉 ~85% 杂图/截图）；
  2. Stage 2：独立高分辨率细分（`SigLIP-B/16 @ 384px`），**只在 `collect` 与难负样本上训练**，专攻上身/身材/面部等细粒度反证特征；
  3. 实测串联后的总 FP/FN 降幅与平均 CPU 延迟，决定是否接入插件 `core/pipeline.py`。

### P2：四角平台水印检测（豁免底部手机相机水印）
- **需求**：优先检测图片**四角**是否存在社交/搬运平台水印（小红书、抖音、微博、快手、推特等角标/ID 水印），作为疑似网图或 `skip` 强信号；
- **关键约束**：图片**底部的手机相机水印**（小米/徕卡、OPPO/哈苏、vivo/蔡司、华为/XMAGE、iQOO 底部相机条等）属于原图自拍正常特征，**必须豁免，不能误杀**。

### P3：小修补与线上运维清理
1. **`training/visual_dedupe.py` GIF 优化**：GIF 抽帧改为取中段非空白帧（避免黑屏/白屏首帧导致完全不同的 GIF 被误聚到同一组）；
2. **`training/eval_v2_heatmaps.py` 可视化微调**：遮挡敏感性改用 logit 跌幅（避免 softmax 饱和）+ 遮挡填充色严格对齐 Letterbox fill `(124,116,104)` + 注意力图支持 95 分位截断（避免 SigLIP 寄存器 patch 压暗主体色阶）；
3. **线上空间清理**：确认生产库去重后运行无误，择机清空 `192.168.1.151:~/astrbot/data/plugin_data/astrbot_plugin_img_curator/_dedupe_trash/`（583 个重复文件）。

### P4：备选进阶（按需）
- 若 P0 + P1 完成后热力图仍显示模型过度关注无关背景，再考虑启用 `training/EVIDENCE_SUPERVISION_PLAN.md` 的 Contradict 区域证据监督。

# AstrBot Img Curator V2 — 下一步 TODO 与交接清单

> 更新日期：2027-01-01  
> 用途：开新对话时直接让助手先读本文件 + `astrbot_plugin_img_curator/training/MODEL_V2_BENCHMARK_AND_PLAN.md`，即可无缝接手。

---

## 当前已完成基线（已上线并验证）

- **代码仓库**：本地 `k:\astr_plugin` 与 `192.168.1.151:/home/laiyoi/astr_plugin` 及 GitHub `origin/main` 已同步（Docker 容器 `astrbot` 已重启并健康运行）。
- **线上模型 v2.2.0**（https://huggingface.co/laiyoi/femboydetector，已发布并通过远程校验）：
  - `vit_base_patch16_siglip_224` 二分类（`skip / collect`）+ 解冻后 4 层与 `attn_pool` + **Letterbox 224 全图预处理**（FP32 ONNX，354.5 MB，parity `4.29e-6`）；
  - 基于 290 张全库复核（100 个源改判）+ 同视频帧间 dHash 去重（跳过 943 帧）+ 2-fold OOF 错题挖掘 + **262 张手涂绿画笔 `attn_pool` 注意力引导** + **2× FN 惩罚**；
  - 901 张盲测 test：**PR-AUC 0.9883 / ROC-AUC 0.9932 / `@val-P95` P 95.79% / R 98.27% / F1 0.9701**（FP=15, FN=6）；上线工作阈值 `threshold = 0.55, history_band = 0.15`（`>=0.70` 直接收藏 95.8% 精确率，`[0.40, 0.70]` 不确定带兜底后硬 FN 仅 **3 张 / Recall 99.1%**）。
- **线上数据库 V2 迁移 & 存量去重**（`192.168.1.151`）：
  - 已备份 `state.sqlite3.bak-v2dedupe-20270101-160525`；
  - 新增 `image_events`、`export_batches` 与 `images.{dhash,decision,decision_detail,model_version,distinct_senders,distinct_groups,is_repost,exported_batch_id,exported_at}`；
  - 已清理 **529** 条重复记录（583 个文件/海报移入 `_dedupe_trash/`，未硬删），5,296 张图回填 `dhash`，检出 **109** 张跨群跨人疑似网图。
- **上下文决策引擎 + Web 界面 V2**：
  - 实时 `SHA-256 + dHash` 去重、跨群跨人网图检测（“对图不对人”，绝不因爱搬屎扣发送者信用）、二分类不确定带、冷启动额度、pending 淘汰/TTL/自动重评、同批（Burst）仅正向提拉；
  - Web 新增快捷审核队列（待人工确认 / 错题 / 疑似网图 / 未打包）、最不确定优先排序、**排行榜与图片页一键下载发送者图片 ZIP**、增量数据集打包（默认仅人工真值 + 批次记录 + `manifest.jsonl`）。

---

## 待办事项（按优先级排序）

### ~~P0：应用 290 张全库误判复核结果 → 训练并发布 `SigLIP-B/16 v2.1`~~（✅ 已完成）
- **已完成**：
  1. `training/apply_mistake_reviews.py` 已将 290 条复核中的 100 个独立源文件改判同步至 `training/dataset_clean/`（`collect→skip` 45、`collect→suspicious` 31、`skip→suspicious` 23、`skip→collect` 1；3 个跨帧冲突视频归入 `suspicious`）；可选后续将这批改判同步回生产库 `state.sqlite3`；
  2. `training/prepare_bench_dataset.py` 已加入同视频内帧间 dHash 去重（`dhash <= 4` 跳过，本次跳过 943 张重复帧）；
  3. `training/train_siglip_release.py` 已按 `T1` 配方重训并导出 FP32 ONNX（`val-P95` 阈值 `0.5322`，parity `2.265e-6`），盲测 901 张达 **PR-AUC 0.9800 / ROC-AUC 0.9917 / P 95.52% / R 98.27% / F1 0.9688**，已通过 `publish_hf.py` 发布 `v2.1.0` 至 Hugging Face（线上服务器需拉取新权重重启生效）。

### ~~P2：四角平台水印检测（豁免底部手机相机水印）~~（✅ 已完成）
- **实现**：
  - 新增 `core/watermark.py`（`CornerWatermarkDetector`）：将四角裁剪拼成单张 2×2 网格走单次 `rapidocr-onnxruntime` OCR（仅对进入收藏/不确定带的候选图触发，缺依赖时自动无痛降级）；
  - **双重相机水印豁免**：全宽底部纯白/纯黑相机条几何检测 + 主流手机品牌/光学参数白名单（小米/徕卡、OPPO/哈苏、vivo/蔡司、华为/XMAGE、iQOO、一加、荣耀、`mm`/`f/`/`ISO`/日期戳等）；
  - **分级处置**（可在配置页开关/调整）：明确平台名（小红书/抖音/微博/快手/B站/推特/IG/Lofter/贴吧/知乎等）→ 直接 `skip`（`watermark_skip`），弱信号角落 `@ID` → 转 `pending` 人工确认（`watermark_pending`）；已同步更新 `core/config.py`、`core/decision.py`、`core/pipeline.py`、`_conf_schema.json`、`views/curator/index.html`、`requirements*.txt` 及单元测试 `tests/test_watermark.py`；
- **真实数据抽检验证**（240 张）：120 张 `collect` 中 **0 张强误杀**、成功豁免 8 张手机相机水印（仅 1 张真实贴吧图 `@hifi交易吧` 转 `pending`）；120 张 `skip` 中精准捕获 `小红书`、`X.com/...` 及 `@kigurumi吧` 等搬运角标，候选图单张 ~140–166 ms（全群聊摊薄约 ~22 ms）。

### P3：小修补与线上运维清理
1. ~~**`training/visual_dedupe.py` GIF 优化**~~（✅ 已完成）：新增 `pick_gif_nonblank_frame()` 优先取中段非空白帧（标准差 `>= 12.0`），避免黑屏/白屏首帧误聚；
2. ~~**`training/eval_v2_heatmaps.py` 可视化微调**~~（✅ 已完成）：遮挡敏感性已改用 logit margin 跌幅 + 遮挡填充色对齐 Letterbox fill `(124,116,104)` + 注意力图 95 分位截断，已生成 `runs/taste_siglip_v2_1/heatmaps/index.html` 与 `runs/taste_siglip_v2_2_attn/heatmaps/index.html`；
3. **线上空间清理**（待运维择机执行）：确认生产库去重后运行无误，择机清空 `192.168.1.151:~/astrbot/data/plugin_data/astrbot_plugin_img_curator/_dedupe_trash/`（583 个重复文件）。

### ~~P4：备选进阶（注意力监督）~~（✅ 已在 v2.2.0 落地）
- 已落地 `training/box_annotator_webui.py`（绿画笔 Focus 标注 + 一键改判）、`training/mine_oof_mistakes.py`（2-fold OOF 错题挖掘）与 `training/train_siglip_attn_guided.py`（直接监督 SigLIP `attn_pool` 14×14 空间权重 + 2× FN 惩罚），零新增推理参数，盲测 PR-AUC 提升至 **0.9883** / F1 **0.9701**。

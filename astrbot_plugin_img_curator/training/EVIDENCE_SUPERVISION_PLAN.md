# 区域证据监督（Evidence Supervision）设计方案

> **状态：⏸ 暂缓（备选进阶方案）**。V2.0.0 已先行落地二分类 + 解冻后 4 层 + Letterbox + SigLIP-B/16（PR-AUC 0.9762 / F1 0.9423）。待完成 `TODO.md` 中的 P0（v2.1 清洗重训）与 P1（方案 B 384px 细分）后，再决定是否需要启用本文的 Contradict 区域监督。

---

## 0. 结论速览

可行，且能用较小的改动做到：backbone 不动，加一个 5 万参数左右的 Evidence Head，
关掉开关时训练结果与现在完全一致。

但有三处必须先确认，否则做完也达不到目的：

1. **当前训练是 linear probe**：`config.json` 里 `unfreeze_last_blocks=0`、`full_finetune=false`，
   backbone 全程冻结。冻结状态下证据损失**只能训 Evidence Head**，梯度到不了 CLS 特征，
   「让分类更依赖人工区域」这个目标无法实现。要么解锁后几层，要么这个功能只是可视化玩具。
2. **`suspicious` 现在确实是第三类**：`train.py:164` 用 3 类 `CrossEntropyLoss`，`dataset.py`
   的 `CLASS_TO_INDEX` 含 `suspicious=1`，且部署侧 `core/pipeline.py` 的 `_decision` 就在用
   `label == "suspicious"` 走策略。改成二分类会连带改推理契约（见 §7）。
3. **`report.kept` 统计有 bug**：`dataset.py:165` 把 `collect` 统计成 `label == 1`
   （即 suspicious），所以日志里的 `collect` 数其实混了 suspicious。做 A/B/C 对比前建议先修，
   否则样本数对不上。

---

## 1. 当前代码结构与数据流

```text
training/
  config.json          # preprocess / train / calibrate / evaluate / export / test_onnx 六段
  preprocess.py        # raw -> dataset/<split>/<class>/<sha256[:16]>.jpg（缩到短边 256，q95）
  dataset.py           # Record / discover_records / dedupe_records / TasteDataset / class_weights
  model.py             # DinoTasteModel + train/eval transform + checkpoint IO + model_config 写出
  train.py             # 训练循环（CE + label_smoothing 0.05 + class weights）
  calibrate_threshold.py
  evaluate.py          # test 评估 + 4 联热力图（默认开）
  attention.py         # rollout / 逐头 / 分段 / 遮挡 / 面板合成
  export_onnx.py       # ExportWrapper(model) -> 单输出 logits
  test_onnx.py         # PyTorch vs ONNX parity
```

### 1.1 数据流

```text
discover_records(data_root)                 # 必须存在 3 类 × 3 split 目录，否则抛错
  -> dedupe_records(records)                # 同 split 内 sha256/dhash 去重 + 跨 split 去近重
  -> TasteDataset(records, split, transform)   # __getitem__ -> (tensor, label, path_str)
  -> make_loader(...)                       # batch: images / targets / paths
  -> model(images) -> logits[3]
  -> CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
```

关键事实（实测）：

| 事实 | 位置 | 影响 |
|---|---|---|
| 三个类目录必须存在 | `dataset.py:87` | 不能简单删掉 `suspicious/` 目录来"去掉第三类" |
| `class_weights` 要求三类齐全 | `dataset.py:203` | 同上 |
| 返回三元组 | `dataset.py:190` | 加 mask 必须改契约，`train.py`/`evaluate.py` 两处解包要同步 |
| `report.kept` 把 collect 记成 label==1 | `dataset.py:165` | 统计口径错，A/B/C 对比前建议修 |
| 当前 `unfreeze_last_blocks=0`、`full_finetune=false` | `config.json` train 段 | **backbone 冻结**，见 §0.1 |
| 数据集图是 sha256[:16] 命名、短边 256 | `preprocess.py:185` | mask 必须基于 dataset 图标注/映射 |
| 视频抽帧额外带 `_<idx>_<t>.jpg` 后缀 | `preprocess.py:207` | 一帧一张 mask，不能按源视频一把标 |

### 1.2 模型前向（实测）

```text
backbone = timm vit_small_patch14_dinov2.lvd142m, num_classes=0
  forward_features: (B, 257, 384)      # 1 CLS + 256 patch，末尾已过 LayerNorm
  pool(global_pool='token') -> (B, 384) # CLS
  fc_norm = Identity
  head   = Identity
model.head = LayerNorm(384) -> Dropout(0.2) -> Linear(384, 3)
```

所以：**patch token 现成可用**，`backbone.forward_features(x)` 一次前向就能拿到 257×384，
Evidence Head 直接接在上面，不需要再跑一次 backbone。

### 1.3 注意力提取（不要假设固定路径）

`attention.py` 现在的做法是实测验证过的：timm 1.0.30 的 `Attention.forward` 在
`fused_attn=True` 时走 `F.scaled_dot_product_attention`，**不产生注意力矩阵**；因此
`capture_attention()` 临时把每个 block 的 `fused_attn` 置 False，再 hook `attn_drop`
（post-softmax）拿 `[B, heads, N, N]`，退出时恢复。加 Evidence Head 不影响这条路径。

---

## 2. 建议模型结构

最小改动方案：共享 backbone，双头并列。

```text
                    ┌────────────────────────────┐
images ──► backbone │ ViT-S/14, 12 blocks, 384-d  │
                    └────────────┬───────────────┘
                                 │ tokens (B, 257, 384)  [normed]
                    ┌────────────┴─────────────┐
                    │                          │
              CLS (tokens[:,0])          patch (tokens[:,1:])
                    │                          │
        LayerNorm→Dropout→Linear(384,3)   Linear(384,128)→GELU→Linear(128,C)
                    │                          │
              logits[3]（不变）            evidence (B, 16, 16, C)
```

- `C = 1`（单通道 support 概率）或 `C = 2`（support / contradict 双通道），由配置决定；
  默认 `C=2`，因为人工标注里 support 与 contradict 是两种不同的语义，单通道会被稀释。
- 参数增量：`384×128 + 128 + 128×2 + 2 ≈ 49.5k`，相对 22M backbone 可忽略。
- `16×16` 来自 256 patch = 14px 网格，与现有热力图网格完全对齐，可视化可直接叠加。
- **前向契约保持兼容**：

```python
logits = model(images)                          # 现有所有调用点不变
logits, evidence = model(images, return_evidence=True)   # 训练/评估用
```

`ExportWrapper` 不用改（它只调 `model(images)`），默认 ONNX 图不变。

- **checkpoint 兼容**：现有 `load_model_from_checkpoint()` 用 `model.load_state_dict(...)`
  （strict 默认 True）。加了 `evidence_head.*` 之后，**加载旧 checkpoint 会直接报错**。
  必须改成 `load_state_dict(state, strict=False)` 并对缺失键打日志，否则
  `evaluate.py` / `export_onnx.py` / `test_onnx.py` 全部会在旧权重上炸。

### 2.1 训练可训练范围（必须先定的问题）

`set_trainable(model, unfreeze_last_blocks, full_finetune)` 目前是 head-only。
证据损失要影响 CLS，必须让梯度经过 backbone。建议新增配置：

```json
"train": {
  "unfreeze_last_blocks": 4,       // 建议 4（最后 4 个 block + norm 解冻）
  "full_finetune": false,
  "evidence": {
    "enabled": true,
    "lambda": 0.2,
    "warmup_epochs": 2,
    "channels": 2,
    "mask_min_labeled_fraction": 0.2,
    "soft_targets": true,
    "pos_weight": [1.0, 2.0]
  }
}
```

注意 `train.py` 现在给 head 和 backbone 分两组 lr（1e-3 / 1e-4），解冻后自动沿用，
不需要改优化器，只是 `backbone_params` 变多。

---

## 3. Mask 数据存储格式

### 3.1 目录与编码

```text
training/dataset/masks/
  <sha256[:16]>.png        # 与 dataset/<split>/<class>/<同名>.jpg 对应
```

- PNG，`P` 调色板或 `L` 灰度，像素值：

| 值 | 含义 |
|---|---|
| 0 | 未标注（ignore，**不是负样本**） |
| 1 | support（支持当前视觉标签的区域） |
| 2 | contradict（与当前视觉标签矛盾的区域） |

- 用 8-bit 灰度最省事：PIL `Image.open(...).convert("L")` 后按值查表，不依赖调色板索引。
- 可选压缩成 `masks.zip`（一个包），扫描时一次性解到内存；默认走目录，兼容旧数据集
  （没有 `masks/` 目录 = 全部无标注 = 行为不变）。

### 3.2 为什么按 sha256 而不是按路径

`preprocess.py` 用 `sha256[:16]` 给输出图命名，同一源图重跑 preprocess 名字不变，
所以 mask 只要跟着 hash 走，重跑预处理不会丢标注。视频帧另有
`<sha[:12]>_<idx>_<t>.jpg` 后缀，**必须按帧单独标**，不能按源视频整段标。

### 3.3 分辨率与对齐

- 标注直接在 `dataset/` 里的 hash 图上做（不是 `dataset_raw/` 原图），这样 SAM 输出与
  训练图严格同尺寸，避免隐式缩放。
- 加载时仍做一次 `nearest` 缩放到当前图像尺寸，容忍 `resize_size` 未来变动。
- 增强必须图像与 mask 同参数：见 §4.3。

### 3.4 标注工具链（离线，不进训练/推理）

新增 `training/prepare_masks.py`：

```text
输入：SAM 导出的 JSON（polygon / RLE）或黑白 PNG 的多标签目录
输出：dataset/masks/<hash16>.png + masks_report.json

职责：
  1. 按 support/contradict 两个来源目录合并成一张索引图；
  2. 校验：尺寸与 dataset 图一致（不一致则 nearest 缩放并记 warning）；
  3. 校验：每张图的 support/contradict 覆盖率、冲突像素数；
  4. 校验：文件名必须是 dataset 里真实存在的 hash（防止标错图）；
  5. 输出统计：有标注图数 / 每类 / 平均覆盖率 / 冲突率，供人工抽检。
```

SAM 只在标注机上跑，产出静态 PNG；训练脚本只读 PNG，不含任何 SAM 依赖（已核对
`requirements.txt` 不会因此新增包）。

---

## 4. 损失函数设计及其潜在问题

### 4.1 Mask → patch 标签（16×16）

对每个 patch `(i, j)`（14×14 像素格）统计三类像素占比：

```text
f_s = support 像素 / 196
f_c = contradict 像素 / 196
f_l = f_s + f_c                 # 已标注比例
valid = f_l >= mask_min_labeled_fraction      # 默认 0.2，可配
target = f_s / f_l              # 软标签；soft_targets=false 时用 target = 1 if f_s >= f_c
```

- `valid=false` 的 patch **完全不进损失**（不是 0 标签，也不算负样本）。
- support 与 contradict 双通道时：`target = [f_s/f_l, f_c/f_l]`，两通道各自 BCE。
- 覆盖率阈值的作用：避免标注边界上 1–2 个像素的 patch 被当成整块证据。

### 4.2 损失

```text
L_evidence = Σ_{b, patch ∈ valid} BCEWithLogits(e[b,patch], target[b,patch]) / (valid patch 总数)

L = L_cls + λ(epoch) * L_evidence

λ(epoch) = 0                                   epoch < warmup_epochs
         = evidence.lambda                     epoch >= warmup_epochs
L_cls 保持现状：CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
```

为什么用「valid patch 总数」而不是固定的 `batch × 256`：否则标注多寡会改变梯度尺度，
不同图片/不同 epoch（随机增强后覆盖率变化）之间不可比。

### 4.3 增强同步

现在 `train_transform()` 是 torchvision v1 `Compose`，只处理 PIL 图，没有 mask 通道。
方案（不改现有函数）：在 `training/evidence.py` 里实现 `joint_train_transform()`，
用同一批随机参数分别作用于图和 mask：

```text
RandomResizedCrop(224, scale=(0.72,1.0), ratio=(0.75,1.33))  # 图和 mask 同一 crop 参数
RandomHorizontalFlip(p=0.5)                                  # 同一 flip
ColorJitter / ToTensor / Normalize                            # 只作用于图像
mask: resize(crop 后尺寸, NEAREST) -> 再按同一 flip
```

几何参数由我们自己采样（`torch.rand`/`torch.randperm`），保证与 v1 的分布一致；
颜色抖动只对图像。**没有 mask 的图继续走原来的 `train_transform()`**，避免给基线引入
任何行为差异（A/B/C 都是在同一 augmentation 分布下比较）。

### 4.4 潜在问题

| 问题 | 说明 | 缓解 |
|---|---|---|
| **backbone 冻结** | 默认配置下梯度到不了 backbone，证据头独自学习，CLS 分类不变 | 解冻最后 N 个 block；实验必须记录 A/B/C 的 `unfreeze_last_blocks` |
| 梯度冲突 | `L_evidence` 可能把 patch 特征推离 CLS 需要方向 | λ 调小、warmup、监控 backbone 梯度余弦相似度（见 §6.3） |
| 标注稀疏 | 单图可能只有几个 valid patch | batch 内累加再除总 valid 数；λ 不宜过大 |
| 类别不均衡 | contradict 通常远少于 support | 双通道 + per-channel `pos_weight` 可配 |
| 头学好了 ≠ CLS 用了 | 证据头能拟合 mask 不代表分类依赖它 | 必须做区域遮挡实验（§6.3），这是唯一可信判据 |
| `ignore` 用错 | 把 0 当负样本会让模型学「背景=不重要」 | 全程用 `valid` 布尔掩码乘 loss，不用 0 填充 |
| AMP | BCE 在 fp16 下有溢出风险 | 用 logits 版 `binary_cross_entropy_with_logits`，必要时该分支转 fp32 |
| 与 suspicious 改动耦合 | 若同时改类别数，class weights、阈值、部署契约全要重算 | 建议证据监督与 suspicious 处理**解耦**，A/B/C 阶段不动类标签 |

---

## 5. 需要修改的文件与接口

| 文件 | 改动 | 接口/默认行为 |
|---|---|---|
| `model.py` | 新增 `EvidenceHead`；`DinoTasteModel.forward(images, return_evidence=False)`；`write_model_config` 增加 `evidence` 段；`load_model_from_checkpoint` 改 `strict=False` | 默认返回 logits，与现在一致 |
| `training/evidence.py`（新） | mask 读取、patch 标签、joint transform、evidence loss、指标 | 纯新增，不改旧路径 |
| `dataset.py` | `TasteDataset` 增加可选 `mask_root`，返回 `(tensor, label, path, ev_target, ev_valid)`；`evidence.enabled=false` 时 ev_* 返回 `None` | 解包处同步改（train/evaluate 各一处） |
| `train.py` | 读 `evidence` 配置；组合损失；分项记录 `loss_cls`/`loss_evidence`；checkpoint 写入 `evidence` 配置与 `lambda_used` | 关闭时与原逻辑等价 |
| `config.json` | 新增 `train.evidence` 段（全默认关闭） | 未配置 = 不启用 |
| `evaluate.py` | 可选输出 evidence 叠加图；新增区域遮挡指标 | 默认行为不变 |
| `export_onnx.py` | `--with-evidence` 时额外导出 `taste_classifier_evidence.onnx` | 默认只导 logits |
| `attention.py` | 复用 `overlay_heatmap` 渲染 evidence（可选） | 不变 |
| `training/prepare_masks.py`（新） | SAM 结果 → palette mask + 校验报告 | 离线工具 |
| `training/README.md` | 新增一节说明 mask 格式/开关/实验 | — |

---

## 6. 训练、验证、评估、导出改动计划

### 6.1 阶段划分

```text
P0  数据准备（不动模型）
    - 修 dataset.py:165 统计 bug
    - 写 prepare_masks.py，先在 20 张图上跑通：SAM -> mask -> 覆盖率报告
    - 人工抽查 20 张：patch 级标签是否与判断依据一致
    - 确认 mask 只标 collect/skip（suspicious 图片不参与视觉分类监督）

P1  代码开关（关闭时 bit-identical）
    - model.py / evidence.py / dataset.py / train.py / config.json
    - 回归验证：evidence.enabled=false 跑 1 个 epoch，与现有 best.pt 的
      val_loss/F1 完全一致（同 seed）
    - 旧 checkpoint 能被 evaluate.py / export_onnx.py 正常加载（strict=False）

P2  A/B/C 实验（固定 seed=42，val 选型，test 只跑一次）
    A  baseline：现状（unfreeze=0）
    B  support 单通道 + 同样 unfreeze
    C  support/contradict 双通道 + 同样 unfreeze
    D  baseline 但 unfreeze=4（对照，排除"只是解冻带来的提升"）
    E  C + unfreeze=4（推荐主实验）
    每组至少跑 3 个 seed，报均值±方差

P3  评估扩展
    - 分类：P/R/F1、FN/FP、collect 阈值指标（沿用 calibrate 的阈值）
    - 可视化：rollout(last4) / main evidence / 人工 mask 三联图
    - 区域敏感性：遮挡人工 support 区域 vs 随机等面积区域，比较 collect logit 变化
    - 相关性：rollout 与 mask 的 IoU、evidence 与 mask 的 IoU（后者只证明头学会了，不是目标）

P4  导出与部署
    - 默认 export_onnx.py 不变（backbone + CLS head，单输出 logits）
    - 可选 --with-evidence 导出解释用第二份 ONNX（不默认加载）
    - inference.py / 部署依赖不变，不需要 SAM
```

### 6.2 配置（全部默认关闭，兼容无 mask 的旧数据集）

```json
"train": {
  "evidence": {
    "enabled": false,
    "mask_root": "dataset/masks",
    "channels": 2,
    "lambda": 0.2,
    "warmup_epochs": 2,
    "mask_min_labeled_fraction": 0.2,
    "soft_targets": true,
    "pos_weight": [1.0, 1.0],
    "hidden": 128
  }
}
```

### 6.3 判定「真的变好」而不是「图更好看」

三个必须同时看的证据：

1. **分类指标**：A/B/C/D/E 的 P/R/F1、FN、FP（test 只读一次，不用 test mask 调参）；
2. **区域遮挡差**：对同一批图，分别遮挡「人工 support 区域」和「同面积随机区域」，
   比较 `collect` logit 的下降量分布；只有 support 遮挡下降显著变大，才说明 CLS 依赖了这些区域；
3. **梯度归因**：统计 `L_evidence` 与 `L_cls` 在共享 backbone 参数上的梯度余弦相似度与范数比。
   如果证据梯度几乎不流向 backbone（范数比 < 1e-3 或余弦≈0），说明只是头在学，属于无效改进。

只有 (1) 不退步 + (2) 显著改善，才算这条路走通；(3) 是解释为什么。

### 6.4 回滚

- 所有改动都在 `evidence.enabled` 后面，关掉即回到现状；
- checkpoint 新增键可被旧代码忽略（strict=False），旧 checkpoint 也可被新代码加载；
- ONNX 默认导出不变，部署侧零改动。

---

## 7. 已确认的决定（2026-10-29）

### 7.1 `suspicious`：走二分类（选项 C）

视觉模型只输出 skip / collect，suspicious 不进视觉训练；发送者历史判断改为由**独立规则**触发，
不再依赖第三个 logits。现有历史的业务语义必须保留。

⚠️ 追踪代码后发现一个重要事实：现在决定归属的是**「该发送者已收藏数量」**
（`store.count_saved_by_sender` → `COUNT(status='saved')`），**不是 collect 占比**；
占比只存在于后台榜单排序（`store.ranking()`）。迁移前后的对照流程、边界情况与待确认问题
见 [`SUSPICIOUS_TO_BINARY_MIGRATION.md`](SUSPICIOUS_TO_BINARY_MIGRATION.md)。

### 7.2 backbone：解冻最后 4 个 block + norm

`unfreeze_last_blocks=4`、`full_finetune=false`。实验需带「只解冻、不加证据」的对照（D 组）。

### 7.3 标注对象：`dataset/` 里的 hash 图

SAM 离线标注在 `dataset/<split>/<class>/<sha256[:16]>.jpg` 上，输出同尺寸 mask，
按 hash 命名存到 `dataset/masks/`；视频帧逐帧单独标。

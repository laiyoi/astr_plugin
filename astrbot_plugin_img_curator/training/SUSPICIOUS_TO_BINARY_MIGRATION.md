# suspicious → 二分类迁移：现状追踪与方案

> **状态：分析稿，未改代码。** 本文基于仓库实际代码（行号对应本仓库当前状态）。
> 结论先说：**现在决定 suspicious 归属的规则是「该发送者已收藏图片的数量」，不是「collect 占比」。**
> 占比只存在于后台榜单的排序字段里，不参与决策。这一条和你的描述不一致，需要你确认口径。

---

## 1. 现状追踪：suspicious 分数是怎么一路走到决策的

### 1.1 调用链

```text
模型推理
  inference.py:TasteClassifier.predict()
    label = argmax(probs)                    # 三分类里挑最大
    collect_score    = probs[2]
    suspicious_score = probs[1]
        │
        ▼
core/model.py:TasteOnnxModel.classify_sync()
    TasteResult(label, score=collect_score, class_scores, raw)
        │
        ▼
core/pipeline.py:_finalize_image() / _finalize_video()
    status = self._decision(job, result)      # 决策唯一入口
        │
        ├─ "saved"    → 写 save_dir，status='saved'
        ├─ "pending"  → 写 pending_dir，status='pending'（save_pending=false 时按 rejected 处理）
        └─ "rejected" → mark_seen(status='rejected')，不落库为图片
        │
        ▼
core/pipeline.py:_decision()  ← 本次要改的地方
    label == "collect"   → "saved"
    label == "skip"      → "rejected"
    label == "suspicious"→ 查历史 → decide_save() → save/cache/skip
    其它                  → "rejected"
```

### 1.2 关键代码（现状）

`core/pipeline.py:357-377`：

```python
def _decision(self, job: Job, result: TasteResult) -> str:
    if result.label == "collect":
        return "saved"
    if result.label == "skip":
        return "rejected"
    if result.label != "suspicious":
        return "rejected"
    count = self.store.count_saved_by_sender(job.sender_id)   # ← 计数，不是占比
    action = decide_save("suspicious", count, {
        "save_at_saved_count": self.cfg.suspicious_save_at,          # 默认 5
        "cache_below_saved_count": self.cfg.suspicious_cache_below,  # 默认 3
    })
    if action == "save":  return "saved"
    if action == "cache": return "pending" if self.cfg.save_pending else "rejected"
    return "rejected"
```

`inference.py:108-128`（纯函数，同样只看计数）：

```python
if count < cache_below:  return "cache"
if count >= save_at:     return "save"
return "skip"
```

`core/store.py:900-907`（计数口径）：

```sql
SELECT COUNT(*) FROM images WHERE sender_id = ? AND status = 'saved'
```

`core/config.py:111-112`：`suspicious_save_at` 默认 5、`suspicious_cache_below` 默认 3。

### 1.3 三个必须纠正的事实

| 你的描述 | 代码实际 |
|---|---|
| 「统计该发送者历史发送图片中 collect 的**占比**」 | 决策用的是 `COUNT(status='saved')`，**绝对数量**，没有任何除法 |
| 「collect 类型图片」 | 统计的是**所有 status='saved' 的图片**，不区分它是走进 collect 分支还是 suspicions 分支被收藏的，也不区分图片/视频 |
| 「占比决定归属」 | 占比 `high_ratio = high_count / confidence_samples` 只出现在 `store.ranking()`（后台用户榜单排序，`store.py:832`），**不参与任何存取决策** |

另外两个隐含行为：

- **pending 不计入**：计数只数 `status='saved'`，缓存的图不算。所以一个发送者如果一直只能进 pending，
  count 永远是 0，会一直 pending，不会升级为 saved。
- **sender_id 为空时统计会串**：`COUNT(*) WHERE sender_id=''` 会把**所有**没有 sender 的历史行加在一起
  （历史导入、转发兜底 id 都可能是空串，见 `main.py:160-171`、`store.py:533-535`）。新发送者拿到一个
  虚高的 count 就会被直接 saved。

### 1.4 视频路径

`pipeline.py:207-222`：多帧逐帧分类，按 `collect + suspicious` 之和挑最优帧，再走同一个 `_decision`。
二分类后这行自然退化成只用 `collect`（等价，因为两类概率和为 1）。

### 1.5 落库字段

`pipeline.py:448-474`：`top_group = result.label`（可能是 `"suspicious"`）、`score = collect_score`、
`margin = top1-top2`（`_margin()`，`pipeline.py:490-493`）。后台筛选允许
`collect/suspicious/skip/unlabeled` 四个值（`main.py:319,392,473`）。

---

## 2. 迁移前决策流程（当前）

```text
                 ┌──────────────┐
   图片/视频帧 ──►│ 3 类模型输出 │  skip / suspicious / collect
                 └──────┬───────┘
                        │ argmax
        ┌───────────────┼────────────────┐
        ▼               ▼                ▼
     collect        suspicious          skip
        │               │                │
      saved      count = 已收藏数         rejected
                        │
        ┌───────────────┼────────────────┐
        ▼               ▼                ▼
     count < 3      3 ≤ count < 5    count ≥ 5
        │               │                │
      pending         rejected          saved
   (save_pending=false → rejected)
```

要点：**进不进历史判断，由模型的第三个 logits 用 argmax 决定**；一旦进去，历史规则只看「已收藏数量」。

---

## 3. 迁移方案（二分类 + 独立触发规则）

### 3.1 视觉模型

- 输出 `["skip", "collect"]`，`positive_class_index = 1`；
- `suspicious` 图片**不参与**视觉分类训练（既不进 CE，也不进证据监督）；
- 数据集目录仍可保留 `suspicious/`（`discover_records` 强制三类目录存在，`dataset.py:87`），
  但训练时按配置跳过该类别；`class_weights` 只对 skip/collect 计算。

### 3.2 触发历史判断的独立规则（不看第三个 logits）

用一个**概率带（band）**，只看 collect 概率和当前阈值：

```text
p = P(collect)
决定：
  p >= threshold + band        → saved           （明确收藏）
  p <= threshold - band        → rejected        （明确不收藏）
  threshold - band < p < threshold + band → 交给历史规则
```

- `band` 默认 0.05（可配 `history_band`），`threshold` 仍来自 `model_config.json` 的
  `threshold`（calibrate 产出的那个，二分类下重新校准）。
- 这样「模型不确定」= 概率落在阈值附近，是一个**显式规则**，不是训练出来的第三类，
  也不需要额外模型。
- 可选增强（默认关）：`abs(p - threshold) < band` 之外，再叠加 `margin` 判据。

### 3.3 历史规则（语义保持不变）

- **口径按代码现状保留**：`count_saved_by_sender` = 该 sender 的 `status='saved'` 数量；
  `< cache_below` → cache，`>= save_at` → save，中间 → skip；
- 配置名沿用 `suspicious_save_at` / `suspicious_cache_below`（保留默认 5 / 3，不改值），
  新增别名 `history_save_at` / `history_cache_below` 以表达新语义（两者等价，优先读新名）。

> 如果你要的是**占比**（`saved / 该 sender 处理过的总数`），那是一次口径变更，
> 需要你先定义分母（只算已判定的？含 rejected？含 pending？跨群还是全局？）。
> 见 §7 的第 1 个问题。

### 3.4 边界情况（迁移后必须明确）

| 情况 | 当前行为 | 迁移后建议 |
|---|---|---|
| `sender_id` 为空/兜底 id | count 可能包含全部历史空 sender 行 → 直接 saved | **显式短路：无有效 sender 时按"无历史"处理**，走 pending（`save_pending=false` 则 rejected），并记 meta |
| 全新发送者（count=0） | `< cache_below` → pending | 保持 pending；`save_pending=false` 时 rejected |
| 只有 pending 没有 saved | count 永远 0 → 一直 pending | 保持（口径不变），但在日志/meta 里标注 `history_count=0` 便于排查 |
| 3 ≤ count < 5 | rejected | 保持 rejected |
| count ≥ save_at | saved | 保持 saved |
| `max_pending_files` 已满 | 转 rejected 并记 seen | 保持 |
| 视频多帧 | 按 collect+suspicious 选帧 | 改为按 collect 概率选帧（等价） |
| 模型不可用 | `ModelUnavailable` → 不保存 | 保持 |

---

## 4. 迁移后决策流程

```text
                 ┌──────────────┐
   图片/视频帧 ──►│ 2 类模型输出 │  p = P(collect)
                 └──────┬───────┘
                        │
              ┌─────────┴──────────┐
              │  p 与阈值的关系     │   ← 独立规则（band），不看第三类
              └─────────┬──────────┘
       p ≥ t+band       │        p ≤ t−band
           │            │  t−band < p < t+band            │
         saved          ▼                                  rejected
                    历史规则（完全独立于视觉模型）
                        │
         ┌──────────────┼───────────────┐
         ▼              ▼               ▼
     count < 3     3 ≤ count < 5     count ≥ 5
         │              │               │
      pending        rejected         saved
```

与迁移前的**语义差异只有一处**：进入历史规则的判据，从「模型 argmax 出 suspicious」
变成「collect 概率落在阈值 ±band 内」。之后的分支、阈值、pending 语义、落库字段全部不变。

---

## 5. 代码影响面（二分类部分）

| 文件 | 需要改 | 说明 |
|---|---|---|
| `model.py` | `CLASS_NAMES`、`POSITIVE_INDEX` 改成二分类；`load_model_from_checkpoint` 兼容 3 类旧权重（或明确不兼容） | 常量被 dataset/train/calibrate/evaluate 共用 |
| `dataset.py` | `CLASS_TO_INDEX`、`class_weights`、`discover_records` 的目录要求 | 训练要能跳过 `suspicious/`；目录不再强制存在 |
| `train.py` | 类别过滤；CE 只对 skip/collect；日志 | 三分类代码路径可保留为配置分支 |
| `calibrate_threshold.py` / `evaluate.py` | `POSITIVE_INDEX` 与二分类指标 | evaluate 的 collect-vs-rest 逻辑天然适配 |
| `export_onnx.py` / `test_onnx.py` | 输出 2 logits；`model_config.class_names` 2 项 | `inference.py` 已支持 2 类（`len(class_names) in (2,3)`） |
| `inference.py` | 无需改 | `suspicious_score` 自动变 0.0，`decide_save` 对 2 类仍可用 |
| `core/pipeline.py` | `_decision` 改成 band 规则；视频选帧改 collect | 核心改动点 |
| `core/config.py` | 新增 `history_band`（默认 0.05）、`history_*` 别名 | 旧配置继续生效 |
| `core/store.py` | 可选：`count_saved_by_sender` 增加空 sender 短路；如需占比另加方法 | 不建议改现有语义 |
| `main.py` / 后台 UI | 标签集合仍允许 suspicious（用于统计展示） | 若继续写 `top_group="suspicious"` 则无需改 |
| `model_config.json` | `class_names` 2 项、`positive_class_index=1`、`suspicious_policy` 保留 | 部署侧读取不变 |

### 5.1 落库兼容

建议**继续在 `top_group` 写 `"suspicious"`**（当 band 触发历史路径时），原因：

- 后台筛选/榜单/CSV 都按 `top_group` 分类，写 `"suspicious"` 可保持既有统计口径不变；
- 真正的模型输出标签（collect/skip）另存 `review_label` 或新增列都可，但不改现有列语义；
- 这样 `main.py:473` 的筛选、`store.ranking()` 的 `collect` 口径都不受影响。

如果你更希望 `top_group` 只反映视觉模型的二分类结果（诚实但会让历史统计断层），
那就需要同时决定后台看板怎么统计——这也是 §7 的问题之一。

---

## 6. 与证据监督（Evidence）改动的关系

两件事**互相独立**，建议顺序：

1. 先做二分类迁移 + band 触发，跑一轮 A/B 确认分类指标与线上行为；
2. 再做证据监督（`EVIDENCE_SUPERVISION_PLAN.md`），此时训练只含 skip/collect，正好符合
   「只对明确视觉标签做区域监督」的要求，也避免一次改两个变量。

如果反过来先做证据监督，suspicious 图片要么进 CE（违背要求），要么被 ignore（
但那时输出还是 3 类，第三类缺少监督，分数不可用）。

---

## 7. 已确认的决定（2026-10-29）

1. **历史口径**：保留「已收藏数量」判据与 5 / 3 阈值，不改占比。
   但现在 `n_saved < 3` 的 "cache" 分支是**死路**（pending 不计入 `n_saved`，永远升不上去），
   冷启动、待观察重评、TTL 兜底的设计见
   [`PENDING_AND_COLDSTART_DESIGN.md`](PENDING_AND_COLDSTART_DESIGN.md)。
2. **触发带宽**：`band = 0.05`，即以 calibrate 产出的阈值为中心 ±0.05。
3. **无历史/sender 为空**：走 pending（`no_sender_action=pending`）。
4. **落库标签**：band 触发历史路径时 `top_group` 继续写 `"suspicious"`；
   人工修改写 `review_label`（collect/skip），`top_group` 保留模型原始预测，不覆盖。
   单张与批量修改走同一个 `_apply_label`，行为一致。
5. **训练标签**：只取 `review_label ∈ {collect, skip}` 且 `status != 'pending'` 的图，
   模型自动判定的 collect/skip 不得作为训练标签。

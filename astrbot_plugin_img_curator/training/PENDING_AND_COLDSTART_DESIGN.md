# suspicious 冷启动与待观察机制：现状状态机 + 重设计方案

> **状态：✅ 已于 V2.0.0 落地实施**（见 `core/store.py`、`core/decision.py`、`core/pipeline.py`）。本文保留作历史设计记录。

---

## 1. 现状：完整状态流转

### 1.1 数据落点（`core/store.py:83-127`）

| 表 | 关键字段 | 说明 |
|---|---|---|
| `images` | `status`（`saved` / `pending` / `rejected`）、`top_group`（模型标签）、`review_label`（人工标签）、`reviewed_at`、`sender_id`、`score`、`margin`、`stored_path` | 一张图一行；文件按 status 放在 `save_dir` / `pending_dir` / `skip_dir` |
| `seen` | `(sha256, image_id)`、`status`、`score`、`margin`、`first_seen`、`last_seen` | 去重与统计用；`update_review` 会同步它的 status（`store.py:311`） |
| `meta` | 计数器 | `saved/pending/rejected/duplicates/errors/model_errors` 等 |

### 1.2 状态机（现状）

```text
新图 ──sha 已见──► 丢弃（pipeline 不落库，只 incr_meta duplicates）

新图 ─► 视觉分类（3 类）─► _decision(job, result)  [pipeline.py:357]
          │
          ├─ label=collect ─────────────────────────► status=saved    （文件进 save_dir）
          ├─ label=skip ────────────────────────────► status=rejected （只记 seen，不落 images）
          └─ label=suspicious ─► n = count(status='saved' AND sender_id)
                                   │
                     n < 3 ────────┼─► "cache" ─► status=pending（save_pending=false 则 rejected）
                     3 ≤ n < 5 ────┼─► "skip"  ─► rejected
                     n ≥ 5 ────────┴─► "save"  ─► saved
```

其它转移：

| 触发 | 位置 | 行为 |
|---|---|---|
| 人工标 collect | `main.py:351-366` | 文件 pending→save，`review_label='collect'`，`status='saved'`，`top_group` 不变 |
| 人工标 skip | `main.py:326-349` | 文件 pending→skip，`review_label='skip'`，`status='rejected'` |
| 人工标 suspicious/unlabeled | `main.py:371` | 只写 `review_label`，`status` 不动 |
| pending 容量满 | `pipeline.py:412-425` | **新图**直接 rejected（不是驱逐旧图） |
| `save_pending=false` | `pipeline.py:376` | 所有 cache 直接 rejected |

### 1.3 计数口径（`store.py:900-907`）

```sql
SELECT COUNT(*) FROM images WHERE sender_id = ? AND status = 'saved'
```

- 只数 `saved`，**不含 pending**，也不含 rejected；
- 包含人工从 pending 提升为 collect 的图（`update_review` 把它改成 saved）；
- 不区分来源（模型 collect / 历史 save / 冷启动 / 人工）；
- `sender_id=''` 时会把所有空 sender 的历史行算在一起（已知坑，见 §5）。

---

## 2. 死锁是怎么形成的（三种情形）

前提：`suspicious` 图片只有落成 `saved` 才会让 `n` 增长，而 pending 不计入 `n`。

| 情形 | 触发条件 | 结果 |
|---|---|---|
| **A. 直接丢弃** | `save_pending=false`，或 `n` 落在 3–4 | suspicious 图立刻 rejected，`n` 永不增长 |
| **B. 缓存堆积到封顶** | `save_pending=true` 且该发送者的图**全部**落在 band 内 | 全部进 pending，`n` 一直是 0；`max_pending_files`（默认 500）满后**新图**被 rejected |
| **C. 只有人工能解** | 没有人去后台审核 pending | pending 永远停在 pending，`n` 永远 0 |

也就是说：**只要发送者没有一张"模型很确定是 collect"的图，他就永远进不了 `saved`，
历史规则就永远停在"证据不足"分支。** 现有代码没有任何自动出路，只有人工审核这一条。

这就是你说的冷启动死循环，只是机制是「pending 不计入 + 没有重评/升级通道」，不是"被永久丢弃"
（在 B/C 情形下是"永久挂起"，直到缓存满后被拒绝）。

---

## 3. 重设计：证据三分 + 冷启动种子 + 待观察重评

### 3.1 三个概念（不改 5/3 判据）

```text
n_saved = COUNT(status='saved')     # 唯一参与 5/3 判定的计数（口径完全不变）
n_pending = COUNT(status='pending') # 只用于容量/观测，不参与判定
证据状态：
   不足   n_saved < cache_below(3)        → 待观察（pending），可被重评/兜底
   中     cache_below ≤ n_saved < save_at(5) → 历史表明 skip → rejected
   充足   n_saved ≥ save_at(5)            → save
```

要点：**"证据不足"和"证据表明 skip"分开处理**——不足=先挂着，中=明确拒绝，充足=收藏。
现在代码把它们混在 `decide_save` 的 cache/skip 两个返回值里，但 cache 之后的生命周期是缺失的。

### 3.2 冷启动兜底（让 n 能从 0 长起来）

四条互补机制，按优先级：

1. **人工审核**（已有）：后台把 pending 改成 collect → `saved` → `n+1`。
2. **冷启动额度**（新增，默认 1）：`n_saved == 0` 的发送者，第一次 band 触发且
   `p ≥ threshold`（band 上半区）时，直接 `saved`，并记 `decision='cold_start'`。
   同一发送者**最多一次**（用 `COUNT(decision='cold_start')` 判定），防止新号刷图刷出收藏。
3. **TTL 兜底**（新增，默认 72h）：pending 超过 `pending_ttl_hours` 仍未决时——
   `p ≥ threshold` → `saved`（reason `ttl_save`），否则 → `rejected`（reason `ttl_skip`）。
   `pending_ttl_hours=0` 关闭。
4. **重评（reeval）**（新增）：该发送者的 `n_saved` 发生变化时（新图被 saved、人工提升、
   冷启动放行、TTL 放行），立刻重扫他名下的 pending：
   `n_saved` 到 3–4 → 这批变 `rejected`；到 ≥5 → 变 `saved`。
   这保证早期挂起的图不会被"永久挂起"。

这样 `n` 的成长路径有三条（人工、冷启动、TTL），不再依赖"发送者恰好发一张自信图"。

### 3.3 pending 容量策略（避免新图被无脑拒绝）

现状：满了就拒绝**新图**（`pipeline.py:412`）。改为可配 `pending_evict`：

| 值 | 行为 |
|---|---|
| `lowest_score`（默认） | 淘汰 score 最低的旧 pending（→ rejected，reason `evicted`），新图入队 |
| `oldest` | 淘汰最旧的 |
| `reject_new` | 保持现状 |

`max_pending_files` 语义不变（容量上限），只是满了之后的取舍变了。

### 3.4 重评与并发的防重复

- 重评只处理 `status='pending'` 的行，处理完即离开 pending，天然不会重复处理；
- 文件移动与 DB 更新放在同一处，用**条件更新**抢锁：
  `UPDATE images SET status=?, ... WHERE id=? AND status='pending'`，
  `rowcount=0` 说明被别人（人工审核/另一个重评）拿走了，跳过；
- 所有 store 操作走已有的 `self._lock`，管线是单 worker 串行，人工审核来自 Flask 线程，
  两者靠条件更新互斥；
- 去重：pending 行已存在，重评不重新下载、不重新分类，`sha256` 不变，不会产生第二条记录。

---

## 4. 完整状态流转图（重设计后）

```text
                        ┌──────────────────────────┐
   新图 ───────────────►│ 视觉二分类 p=P(collect)   │
                        └────────────┬─────────────┘
                                     │
                  p ≥ t+band         │          p ≤ t−band
              ┌──────────────────────┴──────────────────────┐
              ▼                                             ▼
          ┌────────┐                                  ┌───────────┐
          │ saved  │                                  │ rejected  │
          └───┬────┘◄──────────────┐                  └───────────┘
              │                   │
              │        t−band < p < t+band  ──► 历史规则
              │                   │
              │            n_saved = COUNT(status='saved')
              │                   │
              │   n_saved<3       │    3≤n<5          n_saved≥5
              │        ▼          │       ▼                  ▼
              │   ┌──────────┐    │  ┌──────────┐      ┌────────┐
              │   │ pending  │    │  │ rejected │      │ saved  │──┐
              │   └────┬─────┘    │  └──────────┘      └────────┘  │
              │        │          └──────────────────────────────────┘
              │        │
              │        ├─ 冷启动：n_saved==0 且 p≥t 且未用额度 ──► saved (cold_start)
              │        ├─ TTL 到期：p≥t ──► saved (ttl_save)；p<t ──► rejected (ttl_skip)
              │        ├─ 重评（n_saved 变化）：3..4 ──► rejected；≥5 ──► saved
              │        ├─ 容量满：按 pending_evict 淘汰旧项
              │        └─ 人工：collect ──► saved；skip ──► rejected（文件同步移动）
              │
              ▼  （n_saved 增长后，触发该 sender 其余 pending 的重评）
```

### 4.1 三种情况一览

| 情况 | n_saved | 当前行为 | 重设计后 |
|---|---|---|---|
| **冷启动**（全新发送者） | 0 | 全部进 pending，永不升级 | 首次 band 且 `p≥t` → 放行 1 张（`cold_start`）；其余 pending 等 TTL/重评 |
| **历史不足** | 1–2 | 全部进 pending，永不升级 | 同上；一旦 `n_saved` 到 3，pending 批量转 rejected；到 5 批量转 saved |
| **历史中等** | 3–4 | rejected | rejected（`history_skip`），人工可推翻 |
| **历史充足** | ≥5 | saved | saved（`history_save`） |

---

## 5. 需要一并处理的边界

| 情况 | 现状问题 | 设计 |
|---|---|---|
| `sender_id` 为空/兜底 id | `COUNT WHERE sender_id=''` 把所有历史空行算在一起 → 可能直接 saved | `no_sender_action`（默认 `pending`），不参与 `n_saved` 统计；落 `decision='no_sender'` |
| 人工审核 pending → collect | 文件从 pending_dir 移到 save_dir，`n_saved+1` | 保持；同时**触发该 sender 的 pending 重评**（UI 上应提示"这次修改会影响同发送者其他待观察图"） |
| 人工审核 pending → skip | 文件移到 skip_dir，`status='rejected'` | 保持；不参与 `n_saved` |
| 同一个 sha 再次出现 | pipeline 已按 `seen` 去重 | 保持；重评不触发重新分类 |
| 视频多帧 | 多帧共用一次决策 | 保持；pending 存的是整段视频文件 + poster |
| `save_pending=false` | cache 直接 rejected，冷启动死锁最严重 | 若关闭 pending，则冷启动/TTL 机制自动失效；建议此时 `cold_start_saves` 至少为 1，或明确文档写"关闭 pending = 接受漏收" |

---

## 6. 人工标签：现状已满足你的 7 条要求（不需要加 `training_label`）

你列的规则与现有字段的对应关系：

| 你的要求 | 现有实现 | 结论 |
|---|---|---|
| 人工改 suspicious → collect / skip | `main.py:_apply_label` 写 `review_label`，并把文件移到 `save_dir` / `skip_dir`，同时 `status='saved'/'rejected'` | 已满足 |
| 人工标签直接作为训练监督 | `review_label ∈ {collect, skip}` 就是人工真值 | 已满足（导出时按它过滤，见 §6.1） |
| 保留原始模型预测 | `top_group` 只在入库时写一次，人工修改**从不覆盖**它 | 已满足 |
| 能区分人工修改 vs 模型自动 | `review_label` 非空 = 人工改过 | 已满足 |
| 未人工修改的 suspicious/pending 不得进训练 | 靠导出查询过滤（见 §6.1） | 需要约束导出脚本 |
| 单张与批量一致 | `api_label` 与 `api_batch_label` 都走 `_apply_label`（`main.py:383, 407`） | 已满足 |

> ⚠️ 你说"人工改 collect 后直接更新 `top_group=collect`"。**不建议真的覆盖 `top_group`**：
> 那样会丢掉模型原始预测（违背你第 4 条），要同时保留就必须新增 `model_label` 列——反而多了字段。
> 现有 `COALESCE(NULLIF(review_label,''), top_group)`（`store.py:717`、`main.py:602,639`）已经等价于
> "有效标签"，人工改完展示就是 collect/skip，且原预测还在 `top_group` 里。建议保持。

### 6.1 训练集导出规则（约束）

```sql
SELECT * FROM images
WHERE status IN ('saved', 'rejected')        -- 排除 pending
  AND review_label IN ('collect', 'skip')    -- 只取人工真值
  AND COALESCE(stored_path,'') <> ''
```

注意：不要复用界面上的 `COALESCE(review_label, top_group)` —— 那会把模型自动判的 collect
当成训练标签，正是你要禁止的。

---

## 7. 改动清单（实施时）

| 文件 | 改动 |
|---|---|
| `core/config.py` | 新增 `history_band`(0.05)、`history_save_at`/`history_cache_below`（兼容旧 `suspicious_*`）、`cold_start_saves`(1)、`pending_ttl_hours`(72)、`pending_evict`(`lowest_score`)、`no_sender_action`(`pending`)、`reeval_on_save`(true) |
| `core/store.py` | `decision` 列（`_ensure_columns` 已有迁移机制，取值见 §8）；`pending_by_sender()`、`pending_older_than()`、`promote_pending()`（条件更新 + 文件移动）、`count_saved_by_sender()` 增加空 sender 保护 |
| `core/pipeline.py` | `_decision` 用 band 规则；saved 后触发 `_reevaluate_sender`；pending 满时按 `pending_evict` 处理；`save_pending=false` 时走冷启动兜底 |
| `core/worker`（`pipeline._run`，`pipeline.py:97`） | 每 N 个 job 或每 N 分钟扫一次 TTL 超期的 pending（无需新线程） |
| `main.py` | 人工审核后同样触发重评（单张/批量已走同一函数，只需在 `_apply_label` 返回前调用） |
| `core/config.py` + `_conf_schema.json` | 新配置项要能在后台配置界面里露出来 |
| 文档 | 本文件 + 数据流更新 |

### 7.1 唯一的 schema 变化

新增 `images.decision TEXT`（NULL 允许），取值：

```text
model_collect / model_skip
history_pending / history_save / history_skip
cold_start / ttl_save / ttl_skip / evicted
no_sender / human_collect / human_skip / pending_expired
```

用途：审计与统计（区分"为什么收/不收"），也是冷启动额度、TTL、淘汰策略的判据来源。
若你不想加列，替代方案是用 `meta` 计数器 + `source` 字段拼字符串，但可查询性差很多。

---

## 8. 验收标准

1. **冷启动不饿死**：造一个只有 band 内图片的新发送者，连续发 10 张 →
   至少 1 张 `saved`（冷启动）；其余 pending 在 TTL 后按 `p` 分流，不会全部被拒。
2. **历史证据生效**：手工把某 sender 造到 `n_saved=3` → 他名下 pending 批量 rejected；
   造到 5 → 批量 saved。
3. **pending 计入口径不变**：`n_saved` 仍然只数 `status='saved'`；5/3 阈值语义不变。
4. **不重复处理**：重评与人工审核并发时，`UPDATE ... WHERE status='pending'` 只有一个生效，
   文件不会出现两条路径/两份。
5. **无 sender**：`sender_id=''` 不参与 `n_saved`，一律走 `no_sender_action`。
6. **训练标签**：导出查询只取 `review_label ∈ {collect, skip}` 且非 pending。

---

## 9. 待确认

1. 冷启动额度 `cold_start_saves=1` 是否合适？还是允许 2（更激进，漏收更少，误收更多）？
2. `pending_ttl_hours=72` 是否合适？插件是多群长期运行，还是短期活动用？
3. `pending_evict` 默认用 `lowest_score`（保新弃旧低分）还是 `oldest`（保新弃最旧）？
4. 是否接受新增 `images.decision` 列（用于审计与冷启动额度判定）？不接受的替代方案见 §7.1。

# Femboy Detector 收藏插件（V2）

使用 Hugging Face 模型 [`laiyoi/femboydetector`](https://huggingface.co/laiyoi/femboydetector) 的 **SigLIP-B/16 二分类 ONNX** 分类器（Letterbox 224 全图预处理），结合上下文决策引擎在 CPU 上收藏图片/短视频。

## 核心能力

- **两层解耦判别**：
  - **视觉层**：SigLIP-B/16 二分类（`skip / collect`）+ Letterbox 全图预处理（不裁切上下文字/UI 边框与全身构图）；
  - **上下文决策层**（`core/decision.py`）：
    - 二分类不确定带（`threshold ± history_band`）触发发送者原创历史策略（单调规则：`≥5 save` / `<5 pending`，新人 0 贡献带冷启动额度）；
    - **冷启动额度 + pending 容量淘汰 + TTL 兜底 + 收藏达标后自动将 pending 转正**；
    - **同批次（Burst）仅正向提拉**：同一合并转发或 60s 内连发有多张高分原创时拉一把局部图，绝不连坐封杀；
    - **实时 `SHA-256 + dHash` 感知去重 + 跨群且跨人疑似网图检测**（`image_events` 记录出现事件，严格要求不同发送者且不同群，绝不误标同人跨群自拍，也绝不因发梗图扣发送者信用）；
    - **四角平台水印检测（豁免底部手机相机水印）**：仅对进入收藏/不确定带的候选图触发，明确平台名（小红书/抖音/微博/快手等）直接 `skip`，角落 `@ID` 转 `pending`，底部手机相机条与品牌/EXIF 参数自动豁免。
- **多媒体支持**：群图片/短视频/闪照/合并聊天记录（含嵌套转发）与私聊；视频抽帧仅用于识别，原视频保存并生成海报缩略图。
- **自动转发与群控**：群聊黑白名单（`group_whitelist` / `group_blacklist`）；收藏后自动私聊转发（支持多 QQ / SnowLuma 路由记忆）。
- **Web 可视化审核与数据集闭环**（AstrBot 管理界面 → 插件 → 可视化视图）：
  - 卡片清晰区分「✓ 人工确认」与「模型预测」、展示「疑似网图（跨群且跨人）」与决策来源；
  - 快捷队列：待人工确认 / 已人工确认 / 错题（模型≠人工）/ 疑似网图 / 未打包进训练集 + 「最不确定优先 (0.5)」排序；
  - **一键下载指定发送者的全部收藏图片 ZIP**（排行榜每行 + 图片管理页）；
  - **增量数据集打包**：默认仅导出人工确认真值 + 仅上次打包后新增 + 排除疑似网图 + 批次记录（`export_batches`），附带标出错题难例的 `manifest.jsonl`。

## 模型自动更新

公共仓库 `laiyoi/femboydetector` 自动下载到插件数据目录 `models/femboydetector/`，并按 `model_update_interval_sec` 自动检查热更新（先下载至 `.staging` 临时目录，校验 `schema_version` 与试跑推理通过后再原子替换，异常时静默保留本地旧权重）；管理员也可执行 `/imgfilter model update` 手动拉取。

## 部署

- **Python 依赖**：`onnxruntime`、`numpy`、`Pillow`、`aiohttp`、`huggingface_hub`（可选 `rapidocr-onnxruntime` 启用四角平台水印检测，不装则自动跳过）；
- **系统依赖**：`ffmpeg`（短视频抽帧与海报缩略图生成，宿主机或 Docker 容器需可调用 `ffmpeg`）。

更新源码执行仓库根目录 `./install.sh` 后重启 AstrBot 或重载插件。

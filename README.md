# AstrBot Img Curator

一个本地运行的 AstrBot 图片/视频收藏插件（V2：SigLIP-B/16 二分类 + 上下文决策引擎 + Web 数据集迭代闭环），以及完全独立的 PyTorch 训练目录。

## 目录

```text
astrbot_plugin_img_curator/
  astrbot_plugin_img_curator/ # 插件本体：安装到 AstrBot 只需要这层
  training/                   # Windows + CUDA 训练、视觉去重、评估、ONNX 导出
TODO.md                       # 当前进度与下一步待办
install.sh                    # 只复制插件源码到 ~/astrbot/data/plugins
pyproject.toml                # 本地开发环境（uv），不含 torch
```

插件运行时依赖：
- **Python 依赖**：`onnxruntime`、`numpy`、`Pillow`、`aiohttp`、`huggingface_hub`（不需要 PyTorch/CUDA）；可选安装 `rapidocr-onnxruntime` 启用四角平台水印检测（缺省自动无痛降级）；
- **系统依赖**：`ffmpeg`（用于短视频抽帧与海报缩略图生成；容器或宿主机需在 `PATH` 中可用）。

## 插件安装与更新

```bash
./install.sh
```

默认复制到 `~/astrbot/data/plugins/astrbot_plugin_img_curator`（可用 `ASTRBOT_DATA_DIR` 覆盖），只复制内层插件源码，不会带上 `training/`。复制后重启 AstrBot 或重载插件即可。

## 模型与发布

- 公开模型仓库：https://huggingface.co/laiyoi/femboydetector
- 当前线上版本：**v2.2.0**（`vit_base_patch16_siglip_224` 二分类 `skip / collect` + Letterbox 224 全图预处理 + 绿画笔注意力引导 + 2× FN 惩罚，FP32 ONNX）
- 实验记录与选型依据见 [`astrbot_plugin_img_curator/training/MODEL_V2_BENCHMARK_AND_PLAN.md`](astrbot_plugin_img_curator/training/MODEL_V2_BENCHMARK_AND_PLAN.md)
- 发布/更新模型：

```powershell
cd astrbot_plugin_img_curator
python training\publish_hf.py           # 生成清洗发布目录 + 上传 + 远程校验
python training\publish_hf.py --dry-run # 仅本地生成，不上传
```

## 数据与隐私

`dataset/`、`dataset_clean/`、`dataset_bench/`、`dataset_prod_raw/`、`dedupe_work/`、`runs/`、模型权重和 `apikey` 均已加入 `.gitignore`，不会提交到仓库。

# Drama-3 GGUF LoRA Trainer

[English](README.md) | [日本語](README.ja.md) | **中文**

独立的 PyTorch LoRA 训练工具，可直接基于量化后的 **GGUF** 模型文件对 **Drama-3（35B-A3B Qwen3.5-MoE + Codebook-MTP 音频解码器）** 进行 LoRA 微调，无需 FP16/BF16 Hugging Face 权重，且绝不修改原始 `.gguf` 基础模型。

> **平台要求：仅支持 Windows (x64) + NVIDIA GPU (CUDA)**
>
> 本工具仅针对 **Windows x64 + NVIDIA GPU** 环境设计与测试。尽管预处理桥接程序（`drama3-train-bridge.exe`）默认使用 `Vulkan0`，但核心 PyTorch LoRA 训练循环（`train_lora.py`）必须依赖 **NVIDIA CUDA（通过 `uv sync` 安装的 `pytorch-cu128`）**。**不支持** Linux、macOS、AMD/Intel GPU 或纯 CPU 训练。

---

## 规格概述

### 1. 目标模型架构
Drama-3 GGUF 模型在单个 `.gguf` 容器中包含三个子系统：

| 组件 | 结构 | 存储精度 | 作用 |
| --- | --- | --- | --- |
| **Backbone** (`blk.0..39`) | 40 层混合 Qwen3.5-MoE（30 层 Gated DeltaNet + 10 层 Full-Attention，256 个路由专家 / 每 token 激活 top-8，每层 1 个共享专家） | 路由专家：`Q4_K`；Attention / GDN / 共享专家 / `output` 头：`Q8_0` | 预测语义 Codebook-0 token 及 EOS（通过 `output.weight` 输出 `4097` 类） |
| **Audio Decoder** (`ad.shared.0..3`, `ad.layer.0..8`) | 13 层 Codebook-MTP Transformer（4 层共享层 + 9 层残差码本层） | `Q8_0` / `F32` | 基于主干隐藏状态预测残差声学码本 `1..9` |
| **Audio Codec** | 10 码本神经音频编解码器（`21.5 Hz` 帧率，`44.1 kHz` 波形） | 内置于 GGUF | 在数据集准备阶段将训练 WAV 编码为离散码本帧 |

### 2. 混合分层（Split-Layer）训练设计
以 FP16/BF16 训练 35B MoE 模型的全部 40 层需要 70 GB 以上显存。本工具采用 **分层混合管线**，使主干后半段与音频解码器的联合 LoRA 训练可在消费级 NVIDIA GPU（如 RTX 4090 / RTX 5090，24–32 GB 显存）上以 **约 7–10 GB 显存** 运行：

1. **一次性前缀缓存（`drama3-train-bridge.exe prepare-batch`）**
   - 使用 GGUF 内置编解码器对清单中的全部 WAV 进行编码，构建精确的提示词与语义/残差音频帧矩阵，在单次模型加载中运行冻结主干前缀层 `blk.0 .. blk.(split_layer - 1)`，并将 `frames` 与分离的 `h_prefix`（`[T, 2048]`）按内容 SHA-256 键缓存为 `.safetensors` 文件。
2. **主干后缀 + 音频解码器联合 LoRA 训练（PyTorch CUDA）**
   - 直接从基础 GGUF 加载主干后缀层 `blk.split_layer .. blk.39`（默认 `split_layer = 32`，即最后 8 层）、`output_norm`、`4097` 类语义+EOS `output` 头以及全部 13 层音频解码器。
   - **重计算型 Q4_K MoE Autograd**：路由专家在 GPU 上保持压缩的 `Q4_K`（`uint8` 块）格式，在前向与反向传播中按活跃专家组即时反量化并执行批量 `torch.bmm`，在 `split_layer = 32`（`bf16`）下将峰值显存控制在 **约 7 GB**。LoRA 参数（`lora_A` / `lora_B`）始终以 `float32` 主权重保存，避免 `bf16` 精度下小步长更新被舍入归零。
   - **损失函数**：仅在 Assistant 音频与 EOS 位置计算联合交叉熵损失：
     - `semantic_loss`：`4097` 类（Codebook-0 + EOS）下一 token 交叉熵损失，用于适配说话人身份、韵律、语速与停顿/结束行为。
     - `codebook_loss`：13 层音频解码器残差声学码本 `1..9` 的平均交叉熵损失，用于适配音色与声学细节。
   - **优化策略**：带线性预热和余弦衰减（衰减至峰值学习率的 `10%`）的 `AdamW`、梯度累积、梯度裁剪、确定性轮次打乱、定期检查点保存、验证集追踪（`best_adapter`），以及训练结束后的严格重载一致性校验。

### 3. LoRA 目标模块（`drama3-gguf-lora-v2`）
每个 LoRA 模块均与 GGUF 张量名称 **一对一** 映射：

- `backbone_attn`（`split_layer..39` 层）：
  - Full-Attention 层：`blk.<L>.attn_q`, `blk.<L>.attn_gate`, `blk.<L>.attn_k`, `blk.<L>.attn_v`, `blk.<L>.attn_output`
  - Gated DeltaNet 层：`blk.<L>.ssm_in_qkv`, `blk.<L>.ssm_in_z`, `blk.<L>.ssm_out`
- `backbone_shared_mlp`（`split_layer..39` 层）：
  - `blk.<L>.ffn_gate_shexp`, `blk.<L>.ffn_up_shexp`, `blk.<L>.ffn_down_shexp`
- `tower_attn`（全部 13 层音频解码器）：
  - `ad.shared.<0..3>.(attn_q|attn_gate|attn_k|attn_v|attn_output)`
  - `ad.layer.<0..8>.(attn_q|attn_gate|attn_k|attn_v|attn_output)`
- `tower_mlp`（全部 13 层音频解码器）：
  - `ad.shared.<0..3>.(eh_proj|ffn_gate|ffn_up|ffn_down)`
  - `ad.layer.<0..8>.(eh_proj|ffn_gate|ffn_up|ffn_down)`

在 `split_layer = 32`、`rank = 16` 时，共注入 **169 个 LoRA 模块（约 1520 万可训练参数）**。

### 4. 输出适配器格式
保存于 `<output_dir>/final_adapter/`（以及 `best_adapter/`、`checkpoint-<step>/`）：

- `adapter_model.safetensors`：张量命名为 `<gguf_tensor_name>.lora_A`（`[r, in]`）与 `<gguf_tensor_name>.lora_B`（`[out, r]`）。
- `adapter_meta.json`：包含架构版本（`drama3-gguf-lora-v2`）、`rank`、`alpha`、`dropout`、`split_layer`、`target_tensors` 及严格的完整文件 `base_gguf_sha256` 校验信息。

训练完成的适配器可通过以下任一方式使用：
- 由支持 `drama3-gguf-lora-v2` 的 `speech.cpp` 运行时在推理时动态加载（`SPEECH_DRAMA3_LORA=<adapter_dir>`）；
- 通过 `train_lora.py merge` 合并生成全新的独立 `.gguf` 文件（仅对适配的 `Q8_0` 张量重新量化，绝不修改原始基础 `.gguf`）。

---

## 环境要求

- **操作系统**：Windows 10 / 11 (x64)
- **GPU**：支持 CUDA 12.8+ 驱动的 NVIDIA GPU（推荐：`split_layer=32` 需 24–32 GB 显存；12–16 GB 显存可设置 `backbone_suffix_layers: 0` / `4` 与 `bridge_experts_on_cpu: true`）
- **系统内存**：建议 32 GB 及以上（建议 64 GB 及以上以获得更快的 GGUF 缓存速度）
- **Python 包管理器**：[`uv`](https://docs.astral.sh/uv/)（Python 3.11 或 3.12）
- **所需运行时与桥接程序（`speech.exe` / `drama3-train-bridge.exe`）**：
  - 位于配套的 `speech.cpp` 分支仓库：https://github.com/forestsource/speech.cpp-for-dram3-trainner
- **基础 GGUF 模型（需另行下载）**：
  - Drama-3 GGUF 模型文件（`.gguf`）。

### 已测试的基础模型与来源链接

- **已测试 GGUF 模型（`Q4_K`）**：[`Drama-35B-A3B-Japanese-v3-Q4_K.gguf`](https://huggingface.co/StudioYebisu-ship-it/Drama-3-Japanese-speech-cpp-gguf/resolve/cca4c0d8cfab67a2bccbb634d52e544199ac5108/Drama-35B-A3B-Japanese-v3-Q4_K.gguf)
  - GGUF 仓库：https://huggingface.co/StudioYebisu-ship-it/Drama-3-Japanese-speech-cpp-gguf
- **上游基础模型**：https://huggingface.co/Aratako/Drama-3-Japanese (`tree/e3762febfc794eaa1d08ee9931215365f92968a8`)

---

## 安装（`uv sync`）

```powershell
# 安装全部依赖（包含 CUDA 12.8 版 PyTorch）
uv sync

# 可选：包含用于运行内置单元测试的 pytest
uv sync --extra dev
```

验证 Windows + NVIDIA CUDA 环境是否正常识别：

```powershell
uv run python train_lora.py check
# 可选：同时检查 Drama-3 GGUF 模型元数据
uv run python train_lora.py check --gguf ./models/drama3.gguf
```

---

## 数据集清单格式

创建 UTF-8 编码的 JSONL 文件（参考 `manifest.example.jsonl`），每行一个 JSON 对象：

```json
{"id": "sample_0001", "audio": "./data/wavs/sample_0001.wav", "text": "Hello, this is the first sample utterance for training.", "speaker": "0"}
{"id": "sample_0002", "audio": "./data/wavs/sample_0002.wav", "text": "Here is a second sample utterance with natural pacing.", "speaker": "0"}
```

- `audio`：`.wav` 文件路径（相对路径按清单文件所在目录解析）。
- `text`：对应文本。若未以 `<|speaker:N|>` 开头，训练器会自动在开头补全 `<|speaker:<speaker>|>`。
- `speaker`：数字说话人槽位（默认 `"0"`）。
- `id`：可选的唯一语段标识符。

---

## 使用方法

### 1. 通过 YAML 配置文件训练
将 `config.example.yaml` 复制为 `config.yaml`，修改其中的路径（`gguf_model_path`、`bridge_exe_path`、`train_manifest`、`output_dir`）后运行：

```powershell
uv run python train_lora.py train --config ./config.yaml
```

### 2. 直接通过命令行参数训练

```powershell
uv run python train_lora.py train `
  --gguf ./models/drama3.gguf `
  --bridge-exe ./bin/drama3-train-bridge.exe `
  --bridge-device Vulkan0 `
  --train-manifest ./data/train.jsonl `
  --val-manifest ./data/val.jsonl `
  --output-dir ./loras/my_lora `
  --backbone-suffix-layers 8 `
  --rank 16 `
  --alpha 32 `
  --lr 4e-5 `
  --max-steps 1000
```

从已有检查点继续训练：

```powershell
uv run python train_lora.py train --config ./config.yaml --resume-from ./loras/my_lora/checkpoint-400
```

### 3. 将 LoRA 合并为新的独立 GGUF 文件（可选）

```powershell
uv run python train_lora.py merge `
  --base-gguf ./models/drama3.gguf `
  --adapter ./loras/my_lora/final_adapter `
  --output-gguf ./loras/my_lora/merged.gguf
```

原始 `.gguf` 文件以只读方式打开，绝不会被覆盖。

### 4. 加载训练好的 LoRA 进行推理（`infer_lora.py`）

可使用支持 `drama3-gguf-lora-v2` 的 `speech.exe` 直接进行推理（默认使用 `Vulkan0`，若使用 CUDA 编译版本也支持 `--device CUDA0`）：

```powershell
uv run python infer_lora.py `
  --gguf ./models/drama3.gguf `
  --adapter ./loras/my_lora/final_adapter `
  --speech-exe ./bin/speech.exe `
  --text "こんにちは。学習したLoRAのテスト音声です。" `
  --output ./out_lora.wav
```

省略 `--adapter` 即使用基础模型进行推理。

---

## 桌面端 GUI（Tauri v2）

本仓库在 `gui/` 目录提供了基于 **Tauri v2 + React + TypeScript** 的桌面工作站界面（支持英文 / 日文切换），集成以下功能：
- **推理（Studio）**：LoRA 语音合成、波形播放器、Base 与 LoRA 的 A/B 对比试听与历史记录
- **训练（Train）**：可视化参数配置、实时 Loss 曲线、流式日志、适配器管理与一键 GGUF 合并
- **数据集（Dataset）**：静音切分、去头尾静音、44.1 kHz 重采样、RMS/峰值归一化、`faster-whisper` 自动转写、内置试听、在线编辑文本、重复泄漏检查与 Train/Val JSONL 导出
- **环境设置（Setup）**：本地路径配置与一键硬件/模型环境检测

前置要求：Windows 10/11、**Node.js 20+**、**Rust（MSVC 工具链）**

从仓库根目录一键启动：

```powershell
# 双击 start.bat（首次自动从 GitHub Releases 下载 speech.exe / drama3-train-bridge.exe 到 .\bin\，构建并启动 Release 版 GUI）:
.\start.ps1
# 仅构建/重新构建 Release 版 GUI（或双击 build.bat）:
.\build.bat
# 开发热重载模式:
.\start.ps1 -Dev
```

也可直接通过命令行运行预处理与 `faster-whisper` 转写（`dataset_prep.py`）：

```powershell
uv run python dataset_prep.py pipeline --input ./raw_audio --output-dir ./data/my_speaker --language ja --whisper-model large-v3-turbo
```

---

## 音频对比样例（应用 LoRA 前 vs 应用 LoRA 后）

以下对比样例均基于各开源数据集中的 **45 条训练语段 + 5 条验证语段（约 5–6 分钟）**，使用 `split_layer=32`（8 层主干 + 13 层音频解码器）、`rank=16`、`alpha=32`、`dropout=0.05`、`lr=4e-5`、`max_steps=2000` 训练得到，并在两条未见过的日语测试句上以 `--voice none`、`seed=42` 合成。

| 数据集 / 说话人 | 应用 LoRA 前 (Base) | 应用 LoRA 后 (Step 1000) | 应用 LoRA 后 (Step 2000) | 说话人相似度 (Base -> 1000 / 2000) | ASR CER (Base -> 1000 / 2000) |
| --- | --- | --- | --- | :---: | :---: |
| **Tsukuyomi-chan**（女性，动漫声线） | [Prompt 1](samples/base_sent1.wav) / [Prompt 2](samples/base_sent2.wav) | [Prompt 1](samples/tsukuyomi_step1000_sent1.wav) / [Prompt 2](samples/tsukuyomi_step1000_sent2.wav) | [Prompt 1](samples/tsukuyomi_step2000_sent1.wav) / [Prompt 2](samples/tsukuyomi_step2000_sent2.wav) | `0.242` -> **`0.850`** / **`0.848`** | `0.00%` -> **`0.00%`** / **`0.00%`** |
| **JVNV `F1`**（女性，情感表达） | [Prompt 1](samples/base_sent1.wav) / [Prompt 2](samples/base_sent2.wav) | [Prompt 1](samples/jvnv_f1_step1000_sent1.wav) / [Prompt 2](samples/jvnv_f1_step1000_sent2.wav) | [Prompt 1](samples/jvnv_f1_step2000_sent1.wav) / [Prompt 2](samples/jvnv_f1_step2000_sent2.wav) | `0.129` -> **`0.709`** / **`0.772`** | `0.00%` -> **`0.00%`** / **`0.00%`** |
| **JVNV `M1`**（男性，情感表达） | [Prompt 1](samples/base_sent1.wav) / [Prompt 2](samples/base_sent2.wav) | [Prompt 1](samples/jvnv_m1_step1000_sent1.wav) / [Prompt 2](samples/jvnv_m1_step1000_sent2.wav) | [Prompt 1](samples/jvnv_m1_step2000_sent1.wav) / [Prompt 2](samples/jvnv_m1_step2000_sent2.wav) | `0.139` -> **`0.840`** / **`0.822`** | `0.00%` -> **`0.00%`** / **`0.00%`** |

*说话人相似度采用 SpeechBrain ECAPA-TDNN 与各目标说话人参考质心的余弦相似度评测；CER 采用 Qwen3-ASR-1.7B 日语字符错误率评测。*

---

## 输出目录结构

```text
loras/my_lora/
├── final_adapter/
│   ├── adapter_model.safetensors
│   └── adapter_meta.json
├── best_adapter/          # 指定 val_manifest 时生成
├── checkpoint-200/        # 定期检查点
├── metrics.jsonl          # 按日志间隔记录的 loss、梯度范数、LR 与 val_loss
└── run_summary.json       # 最终训练报告（含 reload_verified 标志）
```

---

## 运行单元测试

```powershell
uv run pytest -q
```

---

## 故障排查

- **`NVIDIA CUDA GPU not detected`**：请确认 `uv sync` 安装了 `cu128` 版本的 PyTorch，且 NVIDIA 驱动支持 CUDA 12.8+（可运行 `uv run python train_lora.py check` 检查）。
- **桥接程序 DLL 错误（`exit 3221225781` / `0xC0000135`）**：若使用启用 CUDA 编译的 `drama3-train-bridge.exe`，请确保 `CUDA_PATH` 指向已安装的 CUDA Toolkit 以便找到 `bin\x64` 运行时 DLL。
- **特征缓存阶段显存不足**：请在配置中设置 `model.bridge_experts_on_cpu: true`。
- **PyTorch 训练阶段显存不足**：请减小 `lora.backbone_suffix_layers`（如从 `8` 降至 `4` 或 `0`），或减小 `data.max_seq_len`。

---

## 致谢与许可证

**Built with Fish Audio**

### 上游模型与 Drama-3 许可证
本仓库仅包含独立训练脚本，**不**重新分发 Drama-3 模型权重。基于 Drama-3 / Drama-3-Japanese 模型训练的 LoRA 适配器以及生成的音频样例均受上游 **Fish Audio Community License Agreement v1.0** 约束：

- **Fish Audio Drama 3 (`fishaudio/drama-3`)**：https://huggingface.co/fishaudio/drama-3 — [Fish Audio Community License Agreement v1.0](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE)
- **Drama-3-Japanese (`Aratako/Drama-3-Japanese`)**：https://huggingface.co/Aratako/Drama-3-Japanese — [Fish Audio Community License Agreement v1.0](https://huggingface.co/Aratako/Drama-3-Japanese/blob/main/LICENSE)
- **Drama-3-Japanese GGUF (`StudioYebisu-ship-it/Drama-3-Japanese-speech-cpp-gguf`)**：https://huggingface.co/StudioYebisu-ship-it/Drama-3-Japanese-speech-cpp-gguf — [Fish Audio Community License Agreement v1.0](https://huggingface.co/StudioYebisu-ship-it/Drama-3-Japanese-speech-cpp-gguf/blob/main/LICENSE)

### 运行时与桥接工具
- **`speech.cpp-for-dram3-trainner`**（支持 Drama-3 LoRA 与 `drama3-train-bridge` 的分支）：https://github.com/forestsource/speech.cpp-for-dram3-trainner (MIT License)
- **上游 `speech.cpp`**：https://github.com/nyosegawa/speech.cpp (MIT License)

### 对比样例数据集
- **Tsukuyomi-chan Corpus Vol. 1**（CV: Rei Yumesaki）：https://tyc.rei-yumesaki.net/material/corpus/ （免费角色语音语料库，遵循官方使用条款）
- **JVNV 情感语音语料库**（`asahi417/jvnv-emotional-speech-corpus`，说话人 `F1` 与 `M1`）：https://huggingface.co/datasets/asahi417/jvnv-emotional-speech-corpus (CC BY-SA 4.0)

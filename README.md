# Drama-3 GGUF LoRA Trainer

**English** | [日本語](README.ja.md) | [中文](README.zh.md)

Standalone PyTorch LoRA training tool for **Drama-3 (35B-A3B Qwen3.5-MoE + Codebook-MTP Audio Decoder)** directly from a quantized **GGUF** model file — without needing FP16/BF16 Hugging Face checkpoints and without ever modifying the base `.gguf` file.

> **Platform Requirement: Windows (x64) + NVIDIA GPU (CUDA) ONLY**
>
> This tool is designed and tested exclusively for **Windows x64 with an NVIDIA GPU**. Although the `drama3-train-bridge.exe` preprocessing step defaults to `Vulkan0`, the core PyTorch LoRA training loop (`train_lora.py`) requires **NVIDIA CUDA (`pytorch-cu128` via `uv sync`)**. Linux, macOS, AMD/Intel GPUs, and CPU-only training are **not supported**.

---

## Specification Overview

### 1. Target Model Architecture
Drama-3 GGUF models consist of three subsystems inside a single `.gguf` container:

| Component | Structure | Stored Precision | Role |
| --- | --- | --- | --- |
| **Backbone** (`blk.0..39`) | 40-layer hybrid Qwen3.5-MoE (30 Gated DeltaNet + 10 Full-Attention layers, 256 routed experts, top-8 active per token, 1 shared expert per layer) | Routed experts: `Q4_K`; attention / GDN / shared expert / `output` head: `Q8_0` | Predicts semantic codebook-0 tokens and EOS (`4097` classes via `output.weight`) |
| **Audio Decoder** (`ad.shared.0..3`, `ad.layer.0..8`) | 13-layer Codebook-MTP transformer (4 shared layers + 9 per-codebook residual layers) | `Q8_0` / `F32` | Predicts residual acoustic codebooks `1..9` conditioned on backbone hidden states |
| **Audio Codec** | 10-codebook neural audio codec (`21.5 Hz` frame rate, `44.1 kHz` waveform) | Embedded in GGUF | Encodes training WAVs to discrete codec frames during dataset preparation |

### 2. Hybrid Split-Layer Training Design
Training all 40 layers of a 35B MoE model in FP16/BF16 requires >70 GB VRAM. This tool uses a **split-layer hybrid pipeline** so joint backbone + audio-decoder LoRA training fits in **~7–10 GB VRAM** on consumer NVIDIA GPUs (e.g., RTX 4090 / RTX 5090, 24–32 GB VRAM):

1. **One-Time Prefix Caching (`drama3-train-bridge.exe prepare-batch`)**
   - Encodes every WAV in the manifest with the exact GGUF codec, builds the exact prompt + semantic/residual audio frame matrix, runs frozen backbone prefix layers `blk.0 .. blk.(split_layer - 1)` in a single model load, and caches `frames` + detached `h_prefix` (`[T, 2048]`, `float16`) as `.safetensors` files keyed by content SHA-256.
2. **Joint Suffix Backbone + Audio Decoder LoRA Training (PyTorch CUDA)**
   - Loads backbone suffix layers `blk.split_layer .. blk.39` (default `split_layer = 32`, i.e., the last 8 layers), `output_norm`, the `4097`-row semantic+EOS `output` head, and all 13 audio decoder layers directly from the base GGUF.
   - **Rematerializing Q4_K MoE Autograd**: Routed experts remain packed in `Q4_K` on GPU (`uint8` blocks) and are dequantized on the fly per active expert group during forward and backward using batched `torch.bmm`, keeping peak VRAM around **~7 GB** at `split_layer = 32` (`bf16`).
   - **Loss Formulation**: Joint cross-entropy strictly on assistant audio/EOS positions:
     - `semantic_loss`: next-token CE over the `4097`-class semantic codebook-0 + EOS head (`output.weight`), adapting speaker identity, prosody, pacing, and stopping behavior.
     - `codebook_loss`: mean CE across residual acoustic codebooks `1..9` from the 13-layer audio decoder, adapting acoustic timbre and fine detail.
   - **Optimization**: `AdamW` with linear warmup, cosine learning-rate decay (down to `10%` of peak LR), gradient accumulation, gradient clipping, deterministic epoch shuffling, periodic checkpoints, validation tracking (`best_adapter`), and automatic post-training strict reload verification.

### 3. LoRA Target Modules (`drama3-gguf-lora-v2`)
Every LoRA module maps **1-to-1** to an exact GGUF tensor name:

- `backbone_attn` (layers `split_layer..39`):
  - Full-Attention layers: `blk.<L>.attn_q`, `blk.<L>.attn_gate`, `blk.<L>.attn_k`, `blk.<L>.attn_v`, `blk.<L>.attn_output`
  - Gated DeltaNet layers: `blk.<L>.ssm_in_qkv`, `blk.<L>.ssm_in_z`, `blk.<L>.ssm_out`
- `backbone_shared_mlp` (layers `split_layer..39`):
  - `blk.<L>.ffn_gate_shexp`, `blk.<L>.ffn_up_shexp`, `blk.<L>.ffn_down_shexp`
- `tower_attn` (all 13 audio decoder layers):
  - `ad.shared.<0..3>.(attn_q|attn_gate|attn_k|attn_v|attn_output)`
  - `ad.layer.<0..8>.(attn_q|attn_gate|attn_k|attn_v|attn_output)`
- `tower_mlp` (all 13 audio decoder layers):
  - `ad.shared.<0..3>.(eh_proj|ffn_gate|ffn_up|ffn_down)`
  - `ad.layer.<0..8>.(eh_proj|ffn_gate|ffn_up|ffn_down)`

At `split_layer = 32` and `rank = 16`, this injects **169 LoRA modules (~15.2M trainable parameters)**.

### 4. Output Adapter Format
Saved under `<output_dir>/final_adapter/` (and `best_adapter/`, `checkpoint-<step>/`):

- `adapter_model.safetensors`: tensors stored as `<gguf_tensor_name>.lora_A` (`[r, in]`) and `<gguf_tensor_name>.lora_B` (`[out, r]`).
- `adapter_meta.json`: schema version (`drama3-gguf-lora-v2`), `rank`, `alpha`, `dropout`, `split_layer`, `target_tensors`, and strict full-file `base_gguf_sha256` identity metadata.

Trained adapters can either be:
- Loaded dynamically at inference time by a `drama3-gguf-lora-v2`-compatible `speech.cpp` runtime (`SPEECH_DRAMA3_LORA=<adapter_dir>`), or
- Merged losslessly into a new `.gguf` file via `train_lora.py merge` (re-quantizing only the adapted `Q8_0` tensors; the original base `.gguf` is never modified).

---

## Requirements

- **OS**: Windows 10 / 11 (x64)
- **GPU**: NVIDIA GPU with CUDA 12.8+ compatible driver (recommended: 24–32 GB VRAM for `split_layer=32`, or 12–16 GB VRAM with `backbone_suffix_layers: 0` / `4` and `bridge_experts_on_cpu: true`)
- **System RAM**: 32 GB+ recommended (64 GB+ for fast GGUF caching)
- **Python package manager**: [`uv`](https://docs.astral.sh/uv/) (Python 3.11 or 3.12)
- **Required runtime & bridge binaries (`speech.exe` / `drama3-train-bridge.exe`)**:
  - Built from our companion `speech.cpp` fork: https://github.com/forestsource/speech.cpp-for-dram3-trainner
- **Base GGUF model (downloaded separately)**:
  - A Drama-3 GGUF model file (`.gguf`).

### Tested Base Model & Source Links

- **Tested GGUF Model (`Q4_K`)**: [`Drama-35B-A3B-Japanese-v3-Q4_K.gguf`](https://huggingface.co/StudioYebisu-ship-it/Drama-3-Japanese-speech-cpp-gguf/resolve/cca4c0d8cfab67a2bccbb634d52e544199ac5108/Drama-35B-A3B-Japanese-v3-Q4_K.gguf)
  - GGUF Repository: https://huggingface.co/StudioYebisu-ship-it/Drama-3-Japanese-speech-cpp-gguf
- **Upstream Base Model**: https://huggingface.co/Aratako/Drama-3-Japanese (`tree/e3762febfc794eaa1d08ee9931215365f92968a8`)

---

## Installation (`uv sync`)

```powershell
# Install all dependencies (including CUDA 12.8 PyTorch wheels)
uv sync

# Optional: include pytest for running the built-in unit tests
uv sync --extra dev
```

Verify that Windows + NVIDIA CUDA are detected properly:

```powershell
uv run python train_lora.py check
# Optional: also inspect a Drama-3 GGUF file
uv run python train_lora.py check --gguf ./models/drama3.gguf
```

---

## Dataset Manifest Format

Create a UTF-8 JSONL file (see `manifest.example.jsonl`) with one JSON object per line:

```json
{"id": "sample_0001", "audio": "./data/wavs/sample_0001.wav", "text": "Hello, this is the first sample utterance for training.", "speaker": "0"}
{"id": "sample_0002", "audio": "./data/wavs/sample_0002.wav", "text": "Here is a second sample utterance with natural pacing.", "speaker": "0"}
```

- `audio`: Path to a `.wav` file (relative paths are resolved relative to the manifest directory).
- `text`: Transcript text. If it does not already begin with `<|speaker:N|>`, the trainer prepends `<|speaker:<speaker>|>` automatically.
- `speaker`: Numeric speaker slot string (default `"0"`).
- `id`: Optional unique utterance identifier.

---

## Usage

### 1. Train from a YAML Configuration File
Copy `config.example.yaml` to `config.yaml`, update the paths (`gguf_model_path`, `bridge_exe_path`, `train_manifest`, `output_dir`), and run:

```powershell
uv run python train_lora.py train --config ./config.yaml
```

### 2. Train Directly via CLI Flags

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

To resume from an existing checkpoint:

```powershell
uv run python train_lora.py train --config ./config.yaml --resume-from ./loras/my_lora/checkpoint-400
```

### 3. Merge LoRA into a New Standalone GGUF File (Optional)

```powershell
uv run python train_lora.py merge `
  --base-gguf ./models/drama3.gguf `
  --adapter ./loras/my_lora/final_adapter `
  --output-gguf ./loras/my_lora/merged.gguf
```

The base `.gguf` file is opened read-only and never overwritten.

### 4. Run Inference with a Trained LoRA (`infer_lora.py`)

Requires a `drama3-gguf-lora-v2`-compatible `speech.exe` binary (`Vulkan0` is used by default; `--device CUDA0` is also supported on CUDA builds):

```powershell
uv run python infer_lora.py `
  --gguf ./models/drama3.gguf `
  --adapter ./loras/my_lora/final_adapter `
  --speech-exe ./bin/speech.exe `
  --text "Hello, this is a test of the trained LoRA voice." `
  --output ./out_lora.wav
```

Omit `--adapter` to synthesize with the base model.

---

## Desktop GUI (Tauri v2)

An optional desktop workstation GUI (`gui/`, built with **Tauri v2 + React + TypeScript**) is included for visual **Inference (with Base vs. LoRA A/B waveform auditioning)**, **LoRA Training (live loss chart, streaming logs, adapter manager & GGUF merge)**, **Dataset Building & Preprocessing (silence splitting, RMS/peak normalization, 44.1 kHz resampling, `faster-whisper` transcription, inline playback, transcript editing, leakage check, Train/Val JSONL export)**, and **Environment Setup** (with EN / JA language toggle).

Prerequisites: **Node.js 20+** and **Rust (MSVC toolchain)** on Windows 10/11.

Quick launch from the repository root:

```powershell
# Double-click start.bat (auto-downloads speech.exe / drama3-train-bridge.exe into .\bin\ on first run, builds Release GUI if needed, and launches):
.\start.ps1
# Build/rebuild Release GUI only (or double-click build.bat):
.\build.bat
# Developer hot-reload mode:
.\start.ps1 -Dev
```

You can also run the TTS dataset preprocessor directly from the CLI (`dataset_prep.py`):

```powershell
uv run python dataset_prep.py pipeline --input ./raw_audio --output-dir ./data/my_speaker --language ja --whisper-model large-v3-turbo
```

---

## Audio Comparison Samples (Before vs. After LoRA)

All comparison samples below were trained on **45 training utterances + 5 validation utterances (~5–6 min)** per open dataset using `split_layer=32` (8 backbone layers + 13 audio decoder layers), `rank=16`, `alpha=32`, `dropout=0.05`, `lr=4e-5`, `max_steps=2000`, and synthesized on two unseen Japanese prompts with `--voice none` and `seed=42`.

| Dataset / Speaker | Before LoRA (Base) | After LoRA (Step 1000) | After LoRA (Step 2000) | Speaker Sim (Base -> 1000 / 2000) | ASR CER (Base -> 1000 / 2000) |
| --- | --- | --- | --- | :---: | :---: |
| **Tsukuyomi-chan** (Female, Anime) | [Prompt 1](samples/base_sent1.wav) / [Prompt 2](samples/base_sent2.wav) | [Prompt 1](samples/tsukuyomi_step1000_sent1.wav) / [Prompt 2](samples/tsukuyomi_step1000_sent2.wav) | [Prompt 1](samples/tsukuyomi_step2000_sent1.wav) / [Prompt 2](samples/tsukuyomi_step2000_sent2.wav) | `0.242` -> **`0.850`** / **`0.848`** | `0.00%` -> **`0.00%`** / **`0.00%`** |
| **JVNV `F1`** (Female, Expressive) | [Prompt 1](samples/base_sent1.wav) / [Prompt 2](samples/base_sent2.wav) | [Prompt 1](samples/jvnv_f1_step1000_sent1.wav) / [Prompt 2](samples/jvnv_f1_step1000_sent2.wav) | [Prompt 1](samples/jvnv_f1_step2000_sent1.wav) / [Prompt 2](samples/jvnv_f1_step2000_sent2.wav) | `0.129` -> **`0.709`** / **`0.772`** | `0.00%` -> **`0.00%`** / **`0.00%`** |
| **JVNV `M1`** (Male, Expressive) | [Prompt 1](samples/base_sent1.wav) / [Prompt 2](samples/base_sent2.wav) | [Prompt 1](samples/jvnv_m1_step1000_sent1.wav) / [Prompt 2](samples/jvnv_m1_step1000_sent2.wav) | [Prompt 1](samples/jvnv_m1_step2000_sent1.wav) / [Prompt 2](samples/jvnv_m1_step2000_sent2.wav) | `0.139` -> **`0.840`** / **`0.822`** | `0.00%` -> **`0.00%`** / **`0.00%`** |

*Metrics measured with SpeechBrain ECAPA-TDNN cosine similarity against each target speaker's reference centroid and Qwen3-ASR-1.7B Japanese Character Error Rate (CER).*

---

## Output Directory Layout

```text
loras/my_lora/
├── final_adapter/
│   ├── adapter_model.safetensors
│   └── adapter_meta.json
├── best_adapter/          # Created when val_manifest is provided
├── checkpoint-200/        # Periodic checkpoints
├── metrics.jsonl          # Per-log-interval loss, grad norm, LR, and val loss
└── run_summary.json       # Final training report (including reload_verified flag)
```

---

## Running Unit Tests

```powershell
uv run pytest -q
```

---

## Troubleshooting

- **`NVIDIA CUDA GPU not detected`**: Ensure `uv sync` installed the `cu128` PyTorch wheel and that your NVIDIA driver supports CUDA 12.8+. Run `uv run python train_lora.py check` to inspect detected versions.
- **Bridge DLL error (`exit 3221225781` / `0xC0000135`)**: If `drama3-train-bridge.exe` was compiled with CUDA enabled, ensure `CUDA_PATH` points to your installed CUDA Toolkit so its `bin\x64` runtime DLLs are discoverable.
- **Out of VRAM during feature caching**: Set `model.bridge_experts_on_cpu: true` in your config.
- **Out of VRAM during PyTorch training**: Reduce `lora.backbone_suffix_layers` (e.g., from `8` to `4` or `0`) or reduce `data.max_seq_len`.

---

## Credits & Licenses

**Built with Fish Audio**

### Upstream Models & Drama-3 License
This repository contains standalone training scripts only and does **not** redistribute Drama-3 model weights. Any LoRA adapters trained on, or audio samples synthesized from, Drama-3 / Drama-3-Japanese models are subject to the upstream **Fish Audio Community License Agreement v1.0**:

- **Fish Audio Drama 3 (`fishaudio/drama-3`)**: https://huggingface.co/fishaudio/drama-3 — [Fish Audio Community License Agreement v1.0](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE)
- **Drama-3-Japanese (`Aratako/Drama-3-Japanese`)**: https://huggingface.co/Aratako/Drama-3-Japanese — [Fish Audio Community License Agreement v1.0](https://huggingface.co/Aratako/Drama-3-Japanese/blob/main/LICENSE)
- **Drama-3-Japanese GGUF (`StudioYebisu-ship-it/Drama-3-Japanese-speech-cpp-gguf`)**: https://huggingface.co/StudioYebisu-ship-it/Drama-3-Japanese-speech-cpp-gguf — [Fish Audio Community License Agreement v1.0](https://huggingface.co/StudioYebisu-ship-it/Drama-3-Japanese-speech-cpp-gguf/blob/main/LICENSE)

### Runtime & Bridge
- **`speech.cpp-for-dram3-trainner`** (companion fork with Drama-3 LoRA & `drama3-train-bridge`): https://github.com/forestsource/speech.cpp-for-dram3-trainner (MIT License)
- **Upstream `speech.cpp`**: https://github.com/nyosegawa/speech.cpp (MIT License)

### Comparison Sample Datasets
- **Tsukuyomi-chan Corpus Vol. 1** (CV: Rei Yumesaki): https://tyc.rei-yumesaki.net/material/corpus/ (Free character voice corpus; used under the official Tsukuyomi-chan terms).
- **JVNV Emotional Speech Corpus** (`asahi417/jvnv-emotional-speech-corpus`, speakers `F1` and `M1`): https://huggingface.co/datasets/asahi417/jvnv-emotional-speech-corpus (CC BY-SA 4.0).

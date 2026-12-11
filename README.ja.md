# Drama-3 GGUF LoRA Trainer

[English](README.md) | **日本語** | [中文](README.zh.md)

量子化済みの **GGUF** モデルファイルから直接 **Drama-3（35B-A3B Qwen3.5-MoE + Codebook-MTP Audio Decoder）** の LoRA 学習を行える、単体動作の PyTorch 学習ツールです。FP16/BF16 の Hugging Face チェックポイントは不要で、元の `.gguf` ファイルを改変することもありません。

> **動作環境: Windows (x64) + NVIDIA GPU (CUDA) 専用**
>
> 本ツールは **Windows x64 + NVIDIA GPU** 環境専用として設計・検証されています。前処理ブリッジ（`drama3-train-bridge.exe`）は既定で `Vulkan0` を使用しますが、LoRA 学習本体（`train_lora.py`）は **NVIDIA CUDA（`uv sync` で導入される `pytorch-cu128`）** が必須です。Linux・macOS・AMD/Intel GPU・CPU のみの環境は**非対応**です。

---

## 仕様概要

### 1. 対象モデルアーキテクチャ
Drama-3 の GGUF モデルは単一の `.gguf` コンテナ内に 3 つのサブシステムを格納しています。

| コンポーネント | 構造 | 格納精度 | 役割 |
| --- | --- | --- | --- |
| **Backbone** (`blk.0..39`) | 40 層ハイブリッド Qwen3.5-MoE（Gated DeltaNet 30 層 + Full-Attention 10 層、256 routed experts / top-8 活性、各層 shared expert 1 基） | Routed experts: `Q4_K` / Attention・GDN・Shared expert・`output` head: `Q8_0` | セマンティック Codebook-0 トークンおよび EOS（`output.weight` による `4097` クラス）を予測 |
| **Audio Decoder** (`ad.shared.0..3`, `ad.layer.0..8`) | 13 層 Codebook-MTP Transformer（共有 4 層 + 残差コードブック別 9 層） | `Q8_0` / `F32` | バックボーン隠れ状態から残差音響コードブック `1..9` を予測 |
| **Audio Codec** | 10 コードブック神経音声コーデック（`21.5 Hz` フレームレート、`44.1 kHz` 波形） | GGUF 内蔵 | データセット準備時に学習用 WAV を離散コーデックフレームへ変換 |

### 2. ハイブリッド分割層（Split-Layer）学習設計
35B MoE モデルの全 40 層を FP16/BF16 で学習すると 70 GB 超の VRAM が必要になります。本ツールは **分割層ハイブリッド方式** を採用し、コンシューマー向け NVIDIA GPU（RTX 4090 / RTX 5090 などの 24–32 GB VRAM）上で **約 7–10 GB VRAM** に収まるバックボーン＋Audio Decoder 同時 LoRA 学習を実現しています。

1. **初回のみのプレフィックスキャッシュ（`drama3-train-bridge.exe prepare-batch`）**
   - マニフェスト内の全 WAV を GGUF 内蔵コーデックで符号化し、正確なプロンプト＋セマンティック／残差音声フレーム行列を構築。凍結バックボーン前半 `blk.0 .. blk.(split_layer - 1)` を 1 回のモデル読み込みで一括実行し、`frames` と切り離した `h_prefix`（`[T, 2048]`）をコンテンツ SHA-256 キー付き `.safetensors` としてキャッシュします。
2. **後半バックボーン＋Audio Decoder 同時 LoRA 学習（PyTorch CUDA）**
   - ベース GGUF からバックボーン後半 `blk.split_layer .. blk.39`（既定 `split_layer = 32` ＝ 末尾 8 層）、`output_norm`、`4097` クラス `output` ヘッド、および Audio Decoder 全 13 層を直接ロードします。
   - **再計算型 Q4_K MoE Autograd**: Routed experts は GPU 上で `Q4_K`（`uint8` ブロック）のまま保持し、順伝播・逆伝播の双方で活性エキスパート群ごとに動的逆量子化＋バッチ `torch.bmm` を行うことで、`split_layer = 32`（`bf16`）時のピーク VRAM を **約 7 GB** に抑えます。LoRA 重み（`lora_A` / `lora_B`）は `bf16` の丸め落ちを防ぐため常に `float32` マスター精度で保持します。
   - **損失設計**: Assistant 側の音声／EOS 位置のみを厳密にマスクした同時交差エントロピー損失:
     - `semantic_loss`: `4097` クラス（Codebook-0 + EOS）の次トークン CE 損失（話者性・韻律・話速・終了挙動を適応）。
     - `codebook_loss`: 13 層 Audio Decoder による残差コードブック `1..9` の平均 CE 損失（声質・音響ディテールを適応）。
   - **最適化**: 線形ウォームアップ＋コサイン減衰（ピーク LR の 10% まで）付き `AdamW`、勾配累積、勾配クリッピング、決定論的エポックシャッフル、定期チェックポイント保存、検証損失トラッキング（`best_adapter`）、学習後の厳密リロード一致検証を自動実行します。

### 3. LoRA 対象モジュール（`drama3-gguf-lora-v2`）
各 LoRA モジュールは GGUF 内のテンソル名と **1 対 1** に対応します。

- `backbone_attn`（`split_layer..39` 層）:
  - Full-Attention 層: `blk.<L>.attn_q`, `blk.<L>.attn_gate`, `blk.<L>.attn_k`, `blk.<L>.attn_v`, `blk.<L>.attn_output`
  - Gated DeltaNet 層: `blk.<L>.ssm_in_qkv`, `blk.<L>.ssm_in_z`, `blk.<L>.ssm_out`
- `backbone_shared_mlp`（`split_layer..39` 層）:
  - `blk.<L>.ffn_gate_shexp`, `blk.<L>.ffn_up_shexp`, `blk.<L>.ffn_down_shexp`
- `tower_attn`（Audio Decoder 全 13 層）:
  - `ad.shared.<0..3>.(attn_q|attn_gate|attn_k|attn_v|attn_output)`
  - `ad.layer.<0..8>.(attn_q|attn_gate|attn_k|attn_v|attn_output)`
- `tower_mlp`（Audio Decoder 全 13 層）:
  - `ad.shared.<0..3>.(eh_proj|ffn_gate|ffn_up|ffn_down)`
  - `ad.layer.<0..8>.(eh_proj|ffn_gate|ffn_up|ffn_down)`

`split_layer = 32`・`rank = 16` の場合、**169 モジュール（約 1,520 万学習パラメータ）** が注入されます。

### 4. 出力アダプタ形式
`<output_dir>/final_adapter/`（および `best_adapter/`、`checkpoint-<step>/`）に保存されます。

- `adapter_model.safetensors`: `<gguf_tensor_name>.lora_A`（`[r, in]`）および `<gguf_tensor_name>.lora_B`（`[out, r]`）
- `adapter_meta.json`: スキーマバージョン（`drama3-gguf-lora-v2`）、`rank`、`alpha`、`dropout`、`split_layer`、`target_tensors`、および厳密なフルファイル `base_gguf_sha256` 識別情報

学習済みアダプタは以下のいずれかで使用できます。
- `drama3-gguf-lora-v2` 対応 `speech.cpp` ランタイムで推論時に動的読み込み（`SPEECH_DRAMA3_LORA=<adapter_dir>`）
- `train_lora.py merge` により新規 `.gguf` ファイルへマージ（対象 `Q8_0` テンソルのみ再量子化。元の `.gguf` は一切変更しません）

---

## 動作要件

- **OS**: Windows 10 / 11 (x64)
- **GPU**: CUDA 12.8+ 対応ドライバを導入した NVIDIA GPU（推奨: `split_layer=32` で 24–32 GB VRAM。12–16 GB VRAM の場合は `backbone_suffix_layers: 0` / `4` と `bridge_experts_on_cpu: true` を設定）
- **システム RAM**: 32 GB 以上推奨（高速キャッシュには 64 GB 以上推奨）
- **Python パッケージ管理**: [`uv`](https://docs.astral.sh/uv/)（Python 3.11 または 3.12）
- **必要なランタイム／ブリッジ実行ファイル（`speech.exe` / `drama3-train-bridge.exe`）**:
  - 対応フォーク版 `speech.cpp` リポジトリ（`https://github.com/forestsource/speech.cpp-for-dram3-trainner`）に含まれています。
- **ベース GGUF モデル（別途ダウンロード）**:
  - Drama-3 の GGUF モデルファイル（`.gguf`）

### 検証済みベースモデル・元リンク

- **検証済み GGUF モデル（`Q4_K`）**: [`Drama-35B-A3B-Japanese-v3-Q4_K.gguf`](https://huggingface.co/StudioYebisu-ship-it/Drama-3-Japanese-speech-cpp-gguf/resolve/cca4c0d8cfab67a2bccbb634d52e544199ac5108/Drama-35B-A3B-Japanese-v3-Q4_K.gguf)
  - GGUF リポジトリ: https://huggingface.co/StudioYebisu-ship-it/Drama-3-Japanese-speech-cpp-gguf
- **元モデル（Upstream Base Model）**: https://huggingface.co/Aratako/Drama-3-Japanese (`tree/e3762febfc794eaa1d08ee9931215365f92968a8`)

---

## インストール（`uv sync`）

```powershell
# 依存パッケージ一式（CUDA 12.8 版 PyTorch を含む）をインストール
uv sync

# 任意: ユニットテスト実行用の pytest を含める場合
uv sync --extra dev
```

Windows + NVIDIA CUDA が正しく認識されているか確認します。

```powershell
uv run python train_lora.py check
# 任意: Drama-3 GGUF ファイルのメタデータも併せて検査
uv run python train_lora.py check --gguf ./models/drama3.gguf
```

---

## データセットマニフェスト形式

UTF-8 の JSONL ファイル（`manifest.example.jsonl` 参照）を 1 行 1 JSON オブジェクトで作成します。

```json
{"id": "sample_0001", "audio": "./data/wavs/sample_0001.wav", "text": "Hello, this is the first sample utterance for training.", "speaker": "0"}
{"id": "sample_0002", "audio": "./data/wavs/sample_0002.wav", "text": "Here is a second sample utterance with natural pacing.", "speaker": "0"}
```

- `audio`: `.wav` ファイルのパス（相対パスはマニフェスト配置ディレクトリ基準で解決）
- `text`: 書き起こしテキスト（先頭に `<|speaker:N|>` が無い場合は自動で `<|speaker:<speaker>|>` を付与）
- `speaker`: 数値話者スロット（既定 `"0"`）
- `id`: 任意の一意な発話 ID

---

## 使い方

### 1. YAML 設定ファイルから学習
`config.example.yaml` を `config.yaml` にコピーし、パス（`gguf_model_path`、`bridge_exe_path`、`train_manifest`、`output_dir`）を環境に合わせて書き換えて実行します。

```powershell
uv run python train_lora.py train --config ./config.yaml
```

### 2. CLI フラグから直接学習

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

チェックポイントから再開する場合:

```powershell
uv run python train_lora.py train --config ./config.yaml --resume-from ./loras/my_lora/checkpoint-400
```

### 3. 学習済み LoRA を新規 GGUF ファイルへマージ（任意）

```powershell
uv run python train_lora.py merge `
  --base-gguf ./models/drama3.gguf `
  --adapter ./loras/my_lora/final_adapter `
  --output-gguf ./loras/my_lora/merged.gguf
```

元の `.gguf` ファイルは読み取り専用で開かれ、上書きされることはありません。

### 4. 学習済み LoRA を適用して推論する（`infer_lora.py`）

`drama3-gguf-lora-v2` 対応の `speech.exe` を使ってそのまま推論できます（既定は `Vulkan0`、CUDA ビルドでは `--device CUDA0` も利用可能）。

```powershell
uv run python infer_lora.py `
  --gguf ./models/drama3.gguf `
  --adapter ./loras/my_lora/final_adapter `
  --speech-exe ./bin/speech.exe `
  --text "こんにちは。学習したLoRAのテスト音声です。" `
  --output ./out_lora.wav
```

`--adapter` を省略すると LoRA なしのベースモデルで推論します。

---

## デスクトップ GUI（Tauri v2）

**推論（波形プレイヤー & Base vs LoRA の A/B 比較試聴）**、**LoRA 学習（リアルタイム Loss グラフ・ストリーミングログ・アダプタ管理 & GGUF マージ）**、**データセット作成・前処理（無音分割・前後無音カット・44.1 kHz リサンプル・RMS/ピーク正規化・`faster-whisper` 文字起こし・試聴・書き起こし編集・リーク検査・Train/Val JSONL 出力）**、**環境設定** をまとめて操作できる Tauri v2 製デスクトップ GUI（`gui/`・日英切替対応）を同梱しています。

必要環境: Windows 10/11、**Node.js 20+**、**Rust（MSVC ツールチェーン）**

ルート直下のランチャーから起動できます：

```powershell
# start.bat をダブルクリック（初回に .\bin\ へ speech.exe / drama3-train-bridge.exe を GitHub Releases から自動取得し、Release 版 GUI を起動）:
.\start.ps1
# Release 版 GUI のビルド／再ビルドのみ行う（build.bat ダブルクリックでも可）:
.\build.bat
# 開発用ホットリロード起動:
.\start.ps1 -Dev
```

前処理＋`faster-whisper` 文字起こしは CLI（`dataset_prep.py`）単体でも実行できます：

```powershell
uv run python dataset_prep.py pipeline --input ./raw_audio --output-dir ./data/my_speaker --language ja --whisper-model large-v3-turbo
```

---

## 音声比較サンプル（LoRA 適用前 vs 適用後）

以下の比較サンプルは、各オープンデータセットから **学習 45 発話＋検証 5 発話（計 5–6 分）** を用いて `split_layer=32`（バックボーン 8 層＋Audio Decoder 13 層）・`rank=16`・`alpha=32`・`dropout=0.05`・`lr=4e-5`・`max_steps=2000` で学習し、未学習の日本語 2 文を `--voice none`・`seed=42` で合成した結果です。

| データセット / 話者 | LoRA 適用前 (Base) | LoRA 適用後 (Step 1000) | LoRA 適用後 (Step 2000) | 話者類似度 (Base -> 1000 / 2000) | ASR CER (Base -> 1000 / 2000) |
| --- | --- | --- | --- | :---: | :---: |
| **つくよみちゃん**（女性・アニメ調） | [Prompt 1](samples/base_sent1.wav) / [Prompt 2](samples/base_sent2.wav) | [Prompt 1](samples/tsukuyomi_step1000_sent1.wav) / [Prompt 2](samples/tsukuyomi_step1000_sent2.wav) | [Prompt 1](samples/tsukuyomi_step2000_sent1.wav) / [Prompt 2](samples/tsukuyomi_step2000_sent2.wav) | `0.242` -> **`0.850`** / **`0.848`** | `0.00%` -> **`0.00%`** / **`0.00%`** |
| **JVNV `F1`**（女性・感情表現） | [Prompt 1](samples/base_sent1.wav) / [Prompt 2](samples/base_sent2.wav) | [Prompt 1](samples/jvnv_f1_step1000_sent1.wav) / [Prompt 2](samples/jvnv_f1_step1000_sent2.wav) | [Prompt 1](samples/jvnv_f1_step2000_sent1.wav) / [Prompt 2](samples/jvnv_f1_step2000_sent2.wav) | `0.129` -> **`0.709`** / **`0.772`** | `0.00%` -> **`0.00%`** / **`0.00%`** |
| **JVNV `M1`**（男性・感情表現） | [Prompt 1](samples/base_sent1.wav) / [Prompt 2](samples/base_sent2.wav) | [Prompt 1](samples/jvnv_m1_step1000_sent1.wav) / [Prompt 2](samples/jvnv_m1_step1000_sent2.wav) | [Prompt 1](samples/jvnv_m1_step2000_sent1.wav) / [Prompt 2](samples/jvnv_m1_step2000_sent2.wav) | `0.139` -> **`0.840`** / **`0.822`** | `0.00%` -> **`0.00%`** / **`0.00%`** |

*話者類似度は SpeechBrain ECAPA-TDNN による各話者参照セントロイドとのコサイン類似度、CER は Qwen3-ASR-1.7B による日本語文字誤り率です。*

---

## 出力ディレクトリ構成

```text
loras/my_lora/
├── final_adapter/
│   ├── adapter_model.safetensors
│   └── adapter_meta.json
├── best_adapter/          # val_manifest 指定時に生成
├── checkpoint-200/        # 定期チェックポイント
├── metrics.jsonl          # ログ間隔ごとの loss・勾配ノルム・LR・val_loss
└── run_summary.json       # 最終サマリー（reload_verified フラグ含む）
```

---

## ユニットテスト実行

```powershell
uv run pytest -q
```

---

## トラブルシューティング

- **`NVIDIA CUDA GPU not detected`**: `uv sync` で `cu128` 版 PyTorch が導入されているか、および NVIDIA ドライバが CUDA 12.8+ に対応しているかを確認してください（`uv run python train_lora.py check` で確認可能）。
- **ブリッジ DLL エラー（`exit 3221225781` / `0xC0000135`）**: CUDA 有効ビルドの `drama3-train-bridge.exe` を使う場合は、`CUDA_PATH` がインストール済み CUDA Toolkit を指しているか確認してください。
- **特徴キャッシュ時の VRAM 不足**: 設定ファイルで `model.bridge_experts_on_cpu: true` を指定してください。
- **PyTorch 学習時の VRAM 不足**: `lora.backbone_suffix_layers` を減らす（例: `8` -> `4` または `0`）か、`data.max_seq_len` を小さくしてください。

---

## クレジット・ライセンス

**Built with Fish Audio**

### 元モデルおよび Drama-3 ライセンス
本リポジトリは単体学習スクリプトのみを含み、Drama-3 のモデル重みは再配布しません。Drama-3 / Drama-3-Japanese モデル上で学習した LoRA アダプタや生成音声サンプルには、本家の **Fish Audio Community License Agreement v1.0** が適用されます。

- **Fish Audio Drama 3 (`fishaudio/drama-3`)**: https://huggingface.co/fishaudio/drama-3 — [Fish Audio Community License Agreement v1.0](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE)
- **Drama-3-Japanese (`Aratako/Drama-3-Japanese`)**: https://huggingface.co/Aratako/Drama-3-Japanese — [Fish Audio Community License Agreement v1.0](https://huggingface.co/Aratako/Drama-3-Japanese/blob/main/LICENSE)
- **Drama-3-Japanese GGUF (`StudioYebisu-ship-it/Drama-3-Japanese-speech-cpp-gguf`)**: https://huggingface.co/StudioYebisu-ship-it/Drama-3-Japanese-speech-cpp-gguf — [Fish Audio Community License Agreement v1.0](https://huggingface.co/StudioYebisu-ship-it/Drama-3-Japanese-speech-cpp-gguf/blob/main/LICENSE)

### ランタイム・ブリッジ
- **`speech.cpp-for-dram3-trainner`**（Drama-3 LoRA・`drama3-train-bridge` 対応フォーク）: https://github.com/forestsource/speech.cpp-for-dram3-trainner (MIT License)
- **本家 `speech.cpp`**: https://github.com/nyosegawa/speech.cpp (MIT License)

### 比較サンプル用データセット
- **つくよみちゃんコーパス Vol.1**（CV: 夢前黎）: https://tyc.rei-yumesaki.net/material/corpus/ （フリー素材キャラクター音声コーパス。つくよみちゃん公式利用規約に基づき使用）
- **JVNV 感情音声コーパス**（`asahi417/jvnv-emotional-speech-corpus`、話者 `F1`・`M1`）: https://huggingface.co/datasets/asahi417/jvnv-emotional-speech-corpus (CC BY-SA 4.0)

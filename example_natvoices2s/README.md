# NatVoiceS2S: Speech-to-Speech Training

This directory contains scripts and configuration for training a speech-to-speech model on the NatVoiceS2S dataset.

## Setup Requirements

Before running training, ensure the following setup is completed on the **login node** (compute nodes cannot access the internet):

### 1. Install Dependencies

All packages install to `~/.local/` which persists across sessions inside the singularity container.

```bash
# Install slamkit and core dependencies
singularity exec -B /work/u3937558:/work/u3937558 \
  /work/u3937558/slamkit/pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "cd /work/u3937558/slamkit && pip install -e ."

# Install additional required packages
singularity exec -B /work/u3937558:/work/u3937558 \
  /work/u3937558/slamkit/pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  pip install onnxruntime openai-whisper wandb
```

### 2. SSL Certificate

The singularity container lacks proper SSL certificates. Download `cacert.pem` once:

```bash
wget https://curl.se/ca/cacert.pem -O /work/u3937558/slamkit/cacert.pem
```

### 3. Create Cache Directory

```bash
mkdir -p /work/u3937558/.cache
```

### 4. Pre-download HuggingFace Models

Compute nodes on NCHC cannot access HuggingFace. Download models on the login node first:

```bash
singularity exec \
  --env SSL_CERT_FILE=/workspace/cacert.pem \
  -B /work/u3937558:/work/u3937558 \
  -B /work/u3937558/slamkit:/workspace \
  -B /work/u3937558/.cache:/tmp/cache \
  /work/u3937558/slamkit/pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "export HF_HOME=/tmp/cache/huggingface && \
    python -c \"
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM, WhisperModel, WhisperProcessor
print('Downloading Qwen/Qwen3-0.6B...')
AutoConfig.from_pretrained('Qwen/Qwen3-0.6B', trust_remote_code=True)
AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B', trust_remote_code=True)
AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-0.6B', trust_remote_code=True)
print('Downloading openai/whisper-tiny...')
WhisperProcessor.from_pretrained('openai/whisper-tiny')
WhisperModel.from_pretrained('openai/whisper-tiny')
print('All models downloaded!')
\""
```

## Overview

**Task:** Multi-turn speech conversation modeling
- **Input:** Context audio turns (Whisper embeddings) + user audio input
- **Output:** Text response + WavTokenizer speech tokens

**Training Format:**
```
<|im_start|>model
Audio: [whisper_embeddings]
{context_text}<|im_end|>
<|im_start|>user
Audio: [whisper_embeddings]
{user_text}<|im_end|>
<|im_start|>assistant
<text>{response_text}</text>
<speech><W123><W456>...</speech><|im_end|>
```

## Data

- **Training data:** `/work/u3937558/NatVoiceS2S-Bench/natvoices2s_dataset-train.jsonl` (70,586 samples)
- **Evaluation data:** `/work/u3937558/NatVoiceS2S-Bench/natvoices2s_dataset-bench.jsonl`
- **Audio files:** `/work/u3937558/s2s_data/NaturalVoices/.../podcasts_flac/MSP-PODCAST_XXXX.flac`
- **WavTokenizer tokens:** `/work/u3937558/auv-codec/outputs/MSP-PODCAST_XXXX.pt` (pre-extracted)

## Vocabulary Configuration

- **Base vocabulary:** 151,669 tokens (Qwen/Qwen3-0.6B tokenizer)
- **Modality tokens:** 4 tokens (`<text>`, `</text>`, `<speech>`, `</speech>`)
- **WavTokenizer tokens:** 4,096 tokens (`<W0>` to `<W4095>`)
- **Total vocabulary:** 155,769 tokens

## Training

### Quick Start (16 GPUs, 2 nodes)

```bash
sbatch run_train.sh
```

### Manual Training

```bash
singularity exec --nv \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -B /work/u3937558:/work/u3937558 \
  -B /work/u3937558/slamkit:/workspace \
  -B /work/u3937558/.cache:/tmp/cache \
  /work/u3937558/slamkit/pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "export HF_HOME=/tmp/cache/huggingface && \
    cd /workspace && \
    torchrun --nproc_per_node=2 --master_port=29500 \
    cli/train_speech2speech.py \
      training_args.output_dir='example_natvoices2s/checkpoints/v0.1' \
      training_args.num_train_epochs=1"
```

### Single GPU Debug Run

```bash
singularity exec --nv \
  -B /work/u3937558:/work/u3937558 \
  -B /work/u3937558/slamkit:/workspace \
  /work/u3937558/slamkit/pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "cd /workspace && \
    python cli/train_speech2speech.py \
      training_args.output_dir='example_natvoices2s/checkpoints/debug' \
      data.streaming=false \
      +training_args.max_steps=100 \
      training_args.logging_steps=5"
```

## Inference

Run inference on a single sample from the dataset using `cli/infer_speech2speech.py`. This loads a trained checkpoint, generates a text + speech response, and decodes WavTokenizer codes to audio.

### Quick Start

```bash
srun --partition dev --gpus-per-node 1 --account MST115022 -N 1 -n 1 \
  singularity exec --nv -B /work/u3937558:/work/u3937558 \
  /work/u3937558/slamkit/pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "export HF_HOME=/work/u3937558/.cache/huggingface && \
    export HF_HUB_OFFLINE=1 && export TRANSFORMERS_OFFLINE=1 && \
    unset SSL_CERT_FILE && \
    cd /work/u3937558/slamkit && \
    python cli/infer_speech2speech.py --config-name=infer_speech2speech_v04a"
```

### Configuration

The inference config is at `config/infer_speech2speech_v04a.yaml`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `model.checkpoint_path` | `example_natvoices2s/checkpoints/v0.4a_.../checkpoint-3800` | Trained model checkpoint |
| `data.bench_path` | v0.4a bench JSONL | Dataset to sample from |
| `data.sample_index` | 0 | Which sample to run inference on |
| `data.max_context_turns` | 3 | Max dialogue context turns |
| `inference.max_new_tokens` | 500 | Max generated tokens |
| `inference.do_sample` | true | Use sampling (false = greedy) |
| `inference.temperature` | 0.8 | Sampling temperature |
| `inference.top_p` | 0.9 | Nucleus sampling threshold |
| `output_dir` | `./generated_s2s_v04a/` | Output directory |

### Running on Different Samples

```bash
# Run on a specific sample from the bench set
python cli/infer_speech2speech.py --config-name=infer_speech2speech_v04a data.sample_index=42

# Run on a sample from the training set
python cli/infer_speech2speech.py --config-name=infer_speech2speech_v04a \
  data.bench_path=/work/u3937558/NatVoiceS2S-Bench/natvoices2s_dataset_v0.4a-train.jsonl \
  data.sample_index=290846

# Greedy decoding
python cli/infer_speech2speech.py --config-name=infer_speech2speech_v04a inference.do_sample=false
```

### Output Files

For each sample, the script saves the following to `output_dir`:

| File | Description |
|------|-------------|
| `sample_N.txt` | Ground truth vs generated text |
| `sample_N.wav` | Generated speech audio (24kHz, decoded from WavTokenizer) |
| `sample_N_codes.pt` | Raw WavTokenizer discrete codes |
| `sample_N_context_K_ROLE.wav` | Context turn K audio (for debugging) |
| `sample_N_user_input.wav` | User input audio |
| `sample_N_ground_truth.wav` | Ground truth response audio |

## Model Architecture

```
Audio Input → Frozen Whisper Encoder → Downsample (5x) → Trainable Projector → LM Embeddings
                                                                                    ↓
Text Input → LM Embeddings ─────────────────────────────────────────────────────────→ Language Model
                                                                                    ↓
                                                            Output: Text + WavTokenizer Speech Tokens
```

**Components:**
- **Whisper Encoder:** Frozen (openai/whisper-tiny)
- **Audio Projector:** Trainable 2-layer MLP (2560 → 2048 → 1024)
- **Language Model:** Qwen/Qwen3-0.6B with extended vocabulary
- **Frozen:** Base text vocabulary embeddings (via gradient hooks)
- **Trainable:** Modality tokens + WavTokenizer tokens + Audio projector + LM parameters

## Hyperparameters

| Parameter | Value |
|-----------|-------|
| Batch size (per device) | 2 |
| Gradient accumulation | 8 |
| Effective batch size | 256 (16 GPUs) |
| Learning rate | 2e-5 |
| Scheduler | cosine |
| Warmup ratio | 0.1 |
| Max sequence length | 4096 |
| Max context turns | 3 |
| Precision | bfloat16 |
| Gradient checkpointing | enabled |

## Files

| File | Description |
|------|-------------|
| `run_train.sh` | SLURM training script (16 GPUs across 2 nodes, torchrun) |
| `checkpoints/` | Model checkpoints |
| `logs/` | Training logs |

## Key Implementation Files

| File | Description |
|------|-------------|
| `slamkit/model/speech2speech_lm.py` | Model with Whisper encoder + extended LM |
| `slamkit/data/speech2speech_collator.py` | Multi-turn audio data collator |
| `cli/train_speech2speech.py` | Training script |
| `config/train_speech2speech.yaml` | Main config |
| `config/training_args/speech2speech_training_args.yaml` | Training hyperparameters |

## Notes

- **WavTokenizer frame rate:** 40Hz (token_index = seconds * 40)
- **Whisper frame rate:** 50Hz → 10Hz after downsampling (downsample_k=5)
- **Audio caching:** WavTokenizer tokens are cached by podcast_id for efficiency
- **Failed audio:** 22 podcasts have corrupted FLAC files (listed in `/work/u3937558/auv-codec/outputs/failed.json`)

## Future Work: Data Loading Performance

### Problem

Training speed is bottlenecked by `dataloader_num_workers=0`. The current `Speech2SpeechDataCollator` performs GPU operations inside the collator function:

1. **Whisper encoder forward pass** (`model.extract_whisper_embeddings()`) — runs on GPU
2. **Embedding table lookups** (`model.get_input_embeddings()`) — runs on GPU
3. **Audio file I/O** (`torchaudio.load()`) — CPU-bound

Because PyTorch dataloader workers are separate processes that cannot access the main process's GPU memory, `num_workers` must be 0. This means all audio loading, Whisper encoding, and embedding lookups happen sequentially in the main training process, leaving GPUs idle during data preparation.

### Proposed Fix: Decouple CPU and GPU Work in the Collator

Refactor the collator to only return CPU tensors (raw audio waveforms + token IDs), and move GPU operations into the model's `forward()` method:

**Step 1: Collator returns CPU-only data**
- Load audio segments from disk (CPU) — this is the part that benefits from `num_workers > 0`
- Load WavTokenizer `.pt` tokens (CPU)
- Return: raw audio waveforms, sample rates, token ID sequences, label sequences

**Step 2: Model `forward()` handles GPU operations**
- Run Whisper encoder on batched audio waveforms
- Look up embeddings for token IDs via `get_input_embeddings()`
- Concatenate Whisper embeddings + token embeddings into `inputs_embeds`
- Compute loss

**Step 3: Enable parallel data loading**
- Set `dataloader_num_workers=4` (or 8) for parallel audio I/O
- Set `dataloader_pin_memory=true` for faster CPU→GPU transfer
- Optionally set `dataloader_prefetch_factor=2` to prefetch batches

### Expected Impact

- Audio I/O parallelized across worker processes
- GPU stays busy with compute while workers prefetch next batch
- Estimated 2-4x throughput improvement depending on audio loading overhead

### Files to Modify

| File | Changes |
|------|---------|
| `slamkit/data/speech2speech_collator.py` | Return raw audio + token IDs instead of GPU embeddings |
| `slamkit/model/speech2speech_lm.py` | Accept raw audio in `forward()`, run Whisper + embedding lookup there |
| `config/training_args/speech2speech_training_args.yaml` | Set `dataloader_num_workers: 4`, `dataloader_pin_memory: true` |

## Known Issues and Fixes

### 1. Compute nodes cannot access HuggingFace
**Problem:** NCHC compute nodes have no internet access, causing model download failures.

**Solution:**
- Pre-download models on login node (see Setup Requirements above)
- Set offline mode environment variables in training script:
  ```bash
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  ```

### 2. Gradient checkpointing not supported
**Problem:** `ValueError: Speech2SpeechLM does not support gradient checkpointing`

**Solution:** Disabled in config (`gradient_checkpointing: false`). Future work: implement `gradient_checkpointing_enable()` method in Speech2SpeechLM.

### 3. Missing Python dependencies
**Problem:** `ModuleNotFoundError` for hydra, onnxruntime, whisper, or wandb.

**Solution:** Install required packages inside the singularity container (see Setup Requirements above):
```bash
singularity exec -B /work/u3937558:/work/u3937558 \
  /work/u3937558/slamkit/pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "cd /work/u3937558/slamkit && pip install -e . && \
    pip install onnxruntime openai-whisper wandb"
```

### 4. Corrupted FLAC files
**Problem:** Some samples fail with `Error: flac decoder lost sync`

**Solution:** These samples are automatically skipped during training. 22 podcasts are affected (see `/work/u3937558/auv-codec/outputs/failed.json`).

### 5. SSL certificate errors
**Problem:** `FileNotFoundError` for SSL_CERT_FILE when downloading models.

**Solution:** Download `cacert.pem` and set the environment variable:
```bash
wget https://curl.se/ca/cacert.pem -O /work/u3937558/slamkit/cacert.pem
export SSL_CERT_FILE=/work/u3937558/slamkit/cacert.pem
```

### 6. wandb not installed
**Problem:** `AttributeError: module 'wandb' has no attribute 'init'` or `RuntimeError: WandbCallback requires wandb to be installed`.

**Solution:** Either install wandb properly or disable wandb logging:
```bash
# Option A: Install wandb
pip install wandb

# Option B: Remove wandb config from run_train.sh (already done in current version)
# The current run_train.sh uses print logger by default
```

### 7. Output directory already exists
**Problem:** `ValueError: output_dir already exists` when re-running training.

**Solution:** The current `run_train.sh` includes a timestamp in the output directory name (e.g., `v0.1_20260219_120000`) to avoid conflicts.

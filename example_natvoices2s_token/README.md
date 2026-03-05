# NatVoiceS2S Token-Interleaved Training

Token-level interleaving of text and speech tokens for the NatVoiceS2S dataset.

## Overview

Unlike word-interleaved training (which aligns text/speech at word boundaries using CTM), token-level interleaving uses a fixed pattern: **M text tokens** followed by **N speech tokens**, with both pointers advancing independently through their respective sequences. When text tokens are exhausted, all remaining speech tokens are appended.

**Standard S2S** (all text then all speech):
```
<|im_start|>assistant
<text>No, we're just going to keep people guessing.</text>
<speech><W12><W45>...<W789></speech><|im_end|>
```

**Word-interleaved** (each word's text + speech):
```
<|im_start|>assistant
No,<W12><W45><W67> we're<W89><W101><W234> just<W56><W78> ...<|im_end|>
```

**Token-interleaved** (M=3, N=5):
```
<|im_start|>assistant
T1 T2 T3 W1 W2 W3 W4 W5 T4 T5 T6 W6 W7 W8 W9 W10 ... remaining_speech<|im_end|>
```

No CTM forced alignment files are needed. No modality markers are used.

## Hyperparameters

- `data.text_chunk_size` (M): Number of text tokens per chunk (default: 3)
- `data.speech_chunk_size` (N): Number of speech tokens per chunk (default: 5)

These can be overridden via Hydra:
```bash
python cli/train_token_interleaved.py data.text_chunk_size=5 data.speech_chunk_size=10
```

## Data Requirements

1. **NatVoiceS2S dataset** (JSONL with multi-turn conversations)
   - `/work/u3937558/NatVoiceS2S-Bench/natvoices2s_dataset_v0.4a-train.jsonl`

2. **WavTokenizer tokens** (40Hz, pre-extracted)
   - `/work/u3937558/auv-codec/outputs/MSP-PODCAST_XXXX.pt`

3. **Audio files** (FLAC)
   - Used for Whisper embedding extraction on input context/user turns

**Not required**: CTM word alignment files (unlike word-interleaved training).

## Training

```bash
# Full training (2 nodes, 16 GPUs)
sbatch example_natvoices2s_token/run_train.sh

# Debug run (1 GPU, 10 steps)
sbatch example_natvoices2s_token/run_train_dev.sh
```

## Model Architecture

Same as other NatVoiceS2S variants:
- **Input**: Frozen Whisper encoder (openai/whisper-tiny) with trainable projector
- **LM**: Qwen/Qwen3-0.6B with extended vocabulary (+4096 WavTokenizer tokens)
- **Output**: Token-interleaved text + speech tokens

## Training Hyperparameters

| Parameter | Value |
|---|---|
| Learning rate | 1.6e-4 |
| Batch size | 4 per device |
| Gradient accumulation | 2 |
| Effective batch size | 128 (16 GPUs) |
| Epochs | 1 |
| Max sequence length | 4096 |
| Max context turns | 3 |
| Precision | bfloat16 |
| Text chunk size (M) | 3 |
| Speech chunk size (N) | 5 |

# NatVoiceS2S Word-Interleaved Training

Word-level interleaving of text and speech tokens for the NatVoiceS2S dataset.

## Overview

Unlike the standard `example_natvoices2s` which outputs all text first then all speech:
```
<|im_start|>assistant
<text>No, we're just going to keep people guessing.</text>
<speech><W12><W45>...<W789></speech><|im_end|>
```

This example interleaves each word's text tokens with its speech tokens:
```
<|im_start|>assistant
No,<W12><W45><W67> we're<W89><W101><W234> just<W56><W78> ...<|im_end|>
```

No modality markers (`<text>`, `<speech>`) are used between text and speech tokens.

## Data Requirements

1. **NatVoiceS2S dataset** (JSONL with multi-turn conversations)
   - `/work/u3937558/NatVoiceS2S-Bench/natvoices2s_dataset_v0.2-train.jsonl`

2. **Word-level CTM files** from NeMo forced alignment
   - `/work/u3937558/nemo-nfa/outputs/ctm/words/MSP-PODCAST_XXXX.ctm`
   - Format: `AUDIO_ID CHANNEL START_TIME DURATION WORD CONFIDENCE TYPE ALTERNATE`

3. **WavTokenizer tokens** (40Hz, pre-extracted)
   - `/work/u3937558/auv-codec/outputs/MSP-PODCAST_XXXX.pt`

4. **Audio files** (FLAC)
   - Used for Whisper embedding extraction on input context/user turns

## How It Works

For each word in the model response:
1. The CTM file provides word-level timestamps (start time, duration)
2. The word is tokenized as text using the LM tokenizer
3. WavTokenizer tokens are extracted for the word's time span (at 40Hz)
4. Text tokens and speech tokens are concatenated: `[word_text] [word_speech]`

**Gap handling**: Each word's speech span extends to the next word's start time, absorbing inter-word silence. The last word's span extends to the response segment end.

**Text source**: Words come from the CTM files (forced alignment output), not the cleaned text in the JSONL dataset. This ensures exact alignment between text and audio tokens.

## Training

```bash
# Submit SLURM job
sbatch example_natvoices2s_word/run_train.sh

# Debug run (single GPU)
srun --partition dev --gpus-per-node 1 --account MST114563 -N 1 -n 1 \
  singularity exec --nv -B /work/u3937558:/work/u3937558 \
  /work/u3937558/slamkit/pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "source /work/u3937558/auv-codec/venv/bin/activate && \
    cd /work/u3937558/slamkit && \
    python cli/train_word_interleaved.py \
      training_args.output_dir='example_natvoices2s_word/checkpoints/debug' \
      +training_args.max_steps=5 \
      training_args.logging_steps=1 \
      training_args.save_steps=999999"
```

## Model Architecture

Same as `example_natvoices2s`:
- **Input**: Frozen Whisper encoder (openai/whisper-tiny) with trainable projector
- **LM**: Qwen/Qwen3-0.6B with extended vocabulary (+4096 WavTokenizer tokens)
- **Output**: Word-interleaved text + speech tokens

## Hyperparameters

| Parameter | Value |
|---|---|
| Learning rate | 2e-5 |
| Batch size | 2 per device |
| Gradient accumulation | 8 |
| Effective batch size | 32 (2 GPUs) |
| Epochs | 1 |
| Max sequence length | 4096 |
| Max context turns | 3 |
| Precision | bfloat16 |

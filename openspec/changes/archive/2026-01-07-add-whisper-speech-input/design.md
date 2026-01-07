# Design: Whisper Speech Input Architecture

## Context

SlamKit provides speech language model training through discrete tokenization (HuBERT, AUV, CosyVoice), which converts audio to discrete units before language modeling. However, some multimodal tasks benefit from continuous speech representations, particularly for speech-to-text tasks where intermediate speech generation is not required.

The Whisper speech input feature enables a different modality: **speech + text input → text output**, complementing the existing **discrete tokens → discrete tokens** paradigm.

### Constraints
- Must work within existing Hydra-based configuration system
- Must integrate with HuggingFace Transformers ecosystem
- Must support efficient training on HPC/Slurm with Singularity containers
- Must handle variable-length audio inputs during training
- Whisper encoder must remain frozen to avoid catastrophic forgetting of speech representations

### Stakeholders
- Researchers training speech question-answering models
- Users working with datasets like SlamOmni (audio questions + text answers)
- Developers extending SlamKit's multimodal capabilities

## Goals / Non-Goals

### Goals
- Enable training language models with Whisper-encoded speech input
- Support on-the-fly audio processing to avoid storage overhead of pre-extracted embeddings
- Provide multi-mode evaluation to assess performance with/without audio and transcription
- Maintain compatibility with HuggingFace Trainer ecosystem
- Support flexible Whisper model selection (tiny, small, large-v3-turbo, etc.)

### Non-Goals
- Speech output generation (handled by existing discrete tokenization pipeline)
- Fine-tuning Whisper encoder (explicitly frozen to preserve speech representations)
- Real-time streaming inference (focus on offline batch training/inference)
- Support for non-Whisper speech encoders in this change (can be added later)

## Decisions

### Decision 1: Frozen Whisper Encoder + Trainable Projector
**What:** Use a frozen (non-trainable) Whisper encoder with a trainable projector MLP to map speech features to language model embedding space.

**Why:**
- Preserves Whisper's pretrained speech representations without catastrophic forgetting
- Reduces trainable parameters and GPU memory requirements
- Follows proven architecture from vision-language models (CLIP-style projectors)
- Enables fast training by only updating projector + language model

**Alternatives considered:**
- Fine-tune Whisper encoder: Rejected due to risk of forgetting speech representations and increased computational cost
- Use discrete Whisper tokens: Rejected as this defeats the purpose of continuous representations
- Direct embedding concatenation without projection: Rejected as dimensionality mismatch and poor gradient flow

### Decision 2: Downsample via Concatenation (K-striding)
**What:** Downsample Whisper features by concatenating K consecutive frames, then projecting to language model dimension.

**Why:**
- Reduces sequence length for language model (e.g., 5x reduction with K=5)
- More efficient than averaging which loses information
- Compatible with variable-length audio through padding/masking
- Allows tunable compute-quality tradeoff via downsample_k parameter

**Alternatives considered:**
- Average pooling: Simpler but loses temporal information
- Learnable downsampling (e.g., conv layers): Adds complexity and parameters
- No downsampling: Results in extremely long sequences (1500 tokens for 30s audio)

### Decision 3: On-the-fly Audio Processing in DataCollator
**What:** Process audio through Whisper encoder during batch collation rather than pre-extracting embeddings.

**Why:**
- Eliminates need to store large embedding files (Whisper embeddings are ~10x larger than audio)
- Simplifies pipeline: single parquet file contains all data
- Enables dynamic augmentation in future (pitch shift, speed perturbation, etc.)
- Leverages GPU parallelism during data loading

**Alternatives considered:**
- Pre-extract embeddings: Rejected due to storage overhead (10x inflation) and pipeline complexity
- CPU-based extraction: Too slow for large-scale training
- Mixed approach (cache first N epochs): Premature optimization

### Decision 4: Multi-Mode Evaluation (with_both, audio_only, text_only)
**What:** Evaluate models on three input configurations: (1) audio + transcription, (2) audio only, (3) transcription only.

**Why:**
- Reveals whether model learns to rely on transcription crutch vs. audio
- Enables comparison of audio quality vs. text efficiency
- Provides insights into model's multimodal fusion capability
- Aligns with research best practices for multimodal evaluation

**Alternatives considered:**
- Single-mode evaluation: Insufficient for understanding multimodal behavior
- More modes (e.g., partial transcription): Adds complexity without clear benefit for initial implementation

### Decision 5: Transcription Rate Parameter
**What:** Add configurable transcription_rate parameter (0.0-1.0) controlling what percentage of training samples include question transcriptions.

**Why:**
- Prevents model from ignoring audio by always having transcription available
- Enables curriculum learning (start with transcriptions, gradually remove)
- Provides control over audio vs. text reliance during training
- Simple to implement via random masking in collator

**Alternatives considered:**
- Always include transcription: Model may ignore audio entirely
- Never include transcription: Harder training, especially early on
- Separate datasets: More complex data management

### Decision 6: Integration with Existing Hydra Config System
**What:** Create train_whisper_input.py as a separate CLI script with dedicated config files rather than extending existing train.py.

**Why:**
- Whisper input has fundamentally different data requirements (parquet with audio columns vs. jsonl with tokens)
- Separate script avoids config complexity and conditional logic
- Easier to maintain and understand for users
- Follows SlamKit's pattern of separate scripts for different modalities (train.py, train_sft.py, preference_alignment_train.py)

**Alternatives considered:**
- Extend train.py with mode parameter: Too much conditional complexity
- Unified training script: Different data formats make this unwieldy

## Architecture Diagram

```
Input Data (Parquet)
├── question_audio: Audio array [16kHz waveform]
├── question: Text transcription (optional, controlled by transcription_rate)
└── answer: Text response (target)
         ↓
WhisperInputDataCollator
├── Process audio → Whisper mel-spectrogram
├── Randomly include/exclude transcription based on transcription_rate
└── Tokenize text (question + answer)
         ↓
WhisperInputLM
├── Frozen Whisper Encoder: Audio → Features [T, D]
├── Downsample: Concatenate K frames → [T/K, D*K]
├── Trainable Projector: [T/K, D*K] → [T/K, H_lm]
├── Text Embeddings: Tokens → [N, H_lm]
├── Concatenate: [audio_embeddings + text_embeddings] → [T/K + N, H_lm]
└── Language Model: Autoregressive generation → Text output
         ↓
Training (WhisperInputTrainer)
├── Standard training: Compute loss on answer tokens
└── Multi-mode evaluation: Separate metrics for with_both/audio_only/text_only
```

## Data Flow

### Training Step
1. **Batch collation:** WhisperInputDataCollator receives batch of samples from parquet
2. **Audio processing:** Raw audio → Whisper mel-spectrogram → Whisper encoder (frozen, no grad)
3. **Embedding creation:** Whisper features → Downsample → Projector (trainable) → Speech embeddings
4. **Text processing:** Tokenize question (if included) + answer → Text embeddings
5. **Forward pass:** Concatenated embeddings → Language model → Logits
6. **Loss computation:** CrossEntropy on answer tokens only (question masked with -100)
7. **Backward pass:** Gradients flow through projector and language model (Whisper frozen)

### Inference Step
1. **Load checkpoint:** Reconstruct WhisperInputLM from saved projector + language model
2. **Process audio:** User audio → Whisper encoder → Projector → Speech embeddings
3. **Generate:** Speech embeddings (+ optional text prompt) → Language model generation → Text output

## Implementation Files

### Core Model
- `slamkit/model/whisper_input_lm.py` (301 lines)
  - `WhisperInputLMConfig`: Configuration class inheriting from PretrainedConfig
  - `WhisperInputLM`: Main model class with Whisper encoder, projector, and language model
  - Methods: forward(), generate(), save_pretrained(), from_pretrained()

### Data Handling
- `slamkit/data/whisper_input_collator.py` (241 lines)
  - `WhisperInputDataCollator`: Processes audio on-the-fly during batch collation
  - Handles transcription_rate masking
  - Creates proper attention masks and labels for training

### Training
- `cli/train_whisper_input.py` (430 lines)
  - `WhisperInputTrainer`: Custom Trainer with multi-mode evaluation
  - `count_parquet_rows()`: Efficient row counting using parquet metadata
  - `load_whisper_input_dataset()`: Loads parquet datasets with HuggingFace datasets library
  - Main training loop with Hydra configuration

### Configuration
- `config/train_whisper_input.yaml`: Base configuration for Whisper input training
- `config/training_args/whisper_input_training_args.yaml`: HuggingFace TrainingArguments defaults

### Examples
- `example_slamomni/README.md`: Comprehensive documentation
- `example_slamomni/extract_whisper_embeddings.py`: Optional pre-extraction script (588 lines)
- `example_slamomni/test_whisper_input_model_inference.py`: Inference example (255 lines)
- `example_slamomni/run_whisper_input_train.sh`: Training script for Slurm

## Risks / Trade-offs

### Risk 1: GPU Memory Usage
**Risk:** Processing audio through Whisper encoder during training increases GPU memory usage compared to pre-tokenized data.

**Mitigation:**
- Whisper encoder is frozen (no optimizer states needed)
- Use smaller Whisper models (tiny, small) for large-scale training
- Set num_workers=0 and pin_memory=False in dataloader to avoid GPU tensor copying
- Monitor memory usage and adjust batch size accordingly

### Risk 2: Training Speed
**Risk:** On-the-fly audio processing may slow down training compared to pre-extracted embeddings.

**Mitigation:**
- Whisper inference is fast (~50ms for 30s audio on GPU)
- Batch processing amortizes overhead
- Trade-off: Slower training but eliminates 10x storage overhead and simplifies pipeline
- For very large datasets, users can optionally pre-extract embeddings using provided script

### Risk 3: Model Reliance on Transcription
**Risk:** If transcription_rate=1.0 (always included), model may learn to ignore audio entirely.

**Mitigation:**
- Default transcription_rate=0.5 in config
- Multi-mode evaluation reveals audio vs. text reliance
- Users can monitor eval_audio_only metric to ensure model uses audio effectively

### Risk 4: Whisper Encoder Compatibility
**Risk:** Different Whisper model sizes have different hidden dimensions, requiring different projector configurations.

**Mitigation:**
- Projector automatically adapts to Whisper hidden size via config
- Support for all Whisper variants (tiny: 384d, small: 768d, large: 1280d)
- Clear documentation on Whisper model selection trade-offs

## Migration Plan

Not applicable - this is a new feature with no existing users to migrate.

### Adoption Path
1. Users install pyarrow dependency: `pip install pyarrow`
2. Prepare data in parquet format with columns: question_audio, question, answer
3. Run training: `python cli/train_whisper_input.py data.train_path=data/*.parquet`
4. Evaluate with multi-mode metrics to assess audio effectiveness
5. Run inference using example scripts

## Open Questions

### Question 1: Should we support streaming inference?
**Context:** Current implementation processes full audio files. Streaming (incremental audio chunks) could enable real-time applications.

**Decision needed:** Defer to future work. Requires additional engineering (chunking, state management) and unclear demand.

### Question 2: Should projector be more complex (e.g., Q-Former, Perceiver)?
**Context:** Current projector is simple 2-layer MLP. More sophisticated architectures (Q-Former from BLIP-2, Perceiver) might improve performance.

**Decision needed:** Start simple with MLP. Can evaluate more complex architectures if MLP proves insufficient. Follow "simplicity first" principle.

### Question 3: How to handle multilingual audio?
**Context:** Whisper supports 100+ languages, but language model may be English-only.

**Decision needed:** Defer to user choice. If using multilingual LM (e.g., mT5, BLOOMZ), should work automatically. Document language compatibility in README.

### Question 4: Should we support multiple Whisper encoders (ensemble)?
**Context:** Using multiple Whisper models (e.g., tiny + large) could provide complementary features.

**Decision needed:** Not for initial implementation. Single Whisper encoder is simpler and sufficient for most use cases. Can add if research shows clear benefit.

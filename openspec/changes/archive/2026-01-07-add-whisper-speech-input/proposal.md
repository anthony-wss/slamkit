# Change: Add Whisper Speech Input Support

## Why
SlamKit currently supports discrete speech tokenization (HuBERT, AUV, CosyVoice) for speech-only language models, but lacks support for continuous speech representations. Whisper-based speech input enables models to process raw audio through frozen Whisper encoders, providing a complementary approach for speech+text multimodal tasks where the output is text-only (e.g., speech question answering, audio-conditioned dialogue).

This capability is essential for training models on datasets like SlamOmni where user queries are audio (speech questions) and assistant responses are text, enabling direct audio-to-text instruction following without intermediate speech tokenization.

## What Changes
- Add WhisperInputLM model architecture combining frozen Whisper encoder with trainable projector and causal language model
- Add WhisperInputDataCollator for on-the-fly audio processing during training
- Add train_whisper_input.py CLI script for training Whisper speech input models
- Add WhisperInputTrainer with multi-mode evaluation (with_both, audio_only, text_only)
- Add configuration files for Whisper input training pipeline
- Add example scripts and documentation in example_slamomni/ directory
- Add inference capabilities for trained WhisperInputLM models

## Impact
- **Affected specs**: New capability `whisper-speech-input` (no existing specs)
- **Affected code**:
  - New files: `slamkit/model/whisper_input_lm.py` (301 lines)
  - New files: `slamkit/data/whisper_input_collator.py` (241 lines)
  - New files: `cli/train_whisper_input.py` (430 lines)
  - New files: `config/train_whisper_input.yaml`, `config/training_args/whisper_input_training_args.yaml`
  - New files: `example_slamomni/` directory with README, extraction scripts, inference scripts
  - Modified: `slamkit/model/__init__.py` (export WhisperInputLM)
  - Modified: `.gitignore` (add generated files)
- **New dependencies**: Requires Whisper models from HuggingFace, pyarrow for parquet datasets
- **Backwards compatibility**: Fully backwards compatible - adds new optional capability without modifying existing pipelines

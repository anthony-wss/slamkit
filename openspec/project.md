# Project Context

## Purpose
SlamKit is an open-source toolkit for training and evaluating Speech Language Models (SLMs). The project enables:
- Speech-only pre-training on discrete speech units
- Preference alignment using Direct Preference Optimization (DPO)
- Speech-text interleaving for joint multimodal training
- Supervised fine-tuning (SFT) for instruction-following dialogues
- Comprehensive evaluation metrics and audio generation capabilities

Built on HuggingFace Transformers with Hydra-based configuration management for reproducible research.

## Tech Stack
- **Language**: Python 3.x
- **ML Framework**: PyTorch 2.6.0 with CUDA 12.4 and cuDNN 9
- **Transformers**: HuggingFace Transformers library
- **Configuration**: Hydra for declarative configs
- **Audio Processing**: ONNX Runtime, librosa, soundfile
- **Testing**: pytest with custom markers (slow, integration)
- **Deployment**: Singularity containers for HPC/Slurm environments
- **Logging**: WandB integration available

## Project Conventions

### Code Style
- Python-based codebase with type hints where appropriate
- Configuration-driven design: all major components configured via Hydra YAML files in `config/`
- Modular architecture with clear separation of concerns:
  - `slamkit/tokeniser/`: Tokenization logic (speech-only and interleaved)
  - `slamkit/model/`: Model definitions and factories
  - `slamkit/feature_extractor/`: Audio-to-feature conversion
  - `slamkit/trainer/`: Custom HuggingFace trainers
  - `slamkit/metric/`: Evaluation metrics
  - `slamkit/vocoder/`: Token-to-audio conversion
  - `cli/`: Command-line scripts for pipelines
- Factory pattern for model and tokenizer creation
- Avoid over-engineering: keep solutions simple and focused on current requirements

### Architecture Patterns
- **Hydra Configuration System**: All scripts use Hydra configs with key groups:
  - `tokeniser`: Speech tokenizers (unit_hubert_25, unit_auv, unit_cosyvoice, interleaved_hubert_25)
  - `model`: Model architectures (slam, twist, gslm)
  - `training_args`: HuggingFace TrainingArguments
  - `metric`: Evaluation metrics (generate, tstorycloze, sblimp, swuggy, salmon)
  - `vocoder`: Audio synthesis (vocoder_hubert_25)
  - `logger`: Logging backends (wandb, print)

- **Feature Sharing Pattern**: Extract audio features once, reuse across different tokenizers with same feature extractor

- **Tokenizer Pipeline**:
  - `audio_represent()` → `stringify_representation()` → `string_tokenise()`
  - Supports both speech-only and speech-text interleaving

- **Model Hierarchy**:
  - `TokenLM`: Factory for creating models from configs
  - `UnitLM`: Core speech language model (wraps HuggingFace CausalLM)
  - `SpeechLM`: Handles generation and evaluation
  - Built on pre-trained text LMs (OPT, Qwen, Llama) with TWIST initialization

### Testing Strategy
- **pytest-based testing** with custom markers:
  - Unit tests with mocking: Fast tests without external model dependencies
  - Integration tests: Require ONNX models or audio files (auto-skipped if unavailable)
  - `@pytest.mark.slow`: For training tests and feature extraction pipelines

- **Test execution**: Run inside Singularity container with GPU support
- **Selective testing**: Use `-m "not slow"` to skip slow tests during development
- **Test organization**: Tests in `tests/` directory with descriptive names

### Git Workflow
- **Main branch**: `main`
- **Standard workflow**: Feature branches merged to main
- **Commit conventions**: Clear, descriptive commit messages
- Currently working on: `add-openspec` branch for OpenSpec integration

## Domain Context

### Speech Language Models (SLMs)
- Speech tokenization converts raw audio to discrete units for language modeling
- Three main tokenizers supported:
  - **HuBERT**: 500 units at 25Hz using k-means clustering
  - **AUV**: 20480 units at 50Hz using learned vector quantization
  - **CosyVoice**: 4096/8192 units at 25Hz via ONNX neural codec

### Pipeline Stages
1. **Feature Extraction**: Audio → discrete tokens (units + durations)
2. **Token Preparation**: Features → string representations for training
3. **Training**: Pre-training or fine-tuning on prepared tokens
4. **Evaluation**: Generate continuations or run metrics (sBLIMP, sWUGGY, etc.)

### Speech-Text Interleaving
- Supports mixed-modality training with configurable interleaving strategies (Poisson, uniform)
- ChatML formatting for SFT: `<|im_start|>user\n{text}\n{audio}<|im_end|>`
- Label masking: Only assistant responses contribute to training loss

### Key Concepts
- **TWIST Initialization**: Vocabulary adaptation for initializing speech token embeddings from text LM distributions
- **Packing**: Efficient sequence packing (requires flash_attention_2)
- **Vocoding**: Converting discrete units back to audio via HiFi-GAN

## Important Constraints

### Runtime Environment
- **HPC/Slurm requirement**: All commands run inside Singularity containers with GPU support
- **Container setup**: Must load Singularity module and exec into container for all Python commands
- **Package installation**: Use `pip` (not `uv`) inside container; installs to `~/.local/` which persists

### Resource Limitations
- **Audio length**: Process entire files without splitting; use VAD for files >30 min to avoid OOM
- **CosyVoice limit**: Maximum 30 seconds per audio file
- **Batch sizes**: Vary by tokenizer (HuBERT: 16, AUV: 4, CosyVoice: 8)
- **Memory**: Files sorted by length (decreasing) to minimize padding and fail early on OOM

### Technical Constraints
- **Packing**: Only supported with `model.config_args.attn_implementation=flash_attention_2`
- **AUV**: Requires `num_workers=0` due to model initialization constraints
- **Tokenizer-Model matching**: For interleaved models, text_tokeniser_path must match model base_model_name
- **Scheduler**: Default cosine scheduler requires good estimate of total steps

### Manual Downloads
- **Vocoders**: May require manual checkpoint downloads due to SSL issues
  - HiFi-GAN checkpoints for vocoder_hubert_25: Download to `~/.textless/`
- **AUV**: Requires `auv.pt` checkpoint from AUV repository
- **CosyVoice**: Requires ONNX model files (speech_tokenizer_v1.onnx or v2.onnx)

## External Dependencies

### Model Repositories
- **HuggingFace Hub**: Model loading/saving, pre-trained model access
- **AUV Repository**: https://github.com/ishine/AUV (for auv.pt checkpoint)
- **CosyVoice Repository**: https://github.com/FunAudioLLM/CosyVoice (for ONNX models)
- **Textless NLP**: https://dl.fbaipublicfiles.com/textless_nlp/ (for vocoder checkpoints)

### Base Models
- **Text LMs**: Qwen/Qwen3-0.6B, OPT family, Llama family
- **Speech Models**: HuBERT, mHuBERT, AUV neural codec, CosyVoice speech tokenizer
- **Vocoders**: HiFi-GAN-based vocoders for unit-to-audio synthesis

### External Services
- **WandB** (optional): Experiment tracking and logging
- **HuggingFace Datasets**: Dataset loading and processing
- **ONNX Runtime**: Efficient inference for CosyVoice tokenizer

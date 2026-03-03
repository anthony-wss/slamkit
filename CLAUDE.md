<!-- OPENSPEC:START -->
# OpenSpec Instructions

These instructions are for AI assistants working in this project.

Always open `@/openspec/AGENTS.md` when the request:
- Mentions planning or proposals (words like proposal, spec, change, plan)
- Introduces new capabilities, breaking changes, architecture shifts, or big performance/security work
- Sounds ambiguous and you need the authoritative spec before coding

Use `@/openspec/AGENTS.md` to learn:
- How to create and apply change proposals
- Spec format and conventions
- Project structure and guidelines

Keep this managed block so 'openspec update' can refresh the instructions.

<!-- OPENSPEC:END -->

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

SlamKit is an open-source toolkit for training and evaluating Speech Language Models (SLMs). It supports:
- Speech-only pre-training
- Preference alignment (DPO)
- Speech-text interleaving
- Speech-text SFT
- Multiple evaluation metrics and generation capabilities

The codebase is built on HuggingFace Transformers and uses Hydra for configuration management.

## Development Commands

By default, we run all commands inside a Singularity container on HPC/Slurm environments. The container provides Python development headers needed for `torch.compile` and CUDA support.

### Initial Setup

```bash
# Load Singularity module
module load singularity/3.7.1

# Pull PyTorch container with CUDA support (one-time, 6.3GB download)
singularity pull docker://pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel

# Install dependencies in container (one-time setup)
singularity exec --nv -B $PWD:/workspace pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "cd /workspace && pip install -e . && pip install soundfile"
```

**Note**: We use `pip` instead of `uv` inside the container for convenience. Packages install to `~/.local/` which persists across sessions due to automatic home directory bind mounting.

**Optional dependencies**: Some evaluation metrics require additional packages:
- `nltk`: Required for `asr_perplexity` metric. Install with: `pip install nltk`

### GPU and Singularity Usage on NCHC Cluster

When running GPU workloads, follow these guidelines:

**Key Principles:**
1. **Only submit GPU jobs when GPU is actually needed** - Don't use GPU resources for tasks like checking packages, listing files, or downloading models.
2. **Use srun to wrap GPU commands** - Since interactive sessions (`--pty`) don't persist through the Bash tool, wrap each command with srun directly.
3. **Mount /work/u3937558 in singularity** - Use `-B /work/u3937558:/work/u3937558` to make all project files accessible inside the container.

**Running a GPU command with singularity:**
```bash
srun --partition dev --gpus-per-node 1 --account MST115022 -N 1 -n 1 \
  singularity exec --nv -B /work/u3937558:/work/u3937558 \
  /work/u3937558/slamkit/pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "export HF_HOME=/work/u3937558/.cache/huggingface && export HF_HUB_OFFLINE=1 && export TRANSFORMERS_OFFLINE=1 && unset SSL_CERT_FILE && cd /work/u3937558/slamkit && python your_script.py"
```

**Running a CPU-only command in singularity (no GPU allocation):**
```bash
singularity exec -B /work/u3937558:/work/u3937558 \
  /work/u3937558/slamkit/pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "cd /work/u3937558/slamkit && pip list"
```

**Testing GPU availability:**
```bash
srun --partition dev --gpus-per-node 1 --account MST115022 -N 1 -n 1 \
  singularity exec --nv -B /work/u3937558:/work/u3937558 \
  /work/u3937558/slamkit/pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "PYTHONNOUSERSITE=1 python3 -c \"import torch; print('CUDA:', torch.cuda.is_available())\""
```

**Important notes:**
- **The venv at `/work/u3937558/auv-codec/venv` no longer exists.** Packages are installed to `~/.local/` via `pip install --user` inside the container, so no venv activation is needed. Just run python directly inside singularity.
- Use `--nv` flag with singularity to enable GPU access.
- The singularity image is: `/work/u3937558/slamkit/pytorch_2.6.0-cuda12.4-cudnn9-devel.sif`
- Account for job submission: `MST115022`
- Compute nodes cannot access the internet. Set `HF_HOME=/work/u3937558/.cache/huggingface`, `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `unset SSL_CERT_FILE` when running inside singularity on compute nodes.
- To check running jobs: `squeue -u u3937558`

### Running Commands

All Python commands should be run inside the container:
```bash
singularity exec --nv -B $PWD:/workspace pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "cd /workspace && python cli/SCRIPT.py [args]"
```

### Running Unit Tests

All tests are managed by pytest and can be run inside the Singularity container:

```bash
# Run all tests
singularity exec --nv \
    -B /work/u3937558/slamkit:/workspace \
    -B /work/u3937558/.cache:/tmp/cache \
    /work/u3937558/slamkit/pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
    bash -c "export HF_HOME=/tmp/cache/huggingface && \
      export HF_DATASETS_CACHE=/tmp/cache/huggingface/datasets && \
      export TRANSFORMERS_CACHE=/tmp/cache/huggingface/transformers && \
      cd /workspace && python -m pytest tests/"

# Run all tests excluding slow ones
python -m pytest tests/ -m 'not slow'

# Run a specific test file
python -m pytest tests/test_cosyvoice_unit.py

# Run with verbose output
python -m pytest tests/ -v

# Run a specific test
python -m pytest tests/test_cosyvoice_unit.py::TestCosyVoiceFeatureExtractor::test_initialization -v
```

**Test organization**:
- Unit tests with mocking: Fast tests that don't require external models
- Integration tests: Tests that require ONNX models or audio files (automatically skipped if not available)
- Slow tests: Marked with `@pytest.mark.slow` (training tests, feature extraction pipelines)

**Custom markers**:
- `@pytest.mark.slow`: Marks tests as slow (deselect with `-m "not slow"`)

### Core Pipeline (4 main stages)

1. **Extract features** - Convert audio to discrete tokens using speech tokenizers:

**HuBERT-based (500 units, 25Hz):**
```bash
singularity exec --nv -B $PWD:/workspace pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "cd /workspace && python cli/extract_features.py data_path=<AUDIO_DIR> ext=<flac|wav> out_path=<OUTPUT>.jsonl batch_size=16 tokeniser=unit_hubert_25 tokeniser.feature_extractor.compile=true num_workers=4"
```

**AUV-based (20480 units, 50Hz):**
```bash
singularity exec --nv -B $PWD:/workspace pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "cd /workspace && python cli/extract_features.py data_path=<AUDIO_DIR> ext=<flac|wav> out_path=<OUTPUT>.jsonl batch_size=4 tokeniser=unit_auv tokeniser.feature_extractor.checkpoint_path=auv.pt num_workers=0"
```
**Note**: AUV requires the `auv.pt` checkpoint file. Download from [AUV repository](https://github.com/ishine/AUV) and place in the project root. AUV uses a larger codebook (20480 vs 500) and higher frame rate (50Hz vs 25Hz) than HuBERT.

**CosyVoice-based (4096/8192 units, 25Hz):**
```bash
singularity exec --nv -B $PWD:/workspace pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "cd /workspace && python cli/extract_features.py data_path=<AUDIO_DIR> ext=<flac|wav> out_path=<OUTPUT>.jsonl batch_size=8 tokeniser=unit_cosyvoice num_workers=4"
```
**Note**: CosyVoice requires the ONNX model file:
- Download `speech_tokenizer_v2.onnx` (8192 units) or `speech_tokenizer_v1.onnx` (4096 units) from [CosyVoice repository](https://github.com/FunAudioLLM/CosyVoice)
- Place in the project root
- Update `config/tokeniser/feature_extractor/cosyvoice.yaml` to specify the ONNX path and num_units
- CosyVoice uses ONNX Runtime for efficient inference (no PyTorch model loading required)
- Frame rate: 25Hz (0.04 seconds per token)
- Maximum audio length: 30 seconds per file

2. **Prepare tokens** - Create string representations for training:
```bash
singularity exec --nv -B $PWD:/workspace pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "cd /workspace && python cli/prepare_tokens.py data_path=<FEATURES>.jsonl out_path=<OUT_DIR>"
```
**Note**: `out_path` is a directory. The script creates the output file inside it with the same name as the input file. For example, if `data_path=example_data/features.jsonl` and `out_path=example_data/tokens`, the output will be `example_data/tokens/features.jsonl`.

3. **Train** - Pre-train a speech language model:
```bash
singularity exec --nv -B $PWD:/workspace pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "cd /workspace && python cli/train.py data.train_path=<OUT_DIR>/<FEATURES>.jsonl data.val_path=<OUT_DIR>/<FEATURES>.jsonl tokeniser=unit_hubert_25 training_args.num_train_epochs=1 training_args.output_dir=<OUT_DIR>"
```
**Note**: `data.train_path` should point to the output file from step 2. Following the example above, if step 2 used `out_path=example_data/tokens`, then use `data.train_path=example_data/tokens/features.jsonl`.

4. **Eval** - Evaluate or generate continuations:
```bash
singularity exec --nv -B $PWD:/workspace pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "cd /workspace && python cli/eval.py tokeniser=unit_hubert_25 metric=generate batch_size=2 model.pretrained_model=<MODEL_PATH> metric.data_path=<AUDIO>/*.flac metric.num_files=2 metric.used_token_modality=SPEECH vocoder=vocoder_hubert_25 metric.out_path=<OUTPUT_DIR> metric.generate_kwargs.do_sample=false metric.generate_kwargs.max_new_tokens=50"
```
**Note**:
- The vocoder requires downloading checkpoints to `~/.textless/`. See the Vocoders section for details.
- `metric.used_token_modality=SPEECH` must be set when using a vocoder to generate audio.
- For greedy decoding (deterministic), use `metric.generate_kwargs.do_sample=false`.
- Generated audio files are saved to `metric.out_path` directory.

### Preference Alignment

Feature extraction for preference alignment (expects jsonl with prompt_path, chosen_path, rejected_path):
```bash
singularity exec --nv -B $PWD:/workspace pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "cd /workspace && python cli/preference_alignment_feature_extractor.py data_path=<DATA>.jsonl out_path=<OUTPUT>.jsonl"
```

Train with DPO:
```bash
singularity exec --nv -B $PWD:/workspace pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "cd /workspace && python cli/preference_alignment_train.py data.train_path=<DATA>.jsonl model.pretrained_model=<MODEL_PATH>"
```

### SlamOmni (Text-then-Speech & Speech-Input Models)

For advanced SFT workflows including:
- **Text-then-Speech models**: Generate text followed by CosyVoice speech tokens
- **WhisperInputLM**: Process audio input to generate text responses (speech-input, text-output)
- Full-scale training examples (463k samples)
- Token-to-WAV conversion via CosyVoice decoder
- MMLU evaluation integration

See [`example_slamomni/README.md`](example_slamomni/README.md) for detailed documentation.

**Quick reference - WhisperInputLM training:**
```bash
singularity exec --nv -B $PWD:/workspace pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "cd /workspace && python cli/train_whisper_input.py \
    data.train_path='<PARQUET_FILES>' \
    model.whisper_model_name='openai/whisper-tiny' \
    training_args.output_dir='<OUTPUT_DIR>'"
```

## Architecture Overview

### Configuration System (Hydra-based)
All scripts use Hydra configurations located in `config/`. Key config groups:
- **tokeniser**: `unit_hubert_25`, `unit_auv`, `unit_cosyvoice`, `interleaved_hubert_25` (speech-only vs speech-text)
- **model**: `slam`, `twist`, `gslm` (different model architectures)
- **training_args**: Standard HuggingFace TrainingArguments
- **metric**: Evaluation metrics (generate, tstorycloze, sblimp, swuggy, salmon, etc.)
- **vocoder**: For converting tokens back to audio (vocoder_hubert_25)
- **logger**: wandb or print

### Core Components

**Tokenizers** (`slamkit/tokeniser/`):
- `AudioTokeniser`: Abstract base class for all tokenizers
- `UnitTokeniser`: Speech-only tokenization (discrete units)
- `InterleavingTokeniser`: Speech-text interleaving with configurable methods (poisson, uniform)
- Pipeline: `audio_represent()` → `stringify_representation()` → `string_tokenise()`

**Models** (`slamkit/model/`):
- `UnitLM`: Core speech language model (wraps HuggingFace CausalLM)
- `SpeechLM`: Handles generation and evaluation
- `TokenLM`: Factory for creating models from configs
- All models built on top of pre-trained text LMs (e.g., OPT, Qwen, Llama)
- Supports TWIST initialization (vocabulary adaptation for speech tokens)

**Feature Extractors** (`slamkit/feature_extractor/`):
- `AudioFeatureExtractor`: Base class
- `HubertFeatureExtractor`: Extracts features from audio using HuBERT/mHuBERT (500 units, 25Hz)
  - Converts raw audio to discrete tokens via k-means clustering on continuous features
- `AUVFeatureExtractor`: Extracts features using AUV neural codec (20480 units, 50Hz)
  - Uses learned vector quantization instead of k-means clustering
  - Higher codebook size and frame rate than HuBERT
- `CosyVoiceFeatureExtractor`: Extracts features using CosyVoice ONNX speech tokenizer (4096/8192 units, 25Hz)
  - Uses ONNX Runtime for efficient inference (no PyTorch model loading)
  - Supports both v1 (4096 units) and v2 (8192 units) models
  - Whisper mel-spectrogram preprocessing (128 mel bins, 50Hz → 25Hz downsampling)
  - Maximum audio length: 30 seconds
  - Deterministic extraction with batch processing and length masking support

**Trainers** (`slamkit/trainer/`):
- `SLAMTrainer`: Custom trainer extending HuggingFace Trainer
- `SLAMDPOTrainer`: DPO-specific trainer
- Callbacks: `RunTimeStopperCallback`, `MaxTokensStopperCallback`

**Data** (`slamkit/data/`):
- `init_dataset()`: Creates HuggingFace datasets from jsonl files
- Supports packing (requires flash_attention_2)
- Glob patterns supported for multiple files: `data.train_path=path/**/*.jsonl`

**Metrics** (`slamkit/metric/`):
- Modelling metrics: sBLIMP, sWUGGY, sStoryCloze, tStoryCloze, SALMon
- Generative metrics: GenPPL, Auto-BLEU
- Cross-modal generation and evaluation

**Vocoders** (`slamkit/vocoder/`):
- Converts discrete tokens back to audio
- Isolated code from textlesslib (HiFi-GAN based)
- Set `TEXTLESS_CHECKPOINT_ROOT` to customize download location (defaults to `~/.textless/`)

### Key Design Patterns

1. **Feature Sharing**: Extract features once, reuse across different tokenizers with same feature extractor
2. **Hydra Overrides**: Use `+training_args.param=value` for HuggingFace TrainingArguments not already defined in the training args YAML (e.g., `+training_args.max_steps=N`, `+training_args.report_to=none`). Keys already in the YAML (like `output_dir`, `learning_rate`, `save_steps`) can be overridden without `+`.
3. **Multi-file datasets**: Use glob patterns for train/val paths to merge shards
4. **Tokenizer-Model Matching**: For interleaved models, text_tokeniser_path must match model base_model_name
5. **Packing**: Only supported with flash_attention_2 (`model.config_args.attn_implementation=flash_attention_2`)

## Important Notes

### Training
- Default scheduler is cosine - requires good estimate of total steps. Use `+training_args.max_steps=N` when using early stopping via `run_time=24:00`
- For packing: Must use `data.packing=true` with `model.config_args.attn_implementation=flash_attention_2`
- Warmup: If both warmup_steps and warmup_ratio set, maximum is used
- Model vocab_size=-1 auto-sets to tokenizer vocab size

### Feature Extraction
- Processes entire audio files without splitting - use VAD for long files (>30 min) to avoid OOM
- Files sorted by length (decreasing) to minimize padding and fail early on OOM
- Use `data_skip=N data_take=M` to subset data
- Use `tokeniser.feature_extractor.compile=true` for torch.compile (faster but higher init latency)
- **AUV-specific notes**:
  - Requires `auv.pt` checkpoint file (download from AUV repository)
  - Set `num_workers=0` due to AUV model initialization constraints
  - Use smaller batch sizes (e.g., `batch_size=4`) compared to HuBERT
  - Configure checkpoint path: `tokeniser.feature_extractor.checkpoint_path=auv.pt`
  - Optional: Enable bfloat16 with `tokeniser.feature_extractor.use_bf16=true`
- **CosyVoice-specific notes**:
  - Requires ONNX model file: `speech_tokenizer_v1.onnx` (4096 units) or `speech_tokenizer_v2.onnx` (8192 units)
  - Download from [CosyVoice repository](https://github.com/FunAudioLLM/CosyVoice)
  - Uses ONNX Runtime (install with: `pip install onnxruntime`)
  - Configure ONNX path and num_units in `config/tokeniser/feature_extractor/cosyvoice.yaml`
  - Maximum audio length: 30 seconds (longer files will raise ValueError)
  - Frame rate: 25Hz (0.04 seconds per token) - slower than HuBERT's 50Hz but matches actual frame rate
  - Uses Whisper mel-spectrogram preprocessing (requires `openai-whisper`: `pip install openai-whisper`)
  - Supports GPU acceleration via CUDA Execution Provider (automatically uses CPU if CUDA unavailable)
  - Batch processing supported with good memory efficiency

### WhisperInputLM

WhisperInputLM models process audio input (with optional text) to generate text responses. The model uses a frozen Whisper encoder with a trainable projector.

**Training**: See [`example_slamomni/README.md`](example_slamomni/README.md) for training documentation.

**Inference with audio + text**:
```bash
singularity exec --nv \
  -B $PWD:/workspace \
  -B /work/u3937558/.cache:/tmp/cache \
  pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "export HF_HOME=/tmp/cache/huggingface && \
    export HF_DATASETS_CACHE=/tmp/cache/huggingface/datasets && \
    export TRANSFORMERS_CACHE=/tmp/cache/huggingface/transformers && \
    cd /workspace && python cli/infer_whisper_input.py \
    audio_path=./example_data/audio/audio1.flac \
    model.checkpoint_path=./example_slamomni/output/whisper_input_v0.3/final_model \
    text_input='Give me the transcription of this audio' include_transcription=true \
    inference.max_new_tokens=256"
```

**Inference with audio only**:
```bash
singularity exec --nv \
  -B $PWD:/workspace \
  -B /work/u3937558/.cache:/tmp/cache \
  pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "export HF_HOME=/tmp/cache/huggingface && \
    export HF_DATASETS_CACHE=/tmp/cache/huggingface/datasets && \
    export TRANSFORMERS_CACHE=/tmp/cache/huggingface/transformers && \
    cd /workspace && python cli/infer_whisper_input.py \
    audio_path=./example_data/audio/audio1.flac \
    model.checkpoint_path=./example_slamomni/output/whisper_input_v0.3/final_model \
    inference.max_new_tokens=256"
```

**Save output to file**:
```bash
singularity exec --nv -B $PWD:/workspace pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "cd /workspace && python cli/infer_whisper_input.py audio_path=<AUDIO_FILE> model.checkpoint_path=<MODEL_PATH> inference.output_path=<OUTPUT_FILE>"
```

**Configuration options**:
- `audio_path`: Path to input audio file (required)
- `model.checkpoint_path`: Path to trained model checkpoint (required)
- `text_input`: Optional transcription text to include in prompt
- `include_transcription`: Whether to include text_input (default: true)
- `inference.max_new_tokens`: Maximum tokens to generate (default: 512)
- `inference.temperature`: Sampling temperature (default: 0.7)
- `inference.top_p`: Nucleus sampling parameter (default: 0.9)
- `inference.do_sample`: Use sampling vs greedy decoding (default: true)
- `inference.output_path`: Optional file path to save generated text
- `model.language_model_name`: Base model name (default: Qwen/Qwen3-0.6B, must match training)
- `device`: Device to use (default: cuda)

### Evaluation
- Generation config matches paper defaults
- For non-DPO models, may want `metric.generate_kwargs.repetition_penalty=1.0`
- Only one metric per eval.py run (use Hydra multirun for multiple)
- Generated files saved to `metric.out_path` directory (defaults to `generated/`)
- **Vocoder setup**: Vocoders download checkpoints to `~/.textless/` automatically. If download fails due to SSL issues, manually download the required files:
  - For `vocoder_hubert_25` (mHuBERT-based):
    - https://dl.fbaipublicfiles.com/textless_nlp/twist/speech_tokenizer/hifigan_lj_mhubert_base_25hz.pt
    - https://dl.fbaipublicfiles.com/textless_nlp/twist/speech_tokenizer/hifigan_lj_mhubert_base_25hz_config.json

### Library Usage
The toolkit can be used as a library:
```python
from slamkit.model import UnitLM
model = UnitLM.from_pretrained("slprl/slam_scaled")
model.push_to_hub('<entity>/model_name')  # HuggingFace integration
```

## Related Work
- **SLAM**: Speech-only pre-training on 1 GPU - see `docs/SLAM.md`
- **SIMS**: Scaling analysis of interleaved speech-text models - see `docs/SIMS.md`

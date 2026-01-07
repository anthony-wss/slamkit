# whisper-speech-input Specification

## Purpose
TBD - created by archiving change add-whisper-speech-input. Update Purpose after archive.
## Requirements
### Requirement: WhisperInputLM Architecture
The system SHALL provide a WhisperInputLM model that processes speech and text inputs to generate text outputs using a frozen Whisper encoder, trainable projector, and causal language model.

#### Scenario: Model initialization
- **WHEN** WhisperInputLM is initialized with language_model_name and whisper_model_name
- **THEN** the model loads a frozen Whisper encoder, creates a trainable projector, and loads the language model with proper embedding configuration

#### Scenario: Speech input processing
- **WHEN** audio waveform is provided as input
- **THEN** the frozen Whisper encoder extracts continuous features, downsamples by factor K, and the projector maps them to language model embedding space

#### Scenario: Mixed speech-text input
- **WHEN** input contains both speech embeddings and text tokens
- **THEN** the model processes concatenated embeddings through the language model to generate text output

#### Scenario: Text-only input
- **WHEN** input contains only text tokens without speech
- **THEN** the model processes text through language model embeddings normally without invoking the audio pipeline

### Requirement: On-the-fly Audio Processing
The system SHALL provide WhisperInputDataCollator that processes raw audio during training without requiring pre-extracted embeddings.

#### Scenario: Batch audio processing
- **WHEN** data collator receives a batch with question_audio fields
- **THEN** audio is processed through Whisper encoder on-the-fly and converted to embeddings for training

#### Scenario: Transcription rate control
- **WHEN** transcription_rate parameter is set (e.g., 0.5)
- **THEN** the collator includes transcription text for the specified percentage of samples and omits it for the remainder

#### Scenario: Variable input lengths
- **WHEN** batch contains audio of different lengths
- **THEN** the collator pads sequences appropriately and creates attention masks for proper gradient computation

### Requirement: Multi-Mode Evaluation
The system SHALL provide WhisperInputTrainer that evaluates models on multiple input modalities simultaneously.

#### Scenario: Three-mode evaluation
- **WHEN** evaluation is triggered during training
- **THEN** the trainer evaluates on with_both (audio+text), audio_only, and text_only modes, reporting separate metrics for each

#### Scenario: Mode-specific metrics
- **WHEN** evaluation completes for all modes
- **THEN** metrics are logged with prefixes eval_with_both, eval_audio_only, and eval_text_only to distinguish performance across modalities

### Requirement: Training Pipeline
The system SHALL provide train_whisper_input.py CLI script for training WhisperInputLM models on parquet datasets.

#### Scenario: Training from parquet files
- **WHEN** train_whisper_input.py is invoked with data.train_path pointing to parquet files
- **THEN** the script loads data, initializes WhisperInputLM, and trains using HuggingFace Trainer with custom collator

#### Scenario: Configurable Whisper models
- **WHEN** model.whisper_model_name is set (e.g., openai/whisper-tiny, openai/whisper-large-v3-turbo)
- **THEN** the training script uses the specified Whisper encoder for audio processing

#### Scenario: Downsample factor configuration
- **WHEN** model.downsample_k is set to an integer K
- **THEN** the model downsamples Whisper features by concatenating K consecutive frames before projection

#### Scenario: Training statistics
- **WHEN** training begins on parquet dataset
- **THEN** the script counts and logs total rows using parquet metadata for accurate step calculation

### Requirement: Model Persistence
The system SHALL support saving and loading trained WhisperInputLM models with all components.

#### Scenario: Save trained model
- **WHEN** model.save_pretrained() is called
- **THEN** the system saves language model, projector weights, and configuration to enable future loading

#### Scenario: Load pretrained model
- **WHEN** WhisperInputLM.from_pretrained() is called with a checkpoint path
- **THEN** the system reconstructs the complete model with frozen Whisper encoder and trained projector

### Requirement: Inference Support
The system SHALL provide inference capabilities for generating text responses from audio and text inputs.

#### Scenario: Audio question answering
- **WHEN** inference script receives audio question and generates response
- **THEN** the model processes audio through Whisper encoder and generates text answer using the language model

#### Scenario: Batch inference
- **WHEN** multiple audio samples are processed for inference
- **THEN** the system efficiently batches audio processing through Whisper encoder before generation

### Requirement: Hydra Configuration Integration
The system SHALL integrate Whisper speech input training with existing Hydra configuration system.

#### Scenario: Configuration file structure
- **WHEN** train_whisper_input.py is invoked
- **THEN** it uses config/train_whisper_input.yaml as base configuration with overrideable parameters

#### Scenario: Training arguments override
- **WHEN** training parameters are specified via command line (e.g., training_args.learning_rate=1e-4)
- **THEN** they override defaults from config/training_args/whisper_input_training_args.yaml

### Requirement: Example Documentation
The system SHALL provide comprehensive documentation and example scripts in example_slamomni/ directory.

#### Scenario: README documentation
- **WHEN** users access example_slamomni/README.md
- **THEN** they find complete documentation on data format, training commands, inference scripts, and evaluation procedures

#### Scenario: Inference examples
- **WHEN** users run example_slamomni/test_whisper_input_model_inference.py
- **THEN** the script demonstrates audio question answering with a trained model and saves generated responses

#### Scenario: Whisper embedding extraction (optional)
- **WHEN** users want to pre-extract Whisper embeddings for faster training iterations
- **THEN** example_slamomni/extract_whisper_embeddings.py provides batch extraction from parquet datasets

### Requirement: CLI Inference Script
The system SHALL provide a production-ready CLI inference script (`cli/infer_whisper_input.py`) for generating text responses from audio and optional text inputs using trained WhisperInputLM models.

#### Scenario: Basic audio-only inference
- **WHEN** user runs `infer_whisper_input.py` with `audio_path=<audio_file>` and `model.checkpoint_path=<model_path>`
- **THEN** the script loads the model, processes the audio through Whisper encoder, generates text response, and outputs to stdout

#### Scenario: Audio with transcription inference
- **WHEN** user runs with `audio_path=<audio_file>`, `text_input="<transcription>"`, and `include_transcription=true`
- **THEN** the script includes the transcription text in the prompt alongside audio embeddings

#### Scenario: Configurable generation parameters
- **WHEN** user specifies generation parameters (e.g., `inference.max_new_tokens=256`, `inference.temperature=0.7`, `inference.do_sample=true`)
- **THEN** the script applies these parameters to the model's generate() method

#### Scenario: Output to file
- **WHEN** user specifies `inference.output_path=<file_path>`
- **THEN** the script saves the generated text response to the specified file in addition to stdout

#### Scenario: Hydra configuration integration
- **WHEN** user runs the script without parameters
- **THEN** it loads defaults from `config/infer_whisper_input.yaml` with overrideable parameters following Hydra conventions

#### Scenario: Model initialization
- **WHEN** script initializes the model
- **THEN** it uses `WhisperInputLM.from_pretrained()` with the specified checkpoint path and loads the appropriate tokenizer matching the base language model


## ADDED Requirements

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

# Change: Add Minimal CLI Inference Script for WhisperInputLM

## Why
Users currently have only example/test scripts (`example_slamomni/test_whisper_input_model_inference.py`) for WhisperInputLM inference. These scripts are hardcoded, located in the examples directory, and not suitable for production use. A production-ready CLI inference script following SlamKit's Hydra configuration pattern is needed for consistent, configurable inference workflows.

## What Changes
- Add `cli/infer_whisper_input.py` CLI script with Hydra configuration support
- Add `config/infer_whisper_input.yaml` base configuration file
- Add inference configuration group in `config/inference/` for generation parameters
- Minimal script takes audio file path, optional text input, and model checkpoint
- Outputs text response to stdout and optionally to a file
- Follows existing CLI patterns established by `cli/eval.py` and `cli/train_whisper_input.py`

## Impact
- Affected specs: `whisper-speech-input`
- Affected code:
  - New: `cli/infer_whisper_input.py`
  - New: `config/infer_whisper_input.yaml`
  - New: `config/inference/whisper_input_inference.yaml`

## 1. Configuration Setup
- [x] 1.1 Create `config/inference/whisper_input_inference.yaml` with default generation parameters (max_new_tokens, temperature, top_p, do_sample, output_path)
- [x] 1.2 Create `config/infer_whisper_input.yaml` base configuration file that references model, inference, and device settings

## 2. CLI Script Implementation
- [x] 2.1 Create `cli/infer_whisper_input.py` with Hydra main function
- [x] 2.2 Implement model loading using `WhisperInputLM.from_pretrained()`
- [x] 2.3 Implement audio loading and validation (check file exists, load with torchaudio, convert stereo to mono)
- [x] 2.4 Implement Whisper embedding extraction from audio
- [x] 2.5 Implement prompt construction (with and without transcription text)
- [x] 2.6 Implement text generation using model.generate() with configurable parameters
- [x] 2.7 Implement output handling (print to stdout, optionally save to file)
- [x] 2.8 Add error handling and logging for common failure modes

## 3. Testing
- [x] 3.1 Add unit tests for configuration loading and audio processing
- [x] 3.2 Add integration test with real model checkpoint (mark as @pytest.mark.slow)
- [x] 3.3 Verify script works with both audio-only and audio+text inputs

## 4. Documentation
- [x] 4.1 Add usage example to CLAUDE.md in the "Core Pipeline" section
- [x] 4.2 Update example command with Singularity container wrapper

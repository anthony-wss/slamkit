# Implementation Tasks: Add Whisper Speech Input

## 1. Core Model Implementation
- [x] 1.1 Create WhisperInputLMConfig class inheriting from PretrainedConfig
- [x] 1.2 Implement WhisperInputLM model with frozen Whisper encoder
- [x] 1.3 Implement trainable projector (2-layer MLP) for Whisper→LM embedding mapping
- [x] 1.4 Add downsample functionality (K-stride concatenation)
- [x] 1.5 Implement forward() method for speech+text input processing
- [x] 1.6 Implement generate() method for inference
- [x] 1.7 Add save_pretrained() and from_pretrained() for model persistence
- [x] 1.8 Export WhisperInputLM in slamkit/model/__init__.py

**Validation:** Load WhisperInputLM, process sample audio+text, verify output shape and trainable parameters

## 2. Data Collator Implementation
- [x] 2.1 Create WhisperInputDataCollator class
- [x] 2.2 Implement on-the-fly Whisper mel-spectrogram processing
- [x] 2.3 Add transcription_rate parameter for random transcription masking
- [x] 2.4 Implement audio batching with proper padding and attention masks
- [x] 2.5 Add label masking (user portion: -100, assistant portion: actual tokens)
- [x] 2.6 Handle variable-length audio sequences in batches
- [x] 2.7 Support three evaluation modes: with_both, audio_only, text_only

**Validation:** Collate batch of samples, verify audio processing, check label masking correctness

## 3. Custom Trainer Implementation
- [x] 3.1 Create WhisperInputTrainer class extending HuggingFace Trainer
- [x] 3.2 Override evaluation_loop() for multi-mode evaluation
- [x] 3.3 Implement separate dataloaders for with_both, audio_only, text_only modes
- [x] 3.4 Add metric prefixing (eval_with_both, eval_audio_only, eval_text_only)
- [x] 3.5 Aggregate metrics from all three evaluation modes

**Validation:** Run evaluation, verify three sets of metrics are logged

## 4. Training Script Implementation
- [x] 4.1 Create cli/train_whisper_input.py with Hydra integration
- [x] 4.2 Implement count_parquet_rows() for efficient dataset size estimation
- [x] 4.3 Implement load_whisper_input_dataset() for parquet loading
- [x] 4.4 Add support for glob patterns in data paths (e.g., /data/train/*.parquet)
- [x] 4.5 Integrate with existing SlamKit utilities (init_wandb, init_compile)
- [x] 4.6 Add RunTimeStopperCallback and MaxTokensStopperCallback support
- [x] 4.7 Implement proper train/eval split handling

**Validation:** Run training on sample parquet dataset, verify loss decreases and checkpoints are saved

## 5. Configuration Files
- [x] 5.1 Create config/train_whisper_input.yaml base configuration
- [x] 5.2 Create config/training_args/whisper_input_training_args.yaml
- [x] 5.3 Add defaults for model.whisper_model_name (openai/whisper-tiny)
- [x] 5.4 Add defaults for model.downsample_k (5)
- [x] 5.5 Add defaults for data.transcription_rate (0.5)
- [x] 5.6 Configure training arguments (learning_rate, batch_size, epochs)

**Validation:** Load config with Hydra, verify all parameters are set correctly

## 6. Example Scripts and Documentation
- [x] 6.1 Create example_slamomni/ directory structure
- [x] 6.2 Write comprehensive example_slamomni/README.md with:
  - [ ] Data format specification
  - [ ] Training commands with Singularity
  - [ ] Inference examples
  - [ ] Evaluation procedures
- [x] 6.3 Implement extract_whisper_embeddings.py for optional pre-extraction
- [x] 6.4 Implement test_whisper_input_model_inference.py for inference testing
- [x] 6.5 Create run_whisper_input_train.sh Slurm script
- [x] 6.6 Add sample.wav for testing

**Validation:** Follow README instructions, successfully train and run inference

## 7. Inference Support
- [x] 7.1 Implement test_whisper_input_model_inference.py script
- [x] 7.2 Add audio loading and preprocessing for inference
- [x] 7.3 Support batch inference for multiple samples
- [x] 7.4 Save generated responses to JSON files
- [x] 7.5 Add evaluation mode examples (with_both, audio_only, text_only)

**Validation:** Run inference on sample audio, verify text generation quality

## 8. Integration and Testing
- [x] 8.1 Update .gitignore for generated files and checkpoints
- [x] 8.2 Test training pipeline end-to-end on sample data
- [x] 8.3 Verify multi-mode evaluation produces separate metrics
- [x] 8.4 Test model saving and loading from checkpoint
- [x] 8.5 Verify transcription_rate parameter effects on training
- [x] 8.6 Test with different Whisper model sizes (tiny, small, large-v3-turbo)
- [x] 8.7 Test with different downsample_k values (3, 5, 8)

**Validation:** All integration tests pass, model trains successfully on SlamOmni dataset

## 9. Documentation Updates
- [x] 9.1 Document Whisper speech input in main README (if applicable)
- [x] 9.2 Add PyArrow dependency note to installation instructions
- [x] 9.3 Document Whisper model selection trade-offs
- [x] 9.4 Add troubleshooting section for common issues
- [x] 9.5 Document multi-mode evaluation interpretation

**Validation:** Documentation is complete and accurate

## Dependencies
- Tasks in section 2 (Data Collator) depend on section 1 (Core Model) for model interface
- Tasks in section 3 (Trainer) depend on section 2 for data collator interface
- Tasks in section 4 (Training Script) depend on sections 1-3 for all components
- Tasks in sections 6-7 (Examples/Inference) can proceed in parallel with section 4-5
- Section 8 (Integration) requires all previous sections complete

## Parallelizable Work
- Sections 1 (Model) and 2 (Collator) can be developed in parallel after interface agreement
- Sections 6 (Examples) and 7 (Inference) can be developed in parallel
- Section 5 (Config) can be developed early and refined as needed

#!/usr/bin/env python3
"""
Train a Speech-to-Speech model on multi-turn conversation data.

This script trains a model for multi-turn audio input -> text + speech output tasks.
Context audio is processed on-the-fly using a frozen Whisper encoder with a trainable projector.
Speech output uses pre-extracted WavTokenizer tokens.
"""

import logging
import math
import os
from pathlib import Path

import hydra
import torch
from datasets import load_dataset
from omegaconf import DictConfig, OmegaConf
from transformers import Trainer, TrainingArguments

from slamkit.model.speech2speech_lm import Speech2SpeechLM, Speech2SpeechLMConfig
from slamkit.data.speech2speech_collator import Speech2SpeechDataCollator
from slamkit.trainer import RunTimeStopperCallback, MaxTokensStopperCallback
from slamkit.utils.init_utils import init_wandb, init_compile

logger = logging.getLogger(__name__)


def count_jsonl_rows(file_path: str) -> int:
    """
    Count rows in a JSONL file.

    Args:
        file_path: Path to JSONL file

    Returns:
        Total number of rows
    """
    count = 0
    with open(file_path, 'r') as f:
        for _ in f:
            count += 1
    logger.info(f"Counted {count:,} rows in {file_path}")
    return count


@hydra.main(config_name='train_speech2speech', config_path='../config', version_base="1.3")
def main(cfg: DictConfig):
    """
    Train a Speech-to-Speech model on NatVoiceS2S dataset.

    The model processes multi-turn conversation context with audio, and generates
    both text and speech token responses.

    Input format:
        <|im_start|>model
        Audio: [whisper_embeddings]
        {context_text}<|im_end|>
        ...
        <|im_start|>user
        Audio: [whisper_embeddings]
        {user_text}<|im_end|>

    Output format:
        <|im_start|>assistant
        <text>{response_text}</text>
        <speech><W123><W456>...</speech><|im_end|>
    """
    logger.info("=" * 80)
    logger.info("Training Speech-to-Speech Language Model")
    logger.info("=" * 80)
    logger.info(f"\nConfig:\n{OmegaConf.to_yaml(cfg)}")

    # Check if output directory already exists when not continuing training
    if not cfg.get('cont_training', False) and os.path.exists(cfg.training_args.output_dir):
        raise ValueError(
            f"output_dir: {cfg.training_args.output_dir} already exists. "
            f"Please use a different output directory or set cont_training=true to resume training."
        )

    # Initialize compile if requested
    if cfg.training_args.get('torch_compile', False):
        init_compile()
        logger.info('torch.compile initialized')

    # Load dataset
    logger.info("Loading dataset...")
    train_dataset = load_dataset(
        "json",
        data_files=cfg.data.train_path,
        split="train",
        streaming=cfg.data.get("streaming", False)
    )

    val_dataset = None
    if cfg.data.get("bench_path"):
        logger.info(f"Loading benchmark/validation dataset from: {cfg.data.bench_path}")
        val_dataset = load_dataset(
            "json",
            data_files=cfg.data.bench_path,
            split="train",
            streaming=cfg.data.get("streaming", False)
        )

    # Optionally subsample the eval dataset
    eval_subset_size = cfg.data.get("eval_subset_size", None)
    if eval_subset_size and val_dataset and not cfg.data.get("streaming", False):
        if eval_subset_size < len(val_dataset):
            logger.info(f"Subsampling eval dataset: {len(val_dataset)} -> {eval_subset_size}")
            val_dataset = val_dataset.select(range(eval_subset_size))

    if cfg.data.get("streaming", False):
        logger.info("Using streaming dataset")
    else:
        logger.info(f"Train samples: {len(train_dataset)}")
        if val_dataset:
            logger.info(f"Validation samples: {len(val_dataset)}")

    # Initialize model
    logger.info("Initializing model...")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if cfg.model.get("pretrained_model"):
        # Load from checkpoint
        logger.info(f"Loading model from checkpoint: {cfg.model.pretrained_model}")
        model = Speech2SpeechLM.from_pretrained(
            pretrained_model_name_or_path=cfg.model.pretrained_model,
            device=device,
        )
    else:
        # Create new model with config
        model_config = Speech2SpeechLMConfig(
            language_model_name=cfg.model.get("language_model_name", "Qwen/Qwen3-0.6B"),
            whisper_model_name=cfg.model.get("whisper_model_name", "openai/whisper-tiny"),
            downsample_k=cfg.model.get("downsample_k", 5),
            projector_hidden_dim=cfg.model.get("projector_hidden_dim", 2048),
            wavtokenizer_vocab_size=cfg.model.get("wavtokenizer_vocab_size", 4096),
            freeze_language_model=cfg.model.get("freeze_language_model", False),
        )
        model = Speech2SpeechLM(model_config, device=device)

    logger.info("Model initialized")

    # Freeze text embeddings if requested
    if cfg.get('freeze_text_embeddings', False):
        logger.info('Freezing base text vocabulary embeddings (keeping speech tokens trainable)...')

        # Get base vocabulary size (before adding new tokens)
        base_vocab_size = model.base_vocab_size

        # Create freeze mask: freeze base vocab, keep new tokens trainable
        total_vocab_size = len(model.tokenizer)
        freeze_mask = torch.zeros(total_vocab_size, dtype=torch.bool)
        freeze_mask[:base_vocab_size] = True

        num_frozen = freeze_mask.sum().item()
        num_trainable_tokens = total_vocab_size - num_frozen
        logger.info(f'Base vocabulary (frozen): {base_vocab_size:,} tokens')
        logger.info(f'New tokens (trainable): {num_trainable_tokens:,} tokens (modality + WavTokenizer)')

        # Register gradient hooks to zero out gradients for frozen tokens
        def freeze_base_vocab_grads(grad):
            grad_mask = freeze_mask.to(grad.device)
            grad[grad_mask] = 0
            return grad

        # Freeze input embeddings for base text tokens
        input_embeddings = model.get_input_embeddings()
        input_embeddings.weight.register_hook(freeze_base_vocab_grads)
        logger.info(f'Registered gradient hook on input embeddings')

        # Freeze output embeddings (lm_head) for base text tokens
        output_embeddings = model.get_output_embeddings()
        if output_embeddings is not None:
            output_embeddings.weight.register_hook(freeze_base_vocab_grads)
            logger.info(f'Registered gradient hook on lm_head')

        # Verify audio projector is still trainable
        projector_trainable = any(p.requires_grad for p in model.audio_projector.parameters())
        logger.info(f'Audio projector trainable: {projector_trainable}')

        # Count trainable parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params
        logger.info(f'Total parameters: {total_params:,}')
        logger.info(f'Trainable parameters (before hook): {trainable_params:,}')
        logger.info(f'Note: Base vocab embeddings are frozen via gradient hooks')

    # Initialize data collator
    logger.info("Initializing data collator...")

    collator = Speech2SpeechDataCollator(
        tokenizer=model.tokenizer,
        model=model,
        audio_base_path=cfg.data.audio_base_path,
        wavtokenizer_tokens_path=cfg.data.wavtokenizer_path,
        max_length=cfg.data.get("max_length", 4096),
        max_context_turns=cfg.data.get("max_context_turns", 3),
        wavtokenizer_frame_rate=cfg.data.get("wavtokenizer_frame_rate", 40),
        max_audio_cache_size=cfg.data.get("max_audio_cache_size", 5),
        max_wavtokenizer_cache_size=cfg.data.get("max_wavtokenizer_cache_size", 20),
    )
    logger.info(f"Data collator initialized")
    logger.info(f"  - Audio path: {cfg.data.audio_base_path}")
    logger.info(f"  - WavTokenizer path: {cfg.data.wavtokenizer_path}")
    logger.info(f"  - Max context turns: {cfg.data.get('max_context_turns', 3)}")
    logger.info(f"  - Max audio cache size: {cfg.data.get('max_audio_cache_size', 5)}")
    logger.info(f"  - Max WavTokenizer cache size: {cfg.data.get('max_wavtokenizer_cache_size', 20)}")

    # Setup training arguments
    training_args = TrainingArguments(**OmegaConf.to_container(cfg.training_args, resolve=True))

    # Initialize W&B if requested
    if cfg.get('logger') and cfg.logger.get('report_to') == 'wandb':
        name = os.path.basename(os.path.normpath(cfg.training_args.output_dir))

        if int(os.environ.get('RANK', 0)) == 0:
            init_wandb(cfg, name)

        training_args.run_name = name
        training_args.report_to = ['wandb']
        logger.info("Weights & Biases initialized")
    else:
        training_args.report_to = []

    # Handle streaming datasets: auto-calculate max_steps if not specified
    if cfg.data.get("streaming", False) and training_args.max_steps <= 0:
        logger.info("Streaming mode enabled and max_steps not set. Calculating from dataset size...")

        # Count rows in training dataset
        num_train_samples = count_jsonl_rows(cfg.data.train_path)

        # Calculate max_steps
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        effective_batch_size = (
            training_args.per_device_train_batch_size
            * training_args.gradient_accumulation_steps
            * world_size
        )

        steps_per_epoch = math.ceil(num_train_samples / effective_batch_size)
        max_steps = steps_per_epoch * training_args.num_train_epochs

        logger.info(f"Dataset size: {num_train_samples:,} samples")
        logger.info(f"Effective batch size: {effective_batch_size}")
        logger.info(f"Steps per epoch: {steps_per_epoch:,}")
        logger.info(f"Calculated max_steps: {max_steps:,}")

        training_args.max_steps = max_steps
        training_args.num_train_epochs = 999999

    # Initialize callbacks
    callbacks = []
    if cfg.training_args.get('run_time'):
        callbacks.append(RunTimeStopperCallback(max_runtime=cfg.training_args.run_time))
        logger.info(f"Added RunTimeStopperCallback: {cfg.training_args.run_time}")

    if cfg.training_args.get('max_tokens'):
        callbacks.append(MaxTokensStopperCallback(max_tokens=cfg.training_args.max_tokens))
        logger.info(f"Added MaxTokensStopperCallback: {cfg.training_args.max_tokens}")

    # Initialize trainer
    logger.info("Initializing trainer...")

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collator,
        callbacks=callbacks,
    )

    logger.info("Trainer initialized")

    # Train
    logger.info("Starting training...")
    logger.info("=" * 80)

    if cfg.get('cont_training', False):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    # Save model
    logger.info("Saving model...")
    output_dir = Path(cfg.training_args.output_dir)
    model.save_pretrained(output_dir / "final_model")

    logger.info("=" * 80)
    logger.info("Training complete!")
    logger.info(f"Model saved to: {output_dir / 'final_model'}")
    logger.info("=" * 80)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
Train a language model with Whisper speech input.

This script trains a model for speech+text input -> text output tasks.
Audio is processed on-the-fly using a frozen Whisper encoder with a trainable projector.
"""

import logging
import math
import os
from pathlib import Path
from glob import glob

import hydra
import torch
from datasets import load_dataset
from omegaconf import DictConfig, OmegaConf
from transformers import AutoTokenizer, Trainer, TrainingArguments

from slamkit.model.whisper_input_lm import WhisperInputLM, WhisperInputLMConfig
from slamkit.data.whisper_input_collator import WhisperInputDataCollator
from slamkit.trainer import RunTimeStopperCallback, MaxTokensStopperCallback
from slamkit.utils.init_utils import init_wandb, init_compile

logger = logging.getLogger(__name__)


def count_parquet_rows(file_pattern: str) -> int:
    """
    Quickly count total rows in parquet file(s) using metadata.

    Args:
        file_pattern: Path to parquet file or glob pattern (e.g., "data/*.parquet")

    Returns:
        Total number of rows across all matching files
    """
    try:
        import pyarrow.parquet as pq
    except ImportError:
        raise ImportError("pyarrow is required for parquet datasets. Install with: pip install pyarrow")

    # Expand glob pattern
    if "*" in file_pattern:
        files = sorted(glob(file_pattern))
    else:
        files = [file_pattern]

    if not files:
        raise ValueError(f"No files found matching pattern: {file_pattern}")

    total_rows = 0
    for file_path in files:
        parquet_file = pq.ParquetFile(file_path)
        total_rows += parquet_file.metadata.num_rows

    logger.info(f"Counted {total_rows:,} rows across {len(files)} parquet file(s)")
    return total_rows


class WhisperInputTrainer(Trainer):
    """
    Custom Trainer for WhisperInputLM that supports multiple evaluation datasets.

    Evaluates on three modes: with_both, audio_only, and text_only.
    """

    def __init__(self, *args, multi_eval_dataset=None, eval_collators=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.multi_eval_dataset = multi_eval_dataset
        self.eval_collators = eval_collators or {}

    def evaluation_loop(self, dataloader, description, prediction_loss_only=None, ignore_keys=None, metric_key_prefix="eval"):
        """
        Run evaluation on all three modes: with_both, audio_only, and text_only.

        This overrides the default evaluation to run on multiple modes.
        """
        # If we have multi-mode evaluation configured, run all three modes
        if self.multi_eval_dataset is not None and self.eval_collators:
            all_metrics = {}
            final_output = None

            for mode in ["with_both", "audio_only", "text_only"]:
                if mode in self.eval_collators:
                    logger.info(f"Running evaluation in mode: {mode}")

                    # Create dataloader for this mode
                    from torch.utils.data import DataLoader
                    mode_dataloader = DataLoader(
                        self.multi_eval_dataset,
                        batch_size=self.args.per_device_eval_batch_size,
                        collate_fn=self.eval_collators[mode],
                        num_workers=0,  # Must be 0 for GPU operations in collator
                        pin_memory=False,  # Must be false since collator returns GPU tensors
                    )

                    # Run evaluation for this mode
                    mode_output = super().evaluation_loop(
                        mode_dataloader,
                        description=f"Evaluation ({mode})",
                        prediction_loss_only=prediction_loss_only,
                        ignore_keys=ignore_keys,
                        metric_key_prefix=f"eval_{mode}",
                    )

                    # Collect metrics
                    if mode_output.metrics:
                        all_metrics.update(mode_output.metrics)

                    # Keep the last output for return
                    final_output = mode_output

            # Update the final output with all collected metrics
            # This way the Trainer logs all metrics once
            if final_output is not None:
                final_output = final_output._replace(metrics=all_metrics)

            return final_output

        else:
            # Fallback to default evaluation
            return super().evaluation_loop(
                dataloader, description, prediction_loss_only, ignore_keys, metric_key_prefix
            )


def load_whisper_input_dataset(cfg: DictConfig):
    """
    Load dataset from parquet files.

    Expected columns in parquet:
        - question: user text
        - question_audio: user audio {'path': '...', 'array': [...], 'sampling_rate': 16000}
        - answer: assistant text
    """
    logger.info(f"Loading dataset from parquet: {cfg.data.train_path}")

    # Load training data
    if "*" in cfg.data.train_path or ".parquet" in cfg.data.train_path:
        train_dataset = load_dataset(
            "parquet",
            data_files=cfg.data.train_path,
            split="train",
            streaming=cfg.data.get("streaming", False)
        )
    else:
        raise ValueError(f"train_path must be a parquet file or glob pattern: {cfg.data.train_path}")

    # Load validation data if provided
    val_dataset = None
    if cfg.data.get("val_path"):
        logger.info(f"Loading validation dataset from: {cfg.data.val_path}")
        val_dataset = load_dataset(
            "parquet",
            data_files=cfg.data.val_path,
            split="train",
            streaming=cfg.data.get("streaming", False)
        )

    # Rename columns to expected format
    column_mapping = {
        cfg.data.get("user_text_column", "question"): "user_text",
        cfg.data.get("user_audio_column", "question_audio"): "user_audio",
        cfg.data.get("assistant_text_column", "answer"): "assistant_text",
    }

    def rename_columns(example):
        """Rename columns and extract audio info."""
        result = {}
        for old_name, new_name in column_mapping.items():
            if old_name in example:
                if new_name == "user_audio":
                    # Extract array and sample rate from audio dict
                    audio_data = example[old_name]
                    result["user_audio_array"] = audio_data["array"]
                    result["user_audio_sr"] = audio_data["sampling_rate"]
                    result["user_audio_path"] = audio_data.get("path", "unknown")
                else:
                    result[new_name] = example[old_name]
        return result

    train_dataset = train_dataset.map(rename_columns, remove_columns=train_dataset.column_names)

    if val_dataset is not None:
        val_dataset = val_dataset.map(rename_columns, remove_columns=val_dataset.column_names)

    dataset_dict = {"train": train_dataset}
    if val_dataset is not None:
        dataset_dict["validation"] = val_dataset

    return dataset_dict


@hydra.main(config_name='train_whisper_input', config_path='../config', version_base="1.3")
def main(cfg: DictConfig):
    """
    Train a language model with Whisper speech input.

    The model processes sequences like:
        <|im_start|>user\nAudio: <whisper_embeddings>\n{user_text}<|im_end|>\n<|im_start|>assistant\n{assistant_text}<|im_end|>

    Only the assistant_text portion contributes to the loss.
    """
    logger.info("=" * 80)
    logger.info("Training Whisper Input Language Model")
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
    dataset_dict = load_whisper_input_dataset(cfg)

    if cfg.data.get("streaming", False):
        logger.info(f"Using streaming dataset")
    else:
        logger.info(f"Train samples: {len(dataset_dict['train'])}")
        if "validation" in dataset_dict:
            logger.info(f"Validation samples: {len(dataset_dict['validation'])}")

    # Initialize model
    logger.info("Initializing model...")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    if cfg.model.get("pretrained_model"):
        # Load from checkpoint
        logger.info(f"Loading model from checkpoint: {cfg.model.pretrained_model}")
        model = WhisperInputLM.from_pretrained(
            pretrained_model_name_or_path=cfg.model.pretrained_model,
            device=device,
        )
    else:
        # Create new model with config
        model_config = WhisperInputLMConfig(
            language_model_name=cfg.model.get("language_model_name", "Qwen/Qwen3-0.6B"),
            whisper_model_name=cfg.model.get("whisper_model_name", "openai/whisper-tiny"),
            downsample_k=cfg.model.get("downsample_k", 5),
            projector_hidden_dim=cfg.model.get("projector_hidden_dim", 2048),
            freeze_language_model=cfg.model.get("freeze_language_model", False),
        )
        model = WhisperInputLM(model_config, device=device)

    logger.info("Model initialized")

    # Freeze text embeddings and lm_head if requested
    if cfg.get('freeze_text_embeddings', False):
        logger.info('Freezing text embeddings and lm_head...')

        # Freeze input embeddings
        input_embeddings = model.language_model.get_input_embeddings()
        input_embeddings.weight.requires_grad = False
        num_input_params = input_embeddings.weight.numel()
        logger.info(f'Frozen input embeddings: {input_embeddings.weight.shape} ({num_input_params:,} parameters)')

        # Freeze output embeddings (lm_head)
        output_embeddings = model.language_model.get_output_embeddings()
        if output_embeddings is not None:
            output_embeddings.weight.requires_grad = False
            num_output_params = output_embeddings.weight.numel()
            logger.info(f'Frozen lm_head: {output_embeddings.weight.shape} ({num_output_params:,} parameters)')

        # Verify audio projector is still trainable
        projector_trainable = any(p.requires_grad for p in model.audio_projector.parameters())
        logger.info(f'Audio projector trainable: {projector_trainable}')

        # Count trainable parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params
        logger.info(f'Total parameters: {total_params:,}')
        logger.info(f'Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)')
        logger.info(f'Frozen parameters: {frozen_params:,} ({100 * frozen_params / total_params:.2f}%)')
        logger.info('Text embeddings and lm_head frozen successfully')

    # Load tokenizer (for the data collator to tokenize text)
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.model.get("language_model_name", "Qwen/Qwen3-0.6B"),
        trust_remote_code=True
    )

    # Initialize data collators
    logger.info("Initializing data collators...")

    # Training collator: uses random mode with transcription_rate
    train_collator = WhisperInputDataCollator(
        tokenizer=tokenizer,
        model=model,
        max_length=cfg.data.get("max_length", 2048),
        mode="random",
        transcription_rate=cfg.data.get("transcription_rate", 0.5),
    )
    logger.info(f"Training mode: random (transcription_rate: {cfg.data.get('transcription_rate', 0.5)})")

    # Evaluation collators: three modes
    eval_collators = {}
    if dataset_dict.get("validation"):
        eval_collators["with_both"] = WhisperInputDataCollator(
            tokenizer=tokenizer,
            model=model,
            max_length=cfg.data.get("max_length", 2048),
            mode="with_both",
        )
        eval_collators["audio_only"] = WhisperInputDataCollator(
            tokenizer=tokenizer,
            model=model,
            max_length=cfg.data.get("max_length", 2048),
            mode="audio_only",
        )
        eval_collators["text_only"] = WhisperInputDataCollator(
            tokenizer=tokenizer,
            model=model,
            max_length=cfg.data.get("max_length", 2048),
            mode="text_only",
        )
        logger.info("Created evaluation collators for: with_both, audio_only, text_only")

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
        num_train_samples = count_parquet_rows(cfg.data.train_path)

        # Calculate max_steps
        # max_steps = (num_samples / effective_batch_size) * num_epochs
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        effective_batch_size = (
            training_args.per_device_train_batch_size
            * training_args.gradient_accumulation_steps
            * world_size
        )

        steps_per_epoch = math.ceil(num_train_samples / effective_batch_size)
        max_steps = steps_per_epoch * training_args.num_train_epochs

        logger.info(f"Dataset size: {num_train_samples:,} samples")
        logger.info(f"Effective batch size: {effective_batch_size} (per_device={training_args.per_device_train_batch_size}, "
                   f"grad_accum={training_args.gradient_accumulation_steps}, world_size={world_size})")
        logger.info(f"Steps per epoch: {steps_per_epoch:,}")
        logger.info(f"Total epochs: {training_args.num_train_epochs}")
        logger.info(f"Calculated max_steps: {max_steps:,}")

        # Update training args
        training_args.max_steps = max_steps

        # Important: Set num_train_epochs to a large value to avoid early stopping
        # The Trainer will stop at max_steps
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

    trainer = WhisperInputTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset_dict["train"],
        eval_dataset=dataset_dict.get("validation"),  # Required by Trainer when eval_strategy is set
        data_collator=train_collator,
        callbacks=callbacks,
        multi_eval_dataset=dataset_dict.get("validation"),
        eval_collators=eval_collators,
    )

    if dataset_dict.get("validation"):
        logger.info("Custom trainer initialized with multi-mode evaluation (with_both, audio_only, text_only)")
    else:
        logger.info("Trainer initialized (no validation dataset)")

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

"""
Whisper Input Language Model for speech+text input -> text output.

Uses a frozen Whisper encoder with a trainable projector to convert
speech embeddings to the language model's embedding space.
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, WhisperModel, WhisperProcessor
from transformers import PreTrainedModel, PretrainedConfig
from typing import Optional, Dict, Any, Union


class WhisperInputLMConfig(PretrainedConfig):
    """Configuration class for WhisperInputLM."""
    model_type = "whisper_input_lm"
    is_composition = True

    def __init__(
        self,
        language_model_name: str = "Qwen/Qwen3-0.6B",
        whisper_model_name: str = "openai/whisper-tiny",
        downsample_k: int = 5,
        projector_hidden_dim: int = 2048,
        freeze_language_model: bool = False,
        trust_remote_code: bool = True,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.language_model_name = language_model_name
        self.whisper_model_name = whisper_model_name
        self.downsample_k = downsample_k
        self.projector_hidden_dim = projector_hidden_dim
        self.freeze_language_model = freeze_language_model
        self.trust_remote_code = trust_remote_code

        # Load language model config to inherit tied weights setting
        from transformers import AutoConfig
        self.language_model_config = AutoConfig.from_pretrained(
            language_model_name, trust_remote_code=trust_remote_code
        )

        # Critical: inherit tie_word_embeddings from language model
        self.tie_word_embeddings = self.language_model_config.tie_word_embeddings


class WhisperInputLM(PreTrainedModel):
    """
    Language model with Whisper speech input capability.

    Architecture:
        Audio → Frozen Whisper Encoder → Downsample → Trainable Projector → LM Embeddings
        Text → LM Embeddings

    The model processes sequences like:
        <|im_start|>user\nAudio: <whisper_embeddings>\n{text}<|im_end|>\n<|im_start|>assistant\n{text}<|im_end|>
    """
    config_class = WhisperInputLMConfig
    base_model_prefix = "language_model"

    def __init__(self, config: WhisperInputLMConfig, device: str = "cuda"):
        super().__init__(config)

        self.downsample_k = config.downsample_k

        # Load language model
        print(f"Loading language model: {config.language_model_name}")
        self.language_model = AutoModelForCausalLM.from_pretrained(
            config.language_model_name,
            trust_remote_code=config.trust_remote_code,
        ).to(device)

        self.lm_hidden_size = self.language_model.config.hidden_size

        # Load Whisper encoder (frozen)
        print(f"Loading Whisper encoder: {config.whisper_model_name}")
        self.whisper_processor = WhisperProcessor.from_pretrained(config.whisper_model_name)
        self.whisper_model = WhisperModel.from_pretrained(config.whisper_model_name).to(device)

        # Freeze Whisper encoder
        for param in self.whisper_model.parameters():
            param.requires_grad = False
        self.whisper_model.eval()

        self.whisper_hidden_size = self.whisper_model.config.d_model
        self.whisper_sample_rate = 16000

        # Create trainable projector (following slam_asr_pytorch architecture)
        # Input: whisper_hidden_size * downsample_k
        # Output: lm_hidden_size
        projector_input_dim = self.whisper_hidden_size * config.downsample_k

        print(f"Creating projector: {projector_input_dim} -> {config.projector_hidden_dim} -> {self.lm_hidden_size}")
        self.audio_projector = nn.Sequential(
            nn.Linear(projector_input_dim, config.projector_hidden_dim),
            nn.ReLU(),
            nn.Linear(config.projector_hidden_dim, self.lm_hidden_size),
        ).to(device)

        # Optionally freeze language model
        if config.freeze_language_model:
            for param in self.language_model.parameters():
                param.requires_grad = False

        # Print trainable parameters
        self._print_trainable_parameters()

        # Important: Mark output embeddings as initialized to prevent re-initialization
        # This prevents tied weights from being broken
        if hasattr(self.language_model, 'get_output_embeddings'):
            output_emb = self.language_model.get_output_embeddings()
            if output_emb is not None:
                output_emb._is_hf_initialized = True

    def _print_trainable_parameters(self):
        """Print information about trainable parameters."""
        trainable_params = 0
        all_params = 0

        print("\n=== Trainable Parameters ===")
        for name, param in self.named_parameters():
            all_params += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
                print(f"  {name}: {param.shape}")

        print(f"\nTotal params: {all_params:,}")
        print(f"Trainable params: {trainable_params:,}")
        print(f"Frozen params: {all_params - trainable_params:,}")
        print(f"Trainable %: {100 * trainable_params / all_params:.2f}%\n")

    @torch.inference_mode()
    def extract_whisper_embeddings(
        self,
        audio_arrays: list,
        sample_rates: list,
    ) -> torch.Tensor:
        """
        Extract and project Whisper embeddings from audio.

        Args:
            audio_arrays: List of audio waveforms (numpy arrays or lists)
            sample_rates: List of sample rates

        Returns:
            Projected embeddings of shape [batch_size, num_frames, lm_hidden_size]
        """
        import numpy as np
        import torchaudio

        # Preprocess audio
        processed_waveforms = []
        for waveform, sample_rate in zip(audio_arrays, sample_rates):
            # Convert to numpy
            if isinstance(waveform, list):
                waveform = np.array(waveform, dtype=np.float32)
            elif isinstance(waveform, torch.Tensor):
                waveform = waveform.numpy()

            # Convert to tensor
            waveform_tensor = torch.from_numpy(waveform)

            # Resample if needed
            if sample_rate != self.whisper_sample_rate:
                waveform_tensor = torchaudio.functional.resample(
                    waveform_tensor, sample_rate, self.whisper_sample_rate
                )

            # Handle multi-channel
            if waveform_tensor.ndim == 2:
                waveform_tensor = waveform_tensor.mean(dim=0)

            processed_waveforms.append(waveform_tensor.numpy())

        # Process with Whisper (with padding to 30 seconds)
        inputs = self.whisper_processor(
            processed_waveforms,
            sampling_rate=self.whisper_sample_rate,
            return_tensors="pt",
        )

        input_features = inputs.input_features.to(self.language_model.device)

        # Extract encoder outputs
        with torch.no_grad():
            encoder_outputs = self.whisper_model.encoder(input_features).last_hidden_state
            # Shape: [B, T_whisper, D]

        # Downsample by factor K
        batch_size, seq_len, hidden_dim = encoder_outputs.shape
        num_windows = seq_len // self.downsample_k
        trimmed_len = num_windows * self.downsample_k

        if trimmed_len < seq_len:
            encoder_outputs = encoder_outputs[:, :trimmed_len, :]

        # Reshape: [B, T//K, K, D] -> [B, T//K, K*D]
        downsampled = encoder_outputs.unfold(1, self.downsample_k, self.downsample_k).flatten(2)

        # Project to LM embedding space (trainable)
        projected = self.audio_projector(downsampled)
        # Shape: [B, T//K, lm_hidden_size]

        return projected

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        **kwargs
    ):
        """
        Forward pass. Can accept either input_ids or inputs_embeds.

        For training, the data collator will provide inputs_embeds with audio injected.
        """
        return self.language_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            inputs_embeds=inputs_embeds,
            **kwargs
        )

    def generate(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor, **kwargs):
        """Generation with embedded inputs."""
        return self.language_model.generate(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            **kwargs
        )

    # Required methods for PreTrainedModel
    def get_input_embeddings(self):
        """Get input embeddings from language model."""
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        """Set input embeddings in language model."""
        self.language_model.set_input_embeddings(value)

    def get_output_embeddings(self):
        """Get output embeddings from language model."""
        return self.language_model.get_output_embeddings()

    def set_output_embeddings(self, new_embeddings):
        """Set output embeddings in language model."""
        self.language_model.set_output_embeddings(new_embeddings)

    def save_pretrained(self, save_directory: str, **kwargs):
        """Save model, config, and projector."""
        from pathlib import Path
        save_path = Path(save_directory)
        save_path.mkdir(parents=True, exist_ok=True)

        # Save config
        self.config.save_pretrained(save_path)

        # Save language model
        self.language_model.save_pretrained(save_path / "language_model")

        # Save projector and Whisper config
        torch.save({
            'audio_projector': self.audio_projector.state_dict(),
        }, save_path / "audio_projector.pt")

        print(f"Model saved to {save_directory}")

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str,
        device: str = "cuda",
        **kwargs
    ):
        """Load model from pretrained checkpoint."""
        from pathlib import Path
        model_path = Path(pretrained_model_name_or_path)

        # Load config
        config = WhisperInputLMConfig.from_pretrained(model_path)

        # Update language model name to point to saved checkpoint
        config.language_model_name = str(model_path / "language_model")

        # Create model instance
        model = cls(config, device=device)

        # Load projector weights
        projector_path = model_path / "audio_projector.pt"
        if projector_path.exists():
            checkpoint = torch.load(projector_path, map_location=device)
            model.audio_projector.load_state_dict(checkpoint['audio_projector'])
            print(f"Loaded audio projector from {projector_path}")
        else:
            print(f"Warning: No audio projector found at {projector_path}")

        return model

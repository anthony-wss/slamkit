"""
Speech-to-Speech Language Model for multi-turn audio input -> text + speech output.

Uses a frozen Whisper encoder with a trainable projector to convert
speech embeddings to the language model's embedding space, and extends
the vocabulary with WavTokenizer tokens for speech output.
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, WhisperModel, WhisperProcessor, AutoTokenizer
from transformers import PreTrainedModel, PretrainedConfig
from typing import Optional, List


# Modality tokens
TEXT_START_TOKEN = "<text>"
TEXT_END_TOKEN = "</text>"
SPEECH_START_TOKEN = "<speech>"
SPEECH_END_TOKEN = "</speech>"
MODALITY_TOKENS = [TEXT_START_TOKEN, TEXT_END_TOKEN, SPEECH_START_TOKEN, SPEECH_END_TOKEN]


class Speech2SpeechLMConfig(PretrainedConfig):
    """Configuration class for Speech2SpeechLM."""
    model_type = "speech2speech_lm"
    is_composition = True

    def __init__(
        self,
        language_model_name: str = "Qwen/Qwen3-0.6B",
        whisper_model_name: str = "openai/whisper-tiny",
        downsample_k: int = 5,
        projector_hidden_dim: int = 2048,
        wavtokenizer_vocab_size: int = 4096,
        freeze_language_model: bool = False,
        trust_remote_code: bool = True,
        **kwargs
    ):
        super().__init__(**kwargs)
        self.language_model_name = language_model_name
        self.whisper_model_name = whisper_model_name
        self.downsample_k = downsample_k
        self.projector_hidden_dim = projector_hidden_dim
        self.wavtokenizer_vocab_size = wavtokenizer_vocab_size
        self.freeze_language_model = freeze_language_model
        self.trust_remote_code = trust_remote_code

        # Load language model config to inherit tied weights setting
        from transformers import AutoConfig
        self.language_model_config = AutoConfig.from_pretrained(
            language_model_name, trust_remote_code=trust_remote_code
        )

        # Critical: inherit tie_word_embeddings from language model
        self.tie_word_embeddings = self.language_model_config.tie_word_embeddings


def create_extended_tokenizer(
    base_model_name: str = "Qwen/Qwen3-0.6B",
    wavtokenizer_vocab_size: int = 4096,
    trust_remote_code: bool = True
):
    """
    Create tokenizer with extended vocabulary for speech-to-speech.

    Adds:
        - Modality tokens: <text>, </text>, <speech>, </speech>
        - WavTokenizer tokens: <W0>, <W1>, ..., <W{wavtokenizer_vocab_size-1}>

    Returns:
        Extended tokenizer with new special tokens added
    """
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=trust_remote_code)

    # Add modality tokens
    wav_tokens = [f"<W{i}>" for i in range(wavtokenizer_vocab_size)]
    all_new_tokens = MODALITY_TOKENS + wav_tokens

    num_added = tokenizer.add_tokens(all_new_tokens, special_tokens=True)
    print(f"Added {num_added} new tokens to tokenizer")
    print(f"  - Modality tokens: {len(MODALITY_TOKENS)}")
    print(f"  - WavTokenizer tokens: {len(wav_tokens)}")
    print(f"New vocabulary size: {len(tokenizer)}")

    return tokenizer


class Speech2SpeechLM(PreTrainedModel):
    """
    Multi-turn speech-to-speech language model.

    Architecture:
        Audio → Frozen Whisper Encoder → Downsample → Trainable Projector → LM Embeddings
        Text → LM Embeddings
        Output → Text + WavTokenizer Speech Tokens

    Input sequence format:
        <|im_start|>model
        Audio: [whisper_embeddings]
        {text}<|im_end|>
        <|im_start|>user
        Audio: [whisper_embeddings]
        {text}<|im_end|>
        <|im_start|>assistant

    Output format:
        <text>{response_text}</text>
        <speech><W123><W456>...</speech><|im_end|>
    """
    config_class = Speech2SpeechLMConfig
    base_model_prefix = "language_model"

    def __init__(self, config: Speech2SpeechLMConfig, device: str = "cuda"):
        super().__init__(config)

        self.downsample_k = config.downsample_k
        self.wavtokenizer_vocab_size = config.wavtokenizer_vocab_size

        # Create extended tokenizer first to get new vocab size
        self.tokenizer = create_extended_tokenizer(
            config.language_model_name,
            config.wavtokenizer_vocab_size,
            config.trust_remote_code
        )
        self.base_vocab_size = len(self.tokenizer) - len(MODALITY_TOKENS) - config.wavtokenizer_vocab_size

        # Load language model
        print(f"Loading language model: {config.language_model_name}")
        self.language_model = AutoModelForCausalLM.from_pretrained(
            config.language_model_name,
            trust_remote_code=config.trust_remote_code,
        ).to(device)

        # Resize embeddings for extended vocabulary
        original_vocab_size = self.language_model.config.vocab_size
        new_vocab_size = len(self.tokenizer)
        if new_vocab_size > original_vocab_size:
            print(f"Resizing embeddings: {original_vocab_size} -> {new_vocab_size}")
            self.language_model.resize_token_embeddings(new_vocab_size)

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

        # Create trainable projector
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

        # Store token IDs for convenience
        self._cache_special_token_ids()

        # Print trainable parameters
        self._print_trainable_parameters()

        # Mark output embeddings as initialized
        if hasattr(self.language_model, 'get_output_embeddings'):
            output_emb = self.language_model.get_output_embeddings()
            if output_emb is not None:
                output_emb._is_hf_initialized = True

    def _cache_special_token_ids(self):
        """Cache special token IDs for quick access."""
        self.text_start_id = self.tokenizer.convert_tokens_to_ids(TEXT_START_TOKEN)
        self.text_end_id = self.tokenizer.convert_tokens_to_ids(TEXT_END_TOKEN)
        self.speech_start_id = self.tokenizer.convert_tokens_to_ids(SPEECH_START_TOKEN)
        self.speech_end_id = self.tokenizer.convert_tokens_to_ids(SPEECH_END_TOKEN)

        # First WavTokenizer token ID
        self.wav_token_offset = self.tokenizer.convert_tokens_to_ids("<W0>")

        print(f"Special token IDs:")
        print(f"  <text>: {self.text_start_id}, </text>: {self.text_end_id}")
        print(f"  <speech>: {self.speech_start_id}, </speech>: {self.speech_end_id}")
        print(f"  WavTokenizer offset (<W0>): {self.wav_token_offset}")

    def wav_tokens_to_ids(self, wav_tokens: torch.Tensor) -> torch.Tensor:
        """Convert WavTokenizer token values (0-4095) to vocabulary IDs."""
        return wav_tokens + self.wav_token_offset

    def ids_to_wav_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Convert vocabulary IDs to WavTokenizer token values (0-4095)."""
        return token_ids - self.wav_token_offset

    def _print_trainable_parameters(self):
        """Print information about trainable parameters."""
        trainable_params = 0
        all_params = 0

        print("\n=== Trainable Parameters ===")
        for name, param in self.named_parameters():
            all_params += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
                # Only print first few to avoid clutter
                if trainable_params < 100_000_000:
                    print(f"  {name}: {param.shape}")

        print(f"\nTotal params: {all_params:,}")
        print(f"Trainable params: {trainable_params:,}")
        print(f"Frozen params: {all_params - trainable_params:,}")
        print(f"Trainable %: {100 * trainable_params / all_params:.2f}%\n")

    @torch.no_grad()
    def extract_whisper_features(
        self,
        audio_arrays: List,
        sample_rates: List[int],
    ) -> torch.Tensor:
        """
        Extract and downsample Whisper features without projection.

        The projection step is intentionally omitted so that the trainable
        audio_projector can be called inside forward() where DDP can track
        its gradients.

        Args:
            audio_arrays: List of audio waveforms (numpy arrays or lists)
            sample_rates: List of sample rates

        Returns:
            Downsampled features of shape [batch_size, num_frames, whisper_hidden_size * downsample_k]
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

        # Process with Whisper
        inputs = self.whisper_processor(
            processed_waveforms,
            sampling_rate=self.whisper_sample_rate,
            return_tensors="pt",
        )

        input_features = inputs.input_features.to(self.language_model.device)

        # Extract encoder outputs (frozen Whisper)
        encoder_outputs = self.whisper_model.encoder(input_features).last_hidden_state

        # Downsample by factor K
        batch_size, seq_len, hidden_dim = encoder_outputs.shape
        num_windows = seq_len // self.downsample_k
        trimmed_len = num_windows * self.downsample_k

        if trimmed_len < seq_len:
            encoder_outputs = encoder_outputs[:, :trimmed_len, :]

        # Reshape: [B, T//K, K, D] -> [B, T//K, K*D]
        downsampled = encoder_outputs.unfold(1, self.downsample_k, self.downsample_k).flatten(2)

        return downsampled

    @torch.no_grad()
    def extract_whisper_embeddings(
        self,
        audio_arrays: List,
        sample_rates: List[int],
    ) -> torch.Tensor:
        """
        Extract, downsample, and project Whisper embeddings (convenience for inference).

        For training, use extract_whisper_features() in the collator and let
        forward() apply the projector so gradients flow correctly.

        Args:
            audio_arrays: List of audio waveforms (numpy arrays or lists)
            sample_rates: List of sample rates

        Returns:
            Projected embeddings of shape [batch_size, num_frames, lm_hidden_size]
        """
        features = self.extract_whisper_features(audio_arrays, sample_rates)
        return self.audio_projector(features)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        audio_features: Optional[torch.Tensor] = None,
        audio_batch_indices: Optional[torch.Tensor] = None,
        audio_seq_positions: Optional[torch.Tensor] = None,
        **kwargs
    ):
        """
        Forward pass. Can accept either input_ids or inputs_embeds.

        For training, the data collator provides:
          - input_ids: token IDs with placeholders at audio positions
          - audio_features: raw Whisper features [N, feat_dim]
          - audio_batch_indices: batch index for each audio frame [N]
          - audio_seq_positions: sequence position for each audio frame [N]

        The embedding lookup and audio_projector are applied here (inside
        forward) so that gradients flow through token embeddings and DDP
        can track the audio_projector gradients.
        """
        # Step 1: Convert input_ids to inputs_embeds (inside autograd graph)
        if inputs_embeds is None and input_ids is not None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
            input_ids = None  # Use inputs_embeds from here on

        # Step 2: Splice projected audio features into embedding positions
        if audio_features is not None and audio_features.numel() > 0:
            projected = self.audio_projector(audio_features)  # [N, lm_hidden_size]
            projected = projected.to(inputs_embeds.dtype)

            B, L, D = inputs_embeds.shape
            flat_idx = audio_batch_indices * L + audio_seq_positions
            flat_idx_exp = flat_idx.unsqueeze(1).expand(-1, D)

            # Zero out placeholder embeddings at audio positions, then add projected
            audio_mask = torch.zeros(B * L, 1, device=inputs_embeds.device, dtype=inputs_embeds.dtype)
            audio_mask.scatter_(0, flat_idx.unsqueeze(1), 1.0)
            inputs_embeds = inputs_embeds * (1 - audio_mask.view(B, L, 1))

            projected_dense = torch.zeros(
                B * L, D, device=projected.device, dtype=projected.dtype
            ).scatter(0, flat_idx_exp, projected).view(B, L, D)
            inputs_embeds = inputs_embeds + projected_dense

        return self.language_model(
            input_ids=None,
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
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.language_model.get_output_embeddings()

    def set_output_embeddings(self, new_embeddings):
        self.language_model.set_output_embeddings(new_embeddings)

    def save_pretrained(self, save_directory: str, **kwargs):
        """Save model, config, tokenizer, and projector."""
        from pathlib import Path
        save_path = Path(save_directory)
        save_path.mkdir(parents=True, exist_ok=True)

        # Save config
        self.config.save_pretrained(save_path)

        # Save tokenizer
        self.tokenizer.save_pretrained(save_path / "tokenizer")

        # Save language model
        self.language_model.save_pretrained(save_path / "language_model")

        # Save projector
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
        config = Speech2SpeechLMConfig.from_pretrained(model_path)

        # Update language model name to point to saved checkpoint
        config.language_model_name = str(model_path / "language_model")

        # Create model instance (this will create a fresh tokenizer)
        model = cls(config, device=device)

        # Load saved tokenizer
        tokenizer_path = model_path / "tokenizer"
        if tokenizer_path.exists():
            model.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
            model._cache_special_token_ids()
            print(f"Loaded tokenizer from {tokenizer_path}")

        # Load projector weights
        projector_path = model_path / "audio_projector.pt"
        if projector_path.exists():
            checkpoint = torch.load(projector_path, map_location=device)
            model.audio_projector.load_state_dict(checkpoint['audio_projector'])
            print(f"Loaded audio projector from {projector_path}")
        else:
            print(f"Warning: No audio projector found at {projector_path}")

        return model

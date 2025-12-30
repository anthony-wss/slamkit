"""
Data collator for Whisper input training.

Handles on-the-fly Whisper embedding extraction and sequence construction.
"""

import torch
import numpy as np
from typing import List, Dict, Any
from transformers import PreTrainedTokenizer
from dataclasses import dataclass


@dataclass
class WhisperInputDataCollator:
    """
    Data collator for speech+text input -> text output training.

    Supports three modes:
        - "random": Randomly include transcription based on transcription_rate
        - "with_both": Always include audio + transcription
        - "audio_only": Audio only (no transcription text)
        - "text_only": Text only (no audio embeddings, no "Audio: " prefix)

    Constructs sequences like:
        with_both: <|im_start|>user\nAudio: <whisper_embeddings>\nTranscription: {user_text}<|im_end|>\n<|im_start|>assistant\n{assistant_text}<|im_end|>
        audio_only: <|im_start|>user\nAudio: <whisper_embeddings><|im_end|>\n<|im_start|>assistant\n{assistant_text}<|im_end|>
        text_only: <|im_start|>user\n{user_text}<|im_end|>\n<|im_start|>assistant\n{assistant_text}<|im_end|>

    Only the assistant_text portion has labels (rest is masked with -100).
    """

    tokenizer: PreTrainedTokenizer
    model: Any  # WhisperInputLM
    max_length: int = 2048
    padding: str = "longest"
    mode: str = "random"  # Options: "random", "with_both", "audio_only", "text_only"
    transcription_rate: float = 0.5  # Probability of including transcription (only used when mode="random")

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """
        Process a batch of samples.

        Each feature should contain:
            - user_text: str
            - user_audio_path: str (or user_audio_array + user_audio_sr for direct arrays)
            - assistant_text: str
        """
        batch_size = len(features)

        # Extract audio and get Whisper embeddings (skip for text_only mode)
        audio_embeddings = None
        if self.mode != "text_only":
            audio_arrays = []
            audio_srs = []

            for feature in features:
                # Load audio
                if 'user_audio_array' in feature and 'user_audio_sr' in feature:
                    # Direct array (from parquet)
                    audio_array = feature['user_audio_array']
                    audio_sr = feature['user_audio_sr']
                elif 'user_audio_path' in feature:
                    # Load from file
                    import torchaudio
                    waveform, sr = torchaudio.load(feature['user_audio_path'])
                    if waveform.shape[0] > 1:
                        waveform = waveform.mean(dim=0, keepdim=True)
                    audio_array = waveform.squeeze(0).numpy()
                    audio_sr = sr
                else:
                    raise ValueError("Feature must contain either 'user_audio_path' or 'user_audio_array'+'user_audio_sr'")

                audio_arrays.append(audio_array)
                audio_srs.append(audio_sr)

            # Extract and project Whisper embeddings
            # Shape: [batch_size, num_frames, lm_hidden_size]
            audio_embeddings = self.model.extract_whisper_embeddings(audio_arrays, audio_srs)

        # Now construct sequences for each sample
        all_inputs_embeds = []
        all_attention_masks = []
        all_labels = []

        for i, feature in enumerate(features):
            user_text = feature['user_text']
            assistant_text = feature['assistant_text']

            # Determine whether to include transcription based on mode
            if self.mode == "random":
                include_transcription = np.random.rand() < self.transcription_rate
            elif self.mode == "with_both":
                include_transcription = True
            elif self.mode == "audio_only":
                include_transcription = False
            elif self.mode == "text_only":
                include_transcription = True  # Text-only mode always has text
            else:
                raise ValueError(f"Invalid mode: {self.mode}. Must be 'random', 'with_both', 'audio_only', or 'text_only'")

            # Build the sequence parts based on mode
            if self.mode == "text_only":
                # Text only: <|im_start|>user\n{user_text}<|im_end|>
                user_full = f"<|im_start|>user\n{user_text}<|im_end|>\n"
                assistant_full = f"<|im_start|>assistant\n{assistant_text}<|im_end|>"

                # Tokenize
                user_ids = self.tokenizer.encode(user_full, add_special_tokens=False)
                assistant_ids = self.tokenizer.encode(assistant_full, add_special_tokens=False)

                # Get embeddings for text tokens
                with torch.no_grad():
                    user_emb = self.model.language_model.get_input_embeddings()(
                        torch.tensor(user_ids, device=self.model.language_model.device)
                    )
                    assistant_emb = self.model.language_model.get_input_embeddings()(
                        torch.tensor(assistant_ids, device=self.model.language_model.device)
                    )

                # Concatenate embeddings: user + assistant (no audio)
                inputs_embeds = torch.cat([user_emb, assistant_emb], dim=0)

                # Labels: mask user portion, only train on assistant
                labels = torch.full((inputs_embeds.shape[0],), -100, dtype=torch.long)
                labels[len(user_ids):] = torch.tensor(assistant_ids, dtype=torch.long)

            else:
                # Modes with audio: with_both, audio_only, random
                audio_emb = audio_embeddings[i]  # [num_frames, lm_hidden_size]
                num_audio_frames = audio_emb.shape[0]

                user_prefix = "<|im_start|>user\nAudio: "

                if include_transcription:
                    # With transcription: <|im_start|>user\nAudio: <embeddings>\nTranscription: {user_text}<|im_end|>
                    user_suffix = f"\nTranscription: {user_text}<|im_end|>\n"
                else:
                    # Without transcription: <|im_start|>user\nAudio: <embeddings><|im_end|>
                    user_suffix = "<|im_end|>\n"

                assistant_full = f"<|im_start|>assistant\n{assistant_text}<|im_end|>"

                # Tokenize each part
                user_prefix_ids = self.tokenizer.encode(user_prefix, add_special_tokens=False)
                user_suffix_ids = self.tokenizer.encode(user_suffix, add_special_tokens=False)
                assistant_ids = self.tokenizer.encode(assistant_full, add_special_tokens=False)

                # Get embeddings for text tokens
                with torch.no_grad():
                    user_prefix_emb = self.model.language_model.get_input_embeddings()(
                        torch.tensor(user_prefix_ids, device=self.model.language_model.device)
                    )
                    user_suffix_emb = self.model.language_model.get_input_embeddings()(
                        torch.tensor(user_suffix_ids, device=self.model.language_model.device)
                    )
                    assistant_emb = self.model.language_model.get_input_embeddings()(
                        torch.tensor(assistant_ids, device=self.model.language_model.device)
                    )

                # Concatenate embeddings: user_prefix + audio + user_suffix + assistant
                inputs_embeds = torch.cat([
                    user_prefix_emb,
                    audio_emb,
                    user_suffix_emb,
                    assistant_emb
                ], dim=0)

                # Create labels
                # Mask everything except assistant response
                labels = torch.full((inputs_embeds.shape[0],), -100, dtype=torch.long)

                # Only assistant tokens have labels
                assistant_start_idx = len(user_prefix_ids) + num_audio_frames + len(user_suffix_ids)
                labels[assistant_start_idx:] = torch.tensor(assistant_ids, dtype=torch.long)

            # Create attention mask (all 1s, no padding yet)
            attention_mask = torch.ones(inputs_embeds.shape[0], dtype=torch.long)

            all_inputs_embeds.append(inputs_embeds)
            all_attention_masks.append(attention_mask)
            all_labels.append(labels)

        # Pad sequences to the same length
        max_len = max(emb.shape[0] for emb in all_inputs_embeds)

        # Truncate if too long
        if max_len > self.max_length:
            max_len = self.max_length

        # Pad embeddings, attention masks, and labels
        padded_inputs_embeds = []
        padded_attention_masks = []
        padded_labels = []

        for inputs_embeds, attention_mask, labels in zip(all_inputs_embeds, all_attention_masks, all_labels):
            seq_len = inputs_embeds.shape[0]

            # Truncate if needed
            if seq_len > max_len:
                inputs_embeds = inputs_embeds[:max_len]
                attention_mask = attention_mask[:max_len]
                labels = labels[:max_len]
                seq_len = max_len

            # Pad if needed
            if seq_len < max_len:
                pad_len = max_len - seq_len

                # Pad embeddings with zeros
                inputs_embeds = torch.cat([
                    inputs_embeds,
                    torch.zeros(pad_len, inputs_embeds.shape[1], device=inputs_embeds.device)
                ], dim=0)

                # Pad attention mask with zeros
                attention_mask = torch.cat([
                    attention_mask,
                    torch.zeros(pad_len, dtype=torch.long, device=attention_mask.device)
                ], dim=0)

                # Pad labels with -100
                labels = torch.cat([
                    labels,
                    torch.full((pad_len,), -100, dtype=torch.long, device=labels.device)
                ], dim=0)

            padded_inputs_embeds.append(inputs_embeds)
            padded_attention_masks.append(attention_mask)
            padded_labels.append(labels)

        # Stack into batch tensors
        batch_inputs_embeds = torch.stack(padded_inputs_embeds, dim=0)
        batch_attention_masks = torch.stack(padded_attention_masks, dim=0)
        batch_labels = torch.stack(padded_labels, dim=0)

        return {
            "inputs_embeds": batch_inputs_embeds,
            "attention_mask": batch_attention_masks,
            "labels": batch_labels,
        }

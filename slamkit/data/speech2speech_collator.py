"""
Data collator for Speech-to-Speech training.

Handles on-the-fly Whisper embedding extraction for multi-turn context
and WavTokenizer token output formatting.
"""

import torch
import numpy as np
import torchaudio
import time
import gc
from collections import OrderedDict
from typing import List, Dict, Any, Optional, Set
from transformers import PreTrainedTokenizer
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Speech2SpeechDataCollator:
    """
    Data collator for multi-turn speech input -> text + speech output training.

    Constructs sequences like:
        <|im_start|>model
        Audio: [whisper_embeddings]
        {context_text}<|im_end|>
        <|im_start|>user
        Audio: [whisper_embeddings]
        {user_text}<|im_end|>
        <|im_start|>assistant
        <text>{response_text}</text>
        <speech><W123><W456>...</speech><|im_end|>

    Only the assistant response portion has labels (rest is masked with -100).
    """

    tokenizer: PreTrainedTokenizer
    model: Any  # Speech2SpeechLM
    audio_base_path: str  # Path to FLAC files
    wavtokenizer_tokens_path: str  # Path to pre-extracted WavTokenizer .pt files
    max_length: int = 4096
    max_context_turns: int = 3  # Limit context turns for memory
    wavtokenizer_frame_rate: int = 40  # WavTokenizer frame rate in Hz
    padding: str = "longest"

    # LRU cache size limits to prevent OOM
    max_audio_cache_size: int = 5  # Max number of audio files to cache
    max_wavtokenizer_cache_size: int = 20  # Max number of token files to cache

    # Retry settings for transient errors
    max_retries: int = 3  # Max retries for file loading
    retry_delay: float = 0.1  # Delay between retries in seconds

    # Cache for loaded WavTokenizer tokens (podcast_id -> tensor) - LRU ordered
    _wavtokenizer_cache: OrderedDict = field(default_factory=OrderedDict)

    # Cache for loaded audio files (podcast_id -> (waveform, sr)) - LRU ordered
    _audio_cache: OrderedDict = field(default_factory=OrderedDict)

    # Cache for files that consistently fail to load (to avoid repeated retries)
    _failed_files: Set[str] = field(default_factory=set)

    def _get_podcast_id(self, metadata: Dict) -> str:
        """Extract podcast ID from metadata."""
        return metadata.get('podcast_id', '0001')

    def _load_wavtokenizer_tokens(self, podcast_id: str) -> torch.Tensor:
        """Load pre-extracted WavTokenizer tokens for a podcast with LRU caching."""
        if podcast_id in self._wavtokenizer_cache:
            # Move to end (most recently used)
            self._wavtokenizer_cache.move_to_end(podcast_id)
            return self._wavtokenizer_cache[podcast_id]

        # Check if this file has consistently failed
        wav_key = f"wav_{podcast_id}"
        if wav_key in self._failed_files:
            raise RuntimeError(f"WavTokenizer tokens for podcast_id={podcast_id} have previously failed to load")

        # Pad podcast ID to 4 digits
        padded_id = podcast_id.zfill(4)
        path = Path(self.wavtokenizer_tokens_path) / f"MSP-PODCAST_{padded_id}.pt"

        if not path.exists():
            self._failed_files.add(wav_key)
            raise FileNotFoundError(f"WavTokenizer tokens not found: {path}")

        # Retry logic for transient errors
        last_error = None
        for attempt in range(self.max_retries):
            try:
                if attempt > 0:
                    gc.collect()
                    time.sleep(self.retry_delay * (attempt + 1))

                tokens = torch.load(path, map_location='cpu', weights_only=True)
                # Shape: [1, 1, num_tokens] -> [num_tokens]
                tokens = tokens.squeeze()

                # Evict oldest entry if cache is full
                while len(self._wavtokenizer_cache) >= self.max_wavtokenizer_cache_size:
                    self._wavtokenizer_cache.popitem(last=False)

                self._wavtokenizer_cache[podcast_id] = tokens
                return tokens

            except Exception as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    print(f"Warning: Retry {attempt + 1}/{self.max_retries} loading WavTokenizer for podcast_id={podcast_id}: {e}")

        # All retries failed
        self._failed_files.add(wav_key)
        raise RuntimeError(f"Failed to load WavTokenizer tokens for podcast_id={podcast_id} after {self.max_retries} retries: {last_error}")

    def _load_audio(self, podcast_id: str) -> tuple:
        """Load audio file for a podcast with LRU caching and retry logic."""
        if podcast_id in self._audio_cache:
            # Move to end (most recently used)
            self._audio_cache.move_to_end(podcast_id)
            return self._audio_cache[podcast_id]

        # Check if this file has consistently failed
        if podcast_id in self._failed_files:
            raise RuntimeError(f"Audio file for podcast_id={podcast_id} has previously failed to load")

        padded_id = podcast_id.zfill(4)
        path = Path(self.audio_base_path) / f"MSP-PODCAST_{padded_id}.flac"

        if not path.exists():
            self._failed_files.add(podcast_id)
            raise FileNotFoundError(f"Audio file not found: {path}")

        # Retry logic for transient errors (e.g., FLAC decoder sync issues)
        last_error = None
        for attempt in range(self.max_retries):
            try:
                # Clear audio cache before retry to free memory
                if attempt > 0:
                    gc.collect()
                    time.sleep(self.retry_delay * (attempt + 1))

                waveform, sr = torchaudio.load(str(path))

                # Evict oldest entry if cache is full
                while len(self._audio_cache) >= self.max_audio_cache_size:
                    self._audio_cache.popitem(last=False)

                self._audio_cache[podcast_id] = (waveform, sr)
                return (waveform, sr)

            except Exception as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    print(f"Warning: Retry {attempt + 1}/{self.max_retries} for podcast_id={podcast_id}: {e}")

        # All retries failed
        self._failed_files.add(podcast_id)
        raise RuntimeError(f"Failed to load audio for podcast_id={podcast_id} after {self.max_retries} retries: {last_error}")

    def _extract_audio_segment(
        self,
        podcast_id: str,
        start_time: float,
        end_time: float
    ) -> tuple:
        """Extract audio segment from podcast file."""
        waveform, sr = self._load_audio(podcast_id)

        # Calculate sample indices
        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)

        # Extract segment
        segment = waveform[:, start_sample:end_sample]

        # Convert to mono if needed
        if segment.shape[0] > 1:
            segment = segment.mean(dim=0, keepdim=True)

        return segment.squeeze(0).numpy(), sr

    def _extract_wavtokenizer_segment(
        self,
        podcast_id: str,
        start_time: float,
        end_time: float
    ) -> torch.Tensor:
        """Extract WavTokenizer tokens for a time segment."""
        full_tokens = self._load_wavtokenizer_tokens(podcast_id)

        # Calculate token indices (40Hz frame rate)
        start_idx = int(start_time * self.wavtokenizer_frame_rate)
        end_idx = int(end_time * self.wavtokenizer_frame_rate)

        # Clamp to valid range
        start_idx = max(0, start_idx)
        end_idx = min(len(full_tokens), end_idx)

        return full_tokens[start_idx:end_idx]

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """
        Process a batch of samples.

        Each feature should contain:
            - context: List[{role, text, start, end}]
            - user_input: {start, end, text}
            - model_response: {start, end, text}
            - metadata: {podcast_id, ...}

        Returns dict with inputs_embeds, attention_mask, labels, and audio
        feature tensors for the model's forward() to project via audio_projector.
        """
        batch_size = len(features)

        all_inputs_embeds = []
        all_attention_masks = []
        all_labels = []
        all_audio_infos = []

        for i, feature in enumerate(features):
            try:
                podcast_id = feature.get('metadata', {}).get('podcast_id', 'unknown')
                inputs_embeds, labels, audio_infos = self._process_single_sample(feature)
                attention_mask = torch.ones(inputs_embeds.shape[0], dtype=torch.long)

                all_inputs_embeds.append(inputs_embeds)
                all_attention_masks.append(attention_mask)
                all_labels.append(labels)
                all_audio_infos.append(audio_infos)
            except Exception as e:
                # Skip samples that fail (e.g., missing files)
                podcast_id = feature.get('metadata', {}).get('podcast_id', 'unknown')
                print(f"Warning: Skipping sample {i} (podcast_id={podcast_id}) due to error: {e}")
                continue

        if len(all_inputs_embeds) == 0:
            # Get podcast IDs for debugging
            failed_ids = [f.get('metadata', {}).get('podcast_id', 'unknown') for f in features]
            raise RuntimeError(f"All {batch_size} samples in batch failed to process. Podcast IDs: {failed_ids}")

        # Pad sequences
        max_len = min(max(emb.shape[0] for emb in all_inputs_embeds), self.max_length)

        padded_inputs_embeds = []
        padded_attention_masks = []
        padded_labels = []

        for inputs_embeds, attention_mask, labels in zip(
            all_inputs_embeds, all_attention_masks, all_labels
        ):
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

                inputs_embeds = torch.cat([
                    inputs_embeds,
                    torch.zeros(pad_len, inputs_embeds.shape[1], device=inputs_embeds.device)
                ], dim=0)

                attention_mask = torch.cat([
                    attention_mask,
                    torch.zeros(pad_len, dtype=torch.long)
                ], dim=0)

                labels = torch.cat([
                    labels,
                    torch.full((pad_len,), -100, dtype=torch.long)
                ], dim=0)

            padded_inputs_embeds.append(inputs_embeds)
            padded_attention_masks.append(attention_mask)
            padded_labels.append(labels)

        # Build flattened audio feature tensors for model.forward()
        audio_features_list = []
        batch_indices_list = []
        seq_positions_list = []

        for batch_idx, audio_infos in enumerate(all_audio_infos):
            for start_pos, feat in audio_infos:
                num_frames = feat.shape[0]
                # Only include frames that fit within max_len
                effective_frames = min(num_frames, max_len - start_pos)
                if effective_frames <= 0:
                    continue
                audio_features_list.append(feat[:effective_frames])
                batch_indices_list.extend([batch_idx] * effective_frames)
                seq_positions_list.extend(range(start_pos, start_pos + effective_frames))

        device = padded_inputs_embeds[0].device

        if audio_features_list:
            audio_features = torch.cat(audio_features_list, dim=0)
            audio_batch_indices = torch.tensor(batch_indices_list, dtype=torch.long, device=device)
            audio_seq_positions = torch.tensor(seq_positions_list, dtype=torch.long, device=device)
        else:
            feat_dim = self.model.whisper_hidden_size * self.model.downsample_k
            audio_features = torch.empty(0, feat_dim, device=device)
            audio_batch_indices = torch.empty(0, dtype=torch.long, device=device)
            audio_seq_positions = torch.empty(0, dtype=torch.long, device=device)

        return {
            "inputs_embeds": torch.stack(padded_inputs_embeds, dim=0),
            "attention_mask": torch.stack(padded_attention_masks, dim=0),
            "labels": torch.stack(padded_labels, dim=0),
            "audio_features": audio_features,
            "audio_batch_indices": audio_batch_indices,
            "audio_seq_positions": audio_seq_positions,
        }

    def _process_single_sample(self, feature: Dict) -> tuple:
        """
        Process a single sample.

        Returns:
            (inputs_embeds, labels, audio_infos) where audio_infos is a list of
            (seq_position, raw_whisper_features) tuples for audio segments.
            The raw features will be projected by the model's audio_projector
            inside forward() so that gradients flow correctly.
        """
        context = feature.get('context', [])
        user_input = feature['user_input']
        model_response = feature['model_response']
        metadata = feature.get('metadata', {})

        podcast_id = self._get_podcast_id(metadata)

        # Limit context turns
        if len(context) > self.max_context_turns:
            context = context[-self.max_context_turns:]

        # Collect all audio segments for batch Whisper processing
        audio_segments = []
        audio_srs = []

        # Context turns
        for turn in context:
            audio, sr = self._extract_audio_segment(
                podcast_id, turn['start'], turn['end']
            )
            audio_segments.append(audio)
            audio_srs.append(sr)

        # User input
        user_audio, user_sr = self._extract_audio_segment(
            podcast_id, user_input['start'], user_input['end']
        )
        audio_segments.append(user_audio)
        audio_srs.append(user_sr)

        # Extract raw Whisper features (no projection - projection happens in forward())
        if audio_segments:
            all_audio_features = self.model.extract_whisper_features(audio_segments, audio_srs)
        else:
            all_audio_features = None

        device = self.model.language_model.device

        # Build the sequence with zero placeholders for audio positions
        all_embeds = []
        all_token_ids = []  # For label creation
        audio_infos = []  # (seq_position, raw_features) tuples
        current_pos = 0

        # Process context turns
        for i, turn in enumerate(context):
            role = turn['role']
            text = turn['text']

            # Turn prefix: <|im_start|>{role}\nAudio:
            prefix = f"<|im_start|>{role}\nAudio: "
            prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False)

            # Turn suffix: \n{text}<|im_end|>\n
            suffix = f"\n{text}<|im_end|>\n"
            suffix_ids = self.tokenizer.encode(suffix, add_special_tokens=False)

            # Get text embeddings
            with torch.no_grad():
                prefix_emb = self.model.get_input_embeddings()(
                    torch.tensor(prefix_ids, device=device)
                )
                suffix_emb = self.model.get_input_embeddings()(
                    torch.tensor(suffix_ids, device=device)
                )

            all_embeds.append(prefix_emb)
            current_pos += len(prefix_ids)

            # Audio: zero placeholder + record raw features for forward()
            if all_audio_features is not None:
                audio_feat = all_audio_features[i]  # [num_frames, feat_dim]
                num_frames = audio_feat.shape[0]
                placeholder = torch.zeros(
                    num_frames, self.model.lm_hidden_size,
                    device=device, dtype=prefix_emb.dtype
                )
                all_embeds.append(placeholder)
                audio_infos.append((current_pos, audio_feat))
                current_pos += num_frames

            all_embeds.append(suffix_emb)
            current_pos += len(suffix_ids)

            # Labels for context (all masked)
            num_audio = all_audio_features[i].shape[0] if all_audio_features is not None else 0
            turn_labels = [-100] * (len(prefix_ids) + num_audio + len(suffix_ids))
            all_token_ids.extend(turn_labels)

        # Process user input
        user_prefix = "<|im_start|>user\nAudio: "
        user_prefix_ids = self.tokenizer.encode(user_prefix, add_special_tokens=False)

        user_suffix = f"\n{user_input['text']}<|im_end|>\n"
        user_suffix_ids = self.tokenizer.encode(user_suffix, add_special_tokens=False)

        with torch.no_grad():
            user_prefix_emb = self.model.get_input_embeddings()(
                torch.tensor(user_prefix_ids, device=device)
            )
            user_suffix_emb = self.model.get_input_embeddings()(
                torch.tensor(user_suffix_ids, device=device)
            )

        all_embeds.append(user_prefix_emb)
        current_pos += len(user_prefix_ids)

        # User audio: zero placeholder + record raw features
        if all_audio_features is not None:
            user_audio_feat = all_audio_features[-1]
            user_num_frames = user_audio_feat.shape[0]
            user_placeholder = torch.zeros(
                user_num_frames, self.model.lm_hidden_size,
                device=device, dtype=user_prefix_emb.dtype
            )
            all_embeds.append(user_placeholder)
            audio_infos.append((current_pos, user_audio_feat))
            current_pos += user_num_frames

        all_embeds.append(user_suffix_emb)
        current_pos += len(user_suffix_ids)

        user_num_audio = all_audio_features[-1].shape[0] if all_audio_features is not None else 0
        user_labels = [-100] * (len(user_prefix_ids) + user_num_audio + len(user_suffix_ids))
        all_token_ids.extend(user_labels)

        # Process assistant response (this is where we compute loss)
        assistant_prefix = "<|im_start|>assistant\n<text>"
        assistant_prefix_ids = self.tokenizer.encode(assistant_prefix, add_special_tokens=False)

        # Response text
        response_text = model_response['text']
        text_content_ids = self.tokenizer.encode(response_text, add_special_tokens=False)

        # Text end + speech start
        text_to_speech = "</text>\n<speech>"
        text_to_speech_ids = self.tokenizer.encode(text_to_speech, add_special_tokens=False)

        # Get WavTokenizer tokens for response
        wav_tokens = self._extract_wavtokenizer_segment(
            podcast_id, model_response['start'], model_response['end']
        )

        # Convert WavTokenizer tokens to vocabulary IDs
        wav_token_ids = self.model.wav_tokens_to_ids(wav_tokens).tolist()

        # Speech end + turn end
        speech_end = "</speech><|im_end|>"
        speech_end_ids = self.tokenizer.encode(speech_end, add_special_tokens=False)

        # Combine all assistant token IDs
        assistant_token_ids = (
            assistant_prefix_ids +
            text_content_ids +
            text_to_speech_ids +
            wav_token_ids +
            speech_end_ids
        )

        # Get embeddings for assistant response
        with torch.no_grad():
            assistant_emb = self.model.get_input_embeddings()(
                torch.tensor(assistant_token_ids, device=device)
            )

        all_embeds.append(assistant_emb)

        # Labels for assistant: mask prefix, compute loss on content
        # Loss on: text content, text_to_speech markers, wav tokens, speech end
        assistant_labels = (
            [-100] * len(assistant_prefix_ids) +  # Mask <|im_start|>assistant\n<text>
            text_content_ids +                      # Predict text content
            text_to_speech_ids +                    # Predict </text>\n<speech>
            wav_token_ids +                         # Predict speech tokens
            speech_end_ids                          # Predict </speech><|im_end|>
        )
        all_token_ids.extend(assistant_labels)

        # Concatenate all embeddings
        inputs_embeds = torch.cat(all_embeds, dim=0)
        labels = torch.tensor(all_token_ids, dtype=torch.long)

        return inputs_embeds, labels, audio_infos

    def clear_cache(self, include_failed: bool = False):
        """Clear audio and token caches.

        Args:
            include_failed: If True, also clear the failed files cache to allow retrying.
        """
        self._wavtokenizer_cache.clear()
        self._audio_cache.clear()
        if include_failed:
            self._failed_files.clear()

    def get_failed_files(self) -> Set[str]:
        """Get the set of podcast IDs that have failed to load."""
        return self._failed_files.copy()

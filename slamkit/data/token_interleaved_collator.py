"""
Data collator for token-level interleaved Speech-to-Speech training.

Handles on-the-fly Whisper embedding extraction for multi-turn context
and fixed-chunk interleaving of text and WavTokenizer speech tokens.

Unlike word-interleaved training (which uses CTM alignment), this collator
interleaves M text tokens followed by N speech tokens with independent
pointer advancement. When text tokens are exhausted, remaining speech
tokens are appended.

Example with M=3, N=5:
    <|im_start|>assistant
    T1 T2 T3 W1 W2 W3 W4 W5 T4 T5 T6 W6 W7 W8 W9 W10 ... remaining_speech<|im_end|>
"""

import torch
import torchaudio
import time
import gc
from collections import OrderedDict
from typing import List, Dict, Any, Set
from transformers import PreTrainedTokenizer
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class TokenInterleavedDataCollator:
    """
    Data collator for multi-turn speech input -> token-interleaved output training.

    Constructs sequences like:
        <|im_start|>model
        Audio: [whisper_embeddings]
        {context_text}<|im_end|>
        <|im_start|>user
        Audio: [whisper_embeddings]
        {user_text}<|im_end|>
        <|im_start|>assistant
        T1 T2 T3 W1 W2 W3 W4 W5 T4 T5 T6 W6 ... remaining_speech<|im_end|>

    M text tokens are followed by N speech tokens. Text and speech pointers
    advance independently. When text is exhausted, all remaining speech
    tokens are appended.

    Only the assistant response portion has labels (rest is masked with -100).
    """

    tokenizer: PreTrainedTokenizer
    model: Any  # Speech2SpeechLM
    audio_base_path: str  # Path to FLAC files
    wavtokenizer_tokens_path: str  # Path to pre-extracted WavTokenizer .pt files
    text_chunk_size: int = 3  # M: number of text tokens per chunk
    speech_chunk_size: int = 5  # N: number of speech tokens per chunk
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

    def _build_token_interleaved_response(
        self,
        podcast_id: str,
        model_response: Dict,
    ) -> List[int]:
        """Build token-interleaved token IDs for the assistant response.

        Interleaves M text tokens with N speech tokens. Both pointers advance
        independently through their respective sequences. When text is
        exhausted, all remaining speech tokens are appended.

        Returns:
            Flat list of token IDs (text and speech interleaved).
        """
        start_time = model_response['start']
        end_time = model_response['end']
        response_text = model_response['text']

        # Tokenize full response text
        text_ids = self.tokenizer.encode(response_text, add_special_tokens=False)

        # Get WavTokenizer tokens for the response time range
        full_wav_tokens = self._load_wavtokenizer_tokens(podcast_id)
        start_idx = max(0, int(start_time * self.wavtokenizer_frame_rate))
        end_idx = min(len(full_wav_tokens), int(end_time * self.wavtokenizer_frame_rate))
        wav_tokens = full_wav_tokens[start_idx:end_idx]
        wav_ids = self.model.wav_tokens_to_ids(wav_tokens).tolist()

        # Interleave: M text tokens, then N speech tokens
        result = []
        text_ptr = 0
        speech_ptr = 0
        M = self.text_chunk_size
        N = self.speech_chunk_size

        while text_ptr < len(text_ids):
            # Take up to M text tokens
            chunk_end = min(text_ptr + M, len(text_ids))
            result.extend(text_ids[text_ptr:chunk_end])
            text_ptr = chunk_end

            # Take up to N speech tokens
            chunk_end = min(speech_ptr + N, len(wav_ids))
            result.extend(wav_ids[speech_ptr:chunk_end])
            speech_ptr = chunk_end

        # Append remaining speech tokens after text is exhausted
        if speech_ptr < len(wav_ids):
            result.extend(wav_ids[speech_ptr:])

        return result

    def _load_wavtokenizer_tokens(self, podcast_id: str) -> torch.Tensor:
        """Load pre-extracted WavTokenizer tokens for a podcast with LRU caching."""
        if podcast_id in self._wavtokenizer_cache:
            self._wavtokenizer_cache.move_to_end(podcast_id)
            return self._wavtokenizer_cache[podcast_id]

        wav_key = f"wav_{podcast_id}"
        if wav_key in self._failed_files:
            raise RuntimeError(f"WavTokenizer tokens for podcast_id={podcast_id} have previously failed to load")

        padded_id = podcast_id.zfill(4)
        path = Path(self.wavtokenizer_tokens_path) / f"MSP-PODCAST_{padded_id}.pt"

        if not path.exists():
            self._failed_files.add(wav_key)
            raise FileNotFoundError(f"WavTokenizer tokens not found: {path}")

        last_error = None
        for attempt in range(self.max_retries):
            try:
                if attempt > 0:
                    gc.collect()
                    time.sleep(self.retry_delay * (attempt + 1))

                tokens = torch.load(path, map_location='cpu', weights_only=True)
                tokens = tokens.squeeze()

                while len(self._wavtokenizer_cache) >= self.max_wavtokenizer_cache_size:
                    self._wavtokenizer_cache.popitem(last=False)

                self._wavtokenizer_cache[podcast_id] = tokens
                return tokens

            except Exception as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    print(f"Warning: Retry {attempt + 1}/{self.max_retries} loading WavTokenizer for podcast_id={podcast_id}: {e}")

        self._failed_files.add(wav_key)
        raise RuntimeError(f"Failed to load WavTokenizer tokens for podcast_id={podcast_id} after {self.max_retries} retries: {last_error}")

    def _load_audio(self, podcast_id: str) -> tuple:
        """Load audio file for a podcast with LRU caching and retry logic."""
        if podcast_id in self._audio_cache:
            self._audio_cache.move_to_end(podcast_id)
            return self._audio_cache[podcast_id]

        if podcast_id in self._failed_files:
            raise RuntimeError(f"Audio file for podcast_id={podcast_id} has previously failed to load")

        padded_id = podcast_id.zfill(4)
        path = Path(self.audio_base_path) / f"MSP-PODCAST_{padded_id}.flac"

        if not path.exists():
            self._failed_files.add(podcast_id)
            raise FileNotFoundError(f"Audio file not found: {path}")

        last_error = None
        for attempt in range(self.max_retries):
            try:
                if attempt > 0:
                    gc.collect()
                    time.sleep(self.retry_delay * (attempt + 1))

                waveform, sr = torchaudio.load(str(path))

                while len(self._audio_cache) >= self.max_audio_cache_size:
                    self._audio_cache.popitem(last=False)

                self._audio_cache[podcast_id] = (waveform, sr)
                return (waveform, sr)

            except Exception as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    print(f"Warning: Retry {attempt + 1}/{self.max_retries} for podcast_id={podcast_id}: {e}")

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

        start_sample = int(start_time * sr)
        end_sample = int(end_time * sr)

        segment = waveform[:, start_sample:end_sample]

        if segment.shape[0] > 1:
            segment = segment.mean(dim=0, keepdim=True)

        return segment.squeeze(0).numpy(), sr

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """
        Process a batch of samples.

        Each feature should contain:
            - context: List[{role, text, start, end}]
            - user_input: {start, end, text}
            - model_response: {start, end, text}
            - metadata: {podcast_id, ...}

        Returns dict with input_ids, attention_mask, labels, and audio feature
        tensors. Embedding lookup and audio projection happen inside model.forward()
        so that gradients flow correctly through DDP.
        """
        batch_size = len(features)

        all_input_ids = []
        all_labels = []
        all_audio_infos = []

        pad_token_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

        for i, feature in enumerate(features):
            try:
                podcast_id = feature.get('metadata', {}).get('podcast_id', 'unknown')
                input_ids, labels, audio_infos = self._process_single_sample(feature)

                all_input_ids.append(input_ids)
                all_labels.append(labels)
                all_audio_infos.append(audio_infos)
            except Exception as e:
                podcast_id = feature.get('metadata', {}).get('podcast_id', 'unknown')
                print(f"Warning: Skipping sample {i} (podcast_id={podcast_id}) due to error: {e}")
                continue

        if len(all_input_ids) == 0:
            failed_ids = [f.get('metadata', {}).get('podcast_id', 'unknown') for f in features]
            raise RuntimeError(f"All {batch_size} samples in batch failed to process. Podcast IDs: {failed_ids}")

        # Pad sequences
        max_len = min(max(len(ids) for ids in all_input_ids), self.max_length)

        padded_input_ids = []
        padded_attention_masks = []
        padded_labels = []

        for input_ids, labels in zip(all_input_ids, all_labels):
            input_ids_t = torch.tensor(input_ids, dtype=torch.long)
            labels_t = torch.tensor(labels, dtype=torch.long)
            seq_len = len(input_ids)
            attention_mask = torch.ones(seq_len, dtype=torch.long)

            # Truncate if needed
            if seq_len > max_len:
                input_ids_t = input_ids_t[:max_len]
                attention_mask = attention_mask[:max_len]
                labels_t = labels_t[:max_len]
                seq_len = max_len

            # Pad if needed
            if seq_len < max_len:
                pad_len = max_len - seq_len

                input_ids_t = torch.cat([
                    input_ids_t,
                    torch.full((pad_len,), pad_token_id, dtype=torch.long)
                ], dim=0)

                attention_mask = torch.cat([
                    attention_mask,
                    torch.zeros(pad_len, dtype=torch.long)
                ], dim=0)

                labels_t = torch.cat([
                    labels_t,
                    torch.full((pad_len,), -100, dtype=torch.long)
                ], dim=0)

            padded_input_ids.append(input_ids_t)
            padded_attention_masks.append(attention_mask)
            padded_labels.append(labels_t)

        # Build flattened audio feature tensors for model.forward()
        audio_features_list = []
        batch_indices_list = []
        seq_positions_list = []

        for batch_idx, audio_infos in enumerate(all_audio_infos):
            for start_pos, feat in audio_infos:
                num_frames = feat.shape[0]
                effective_frames = min(num_frames, max_len - start_pos)
                if effective_frames <= 0:
                    continue
                audio_features_list.append(feat[:effective_frames])
                batch_indices_list.extend([batch_idx] * effective_frames)
                seq_positions_list.extend(range(start_pos, start_pos + effective_frames))

        if audio_features_list:
            audio_features = torch.cat(audio_features_list, dim=0)
            audio_batch_indices = torch.tensor(batch_indices_list, dtype=torch.long)
            audio_seq_positions = torch.tensor(seq_positions_list, dtype=torch.long)
        else:
            feat_dim = self.model.whisper_hidden_size * self.model.downsample_k
            audio_features = torch.empty(0, feat_dim)
            audio_batch_indices = torch.empty(0, dtype=torch.long)
            audio_seq_positions = torch.empty(0, dtype=torch.long)

        return {
            "input_ids": torch.stack(padded_input_ids, dim=0),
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
            (input_ids, labels, audio_infos) where:
            - input_ids: List[int] with token IDs for text/speech positions
              and placeholder IDs at audio (Whisper) positions
            - labels: List[int] with -100 for masked positions
            - audio_infos: List[(seq_position, raw_whisper_features)] tuples.
              The raw features will be projected by the model's audio_projector
              inside forward().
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

        # Placeholder token ID for audio positions (replaced by projected audio in forward())
        audio_placeholder_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

        # Build input_ids and labels as plain lists
        all_ids = []
        all_labels = []
        audio_infos = []  # (seq_position, raw_features) tuples
        current_pos = 0

        # Process context turns
        for i, turn in enumerate(context):
            role = turn['role']
            text = turn['text']

            prefix = f"<|im_start|>{role}\nAudio: "
            prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False)

            suffix = f"\n{text}<|im_end|>\n"
            suffix_ids = self.tokenizer.encode(suffix, add_special_tokens=False)

            all_ids.extend(prefix_ids)
            current_pos += len(prefix_ids)

            # Audio: placeholder IDs + record raw features for forward()
            num_audio = 0
            if all_audio_features is not None:
                audio_feat = all_audio_features[i]  # [num_frames, feat_dim]
                num_audio = audio_feat.shape[0]
                all_ids.extend([audio_placeholder_id] * num_audio)
                audio_infos.append((current_pos, audio_feat))
                current_pos += num_audio

            all_ids.extend(suffix_ids)
            current_pos += len(suffix_ids)

            # Labels for context (all masked)
            turn_labels = [-100] * (len(prefix_ids) + num_audio + len(suffix_ids))
            all_labels.extend(turn_labels)

        # Process user input
        user_prefix = "<|im_start|>user\nAudio: "
        user_prefix_ids = self.tokenizer.encode(user_prefix, add_special_tokens=False)

        user_suffix = f"\n{user_input['text']}<|im_end|>\n"
        user_suffix_ids = self.tokenizer.encode(user_suffix, add_special_tokens=False)

        all_ids.extend(user_prefix_ids)
        current_pos += len(user_prefix_ids)

        # User audio: placeholder IDs + record raw features
        user_num_audio = 0
        if all_audio_features is not None:
            user_audio_feat = all_audio_features[-1]
            user_num_audio = user_audio_feat.shape[0]
            all_ids.extend([audio_placeholder_id] * user_num_audio)
            audio_infos.append((current_pos, user_audio_feat))
            current_pos += user_num_audio

        all_ids.extend(user_suffix_ids)
        current_pos += len(user_suffix_ids)

        user_labels = [-100] * (len(user_prefix_ids) + user_num_audio + len(user_suffix_ids))
        all_labels.extend(user_labels)

        # Process assistant response (token-interleaved)
        assistant_prefix = "<|im_start|>assistant\n"
        assistant_prefix_ids = self.tokenizer.encode(assistant_prefix, add_special_tokens=False)

        # Build token-interleaved content (already token IDs)
        interleaved_ids = self._build_token_interleaved_response(podcast_id, model_response)

        # End token
        end_ids = self.tokenizer.encode("<|im_end|>", add_special_tokens=False)

        # Full assistant sequence
        assistant_token_ids = assistant_prefix_ids + interleaved_ids + end_ids

        all_ids.extend(assistant_token_ids)

        # Labels: mask prefix, compute loss on interleaved content + end token
        assistant_labels = (
            [-100] * len(assistant_prefix_ids) +
            interleaved_ids +
            end_ids
        )
        all_labels.extend(assistant_labels)

        return all_ids, all_labels, audio_infos

    def clear_cache(self, include_failed: bool = False):
        """Clear all caches.

        Args:
            include_failed: If True, also clear the failed files cache to allow retrying.
        """
        self._wavtokenizer_cache.clear()
        self._audio_cache.clear()
        if include_failed:
            self._failed_files.clear()

    def get_failed_files(self) -> Set[str]:
        """Get the set of file keys that have failed to load."""
        return self._failed_files.copy()

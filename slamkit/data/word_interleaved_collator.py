"""
Data collator for word-interleaved Speech-to-Speech training.

Handles on-the-fly Whisper embedding extraction for multi-turn context
and word-level interleaving of text and WavTokenizer speech tokens using
forced-alignment CTM word boundaries.
"""

import torch
import numpy as np
import torchaudio
import time
import gc
from collections import OrderedDict
from typing import List, Dict, Any, Optional, Set, Tuple
from transformers import PreTrainedTokenizer
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class WordInterleavedDataCollator:
    """
    Data collator for multi-turn speech input -> word-interleaved output training.

    Constructs sequences like:
        <|im_start|>model
        Audio: [whisper_embeddings]
        {context_text}<|im_end|>
        <|im_start|>user
        Audio: [whisper_embeddings]
        {user_text}<|im_end|>
        <|im_start|>assistant
        word1<W12><W45> word2<W89><W101> ...<|im_end|>

    Each word's text tokens are immediately followed by its speech tokens.
    No modality markers between text and speech.

    Only the assistant response portion has labels (rest is masked with -100).
    """

    tokenizer: PreTrainedTokenizer
    model: Any  # Speech2SpeechLM
    audio_base_path: str  # Path to FLAC files
    wavtokenizer_tokens_path: str  # Path to pre-extracted WavTokenizer .pt files
    ctm_base_path: str  # Path to CTM word alignment files
    max_length: int = 4096
    max_context_turns: int = 3  # Limit context turns for memory
    wavtokenizer_frame_rate: int = 40  # WavTokenizer frame rate in Hz
    padding: str = "longest"

    # LRU cache size limits to prevent OOM
    max_audio_cache_size: int = 5  # Max number of audio files to cache
    max_wavtokenizer_cache_size: int = 20  # Max number of token files to cache
    max_ctm_cache_size: int = 50  # Max number of CTM files to cache

    # Retry settings for transient errors
    max_retries: int = 3  # Max retries for file loading
    retry_delay: float = 0.1  # Delay between retries in seconds

    # Cache for loaded WavTokenizer tokens (podcast_id -> tensor) - LRU ordered
    _wavtokenizer_cache: OrderedDict = field(default_factory=OrderedDict)

    # Cache for loaded audio files (podcast_id -> (waveform, sr)) - LRU ordered
    _audio_cache: OrderedDict = field(default_factory=OrderedDict)

    # Cache for parsed CTM files (podcast_id -> list of (word, start, duration)) - LRU ordered
    _ctm_cache: OrderedDict = field(default_factory=OrderedDict)

    # Cache for files that consistently fail to load (to avoid repeated retries)
    _failed_files: Set[str] = field(default_factory=set)

    def _get_podcast_id(self, metadata: Dict) -> str:
        """Extract podcast ID from metadata."""
        return metadata.get('podcast_id', '0001')

    def _load_ctm(self, podcast_id: str) -> List[Tuple[str, float, float]]:
        """Load and parse a CTM file with LRU caching.

        CTM format: AUDIO_ID CHANNEL START_TIME DURATION WORD CONFIDENCE TYPE ALTERNATE

        Returns:
            List of (word, start_time, duration) tuples sorted by start_time.
        """
        if podcast_id in self._ctm_cache:
            self._ctm_cache.move_to_end(podcast_id)
            return self._ctm_cache[podcast_id]

        ctm_key = f"ctm_{podcast_id}"
        if ctm_key in self._failed_files:
            raise RuntimeError(f"CTM file for podcast_id={podcast_id} has previously failed to load")

        padded_id = podcast_id.zfill(4)
        path = Path(self.ctm_base_path) / f"MSP-PODCAST_{padded_id}.ctm"

        if not path.exists():
            self._failed_files.add(ctm_key)
            raise FileNotFoundError(f"CTM file not found: {path}")

        words = []
        with open(path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    start_time = float(parts[2])
                    duration = float(parts[3])
                    word = parts[4]
                    words.append((word, start_time, duration))

        # Evict oldest if cache full
        while len(self._ctm_cache) >= self.max_ctm_cache_size:
            self._ctm_cache.popitem(last=False)

        self._ctm_cache[podcast_id] = words
        return words

    def _get_words_in_range(
        self,
        podcast_id: str,
        start_time: float,
        end_time: float,
    ) -> List[Tuple[str, float, float]]:
        """Get CTM words whose center falls within the given time range.

        Returns:
            List of (word, start_time, duration) tuples within range.
        """
        all_words = self._load_ctm(podcast_id)
        result = []
        for word, w_start, w_dur in all_words:
            center = w_start + w_dur / 2
            if center >= start_time and center <= end_time:
                result.append((word, w_start, w_dur))
        return result

    def _build_word_interleaved_response(
        self,
        podcast_id: str,
        model_response: Dict,
    ) -> List[int]:
        """Build word-interleaved token IDs for the assistant response.

        For each word from CTM:
        1. Tokenize the word text (with leading space for non-first words)
        2. Extract WavTokenizer tokens for the word's speech span
        3. Concatenate text_ids + wav_ids

        Gap handling: each word's speech span extends to the next word's start,
        absorbing inter-word silence. Last word extends to response end.

        Returns:
            Flat list of token IDs (text and speech interleaved).
        """
        start_time = model_response['start']
        end_time = model_response['end']

        words = self._get_words_in_range(podcast_id, start_time, end_time)

        if len(words) == 0:
            raise ValueError(
                f"No CTM words found for podcast_id={podcast_id} "
                f"in range [{start_time:.2f}, {end_time:.2f}]"
            )

        full_wav_tokens = self._load_wavtokenizer_tokens(podcast_id)
        all_ids = []

        for i, (word, w_start, w_dur) in enumerate(words):
            # Tokenize word text
            if i == 0:
                text_to_encode = word
            else:
                text_to_encode = " " + word

            word_text_ids = self.tokenizer.encode(text_to_encode, add_special_tokens=False)

            # Compute speech span (extend to next word's start for gap absorption)
            speech_start = w_start
            if i + 1 < len(words):
                speech_end = words[i + 1][1]  # Next word's start time
            else:
                speech_end = end_time  # Response end for last word

            # Extract WavTokenizer tokens for this span
            start_idx = int(speech_start * self.wavtokenizer_frame_rate)
            end_idx = int(speech_end * self.wavtokenizer_frame_rate)
            start_idx = max(0, start_idx)
            end_idx = min(len(full_wav_tokens), end_idx)

            word_wav_tokens = full_wav_tokens[start_idx:end_idx]
            word_wav_ids = self.model.wav_tokens_to_ids(word_wav_tokens).tolist()

            # Concatenate text + speech for this word
            all_ids.extend(word_text_ids)
            all_ids.extend(word_wav_ids)

        return all_ids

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
        """
        batch_size = len(features)

        all_inputs_embeds = []
        all_attention_masks = []
        all_labels = []

        for i, feature in enumerate(features):
            try:
                podcast_id = feature.get('metadata', {}).get('podcast_id', 'unknown')
                inputs_embeds, labels = self._process_single_sample(feature)
                attention_mask = torch.ones(inputs_embeds.shape[0], dtype=torch.long)

                all_inputs_embeds.append(inputs_embeds)
                all_attention_masks.append(attention_mask)
                all_labels.append(labels)
            except Exception as e:
                podcast_id = feature.get('metadata', {}).get('podcast_id', 'unknown')
                print(f"Warning: Skipping sample {i} (podcast_id={podcast_id}) due to error: {e}")
                continue

        if len(all_inputs_embeds) == 0:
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

            if seq_len > max_len:
                inputs_embeds = inputs_embeds[:max_len]
                attention_mask = attention_mask[:max_len]
                labels = labels[:max_len]
                seq_len = max_len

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

        return {
            "inputs_embeds": torch.stack(padded_inputs_embeds, dim=0),
            "attention_mask": torch.stack(padded_attention_masks, dim=0),
            "labels": torch.stack(padded_labels, dim=0),
        }

    def _process_single_sample(self, feature: Dict) -> tuple:
        """
        Process a single sample.

        Returns:
            (inputs_embeds, labels) tensors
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

        # Extract Whisper embeddings for all audio
        if audio_segments:
            all_audio_embeds = self.model.extract_whisper_embeddings(audio_segments, audio_srs)
        else:
            all_audio_embeds = None

        # Build the sequence
        all_embeds = []
        all_token_ids = []  # For label creation

        # Process context turns
        for i, turn in enumerate(context):
            role = turn['role']
            text = turn['text']

            prefix = f"<|im_start|>{role}\nAudio: "
            prefix_ids = self.tokenizer.encode(prefix, add_special_tokens=False)

            suffix = f"\n{text}<|im_end|>\n"
            suffix_ids = self.tokenizer.encode(suffix, add_special_tokens=False)

            with torch.no_grad():
                prefix_emb = self.model.get_input_embeddings()(
                    torch.tensor(prefix_ids, device=self.model.language_model.device)
                )
                suffix_emb = self.model.get_input_embeddings()(
                    torch.tensor(suffix_ids, device=self.model.language_model.device)
                )

            audio_emb = all_audio_embeds[i] if all_audio_embeds is not None else None

            if audio_emb is not None:
                turn_emb = torch.cat([prefix_emb, audio_emb, suffix_emb], dim=0)
                turn_labels = [-100] * (len(prefix_ids) + audio_emb.shape[0] + len(suffix_ids))
            else:
                turn_emb = torch.cat([prefix_emb, suffix_emb], dim=0)
                turn_labels = [-100] * (len(prefix_ids) + len(suffix_ids))

            all_embeds.append(turn_emb)
            all_token_ids.extend(turn_labels)

        # Process user input
        user_prefix = "<|im_start|>user\nAudio: "
        user_prefix_ids = self.tokenizer.encode(user_prefix, add_special_tokens=False)

        user_suffix = f"\n{user_input['text']}<|im_end|>\n"
        user_suffix_ids = self.tokenizer.encode(user_suffix, add_special_tokens=False)

        with torch.no_grad():
            user_prefix_emb = self.model.get_input_embeddings()(
                torch.tensor(user_prefix_ids, device=self.model.language_model.device)
            )
            user_suffix_emb = self.model.get_input_embeddings()(
                torch.tensor(user_suffix_ids, device=self.model.language_model.device)
            )

        user_audio_emb = all_audio_embeds[-1] if all_audio_embeds is not None else None

        if user_audio_emb is not None:
            user_emb = torch.cat([user_prefix_emb, user_audio_emb, user_suffix_emb], dim=0)
            user_labels = [-100] * (len(user_prefix_ids) + user_audio_emb.shape[0] + len(user_suffix_ids))
        else:
            user_emb = torch.cat([user_prefix_emb, user_suffix_emb], dim=0)
            user_labels = [-100] * (len(user_prefix_ids) + len(user_suffix_ids))

        all_embeds.append(user_emb)
        all_token_ids.extend(user_labels)

        # Process assistant response (word-interleaved)
        assistant_prefix = "<|im_start|>assistant\n"
        assistant_prefix_ids = self.tokenizer.encode(assistant_prefix, add_special_tokens=False)

        # Build word-interleaved content
        interleaved_ids = self._build_word_interleaved_response(podcast_id, model_response)

        # End token
        end_ids = self.tokenizer.encode("<|im_end|>", add_special_tokens=False)

        # Full assistant sequence
        assistant_token_ids = assistant_prefix_ids + interleaved_ids + end_ids

        # Get embeddings for assistant response
        with torch.no_grad():
            assistant_emb = self.model.get_input_embeddings()(
                torch.tensor(assistant_token_ids, device=self.model.language_model.device)
            )

        all_embeds.append(assistant_emb)

        # Labels: mask prefix, compute loss on interleaved content + end token
        assistant_labels = (
            [-100] * len(assistant_prefix_ids) +
            interleaved_ids +
            end_ids
        )
        all_token_ids.extend(assistant_labels)

        # Concatenate all embeddings
        inputs_embeds = torch.cat(all_embeds, dim=0)
        labels = torch.tensor(all_token_ids, dtype=torch.long)

        return inputs_embeds, labels

    def clear_cache(self, include_failed: bool = False):
        """Clear all caches.

        Args:
            include_failed: If True, also clear the failed files cache to allow retrying.
        """
        self._wavtokenizer_cache.clear()
        self._audio_cache.clear()
        self._ctm_cache.clear()
        if include_failed:
            self._failed_files.clear()

    def get_failed_files(self) -> Set[str]:
        """Get the set of file keys that have failed to load."""
        return self._failed_files.copy()

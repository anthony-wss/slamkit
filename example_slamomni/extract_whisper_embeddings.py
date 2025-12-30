#!/usr/bin/env python3
"""
Extract Whisper embeddings for speech input to language models.

This script extracts continuous speech embeddings from audio files using a frozen
Whisper encoder with downsampling (similar to slam_asr_pytorch approach).

Output format:
- Embeddings saved as .npy files in <output_dir>/embeddings/
- Metadata saved as JSONL in <output_file>

Each JSONL line contains:
{
    "audio_path": "path/to/audio.flac",
    "embedding_path": "path/to/embedding.npy",
    "embedding_shape": [num_frames, hidden_dim * downsample_k],
    "duration": 2.5  # seconds
}
"""

import os
import json
import numpy as np
import torchaudio
import torch
from pathlib import Path
from tqdm import tqdm
from typing import Optional
from transformers import WhisperModel, WhisperProcessor
from datasets import load_dataset
from concurrent.futures import ThreadPoolExecutor
import queue
import threading


class WhisperEmbeddingExtractor:
    """
    Extract continuous Whisper encoder embeddings with downsampling.

    This matches the approach in slam_asr_pytorch/modeling/speech_encoder.py:
    - Frozen Whisper encoder
    - Downsample by factor K (e.g., K=5: 50Hz -> 10Hz)
    - Output shape: [num_frames, hidden_dim * K]
    """

    def __init__(
        self,
        model_name: str = "openai/whisper-tiny",
        downsample_k: int = 5,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        compile: bool = False,
    ):
        self.model_name = model_name
        self.downsample_k = downsample_k
        self.device = device
        self.sample_rate = 16000
        self.base_hop_length = 160  # Whisper's mel-spectrogram hop length

        print(f"Loading Whisper model: {model_name}")
        self.processor = WhisperProcessor.from_pretrained(model_name)
        self.model = WhisperModel.from_pretrained(model_name).to(device)

        # Freeze all parameters
        for param in self.model.parameters():
            param.requires_grad = False

        self.model.eval()

        if compile:
            print("Compiling model with torch.compile...")
            self.model.encoder = torch.compile(self.model.encoder, dynamic=True)

        self.hidden_size = self.model.config.d_model
        print(f"Model loaded. Hidden size: {self.hidden_size}")
        print(f"Downsampling factor: {downsample_k} (50Hz -> {50 // downsample_k}Hz)")
        print(f"Output embedding dimension: {self.hidden_size * downsample_k}")

    @torch.inference_mode()
    def extract_embedding(self, waveform, sample_rate: int) -> tuple[np.ndarray, float]:
        """
        Extract embedding from a single audio array.

        Args:
            waveform: Audio waveform as numpy array, list, or tensor (mono, float32)
            sample_rate: Sample rate of the audio

        Returns:
            embeddings: numpy array of shape [num_frames, hidden_dim * downsample_k]
            duration: audio duration in seconds
        """
        # Convert to numpy array first
        if isinstance(waveform, list):
            waveform = np.array(waveform, dtype=np.float32)
        elif isinstance(waveform, torch.Tensor):
            waveform = waveform.numpy()
        elif not isinstance(waveform, np.ndarray):
            raise ValueError(f"Unexpected waveform type: {type(waveform)}")

        # Convert to tensor for processing
        waveform_tensor = torch.from_numpy(waveform)

        # Resample if needed
        if sample_rate != self.sample_rate:
            waveform_tensor = torchaudio.functional.resample(waveform_tensor, sample_rate, self.sample_rate)

        # Handle multi-channel audio
        if waveform_tensor.ndim == 2:
            # Convert stereo to mono
            waveform_tensor = waveform_tensor.mean(dim=0)
        elif waveform_tensor.ndim == 1:
            # Already mono
            pass
        else:
            raise ValueError(f"Unexpected audio shape: {waveform_tensor.shape}")

        # Calculate duration
        duration = len(waveform_tensor) / self.sample_rate

        # Process with Whisper
        # Convert to numpy for the processor
        waveform_np = waveform_tensor.numpy()

        # Whisper expects mel features of length 3000 (30 seconds of audio)
        inputs = self.processor(
            waveform_np,
            sampling_rate=self.sample_rate,
            return_tensors="pt",
            padding="max_length",
            max_length=3000,
            truncation=True
        )

        input_features = inputs.input_features.to(self.device)

        # Extract encoder outputs
        encoder_outputs = self.model.encoder(input_features).last_hidden_state
        # Shape: [1, T_whisper, D]

        # Downsample by factor K using unfold
        batch_size, seq_len, hidden_dim = encoder_outputs.shape

        # Calculate how many full windows we can fit
        num_windows = seq_len // self.downsample_k
        trimmed_len = num_windows * self.downsample_k

        if trimmed_len < seq_len:
            # Trim to multiple of downsample_k
            encoder_outputs = encoder_outputs[:, :trimmed_len, :]

        # Reshape: [1, T//K, K, D] -> [1, T//K, K*D]
        downsampled = encoder_outputs.unfold(1, self.downsample_k, self.downsample_k).flatten(2)

        # Convert to numpy and remove batch dimension
        embedding = downsampled[0].cpu().numpy()  # [T//K, K*D]

        return embedding, duration

    @torch.inference_mode()
    def extract_batch(self, waveforms: list, sample_rates: list) -> tuple[list[np.ndarray], list[float]]:
        """
        Extract embeddings from a batch of audio arrays (faster on GPU).

        Args:
            waveforms: List of audio waveforms
            sample_rates: List of sample rates for each waveform

        Returns:
            embeddings: List of numpy arrays, each of shape [num_frames, hidden_dim * downsample_k]
            durations: List of audio durations in seconds
        """
        # Preprocess all waveforms
        processed_waveforms = []
        durations = []

        for waveform, sample_rate in zip(waveforms, sample_rates):
            # Convert to numpy array first
            if isinstance(waveform, list):
                waveform = np.array(waveform, dtype=np.float32)
            elif isinstance(waveform, torch.Tensor):
                waveform = waveform.numpy()
            elif not isinstance(waveform, np.ndarray):
                raise ValueError(f"Unexpected waveform type: {type(waveform)}")

            # Convert to tensor for processing
            waveform_tensor = torch.from_numpy(waveform)

            # Resample if needed
            if sample_rate != self.sample_rate:
                waveform_tensor = torchaudio.functional.resample(waveform_tensor, sample_rate, self.sample_rate)

            # Handle multi-channel audio
            if waveform_tensor.ndim == 2:
                waveform_tensor = waveform_tensor.mean(dim=0)
            elif waveform_tensor.ndim > 2:
                raise ValueError(f"Unexpected audio shape: {waveform_tensor.shape}")

            # Calculate duration
            duration = len(waveform_tensor) / self.sample_rate
            durations.append(duration)

            # Convert to numpy for processor
            processed_waveforms.append(waveform_tensor.numpy())

        # Process batch with Whisper
        # Whisper expects mel features of length 3000 (30 seconds of audio)
        # Use padding="max_length" to ensure consistent feature length
        inputs = self.processor(
            processed_waveforms,
            sampling_rate=self.sample_rate,
            return_tensors="pt",
        )

        input_features = inputs.input_features.to(self.device)

        # Extract encoder outputs for entire batch
        encoder_outputs = self.model.encoder(input_features).last_hidden_state
        # Shape: [B, T_whisper, D]

        batch_size, seq_len, hidden_dim = encoder_outputs.shape

        # Downsample each sample in the batch
        num_windows = seq_len // self.downsample_k
        trimmed_len = num_windows * self.downsample_k

        if trimmed_len < seq_len:
            encoder_outputs = encoder_outputs[:, :trimmed_len, :]

        # Reshape: [B, T//K, K, D] -> [B, T//K, K*D]
        downsampled = encoder_outputs.unfold(1, self.downsample_k, self.downsample_k).flatten(2)

        # Convert to list of numpy arrays
        embeddings = [downsampled[i].cpu().numpy() for i in range(batch_size)]

        return embeddings, durations


def extract_whisper_embeddings(
    input_path: str,
    output_file: str,
    output_dir: Optional[str] = None,
    model_name: str = "openai/whisper-tiny",
    downsample_k: int = 5,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    compile: bool = False,
    audio_extension: str = "flac",
    audio_column: str = "audio_path",
    num_samples: Optional[int] = None,
    batch_size: int = 8,
    num_workers: int = 4,
):
    """
    Extract Whisper embeddings from audio files.

    Args:
        input_path: Directory containing audio files, path to JSONL manifest, or parquet file pattern
        output_file: Path to output JSONL manifest
        output_dir: Directory to save embeddings (defaults to same dir as output_file)
        model_name: Whisper model name (e.g., 'openai/whisper-tiny', 'openai/whisper-large-v3-turbo')
        downsample_k: Downsampling factor (default: 5, gives 10Hz from 50Hz)
        device: Device to use ('cuda' or 'cpu')
        compile: Whether to use torch.compile for faster inference
        audio_extension: Audio file extension to search for (default: 'flac')
        audio_column: Column name in parquet/jsonl containing audio paths (default: 'audio_path')
        num_samples: Number of samples to process from parquet (default: None, process all)
        batch_size: Batch size for GPU processing (default: 8)
        num_workers: Number of worker threads for parallel data loading (default: 4)
    """

    # Initialize extractor
    extractor = WhisperEmbeddingExtractor(
        model_name=model_name,
        downsample_k=downsample_k,
        device=device,
        compile=compile
    )

    # Determine output directory for embeddings
    if output_dir is None:
        output_dir = Path(output_file).parent / "whisper_embeddings"
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Embeddings will be saved to: {output_dir}")

    # Prepare for streaming processing
    input_path_str = str(input_path)
    output_file_path = Path(output_file)
    output_file_path.parent.mkdir(parents=True, exist_ok=True)

    # Statistics tracking
    total_duration = 0.0
    total_frames = 0
    num_processed = 0

    # Check if input is a parquet file pattern
    if ".parquet" in input_path_str or "*" in input_path_str:
        # Stream from parquet file(s) - process on-the-fly
        print(f"Loading dataset from parquet (streaming mode): {input_path_str}")
        dataset = load_dataset("parquet", data_files=input_path_str, split='train', streaming=True)

        if num_samples is not None and num_samples > 0:
            print(f"Processing first {num_samples} samples...")
            dataset = dataset.take(num_samples)
            total_samples_desc = f"{num_samples} samples"
        else:
            print(f"Processing all samples...")
            total_samples_desc = "samples"

        print(f"\nExtracting embeddings with {num_workers} data loading workers (batch_size={batch_size}) from column '{audio_column}'...")

        # Use dataset with prefetching for faster iteration
        # Convert to iterable dataset with proper prefetching
        dataset = dataset.with_format("numpy")  # Convert arrays to numpy upfront

        # Process audio samples in batches
        import hashlib
        with open(output_file, 'w') as f:
            batch_waveforms = []
            batch_sample_rates = []
            batch_paths = []

            for sample in tqdm(dataset, desc=f"Processing {total_samples_desc}"):
                try:
                    if audio_column not in sample:
                        continue

                    audio_data = sample[audio_column]
                    # audio_data is a dict with 'path', 'array', 'sampling_rate'
                    audio_path = audio_data.get('path', f'sample_{num_processed + len(batch_paths)}')
                    audio_array = audio_data['array']
                    audio_sr = audio_data['sampling_rate']

                    # Add to batch
                    batch_waveforms.append(audio_array)
                    batch_sample_rates.append(audio_sr)
                    batch_paths.append(audio_path)

                    # Process batch when full
                    if len(batch_waveforms) >= batch_size:
                        # Extract embeddings for batch
                        embeddings, durations = extractor.extract_batch(batch_waveforms, batch_sample_rates)

                        # Save each embedding in the batch
                        for audio_path, embedding, duration in zip(batch_paths, embeddings, durations):
                            # Generate embedding filename
                            path_hash = hashlib.md5(str(audio_path).encode()).hexdigest()[:16]
                            embedding_filename = f"{path_hash}.npy"
                            embedding_path = output_dir / embedding_filename

                            # Save embedding
                            np.save(embedding_path, embedding)

                            # Write metadata to JSONL
                            metadata = {
                                "audio_path": str(audio_path),
                                "embedding_path": str(embedding_path),
                                "embedding_shape": list(embedding.shape),
                                "duration": float(duration),
                            }
                            f.write(json.dumps(metadata) + '\n')

                            # Update statistics
                            total_duration += duration
                            total_frames += embedding.shape[0]
                            num_processed += 1

                        # Clear batch
                        batch_waveforms = []
                        batch_sample_rates = []
                        batch_paths = []

                except Exception as e:
                    print(f"\nError processing sample: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

            # Process remaining samples in incomplete batch
            if len(batch_waveforms) > 0:
                try:
                    embeddings, durations = extractor.extract_batch(batch_waveforms, batch_sample_rates)

                    for audio_path, embedding, duration in zip(batch_paths, embeddings, durations):
                        path_hash = hashlib.md5(str(audio_path).encode()).hexdigest()[:16]
                        embedding_filename = f"{path_hash}.npy"
                        embedding_path = output_dir / embedding_filename

                        np.save(embedding_path, embedding)

                        metadata = {
                            "audio_path": str(audio_path),
                            "embedding_path": str(embedding_path),
                            "embedding_shape": list(embedding.shape),
                            "duration": float(duration),
                            "num_frames": int(embedding.shape[0]),
                            "embedding_dim": int(embedding.shape[1]),
                        }
                        f.write(json.dumps(metadata) + '\n')

                        total_duration += duration
                        total_frames += embedding.shape[0]
                        num_processed += 1

                except Exception as e:
                    print(f"\nError processing final batch: {e}")
                    import traceback
                    traceback.print_exc()

    else:
        # Load from directory or JSONL (file paths)
        input_path_obj = Path(input_path_str)
        if input_path_obj.is_dir():
            # Recursively find all audio files
            audio_files = sorted(input_path_obj.rglob(f"*.{audio_extension}"))
            print(f"Found {len(audio_files)} {audio_extension} files in {input_path_obj}")
            audio_samples = [{'path': str(f)} for f in audio_files]
        elif input_path_obj.suffix == ".jsonl":
            # Load from JSONL manifest (expects audio_column field)
            print(f"Loading audio paths from JSONL: {input_path_obj}")
            audio_samples = []
            with open(input_path_obj) as f:
                for line in f:
                    data = json.loads(line)
                    audio_samples.append({'path': data[audio_column]})
            print(f"Loaded {len(audio_samples)} audio paths from manifest")
        else:
            raise ValueError(f"Input path must be a directory, JSONL file, or parquet pattern: {input_path_obj}")

        if len(audio_samples) == 0:
            raise ValueError("No audio samples found!")

        # Process audio samples from files
        print(f"\nExtracting embeddings from audio files...")
        with open(output_file, 'w') as f:
            for audio_sample in tqdm(audio_samples, desc="Processing"):
                try:
                    audio_path = audio_sample['path']

                    # Load from file
                    waveform, sr = torchaudio.load(audio_path)
                    # Convert to mono if needed
                    if waveform.shape[0] > 1:
                        waveform = waveform.mean(dim=0, keepdim=True)
                    waveform = waveform.squeeze(0)
                    embedding, duration = extractor.extract_embedding(
                        waveform.numpy(),
                        sr
                    )

                    # Generate embedding filename (use hash of audio path to avoid conflicts)
                    import hashlib
                    path_hash = hashlib.md5(str(audio_path).encode()).hexdigest()[:16]
                    embedding_filename = f"{path_hash}.npy"
                    embedding_path = output_dir / embedding_filename

                    # Save embedding
                    np.save(embedding_path, embedding)

                    # Write metadata to JSONL
                    metadata = {
                        "audio_path": str(audio_path),
                        "embedding_path": str(embedding_path),
                        "embedding_shape": list(embedding.shape),  # [num_frames, hidden_dim * K]
                        "duration": float(duration),
                        "num_frames": int(embedding.shape[0]),
                        "embedding_dim": int(embedding.shape[1]),
                    }
                    f.write(json.dumps(metadata) + '\n')

                    # Update statistics
                    total_duration += duration
                    total_frames += embedding.shape[0]
                    num_processed += 1

                except Exception as e:
                    print(f"\nError processing {audio_path}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

    # Print statistics
    print(f"\n=== Statistics ===")
    print(f"Total samples processed: {num_processed}")
    print(f"Total audio duration: {total_duration:.1f} seconds ({total_duration / 60:.1f} minutes)")
    print(f"Total frames extracted: {total_frames}")
    if num_processed > 0:
        print(f"Average frames per sample: {total_frames / num_processed:.1f}")
    print(f"Frame rate: {50 // downsample_k}Hz (downsampled from 50Hz by factor {downsample_k})")
    print(f"Embedding dimension: {extractor.hidden_size * downsample_k}")
    print(f"\nOutput manifest: {output_file}")
    print(f"Embeddings directory: {output_dir}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Extract Whisper embeddings for speech input to language models"
    )
    parser.add_argument(
        "--input_path",
        type=str,
        required=True,
        help="Directory containing audio files, JSONL manifest, or parquet file pattern (e.g., /data/*.parquet)"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        required=True,
        help="Path to output JSONL manifest file"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory to save embeddings (default: <output_file_dir>/whisper_embeddings/)"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="openai/whisper-tiny",
        help="Whisper model name (default: openai/whisper-tiny)"
    )
    parser.add_argument(
        "--downsample_k",
        type=int,
        default=5,
        help="Downsampling factor (default: 5, gives 10Hz from 50Hz)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use (default: cuda if available, else cpu)"
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Use torch.compile for faster inference"
    )
    parser.add_argument(
        "--audio_extension",
        type=str,
        default="flac",
        help="Audio file extension to search for (default: flac)"
    )
    parser.add_argument(
        "--audio_column",
        type=str,
        default="audio_path",
        help="Column name in parquet/jsonl containing audio paths (default: audio_path)"
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Number of samples to process from parquet (default: None, process all)"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Batch size for GPU processing (default: 8)"
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=4,
        help="Number of worker threads for parallel data loading (default: 4)"
    )

    args = parser.parse_args()

    extract_whisper_embeddings(
        input_path=args.input_path,
        output_file=args.output_file,
        output_dir=args.output_dir,
        model_name=args.model_name,
        downsample_k=args.downsample_k,
        device=args.device,
        compile=args.compile,
        audio_extension=args.audio_extension,
        audio_column=args.audio_column,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

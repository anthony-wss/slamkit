#!/usr/bin/env python3
"""
Scan for corrupted FLAC files in the NatVoiceS2S dataset.

Uses torchaudio.load to verify each file can be fully loaded.
Uses multiprocessing for speed on compute nodes.
"""

import json
import torchaudio
import argparse
import warnings
from pathlib import Path
from multiprocessing import Pool, cpu_count
from datetime import datetime

warnings.filterwarnings('ignore')

# Default paths
AUDIO_DIR = '/work/u3937558/s2s_data/NaturalVoices/audios_zipped/media/susmitha/HDD_14TB/NaturalVoices/podcasts_flac'
TRAIN_PATH = '/work/u3937558/NatVoiceS2S-Bench/natvoices2s_dataset-train.jsonl'
BENCH_PATH = '/work/u3937558/NatVoiceS2S-Bench/natvoices2s_dataset-bench.jsonl'


def test_file(args):
    """Test if a FLAC file can be fully loaded with torchaudio."""
    pid, audio_dir = args
    padded_id = pid.zfill(4)
    path = Path(audio_dir) / f'MSP-PODCAST_{padded_id}.flac'

    if not path.exists():
        return (pid, f'File not found: {path}')

    try:
        waveform, sr = torchaudio.load(str(path))
        duration = waveform.shape[1] / sr
        return (pid, None, waveform.shape, sr, duration)
    except Exception as e:
        return (pid, str(e), None, None, None)


def main():
    parser = argparse.ArgumentParser(description='Scan for corrupted FLAC files')
    parser.add_argument('--audio-dir', type=str, default=AUDIO_DIR,
                        help='Directory containing FLAC files')
    parser.add_argument('--train-path', type=str, default=TRAIN_PATH,
                        help='Path to training JSONL file')
    parser.add_argument('--bench-path', type=str, default=BENCH_PATH,
                        help='Path to benchmark JSONL file')
    parser.add_argument('--output', type=str, default='corrupted_files.txt',
                        help='Output file for corrupted file list')
    parser.add_argument('--num-workers', type=int, default=None,
                        help='Number of worker processes (default: cpu_count)')
    parser.add_argument('--verbose', action='store_true',
                        help='Print progress for each file')
    args = parser.parse_args()

    print('=' * 60)
    print('Scanning for Corrupted FLAC Files')
    print('=' * 60)
    print(f'Start time: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    print(f'Audio directory: {args.audio_dir}')
    print(f'Train path: {args.train_path}')
    print(f'Bench path: {args.bench_path}')

    # Get unique podcast IDs from both datasets
    podcast_ids = set()
    sample_counts = {}

    for path in [args.train_path, args.bench_path]:
        if Path(path).exists():
            with open(path) as f:
                for line in f:
                    sample = json.loads(line)
                    pid = sample['metadata']['podcast_id']
                    podcast_ids.add(pid)
                    sample_counts[pid] = sample_counts.get(pid, 0) + 1

    podcast_ids = sorted(podcast_ids)
    print(f'\nUnique podcast files to test: {len(podcast_ids)}')

    # Determine number of workers
    num_workers = args.num_workers or min(32, cpu_count())
    print(f'Using {num_workers} worker processes')

    # Prepare arguments for multiprocessing
    test_args = [(pid, args.audio_dir) for pid in podcast_ids]

    # Run tests with multiprocessing
    print('\nScanning files...')
    corrupted = []
    valid_count = 0

    with Pool(processes=num_workers) as pool:
        for i, result in enumerate(pool.imap(test_file, test_args)):
            pid = result[0]
            err = result[1]

            if err:
                corrupted.append((pid, err))
                print(f'  CORRUPTED: {pid} - {err}')
            else:
                valid_count += 1
                if args.verbose:
                    shape, sr, duration = result[2], result[3], result[4]
                    print(f'  OK: {pid} - {duration:.1f}s')

            # Progress update every 500 files
            if (i + 1) % 500 == 0:
                print(f'  Progress: {i + 1}/{len(podcast_ids)} tested, '
                      f'{len(corrupted)} corrupted, {valid_count} valid')

    # Summary
    print('\n' + '=' * 60)
    print('SUMMARY')
    print('=' * 60)
    print(f'Total files tested: {len(podcast_ids)}')
    print(f'Valid files: {valid_count}')
    print(f'Corrupted files: {len(corrupted)}')

    if corrupted:
        print(f'\nCorrupted podcast IDs:')
        total_affected_samples = 0
        for pid, err in corrupted:
            affected = sample_counts.get(pid, 0)
            total_affected_samples += affected
            print(f'  {pid}: {err} ({affected} samples affected)')

        print(f'\nTotal samples affected: {total_affected_samples}')

        # Save to output file
        with open(args.output, 'w') as f:
            f.write(f'# Corrupted FLAC files found on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}\n')
            f.write(f'# Total: {len(corrupted)} files\n')
            f.write('#\n')
            for pid, err in corrupted:
                f.write(f'{pid}\t{err}\n')

        print(f'\nCorrupted file list saved to: {args.output}')
    else:
        print('\nNo corrupted files found!')

    print(f'\nEnd time: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}')
    print('=' * 60)


if __name__ == '__main__':
    main()

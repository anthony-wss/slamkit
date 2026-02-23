# Audio Corruption Check

This directory contains scripts to scan for corrupted FLAC files in the NatVoiceS2S dataset.

## Corrupted Files Found

Scan performed on: 2026-02-23

**Total corrupted files: 33**

| Podcast ID | Error |
|------------|-------|
| 0069 | flac decoder lost sync |
| 0103 | flac decoder lost sync |
| 0187 | unknown error in flac decoder |
| 0203 | flac decoder lost sync |
| 0236 | flac decoder lost sync |
| 0286 | flac decoder lost sync |
| 0625 | flac decoder lost sync |
| 0666 | flac decoder lost sync |
| 0746 | flac decoder lost sync |
| 0759 | flac decoder lost sync |
| 0963 | unknown error in flac decoder |
| 0989 | flac decoder lost sync |
| 1082 | flac decoder lost sync |
| 1589 | unknown error in flac decoder |
| 1731 | flac decoder lost sync |
| 1902 | flac decoder lost sync |
| 2040 | flac decoder lost sync |
| 2104 | flac decoder lost sync |
| 2514 | flac decoder lost sync |
| 2707 | flac decoder lost sync |
| 2888 | unknown error in flac decoder |
| 3008 | flac decoder lost sync |
| 3080 | flac decoder lost sync |
| 3442 | flac decoder lost sync |
| 3650 | flac decoder lost sync |
| 4378 | flac decoder lost sync |
| 4527 | flac decoder lost sync |
| 4797 | flac decoder lost sync |
| 5261 | flac decoder lost sync |
| 5903 | unknown error in flac decoder |
| 5966 | flac decoder lost sync |
| 5989 | flac decoder lost sync |
| 6011 | flac decoder lost sync |

## Impact on Dataset

| Dataset | Original | Filtered (v0.2) | Removed | Percentage |
|---------|----------|-----------------|---------|------------|
| Train   | 70,586   | 69,815          | 771     | 1.09%      |
| Bench   | 7,933    | 7,869           | 64      | 0.81%      |
| **Total** | **78,519** | **77,684**   | **835** | **1.06%**  |

## Dataset Versions

- **v0.1 (original)**: `/work/u3937558/NatVoiceS2S-Bench/natvoices2s_dataset-{train,bench}.jsonl`
- **v0.2 (filtered)**: `/work/u3937558/NatVoiceS2S-Bench/natvoices2s_dataset_v0.2-{train,bench}.jsonl`

## Scripts

- `scan_corrupted_flac.py` - Python script to scan for corrupted files using torchaudio
- `run_scan.sbatch` - Sbatch script to run the scan on compute nodes
- `corrupted_files.txt` - Output file with list of corrupted podcast IDs

## Usage

```bash
# Submit scan job
sbatch scripts/check_audios/run_scan.sbatch

# Check results
cat scripts/check_audios/corrupted_files.txt
```

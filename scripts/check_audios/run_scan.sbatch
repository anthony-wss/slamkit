#!/bin/bash
#SBATCH --job-name=scan_flac
#SBATCH --account=MST114563
#SBATCH --partition=dev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --gpus-per-node=1
#SBATCH --output=scripts/check_audios/logs/scan_%j.out
#SBATCH --error=scripts/check_audios/logs/scan_%j.err

echo "Job started at $(date)"
echo "Node: $(hostname)"
echo "CPUs: $SLURM_CPUS_PER_TASK"

# Create logs directory if it doesn't exist
mkdir -p scripts/check_audios/logs

# Change to project directory
cd /work/u3937558/slamkit

# Run the scan script inside singularity
singularity exec \
    -B /work/u3937558:/work/u3937558 \
    /work/u3937558/slamkit/pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
    bash -c "source /work/u3937558/auv-codec/venv/bin/activate && \
        python scripts/check_audios/scan_corrupted_flac.py \
            --num-workers 32 \
            --output scripts/check_audios/corrupted_files.txt"

echo "Job finished at $(date)"

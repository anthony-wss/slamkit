#!/bin/bash
#SBATCH --job-name=natvoices2s-token-dev
#SBATCH --output=/work/u3937558/slamkit/example_natvoices2s_token/logs/train_%j.out
#SBATCH --error=/work/u3937558/slamkit/example_natvoices2s_token/logs/train_%j.err
#SBATCH --partition=dev
#SBATCH --account=MST115022
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=00:30:00

# NatVoiceS2S Token-Interleaved Debug Training Script
# Uses 1 GPU on dev partition for quick validation

echo "Job started at $(date)"
echo "Node: $(hostname)"
echo "GPUs: $CUDA_VISIBLE_DEVICES"

module load singularity 2>/dev/null || true

# Create directories
mkdir -p /work/u3937558/slamkit/example_natvoices2s_token/logs
mkdir -p /work/u3937558/slamkit/example_natvoices2s_token/checkpoints

# Generate timestamp for unique output directory
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="example_natvoices2s_token/checkpoints/dev_${TIMESTAMP}"

echo "Output directory: ${OUTPUT_DIR}"

singularity exec --nv \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -B /work/u3937558:/work/u3937558 \
  -B /work/u3937558/slamkit:/workspace \
  -B /work/u3937558/.cache:/tmp/cache \
  -B $HOME:$HOME \
  /work/u3937558/slamkit/pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "export HF_HOME=/tmp/cache/huggingface && \
    export HF_DATASETS_CACHE=/tmp/cache/huggingface/datasets && \
    export TRANSFORMERS_CACHE=/tmp/cache/huggingface/transformers && \
    export HF_HUB_OFFLINE=1 && \
    export TRANSFORMERS_OFFLINE=1 && \
    export HYDRA_FULL_ERROR=1 && \
    cd /workspace && \
    python cli/train_token_interleaved.py \
      training_args.output_dir=\"${OUTPUT_DIR}\" \
      training_args.num_train_epochs=1 \
      training_args.learning_rate=2e-5 \
      training_args.per_device_train_batch_size=2 \
      training_args.gradient_accumulation_steps=1 \
      training_args.eval_steps=500 \
      training_args.save_steps=5 \
      training_args.logging_steps=1 \
      +training_args.max_steps=10 \
      +training_args.report_to=none \
      logger=print"

echo "Training completed at $(date)"

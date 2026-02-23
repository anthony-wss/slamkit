#!/bin/bash
#SBATCH --job-name=natvoices2s-word
#SBATCH --output=/work/u3937558/slamkit/example_natvoices2s_word/logs/train_%j.out
#SBATCH --error=/work/u3937558/slamkit/example_natvoices2s_word/logs/train_%j.err
#SBATCH --partition=normal
#SBATCH --account=MST114563
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=2
#SBATCH --time=48:00:00

# NatVoiceS2S Word-Interleaved Training Script
# Uses 2 GPUs with torchrun for distributed training

echo "Job started at $(date)"
echo "Node: $(hostname)"
echo "GPUs: $CUDA_VISIBLE_DEVICES"

module load singularity/3.7.1

# Create directories
mkdir -p /work/u3937558/slamkit/example_natvoices2s_word/logs
mkdir -p /work/u3937558/slamkit/example_natvoices2s_word/checkpoints

# Generate timestamp for unique output directory
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="example_natvoices2s_word/checkpoints/v0.1_${TIMESTAMP}"

echo "Output directory: ${OUTPUT_DIR}"

singularity exec --nv \
  --env SSL_CERT_FILE=/workspace/cacert.pem \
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
    export WANDB_API_KEY=${WANDB_API_KEY:-} && \
    source /work/u3937558/auv-codec/venv/bin/activate && \
    cd /workspace && \
    torchrun --nproc_per_node=2 --master_port=29500 \
    cli/train_word_interleaved.py \
      training_args.output_dir=\"${OUTPUT_DIR}\" \
      training_args.num_train_epochs=1 \
      training_args.learning_rate=2e-5 \
      training_args.per_device_train_batch_size=2 \
      training_args.gradient_accumulation_steps=8 \
      training_args.eval_steps=500 \
      training_args.save_steps=100 \
      training_args.logging_steps=10"

echo "Training completed at $(date)"

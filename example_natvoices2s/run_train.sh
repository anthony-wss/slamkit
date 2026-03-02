#!/bin/bash
#SBATCH --job-name=natvoices2s
#SBATCH --output=/work/u3937558/slamkit/example_natvoices2s/logs/train_%j.out
#SBATCH --error=/work/u3937558/slamkit/example_natvoices2s/logs/train_%j.err
#SBATCH --partition=normal
#SBATCH --account=MST115022
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --gpus-per-node=8
#SBATCH --time=24:00:00

# NatVoiceS2S Speech-to-Speech Training Script
# Uses 16 GPUs (2 nodes x 8 GPUs) with torchrun for distributed training

echo "Job started at $(date)"
echo "Node: $(hostname)"
echo "GPUs: $CUDA_VISIBLE_DEVICES"

# Create directories
mkdir -p /work/u3937558/slamkit/example_natvoices2s/logs
mkdir -p /work/u3937558/slamkit/example_natvoices2s/checkpoints
mkdir -p /work/u3937558/.cache

# Generate timestamp for unique output directory
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_DIR="example_natvoices2s/checkpoints/v0.4a_${TIMESTAMP}"

echo "Output directory: ${OUTPUT_DIR}"

# W&B API key (get from https://wandb.ai/authorize)
# Option 1: Set here directly
# export WANDB_API_KEY="your-api-key-here"
# Option 2: Or run 'wandb login' once before submitting jobs

# Multi-node setup
export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500
echo "Master node: ${MASTER_ADDR}:${MASTER_PORT}"
echo "Total nodes: $SLURM_NNODES"

srun singularity exec --nv \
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
    cd /workspace && \
    torchrun --nproc_per_node=8 --nnodes=2 \
    --node_rank=\$SLURM_NODEID \
    --master_addr=${MASTER_ADDR} \
    --master_port=${MASTER_PORT} \
    cli/train_speech2speech.py \
      data.train_path=/work/u3937558/NatVoiceS2S-Bench/natvoices2s_dataset_v0.4a-train.jsonl \
      data.bench_path=/work/u3937558/NatVoiceS2S-Bench/natvoices2s_dataset_v0.4a-bench.jsonl \
      +data.eval_subset_size=6000 \
      training_args.output_dir=\"${OUTPUT_DIR}\" \
      training_args.num_train_epochs=1 \
      training_args.learning_rate=1.6e-4 \
      training_args.per_device_train_batch_size=4 \
      training_args.gradient_accumulation_steps=2 \
      training_args.eval_steps=100 \
      training_args.save_steps=100 \
      training_args.logging_steps=10"

echo "Training completed at $(date)"

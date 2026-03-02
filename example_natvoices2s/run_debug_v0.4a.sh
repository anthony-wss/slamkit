#!/bin/bash
#SBATCH --job-name=s2s-debug
#SBATCH --output=/work/u3937558/slamkit/example_natvoices2s/logs/debug_v0.4a_%j.out
#SBATCH --error=/work/u3937558/slamkit/example_natvoices2s/logs/debug_v0.4a_%j.err
#SBATCH --partition=dev
#SBATCH --account=MST115022
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --time=00:30:00

# Debug training run for NatVoiceS2S with v0.4a dataset (corrupted FLACs filtered)

echo "Job started at $(date)"
echo "Node: $(hostname)"
echo "GPUs: $CUDA_VISIBLE_DEVICES"

mkdir -p /work/u3937558/slamkit/example_natvoices2s/logs

singularity exec --nv \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -B /work/u3937558:/work/u3937558 \
  -B /work/u3937558/slamkit:/workspace \
  -B /work/u3937558/.cache:/tmp/cache \
  /work/u3937558/slamkit/pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "export HF_HOME=/tmp/cache/huggingface && \
    export HF_DATASETS_CACHE=/tmp/cache/huggingface/datasets && \
    export TRANSFORMERS_CACHE=/tmp/cache/huggingface/transformers && \
    export HF_HUB_OFFLINE=1 && \
    export TRANSFORMERS_OFFLINE=1 && \
    unset SSL_CERT_FILE && \
    cd /workspace && \
    python cli/train_speech2speech.py \
      data.train_path=/work/u3937558/NatVoiceS2S-Bench/natvoices2s_dataset_v0.4a-train.jsonl \
      data.bench_path=/work/u3937558/NatVoiceS2S-Bench/natvoices2s_dataset_v0.4a-bench.jsonl \
      training_args.output_dir=example_natvoices2s/checkpoints/debug_v0.4a_2 \
      training_args.num_train_epochs=1 \
      +training_args.max_steps=20 \
      training_args.per_device_train_batch_size=2 \
      training_args.gradient_accumulation_steps=1 \
      training_args.eval_steps=10 \
      training_args.save_steps=20 \
      training_args.logging_steps=1 \
      +data.eval_subset_size=6126 \
      logger=print"

echo "Training completed at $(date)"

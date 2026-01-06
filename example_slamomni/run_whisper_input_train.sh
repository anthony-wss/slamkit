#!/bin/bash
#SBATCH --job-name=whisper_input_train
#SBATCH --output=/work/u3937558/slamkit/example_slamomni/logs/whisper_input_train_%j.out
#SBATCH --error=/work/u3937558/slamkit/example_slamomni/logs/whisper_input_train_%j.err
#SBATCH --partition=normal
#SBATCH --account=MST111038
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --time=24:00:00

# Create logs directory if it doesn't exist
mkdir -p logs

# Load Singularity module
module load singularity/3.7.1

# Run training
singularity exec --nv \
  --env SSL_CERT_FILE=/workspace/cacert.pem \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -B /work/u3937558/slamkit:/workspace \
  -B /work/u3937558/data:/data \
  -B /work/u3937558/.cache:/tmp/cache \
  /work/u3937558/slamkit/pytorch_2.6.0-cuda12.4-cudnn9-devel.sif \
  bash -c "export HF_HOME=/tmp/cache/huggingface && \
    export HF_DATASETS_CACHE=/tmp/cache/huggingface/datasets && \
    export TRANSFORMERS_CACHE=/tmp/cache/huggingface/transformers && \
    cd /workspace && python cli/train_whisper_input.py \
      data.train_path='/data/train/*.parquet' \
      data.val_path='/data/eval/*.parquet' \
      data.transcription_rate=0.5 \
      model.whisper_model_name='openai/whisper-tiny' \
      model.downsample_k=5 \
      training_args.output_dir='example_slamomni/output/whisper_input_v0.3' \
      training_args.num_train_epochs=1 \
      training_args.learning_rate=5e-5 \
      training_args.logging_steps=10 \
      training_args.per_device_train_batch_size=8 \
      training_args.gradient_accumulation_steps=8 \
      training_args.per_device_eval_batch_size=16 \
      training_args.eval_strategy=steps \
      logger.report_to=wandb \
      +logger.project=whisper_input_model \
      training_args.save_steps=1000 \
      training_args.eval_steps=2000 \
      +freeze_text_embeddings=true"

echo "Training completed at $(date)"

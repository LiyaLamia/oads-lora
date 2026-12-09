#!/bin/bash
#SBATCH --job-name=oads-lora
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

# Train on OADS_Train.csv and evaluate on OADS_Test.csv.
# Usage: sbatch scripts/run_lora_oads.slurm <hf_model> <run_name> [extra args]
#   sbatch scripts/run_lora_oads.slurm Qwen/Qwen3-4B qwen3-4b
#   sbatch -p high-gpu-mem --mem=64G scripts/run_lora_oads.slurm Qwen/Qwen3-14B qwen3-14b-s1 --seed 1

MODEL=${1:-Qwen/Qwen3-4B}
NAME=${2:-qwen3-4b}
shift 2
EXTRA="$@"

source ~/envs/lora/bin/activate
export HF_HOME=/scratch/$USER/hf_cache
mkdir -p "$HF_HOME" logs

echo "Model: $MODEL | run: $NAME | extra: $EXTRA"
nvidia-smi --query-gpu=name,memory.total --format=csv

python train_lora_oads.py \
    --train_file OADS_Train.csv \
    --test_file OADS_Test.csv \
    --label_col label \
    --text_cols preceding target trailing \
    --model "$MODEL" \
    --max_len 384 \
    --epochs 4 \
    --out runs/$NAME \
    $EXTRA

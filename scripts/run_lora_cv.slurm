#!/bin/bash
#SBATCH --job-name=oads-lora-cv
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out

# Stratified 5-fold cross-validation on OADS_All.csv (train and test merged).
# Usage: sbatch scripts/run_lora_cv.slurm <hf_model> <run_name> [extra args]

MODEL=${1:-Qwen/Qwen3-4B}
NAME=${2:-qwen3-4b-cv}
shift 2

source ~/envs/lora/bin/activate
export HF_HOME=/scratch/$USER/hf_cache
mkdir -p "$HF_HOME" logs

python train_lora_oads.py \
    --data OADS_All.csv \
    --label_col label \
    --text_cols preceding target trailing \
    --model "$MODEL" \
    --max_len 384 \
    --epochs 4 \
    --folds 5 \
    --out runs/$NAME \
    "$@"

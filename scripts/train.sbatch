#!/bin/bash
#SBATCH --job-name=vindr-yolo
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x-%j.out
# Ajuste particao, ambiente e caminhos ao cluster do VCL.

DATA=${DATA:-/dados/vindr_mammo_yolo_mass/data.yaml}
MODEL=${MODEL:-yolo26m.pt}
IMGSZ=${IMGSZ:-1280}
BATCH=${BATCH:-8}
SEED=${SEED:-0}

mkdir -p logs
# source ~/miniconda3/etc/profile.d/conda.sh && conda activate yolo

python train.py --data "$DATA" --model "$MODEL" --imgsz "$IMGSZ" --batch "$BATCH" \
    --epochs 100 --seed "$SEED" --workers "$SLURM_CPUS_PER_TASK" \
    --name "mass_$(basename "$MODEL" .pt)_${IMGSZ}_s${SEED}"

#!/bin/bash
#SBATCH --job-name=run_pipeline
#SBATCH --output=/scratch/siddharth.mago/DIP_Project/pipeline-C/logs/methodC_%j.out
#SBATCH --error=/scratch/siddharth.mago/DIP_Project/pipeline-C/logs/methodC_%j.err
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -A akr
#SBATCH -w gnode077

echo "Job started on $(hostname) at $(date)"

# Activate your existing venv (same style as baseline)
source /scratch/siddharth.mago/DIP_Project/.venv/bin/activate

# Move into project root
cd /scratch/siddharth.mago/DIP_Project

# Run Method C script
python pipeline-C/pipeline.py

echo "Job finished at $(date)"
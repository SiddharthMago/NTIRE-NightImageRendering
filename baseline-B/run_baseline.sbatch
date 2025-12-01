#!/bin/bash
#SBATCH --job-name=run_baseline
#SBATCH --output=/scratch/siddharth.mago/DIP_Project/baseline/logs/baseline_%j.out
#SBATCH --error=/scratch/siddharth.mago/DIP_Project/baseline/logs/baseline_%j.err
#SBATCH --time=24:00:00
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -A akr
#SBATCH -w gnode077

echo "Job started on $(hostname) at $(date)"

# Activate your environment
source /scratch/siddharth.mago/DIP_Project/.venv/bin/activate

# Move into baseline folder
cd /scratch/siddharth.mago/DIP_Project/baseline

# Run the baseline script
python run_baseline.py

echo "Job finished at $(date)"
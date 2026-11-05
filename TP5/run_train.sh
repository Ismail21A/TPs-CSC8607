#!/bin/bash
#SBATCH --job-name=tp5-caption
#SBATCH --partition=gpu
#SBATCH --account=csc_8607
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-tp5-%j.out

set -e

cd ~/TPs-CSC8607/TP5

source ~/miniforge3/etc/profile.d/conda.sh
conda activate deeplearning

python -u train.py

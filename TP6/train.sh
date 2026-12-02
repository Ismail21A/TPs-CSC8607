#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --account=csc_8607
#SBATCH --qos=normal
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:20:00
#SBATCH -J tp6-train
#SBATCH -o logs/%x-%j.out

set -euo pipefail
source tp6_env.sh
# Ajout (vérification ex. 3, question 4) : débit moyen sur une époque complète avec 3 workers,
# pour le comparer au débit médian de ex3.sh
for D in raw small; do
    python -u bench.py --tag bf16-cl-compile-$D-w3-epoch --precision bf16 --channels-last --compile \
           --data $D --workers 3 --repeat 1 --epoch
done
# Adaptez les options à VOTRE meilleure configuration de l'exercice 3
python -u train.py --tag best --precision bf16 --channels-last --compile --epochs 2

#!/bin/bash
# OT-ICA on the pure-distribution rows (arXiv v3, App. G): 120 mixtures, one after another,
# on one RTX 2080 Ti (gpux2, as in the 28 Oct rerun, so timings stay comparable).
# Submit from exp/:
#     mkdir -p results/rebuttal_pure_benchmark/logs
#     sbatch pure_otica.sbatch                                          # full run
#     sbatch pure_otica.sbatch otica --tasks 80 --out results/pure_smoke   # smoke test
#     sbatch pure_otica.sbatch port-check otica                         # vs. 28 Oct results
#SBATCH --job-name=pure_otica
#SBATCH --partition=iai
#SBATCH --account=student
#SBATCH --nodelist=gpux2
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=results/rebuttal_pure_benchmark/logs/%x_%j.out

set -euo pipefail
cd ~/projects/linearICA_via_OT/ot_in_linear_ica/exp

source ~/PATH/TO/OTICA_ENV/bin/activate   # TODO: the env behind the "otica (cluster)" kernel
export PYTHONUNBUFFERED=1

nvidia-smi --query-gpu=name,memory.used --format=csv   # gpu assigned?
git -C .. rev-parse HEAD
python pure_benchmark.py check-chisq                   # stops the job if Chi-square != Exponential
python pure_benchmark.py "${@:-otica}"

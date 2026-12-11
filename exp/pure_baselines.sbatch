#!/bin/bash
# FastICA (all 50 runs), JADE, InfoMax, Picard on the pure-distribution rows (arXiv v3, App. G):
# 120 mixtures, one after another, single-threaded on one CPU core of gpux2 (as on 28 Oct).
# Pure continuous sources converge fast: about 2-3 s per d=30 mixture, so well under an hour.
# Submit from exp/:
#     mkdir -p results/rebuttal_pure_benchmark/logs
#     sbatch pure_baselines.sbatch                                             # full run
#     sbatch pure_baselines.sbatch baselines --tasks 80 --out results/pure_smoke  # smoke test
#     sbatch pure_baselines.sbatch port-check baselines                        # vs. 28 Oct results
#SBATCH --job-name=pure_baselines
#SBATCH --partition=iai
#SBATCH --account=student
#SBATCH --nodelist=gpux2
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=results/rebuttal_pure_benchmark/logs/%x_%j.out

set -euo pipefail
cd ~/projects/linearICA_via_OT/ot_in_linear_ica/exp

source ~/PATH/TO/OTICA_ENV/bin/activate   # TODO: the env behind the "otica (cluster)" kernel
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

git -C .. rev-parse HEAD
python pure_benchmark.py check-chisq                   # stops the job if Chi-square != Exponential
python pure_benchmark.py "${@:-baselines}"

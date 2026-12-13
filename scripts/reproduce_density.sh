#!/usr/bin/env bash
# Mixtures of 8 Gaussians on eight tabular data sets and CIFAR-10 patches (180 runs) and the ablations
# (56 runs), 2000 epochs each on CPU, then the EM reference on the same splits.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python experiments/run_jobs.py experiments/jobs/density.txt "${WORKERS:-8}"
python experiments/run_jobs.py experiments/jobs/density_ablation.txt "${WORKERS:-8}"
for ds in superconduct MiniBooNE higgs cpu_act house_16H eye_movements MiamiHousing2016 MagicTelescope; do
  python experiments/em_reference.py --data "$ds" --K 8 --out "results/em_reference/$ds.json"
done
python experiments/em_reference.py --data cifar8 --K 8 --n_train 20000 --out results/em_reference/cifar8.json

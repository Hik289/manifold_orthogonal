#!/usr/bin/env bash
# Mechanism: constant step sizes with reshuffled and with i.i.d. minibatches (48 runs), gradient noise of fitted
# mixtures in three coordinate systems, Fisher condition numbers and the cost per step.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
python experiments/run_jobs.py experiments/jobs/constant_lr.txt "${WORKERS:-8}"
python experiments/run_jobs.py experiments/jobs/constant_lr_iid.txt "${WORKERS:-8}"
for ds in MiniBooNE superconduct; do
  python experiments/gradient_noise.py --data "$ds" --K 8 --n_train 10000 --em_iters 200 --M 200 \
    --out "results/gradient_noise/${ds}_deq.json"
done
python experiments/gradient_noise.py --data cifar8 --K 8 --out results/gradient_noise/cifar8.json
python experiments/fisher_kappa.py
OMP_NUM_THREADS=1 python experiments/bench.py --dims 16,32,64,128 --out results/bench.json

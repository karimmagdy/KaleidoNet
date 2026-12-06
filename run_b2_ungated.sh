#!/bin/bash
# Workstream B2 (RES-16): ungated projected primal-dual baseline.
# R2 #2 / R6 #4. Approved by KM 20 Aug, eta_lambda = 0.01.
#
# Identical to the gated Lagrangian arm in every respect except the ReLU gate
# on the primal penalty. Smoke-tested before launch: penalty gradient is
# exactly 0 when the constraint is satisfied under gating and non-zero without
# it, and the two arms are numerically identical in the violated regime.
#
# 3 datasets x 5 seeds = 15 runs, one dataset per card, seeds sequential.
# Determinism is pinned (set_seed sets cudnn.deterministic / benchmark=False).
cd /home/sweilam/Research/KaleidoNet || exit 1
mkdir -p logs

run() { # gpu dataset
  CUDA_VISIBLE_DEVICES=$1 python3 experiments/run_convergence.py \
    --method ungated --dataset $2 --seeds 1 2 3 4 5 \
    --steps 50000 --skip-existing > logs/b2_$2.log 2>&1
  echo "LANE_DONE $2 $(date +%s)" >> logs/b2_driver.log
}

run 0 cifar10 &
run 1 cifar100 &
run 2 tiny_imagenet &
wait
echo "B2_ALL_DONE $(date +%s)" > logs/b2_DONE.flag

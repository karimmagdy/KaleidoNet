#!/bin/bash
# RES-16 §4-D / R2 #9: close the n=5 gap on the three ablation arms.
# 18 runs = 3 methods x 3 datasets x seeds {4,5}. Launched 7 Aug 2026 on KM go.
# One dataset per card, methods sequential within a card. --skip-existing
# protects seeds 1-3. No parameter chosen; identical invocation to the
# 1 Aug lagrangian seed-4/5 launch except --method.
cd /home/sweilam/Research/KaleidoNet || exit 1
mkdir -p logs

lane () {  # $1=gpu $2=dataset
  local gpu="$1" ds="$2" m
  for m in cubic_only masking_only dual_only; do
    echo "=== $m / $ds seeds 4 5  $(date +%F_%H:%M:%S) ===" >> logs/abl_${ds}_s45.log
    CUDA_VISIBLE_DEVICES=$gpu python3 experiments/run_convergence.py \
      --method "$m" --dataset "$ds" --seeds 4 5 --steps 50000 --skip-existing \
      >> logs/abl_${ds}_s45.log 2>&1
  done
  echo "LANE_DONE $ds $(date +%s)" >> logs/abl_${ds}_s45.log
}

lane 0 cifar10 &
lane 1 cifar100 &
lane 2 tiny_imagenet &
wait
echo "ABLATION_S45_ALL_DONE $(date +%s)" > logs/abl_s45_DONE.flag

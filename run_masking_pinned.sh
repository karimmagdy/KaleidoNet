#!/bin/bash
# masking_only @ 50k, seeds 1-5, cuDNN determinism pinned (19 Aug 2026).
# One dataset per card, seeds sequential within a card.
cd /home/sweilam/Research/KaleidoNet || exit 1
run() { # gpu dataset
  CUDA_VISIBLE_DEVICES=$1 python3 experiments/run_convergence.py \
    --method masking_only --dataset $2 --seeds 1 2 3 4 5 \
    --steps 50000 --skip-existing > logs/maskpin_$2.log 2>&1
  echo "LANE_DONE $2" >> logs/maskpin_driver.log
}
run 0 cifar10 &
run 1 cifar100 &
run 2 tiny_imagenet &
wait
echo "MASKPIN_ALL_DONE $(date +%s)" > logs/maskpin_DONE.flag

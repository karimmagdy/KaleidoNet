#!/bin/bash
# cubic_only @ 50k, seeds 1-5, cuDNN determinism pinned. Queued behind the
# masking_only sweep PER CARD: each lane starts as soon as its own masking
# lane exits, so a card never idles waiting on the other two.
cd /home/sweilam/Research/KaleidoNet || exit 1
mkdir -p logs

wait_lane() { # dataset
  # Match the trailing --seeds: "--dataset cifar10" is a prefix of
  # "--dataset cifar100" and pgrep -f is a substring match.
  # Also catches DataLoader workers (they inherit the parent argv), which is
  # what we want here: proceed only when nothing for this lane is alive.
  while pgrep -f "run_convergence.py --method masking_only --dataset $1 --seeds" > /dev/null; do
    sleep 60
  done
}

run() { # gpu dataset
  wait_lane $2
  echo "STARTING $2 $(date +%s)" >> logs/cubicpin_driver.log
  CUDA_VISIBLE_DEVICES=$1 python3 experiments/run_convergence.py \
    --method cubic_only --dataset $2 --seeds 1 2 3 4 5 \
    --steps 50000 --skip-existing > logs/cubicpin_$2.log 2>&1
  echo "LANE_DONE $2 $(date +%s)" >> logs/cubicpin_driver.log
}

run 0 cifar10 &
run 1 cifar100 &
run 2 tiny_imagenet &
wait
echo "CUBICPIN_ALL_DONE $(date +%s)" > logs/cubicpin_DONE.flag

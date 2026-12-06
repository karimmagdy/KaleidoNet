#!/bin/bash
# B1: per-dataset executed-FLOPs calibration at 50k.
# CIFAR-100 is done (target 0.345 -> 132.7M). CIFAR-10 and Tiny-ImageNet need
# their own targets: the target->executed map differs sharply by dataset (at
# target 0.50 the three arms executed 65.8 / 70.0 / 76.0 % of active path), so
# one target cannot match all three.
# Brackets anchored on the measured CIFAR-100 slope (~85 %-points per unit
# target) applied to each dataset's own 0.50 anchor.
cd /home/sweilam/Research/KaleidoNet || exit 1
mkdir -p logs results
export KN_MIN_WIDTH_FRAC=0.10

lane() { # gpu dataset target tag
  CUDA_VISIBLE_DEVICES=$1 CALIB_DS=$2 CALIB_TARGETS="$3" CALIB_STEPS=50000 \
  CALIB_OUT="results/b1_ds_$4.json" \
    python3 b1_calib.py > "logs/b1_ds_$4.log" 2>&1
  echo "LANE_DONE $4 $(date +%s)" >> logs/b1_ds_driver.log
}

# round 1 - CIFAR-10
lane 0 cifar10 "0.34" c10a &
lane 1 cifar10 "0.37" c10b &
lane 2 cifar10 "0.40" c10c &
wait
# round 2 - Tiny-ImageNet
lane 0 tiny_imagenet "0.23" tina &
lane 1 tiny_imagenet "0.26" tinb &
lane 2 tiny_imagenet "0.29" tinc &
wait
echo "B1_DS_ALL_DONE $(date +%s)" > logs/b1_ds_DONE.flag

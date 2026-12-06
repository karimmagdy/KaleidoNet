#!/bin/bash
# Run 9 baseline experiments across 3 GPUs in parallel
# GPU 0: dense (3 seeds)
# GPU 1: magnitude (3 seeds)  
# GPU 2: random (3 seeds)

cd ~/Research/KaleidoNet
mkdir -p results/convergence/logs

echo '============================================================'
echo 'KaleidoNet 3-GPU Parallel Training'
echo 'GPU 0: Dense | GPU 1: Magnitude | GPU 2: Random'
echo '============================================================'

# GPU 0: Dense baselines
CUDA_VISIBLE_DEVICES=0 python3 experiments/run_convergence.py   --method dense   --dataset cifar100   --steps 50000   --seeds 1 2 3   --skip-existing   > results/convergence/logs/gpu0_dense.log 2>&1 &
PID0=$!
echo "GPU 0 (Dense): PID $PID0"

# GPU 1: Magnitude baselines
CUDA_VISIBLE_DEVICES=1 python3 experiments/run_convergence.py   --method magnitude   --dataset cifar100   --steps 50000   --seeds 1 2 3   --skip-existing   > results/convergence/logs/gpu1_magnitude.log 2>&1 &
PID1=$!
echo "GPU 1 (Magnitude): PID $PID1"

# GPU 2: Random baselines
CUDA_VISIBLE_DEVICES=2 python3 experiments/run_convergence.py   --method random   --dataset cifar100   --steps 50000   --seeds 1 2 3   --skip-existing   > results/convergence/logs/gpu2_random.log 2>&1 &
PID2=$!
echo "GPU 2 (Random): PID $PID2"

echo ''
echo 'All 3 GPUs training. Monitor with:'
echo '  tail -f results/convergence/logs/gpu0_dense.log'
echo '  tail -f results/convergence/logs/gpu1_magnitude.log'  
echo '  tail -f results/convergence/logs/gpu2_random.log'
echo ''
echo 'Check GPU usage: nvidia-smi'
echo ''

# Wait for all
wait $PID0 $PID1 $PID2
echo '============================================================'
echo 'ALL DONE!'
echo '============================================================'
ls -la results/convergence/*.json

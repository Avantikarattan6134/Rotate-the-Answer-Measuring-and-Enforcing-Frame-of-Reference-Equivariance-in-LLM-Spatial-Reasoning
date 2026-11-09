#!/bin/bash
#SBATCH --job-name=headdig
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=headdigits_%j.out
# Position-transfer test: digit classifier trained on theta's digits only. On the extrap split the hundreds slot
# then never holds a '3' in training; 'digits' (shared across slots) can transfer it from the tens/ones slots,
# 'digitpos' (one classifier per slot) cannot. Both must still be 100% on random/objects.
set -e
cd ~/cse595
source ~/cse595/venv/bin/activate
for P in qwen qwen3; do
  echo "=== $P, digit classifier trained on theta tokens only ==="
  python train_lift.py --train forest_c_orbit.jsonl --train-feats ${P}_rich_orbit_richfeats.npz \
                       --test forest_c_stage1.jsonl --test-feats ${P}_rich_base_richfeats.npz \
                       --splits extrap random --heads digits digitpos --seeds 3 --steps 2000 --digit-src theta
done

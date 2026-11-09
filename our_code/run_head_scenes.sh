#!/bin/bash
#SBATCH --job-name=headsc
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --output=headscenes_%j.out
# Equivariance error of the heads: train on 400 scenes of the orbit set, test on the other 100 scenes
# with all 8 rotations, score bin acc / MAE and the A1 pair metric (eq_dev, eq_err90) on the held-out orbits.
set -e
cd ~/cse595
source ~/cse595/venv/bin/activate
for P in "qwen qwen_orbit_feats.npy" "qwen3 qwen3_orbit_feats.npy"; do
  set -- $P
  echo "=== $1 ==="
  python train_head.py --train forest_c_orbit.jsonl --train-feats $2 --test forest_c_orbit.jsonl --test-feats $2 \
                       --splits scenes --configs mlp:none mlp:out decomp:none decomp:out vn:none vn:out --seeds 3 --steps 2000
done

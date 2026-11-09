#!/bin/bash
#SBATCH --job-name=headth
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=headtheta_%j.out
# Shape of the extrapolation failure: dump per-item theta/beta readout predictions on the extrap test set
# (number-token features, decomp head) for both models.
set -e
cd ~/cse595
source ~/cse595/venv/bin/activate
for P in qwen qwen3; do
  python train_head.py --train forest_c_orbit.jsonl --train-feats ${P}_num_orbit_numfeats.npy \
                       --test forest_c_stage1.jsonl --test-feats ${P}_num_base_numfeats.npy \
                       --splits extrap random --configs decomp:none --split-feats --seeds 3 --steps 2000 --dump ${P}_numtok
done
ls -la *_numtok_*.npz

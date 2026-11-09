#!/bin/bash
#SBATCH --job-name=headnum
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=headnum_%j.out
# Heads on number-token features: decomp reads theta from the theta token and beta from the beta token.
# Strict extrapolation is the number that matters; mlp on the concatenated pair is the control.
set -e
cd ~/cse595
source ~/cse595/venv/bin/activate
for P in qwen qwen3; do
  echo "=== $P number-token features, strict (no span) ==="
  python train_head.py --train forest_c_orbit.jsonl --train-feats ${P}_num_orbit_numfeats.npy \
                       --test forest_c_stage1.jsonl --test-feats ${P}_num_base_numfeats.npy \
                       --splits random extrap objects --configs decomp:none mlp:none --split-feats --seeds 3 --steps 2000
  echo "=== $P number-token features, extrap + span ==="
  python train_head.py --train forest_c_orbit.jsonl --train-feats ${P}_num_orbit_numfeats.npy \
                       --test forest_c_stage1.jsonl --test-feats ${P}_num_base_numfeats.npy \
                       --splits extrap --configs decomp:out mlp:out --split-feats --span --seeds 3 --steps 2000
done

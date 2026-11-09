#!/bin/bash
#SBATCH --job-name=headrich
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=headrich_%j.out
# Heads on rich features: decomp1 (control), vnprod (multi-readout VN product), digits / digitpos (compositional lift).
# OLMo's tokenizer gives one token per number, so only the readout heads apply there.
set -e
cd ~/cse595
source ~/cse595/venv/bin/activate
for P in qwen qwen3; do
  echo "=== $P ==="
  python train_lift.py --train forest_c_orbit.jsonl --train-feats ${P}_rich_orbit_richfeats.npz \
                       --test forest_c_stage1.jsonl --test-feats ${P}_rich_base_richfeats.npz \
                       --splits random extrap objects --heads decomp1 vnprod digits digitpos --seeds 3 --steps 2000
done

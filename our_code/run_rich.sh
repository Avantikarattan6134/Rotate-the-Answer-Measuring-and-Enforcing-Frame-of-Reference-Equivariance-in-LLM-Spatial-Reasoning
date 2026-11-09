#!/bin/bash
#SBATCH --job-name=rich
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=rich_%j.out
# Rich number-token features: every digit token of theta and beta at 3 depths, one-word prompt,
# three models, base + orbit sets. <out>_richfeats.npz (n, 2, 3, 3, d) float16.
set -e
cd ~/cse595
source ~/cse595/venv/bin/activate
export HF_HOME=~/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for M in "Qwen/Qwen2.5-7B-Instruct qwen" "Qwen/Qwen3-8B qwen3"; do
  set -- $M
  python forest_c_llm.py --model $1 --data forest_c_stage1.jsonl --perspective relatum --richfeats --out ${2}_rich_base
  python forest_c_llm.py --model $1 --data forest_c_orbit.jsonl  --perspective relatum --richfeats --out ${2}_rich_orbit
done
ls -la *_richfeats.npz

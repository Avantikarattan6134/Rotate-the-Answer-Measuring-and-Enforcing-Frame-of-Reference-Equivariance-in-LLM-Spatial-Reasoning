#!/bin/bash
#SBATCH --job-name=numfeats
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=numfeats_%j.out
# Features at the theta and beta number tokens (plus the usual last-token file), one-word prompt,
# both models, base set and orbit set. Preds from Qwen3 one-word are unparsed; only features matter here.
set -e
cd ~/cse595
source ~/cse595/venv/bin/activate
export HF_HOME=~/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for M in "Qwen/Qwen2.5-7B-Instruct qwen" "Qwen/Qwen3-8B qwen3"; do
  set -- $M
  python forest_c_llm.py --model $1 --data forest_c_stage1.jsonl --perspective relatum --numfeats --out ${2}_num_base
  python forest_c_llm.py --model $1 --data forest_c_orbit.jsonl  --perspective relatum --numfeats --out ${2}_num_orbit
done
ls -la *_numfeats.npy

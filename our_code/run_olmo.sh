#!/bin/bash
#SBATCH --job-name=olmo
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=olmo_%j.out
# Third model family: OLMo-2-7B-Instruct (AllenAI, ungated). One-word zero-shot on the base set and the
# orbit set, saving last-token features (<out>_feats.npy) and number-token features (<out>_numfeats.npy).
set -e
cd ~/cse595
source ~/cse595/venv/bin/activate
export HF_HOME=~/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=allenai/OLMo-2-1124-7B-Instruct
python forest_c_llm.py --model $M --data forest_c_stage1.jsonl --perspective relatum --numfeats --richfeats --out olmo_num_base
python forest_c_llm.py --model $M --data forest_c_orbit.jsonl  --perspective relatum --numfeats --richfeats --out olmo_num_orbit
ls -la olmo_num_*np?

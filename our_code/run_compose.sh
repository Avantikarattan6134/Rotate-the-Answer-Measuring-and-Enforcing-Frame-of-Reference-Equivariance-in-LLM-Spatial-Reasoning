#!/bin/bash
#SBATCH --job-name=compose
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=compose_%j.out
# Composition task (wave 3, item 2):  sbatch run_compose.sh olmo | qwen | qwen3
#   generate 4000 two-step items, zero-shot answers + features at the theta / gamma / beta tokens,
#   then mlp vs decomp2 vs decomp3 heads on the random and combinatorial splits (3 seeds)
set -e
cd ~/cse595
source ~/cse595/venv/bin/activate
export HF_HOME=~/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=$1
case $P in
  qwen)  M=Qwen/Qwen2.5-7B-Instruct ;;
  qwen3) M=Qwen/Qwen3-8B ;;
  olmo)  M=allenai/OLMo-2-1124-7B-Instruct ;;
  *) echo "unknown model $P"; exit 1 ;;
esac
echo "##### COMPOSE $P #####"
python forest_c_compose.py --n 4000 --seed 1 --out forest_c_compose.jsonl
echo "=== $P: zero-shot + number-token features (theta, gamma, beta) ==="
python forest_c_llm.py --model $M --data forest_c_compose.jsonl --perspective relatum --numfeats --out ${P}_compose
echo "=== smoke test ==="
python train_compose.py --data forest_c_compose.jsonl --feats ${P}_compose_numfeats.npy --splits random --heads decomp3 --seeds 1 --steps 20
echo "=== $P: heads ==="
python train_compose.py --data forest_c_compose.jsonl --feats ${P}_compose_numfeats.npy \
    --splits random combo:0,2 combo:0,1,2 --heads mlp decomp2 decomp3 --seeds 3 --steps 2000
echo "##### DONE compose $P #####"

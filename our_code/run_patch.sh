#!/bin/bash
#SBATCH --job-name=patch
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=patch_%j.out
# Activation patching of the theta tokens:  sbatch run_patch.sh olmo | qwen | qwen3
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
echo "##### PATCH $P #####"
echo "=== smoke test (8 pairs, 2 layers) ==="
python patch_theta.py --model $M --data forest_c_orbit.jsonl --numfeats ${P}_num_orbit_numfeats.npy \
    --n 8 --layers 0 8 --steps 200 --shift 90 --out patch_${P}_smoke.json
echo "=== smoke ok ==="
for S in 90 180; do
  echo "=== $P: shift $S ==="
  python patch_theta.py --model $M --data forest_c_orbit.jsonl --numfeats ${P}_num_orbit_numfeats.npy \
      --n 200 --shift $S --out patch_${P}_${S}.json
done
echo "##### DONE patch $P #####"

#!/bin/bash
#SBATCH --job-name=lora
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=lora_%j.out
# LoRA with a consistency loss on the model's own answer distribution (wave 3, item 5):
#   sbatch run_lora.sh olmo | qwen | qwen3        (needs: pip install peft, in the venv)
# Four conditions on the relatum orbit: base model, sup (labels, theta < 270), sup+cons, cons only.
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
python -c "import peft; print('peft', peft.__version__)" || { echo "peft missing: run  pip install peft  in the venv"; exit 1; }
echo "##### LORA $P #####"
echo "=== smoke test (sup+cons, 5 steps, held-out eval only) ==="
python lora_consistency.py --model $M --mode sup+cons --steps 5 --base "" --out lora_${P}_smoke.json
echo "=== smoke ok ==="
for MODE in base sup sup+cons cons; do
  echo "=== $P: $MODE ==="
  python lora_consistency.py --model $M --mode $MODE --steps 600 --out lora_${P}_${MODE}.json
done
echo "##### DONE lora $P #####"

#!/bin/bash
#SBATCH --job-name=a2
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=a2_%j.out
# A2 on FoREST: extraction (six fields, two fixed examples) by the LLM + deterministic rotator, on the four QA files, then
# the field scorer (with the model's one-word answers side by side if <model>_qa_*.jsonl exist) and the orbit metrics.
#   sbatch run_a2.sh olmo|qwen|qwen3|llama|gemma [ctx]  needs ~/cse595/forest_qa/*.json
# ctx = context-only extraction (--context-only: no question shown, five fields); output prefix <model>_extctx.
set -e -o pipefail
cd ~/cse595
source ~/cse595/venv/bin/activate
export HF_HOME=${HF_HOME:-~/hf}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
case $1 in
  olmo)  M=allenai/OLMo-2-1124-7B-Instruct ;;
  qwen)  M=Qwen/Qwen2.5-7B-Instruct ;;
  qwen3) M=Qwen/Qwen3-8B ;;
  llama) M=meta-llama/Llama-3.1-8B-Instruct ;;
  gemma) M=google/gemma-3-12b-it ;;
  *) echo "usage: sbatch run_a2.sh olmo|qwen|qwen3|llama|gemma"; exit 1 ;;
esac
if [ "$2" = ctx ]; then P=$1_extctx; OPTS="--context-only"; else P=$1_ext; OPTS=""; fi
echo "##### A2 $P  model=$M  opts=$OPTS #####"
echo "=== smoke: 32 items ==="
python forest_extract_llm.py --model $M --data forest_qa/C-split_QA_relatum_total.json --n 32 $OPTS --out smoke_$P
head -3 smoke_$P.jsonl
python -I score_extract.py --preds smoke_$P.jsonl
echo "=== smoke ok ==="
for f in C-split_QA_relatum_total C-split_QA_camera_total A-split_QA_relatum_total A-split_QA_camera_total; do
  echo "=== $f ==="
  python forest_extract_llm.py --model $M --data forest_qa/$f.json $OPTS --out ${P}_$f
done
echo "=== field scores and attribution ==="
E2E=$(ls $1_qa_[AC]-split_*.jsonl 2>/dev/null || true)
python -I score_extract.py --preds ${P}_[AC]-split_*.jsonl --e2e $E2E
echo "=== orbit metrics of extract+rotate ==="
python -I forest_orbits.py --data forest_qa --no-selfcheck --preds ${P}_[AC]-split_*.jsonl
echo "##### DONE a2 $P #####"

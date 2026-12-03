#!/bin/bash
#SBATCH --job-name=qa
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=qa_%j.out
# A1 on FoREST proper: answers of an open LLM on the four FoREST QA files (C/A split x relatum/camera perspective),
# then the orbit metrics (forest_orbits.py). Mode qa (one-word, 8 new tokens) also stores last-token features on the
# two C-split files and runs the linear probes (probe_qa.py); mode cot (paper's CoT instruction, 200 new tokens) does not.
#   sbatch run_qa.sh olmo|qwen|qwen3 [qa|cot] [0|4]      needs ~/cse595/forest_qa/{A,C}-split_QA_{camera,relatum}_total.json
# Output prefix: <model>_qa (qa, 0 shots), <model>_cot, <model>_qa4, <model>_cot4.
set -e -o pipefail
cd ~/cse595
source ~/cse595/venv/bin/activate
export HF_HOME=${HF_HOME:-~/hf}        # override with  HF_HOME=/scratch/... sbatch run_qa.sh ...  (weights on scratch)
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
case $1 in
  olmo)  M=allenai/OLMo-2-1124-7B-Instruct ;;
  qwen)  M=Qwen/Qwen2.5-7B-Instruct ;;
  qwen3) M=Qwen/Qwen3-8B ;;                  # thinking block disabled (enable_thinking=False)
  llama) M=meta-llama/Llama-3.1-8B-Instruct ;;   # gated: licence accepted on huggingface.co + token (see below)
  gemma) M=google/gemma-3-12b-it ;;              # gated, 24 GB in bf16; Gemma has no system turn (instruction is in the user turn already)
  *) echo "usage: sbatch run_qa.sh olmo|qwen|qwen3|llama|gemma [qa|cot] [0|4]"; exit 1 ;;
esac
# Gated models: the token written by  huggingface-cli login  (with HF_HOME=~/hf) is read from ~/hf/token and exported, so
# it is found even when HF_HOME points at scratch for the weights. The token is never printed.
for T in ~/hf/token ~/.huggingface/token ~/.cache/huggingface/token; do
  if [ -z "$HF_TOKEN" ] && [ -f $T ]; then export HF_TOKEN=$(cat $T); fi; done
if [ -n "$HF_TOKEN" ]; then echo "hf token: present"; else echo "hf token: none"; fi
MODE=${2:-qa}; SHOTS=${3:-0}
P=$1_$MODE; [ "$SHOTS" = 0 ] || P=$P$SHOTS
if [ "$MODE" = cot ]; then OPTS="--prompt cot --shots $SHOTS --max-new-tokens 200 --batch-size 32"; FEATS=""
else OPTS="--prompt qa --shots $SHOTS --max-new-tokens 8"; FEATS="--feats"; fi
for f in C-split_QA_relatum_total C-split_QA_camera_total A-split_QA_relatum_total A-split_QA_camera_total; do
  [ -f "forest_qa/$f.json" ] || { echo "missing forest_qa/$f.json"; exit 1; }; done
echo "##### QA $P  model=$M  opts=$OPTS #####"
echo "=== gold self-check and baselines ==="
python -I forest_orbits.py --data forest_qa
echo "=== smoke: 32 items ==="
python forest_qa_llm.py --model $M --data forest_qa/C-split_QA_relatum_total.json --n 32 $OPTS $FEATS --out smoke_$P
python -I forest_orbits.py --data forest_qa --no-selfcheck --preds smoke_$P.jsonl
echo "=== smoke raw outputs (first 4) ==="
head -4 smoke_$P.jsonl
echo "=== smoke ok ==="
for f in C-split_QA_relatum_total C-split_QA_camera_total; do
  echo "=== $f ==="
  python forest_qa_llm.py --model $M --data forest_qa/$f.json $OPTS $FEATS --out ${P}_$f
done
for f in A-split_QA_relatum_total A-split_QA_camera_total; do
  echo "=== $f ==="
  python forest_qa_llm.py --model $M --data forest_qa/$f.json $OPTS --out ${P}_$f
done
echo "=== orbit metrics ==="
python -I forest_orbits.py --data forest_qa --no-selfcheck --preds ${P}_[AC]-split_*.jsonl
if [ -n "$FEATS" ]; then
  for f in C-split_QA_relatum_total C-split_QA_camera_total; do
    echo "=== probes $f ==="
    python probe_qa.py --preds ${P}_$f.jsonl --feats ${P}_${f}_feats.npy --data forest_qa --seeds 5
  done
fi
echo "##### DONE qa $P #####"

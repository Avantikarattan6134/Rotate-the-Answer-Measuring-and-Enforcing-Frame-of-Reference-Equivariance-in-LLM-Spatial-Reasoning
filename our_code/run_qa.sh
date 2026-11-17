#!/bin/bash
#SBATCH --job-name=qa
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=qa_%j.out
# A1 on FoREST proper: zero-shot answers of an open LLM on the four FoREST QA files (C/A split x relatum/camera
# perspective), last-token features on the two C-split files, then the orbit metrics (forest_orbits.py) and the
# linear probes (probe_qa.py).   sbatch run_qa.sh olmo|qwen      needs ~/cse595/forest_qa/{A,C}-split_QA_{camera,relatum}_total.json
set -e -o pipefail
cd ~/cse595
source ~/cse595/venv/bin/activate
export HF_HOME=~/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
case $1 in
  olmo)  M=allenai/OLMo-2-1124-7B-Instruct ;;
  qwen)  M=Qwen/Qwen2.5-7B-Instruct ;;
  *) echo "usage: sbatch run_qa.sh olmo|qwen"; exit 1 ;;
esac
P=$1
for f in C-split_QA_relatum_total C-split_QA_camera_total A-split_QA_relatum_total A-split_QA_camera_total; do
  [ -f "forest_qa/$f.json" ] || { echo "missing forest_qa/$f.json"; exit 1; }; done
echo "##### QA $P #####"
echo "=== gold self-check and baselines ==="
python -I forest_orbits.py --data forest_qa
echo "=== smoke: 32 items ==="
python forest_qa_llm.py --model $M --data forest_qa/C-split_QA_relatum_total.json --n 32 --feats --out smoke_qa_$P
python -I forest_orbits.py --data forest_qa --no-selfcheck --preds smoke_qa_$P.jsonl
echo "=== smoke ok ==="
for f in C-split_QA_relatum_total C-split_QA_camera_total; do
  echo "=== $f ==="
  python forest_qa_llm.py --model $M --data forest_qa/$f.json --feats --out ${P}_qa_$f
done
for f in A-split_QA_relatum_total A-split_QA_camera_total; do
  echo "=== $f ==="
  python forest_qa_llm.py --model $M --data forest_qa/$f.json --out ${P}_qa_$f
done
echo "=== orbit metrics ==="
python -I forest_orbits.py --data forest_qa --no-selfcheck --preds ${P}_qa_*.jsonl
for f in C-split_QA_relatum_total C-split_QA_camera_total; do
  echo "=== probes $f ==="
  python probe_qa.py --preds ${P}_qa_$f.jsonl --feats ${P}_qa_${f}_feats.npy --data forest_qa --seeds 5
done
echo "##### DONE qa $P #####"

#!/bin/bash
#SBATCH --job-name=a3
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=a3_%j.out
# A3 on FoREST proper: LoRA with the consistency loss on the C4 orbits of the C-split QA files (lora_forest.py).
#   sbatch run_a3.sh olmo|qwen|qwen3 A|B|C|all [label-dirs]
#   A   = base, sup, sup+cons            (labels at front/left/back only; right never labelled)
#   B   = cons, supall, supall+cons      (cons alone; every orientation labelled, with and without the term)
#   C   = sup, sup+cons with --label-dirs <third arg>, e.g.  run_a3.sh olmo C front  (one orientation in four labelled)
#   W   = sup+cons at each consistency weight of the 4th arg (comma list), e.g.  run_a3.sh olmo W front 0.1,0.3,3,10
#         (about 40 min per weight; output prefix a3_<model>_lab<dirs>_w<weight>). An optional 5th arg lists seeds
#         (LoRA init + batch order; the scene partition does not depend on it; every earlier run used seed 0), e.g.
#         run_a3.sh olmo W front 1,10 1,2  -> four runs, suffix _s<seed>, 2.7 h
#   all = the six of A and B in a row (~3 h)
# Needs ~/cse595/forest_qa/*.json and peft in the venv. Output prefix a3_<model>; per mode a3_<model>_<mode>.json and
# a3_<model>_<mode>_preds.jsonl (scorable locally with  python -I forest_orbits.py --data forest_qa --no-selfcheck --subset --preds ...).
set -e -o pipefail
cd ~/cse595
source ~/cse595/venv/bin/activate
export HF_HOME=${HF_HOME:-~/hf}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
case $1 in
  olmo)  M=allenai/OLMo-2-1124-7B-Instruct ;;
  qwen)  M=Qwen/Qwen2.5-7B-Instruct ;;
  qwen3) M=Qwen/Qwen3-8B ;;
  *) echo "usage: sbatch run_a3.sh olmo|qwen|qwen3 A|B|all"; exit 1 ;;
esac
case ${2:-A} in
  A)   MODES="base sup sup+cons" ;;
  B)   MODES="cons supall supall+cons" ;;
  C)   MODES="sup sup+cons" ;;
  W)   MODES="sup+cons"; WEIGHTS=${4:?"W needs a comma list of consistency weights as 4th argument"} ;;
  all) MODES="base sup sup+cons cons supall supall+cons" ;;
  *) echo "usage: sbatch run_a3.sh olmo|qwen|qwen3 A|B|C|W|all [label-dirs] [weights]"; exit 1 ;;
esac
OPTS=""; P=a3_$1
if [ -n "$3" ]; then OPTS="--label-dirs $3"; P=${P}_lab$(echo $3 | tr -d ,); fi
for f in C-split_QA_relatum_total C-split_QA_camera_total A-split_QA_relatum_total A-split_QA_camera_total; do
  [ -f "forest_qa/$f.json" ] || { echo "missing forest_qa/$f.json"; exit 1; }; done
python -c "import peft; print('peft', peft.__version__)" || { echo "peft missing: run  pip install peft  in the venv"; exit 1; }
echo "##### A3 $P ${2:-A}  model=$M  modes=$MODES  opts=$OPTS #####"
echo "=== smoke (sup+cons, 5 steps, 64 items per partition, no A-split) ==="
python lora_forest.py --model $M --data forest_qa --mode sup+cons --steps 5 --max-eval 64 --no-a-split $OPTS --out smoke_$P
echo "=== smoke ok ==="
for S in $(echo ${5:-0} | tr , " "); do
for W in $(echo ${WEIGHTS:-1} | tr , " "); do
  WOPT=""; PW=$P
  if [ -n "$WEIGHTS" ]; then WOPT="--cons-weight $W"; PW=${P}_w$W; fi
  if [ -n "$5" ]; then WOPT="$WOPT --seed $S"; PW=${PW}_s$S; fi
  for MODE in $MODES; do
    echo "=== $PW: $MODE $WOPT ==="
    python lora_forest.py --model $M --data forest_qa --mode $MODE --steps 600 $OPTS $WOPT --out $PW
  done
done
done
echo "##### DONE a3 $P ${2:-A} #####"

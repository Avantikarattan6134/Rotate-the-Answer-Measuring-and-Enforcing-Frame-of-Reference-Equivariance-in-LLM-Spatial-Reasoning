#!/bin/bash
#SBATCH --job-name=c3feats
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=c3feats_%j.out
# FoREST-C Stage 2 (SO(3): yaw + pitch), zero-shot six-way answers and frozen features on OLMo-2:  sbatch run_c3_feats.sh olmo
#   For each item file: one-word relatum-perspective answer (zero-shot accuracy, confusion), last-token features
#   <out>_feats.npy (n, d) and number-token features <out>_numfeats.npy (n, 4, d) at the theta / psi / beta / phi digits.
#   Order: base set (also camera perspective, answers only), then the orbits most needed first; a time-out loses the tail.
set -e -o pipefail
cd ~/cse595
source ~/cse595/venv/bin/activate
export HF_HOME=~/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
case $1 in
  olmo)  M=allenai/OLMo-2-1124-7B-Instruct ;;
  qwen)  M=Qwen/Qwen2.5-7B-Instruct ;;
  *) echo "usage: sbatch run_c3_feats.sh olmo|qwen"; exit 1 ;;
esac
P=$1
for f in forest_c3_stage2.jsonl forest_c3_orbit_rel.jsonl forest_c3_orbit_pitch.jsonl forest_c3_orbit_loc.jsonl forest_c3_orbit_scene.jsonl; do
  [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
echo "##### C3 FEATS $P #####"
echo "=== smoke: 32 items, both perspectives ==="
python forest_c_llm.py --model $M --data forest_c3_stage2.jsonl --perspective relatum --n 32 --numfeats --out smoke_c3_$P
python forest_c_llm.py --model $M --data forest_c3_stage2.jsonl --perspective camera --n 32 --out smoke_c3_${P}_cam
python - <<'EOF'
import numpy as np
a = np.load("smoke_c3_olmo_numfeats.npy") if __import__("os").path.exists("smoke_c3_olmo_numfeats.npy") else np.load("smoke_c3_qwen_numfeats.npy")
print("smoke numfeats", a.shape, "finite", np.isfinite(a).all()); assert a.ndim == 3 and a.shape[1] == 4
EOF
echo "=== smoke ok ==="
echo "=== base set, relatum perspective (zero-shot six-way) + features ==="
python forest_c_llm.py --model $M --data forest_c3_stage2.jsonl --perspective relatum --numfeats --out ${P}_c3_base
echo "=== base set, camera perspective (zero-shot, answers only) ==="
python forest_c_llm.py --model $M --data forest_c3_stage2.jsonl --perspective camera --out ${P}_c3_base_cam
for O in rel pitch loc scene; do
  echo "=== orbit $O ==="
  python forest_c_llm.py --model $M --data forest_c3_orbit_$O.jsonl --perspective relatum --numfeats --out ${P}_c3_orbit_$O
done
ls -la ${P}_c3_*_feats.npy ${P}_c3_*_numfeats.npy
echo "##### DONE c3 feats $P #####"

#!/bin/bash
#SBATCH --job-name=c3cfeats
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=c3cfeats_%j.out
# FoREST-C Stage 2d, "corners" rendering (the relatum's frame must be composed from three stated corner directions;
# yaw and pitch are never stated):  sbatch run_c3c_feats.sh olmo
#   1. generates the base set and the four orbit files with --render corners (new seeds; same sizes as Stage 2),
#   2. zero-shot six-way answers on the base set (relatum perspective) and last-token features for the four orbits.
#   No number-token features: the context holds eight numbers, so the "clean" regime is deliberately absent and the
#   comparison is on the noisy last-token features, where Stage 2 found the frame / VN gap. Then
#   sbatch --dependency=afterok:<this job> run_c3c_heads.sh olmo
set -e -o pipefail
cd ~/cse595
source ~/cse595/venv/bin/activate
export HF_HOME=~/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
case $1 in
  olmo)  M=allenai/OLMo-2-1124-7B-Instruct ;;
  qwen)  M=Qwen/Qwen2.5-7B-Instruct ;;
  *) echo "usage: sbatch run_c3c_feats.sh olmo|qwen"; exit 1 ;;
esac
P=$1
echo "##### C3C FEATS $P (corners rendering) #####"
echo "=== generate (corners) ==="
F='^ \|^{\|^}\|^example\|^scenes:'
python forest_c3_generator.py --selftest --n 2000 --seed 10 --render corners --out forest_c3c_stage2.jsonl | grep -v "$F"
python forest_c3_generator.py --n 500 --seed 11 --orbit 8 --orbit-kind relatum --render corners --out forest_c3c_orbit_rel.jsonl | grep -v "$F"
python forest_c3_generator.py --n 500 --seed 12 --orbit 7 --orbit-kind pitch   --render corners --out forest_c3c_orbit_pitch.jsonl | grep -v "$F"
python forest_c3_generator.py --n 500 --seed 13 --orbit 8 --orbit-kind locatum --render corners --out forest_c3c_orbit_loc.jsonl | grep -v "$F"
python forest_c3_generator.py --n 300 --seed 14 --orbit 8 --orbit-kind scene   --render corners --out forest_c3c_orbit_scene.jsonl | grep -v "$F"
python - <<'EOF'
import json
it = json.loads(open("forest_c3c_orbit_rel.jsonl", encoding="utf-8").readline())
assert it["render"] == "corners" and f"faces {it['theta']} degrees" not in it["context"] and f"tilt of {it['psi']}" not in it["context"]
print("example context:", it["context"]); print("hidden theta/psi:", it["theta"], it["psi"], " corners:", it["corners"])
EOF
echo "=== smoke: 32 items ==="
python forest_c_llm.py --model $M --data forest_c3c_stage2.jsonl --perspective relatum --n 32 --out smoke_c3c_$P
echo "=== smoke ok ==="
echo "=== base set, relatum perspective (zero-shot six-way) ==="
python forest_c_llm.py --model $M --data forest_c3c_stage2.jsonl --perspective relatum --out ${P}_c3c_base
for O in rel pitch loc scene; do
  echo "=== orbit $O ==="
  python forest_c_llm.py --model $M --data forest_c3c_orbit_$O.jsonl --perspective relatum --out ${P}_c3c_orbit_$O
done
ls -la ${P}_c3c_*_feats.npy
echo "##### DONE c3c feats $P #####"

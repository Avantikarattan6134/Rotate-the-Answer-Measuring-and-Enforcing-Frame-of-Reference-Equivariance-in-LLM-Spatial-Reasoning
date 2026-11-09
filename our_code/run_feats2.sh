#!/bin/bash
#SBATCH --job-name=feats2
#SBATCH --account=cse595f26_class
#SBATCH --partition=spgpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=03:30:00
#SBATCH --output=feats2_%j.out
# Wave-2 features, one model per job:  sbatch run_feats2.sh olmo | qwen | qwen3
#   locatum orbit (beta turns, theta fixed) and whole-scene orbit (both turn): number-token + last-token features
#   relatum orbit: [theta token, beta token, last token] at every 2nd layer, for the layer sweep (~1.3-1.6 GB)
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
echo "##### FEATS2 $P #####"
echo "=== orbit files (same 500 scenes as forest_c_orbit.jsonl: seed 1) ==="
python forest_c_generator.py --n 500 --seed 1 --orbit 8 --orbit-kind locatum --out forest_c_orbit_loc.jsonl | grep -v "^ \|^{\|^}\|^example"
python forest_c_generator.py --n 500 --seed 1 --orbit 8 --orbit-kind scene   --out forest_c_orbit_scene.jsonl | grep -v "^ \|^{\|^}\|^example"
echo "=== $P: locatum orbit ==="
python forest_c_llm.py --model $M --data forest_c_orbit_loc.jsonl --perspective relatum --numfeats --out ${P}_num_orbit_loc
echo "=== $P: whole-scene orbit ==="
python forest_c_llm.py --model $M --data forest_c_orbit_scene.jsonl --perspective relatum --numfeats --out ${P}_num_orbit_scene
echo "=== $P: relatum orbit, all layers (stride 2) ==="
python forest_c_llm.py --model $M --data forest_c_orbit.jsonl --perspective relatum --alllayers 2 --out ${P}_num_orbit_layers
ls -la ${P}_num_orbit_loc* ${P}_num_orbit_scene* ${P}_num_orbit_layers*
echo "##### DONE feats2 $P #####"

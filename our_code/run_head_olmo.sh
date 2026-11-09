#!/bin/bash
#SBATCH --job-name=headolmo
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=headolmo_%j.out
# Heads on OLMo-2 features: the same protocol as the Qwen tables.
set -e
cd ~/cse595
source ~/cse595/venv/bin/activate
echo "=== last-token features, strict ==="
python train_head.py --train forest_c_orbit.jsonl --train-feats olmo_num_orbit_feats.npy \
                     --test forest_c_stage1.jsonl --test-feats olmo_num_base_feats.npy \
                     --splits random extrap objects --configs mlp:none decomp:none vn:none --seeds 3 --steps 2000
echo "=== last-token features, extrap + span ==="
python train_head.py --train forest_c_orbit.jsonl --train-feats olmo_num_orbit_feats.npy \
                     --test forest_c_stage1.jsonl --test-feats olmo_num_base_feats.npy \
                     --splits extrap --configs mlp:out decomp:out --span --seeds 3 --steps 2000
echo "=== number-token features ==="
python train_head.py --train forest_c_orbit.jsonl --train-feats olmo_num_orbit_numfeats.npy \
                     --test forest_c_stage1.jsonl --test-feats olmo_num_base_numfeats.npy \
                     --splits random extrap objects --configs decomp:none mlp:none --split-feats --seeds 3 --steps 2000 --dump olmo_numtok
echo "=== rich features: readout heads (one token per number in OLMo's tokenizer, so no digit lift) ==="
python train_lift.py --train forest_c_orbit.jsonl --train-feats olmo_num_orbit_richfeats.npz                      --test forest_c_stage1.jsonl --test-feats olmo_num_base_richfeats.npz                      --splits random extrap objects --heads decomp1 vnprod --seeds 3 --steps 2000

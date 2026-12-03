#!/bin/bash
#SBATCH --job-name=vnfill
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=vnfill_%j.out
# Fills the blank cells of the Stage 1 head table: the wave-1 VN head (vn_head.VNHead, 5000 steps as in run_final.sh)
# on the splits and features it was never run on. Same data, features, splits, seeds and step counts as run_final.sh,
# so the new cells are comparable with the mlp / decomp cells of the logged five-seed tables.
#   sbatch run_vnfill.sh qwen | qwen3 | olmo
# Blocks: (0) check: last-token random split, expected to reproduce the logged cell (88.9 qwen / 78.4 qwen3 / 84.0 olmo)
#         (1) last token, extrap + spanning pairs (vn:out --span)
#         (2) number tokens, random / extrap / objects (vn:none --split-feats)
#         (3) number tokens, extrap + spanning pairs (vn:out --split-feats --span)
set -e -o pipefail
cd ~/cse595
source ~/cse595/venv/bin/activate
P=$1
case $P in
  qwen)  LT_TR=qwen_orbit_feats.npy;      LT_TE=qwen_relatum_2000_feats.npy ;;
  qwen3) LT_TR=qwen3_orbit_feats.npy;     LT_TE=qwen3_relatum_2000_feats.npy ;;
  olmo)  LT_TR=olmo_num_orbit_feats.npy;  LT_TE=olmo_num_base_feats.npy ;;
  *) echo "usage: sbatch run_vnfill.sh qwen|qwen3|olmo"; exit 1 ;;
esac
NF_TR=${P}_num_orbit_numfeats.npy; NF_TE=${P}_num_base_numfeats.npy
TR=forest_c_orbit.jsonl; TE=forest_c_stage1.jsonl
for f in $TR $TE $LT_TR $LT_TE $NF_TR $NF_TE; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
echo "##### VNFILL $P #####"
echo "=== 0 check: last token, vn, random (expect the logged five-seed cell) ==="
python train_head.py --train $TR --train-feats $LT_TR --test $TE --test-feats $LT_TE \
                     --splits random --configs vn:none --seeds 5 --steps 5000
echo "=== 1 last token: vn, extrap + span ==="
python train_head.py --train $TR --train-feats $LT_TR --test $TE --test-feats $LT_TE \
                     --splits extrap --configs vn:out --span --seeds 5 --steps 5000
echo "=== 2 number token: vn, random / extrap / objects ==="
python train_head.py --train $TR --train-feats $NF_TR --test $TE --test-feats $NF_TE \
                     --splits random extrap objects --configs vn:none --split-feats --seeds 5 --steps 5000
echo "=== 3 number token: vn, extrap + span ==="
python train_head.py --train $TR --train-feats $NF_TR --test $TE --test-feats $NF_TE \
                     --splits extrap --configs vn:out --split-feats --span --seeds 5 --steps 5000
echo "##### DONE vnfill $P #####"

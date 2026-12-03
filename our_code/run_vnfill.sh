#!/bin/bash
#SBATCH --job-name=vnfill
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=vnfill_%j.out
# Fills the blank cells of the Stage 1 head table: the wave-1 VN head (vn_head.VNHead, 5000 steps as in run_final.sh)
# on the splits and features it was never run on. Same data, features, splits, seeds and step counts as run_final.sh,
# so the new cells are comparable with the mlp / decomp cells of the logged five-seed tables.
#   sbatch run_vnfill.sh qwen | qwen3 | olmo [blocks]      blocks = quoted list, default "0 1 2 3", e.g. "1 2 3"
#                                                           block 2 can be split as 2a (random) 2b (extrap) 2c (objects)
# OLMo runs at ~30 min per 5000-step VN run on the 8-core allocation even with the threads pinned (Qwen: ~7 min), so
# the 25 OLMo runs need five jobs of one block each under the 4 h cap: "1", "2a", "2b", "2c", "3".
# 2026-12-03: job 159843 (olmo) hit the 3 h limit after two seeds of block 0 (the earlier run_final.sh job did all 15
# VN runs in < 4 h on the same partition), so the thread count is now pinned to the allocation, the account caps a job at 4 h (AssocMaxWallDurationPerJobLimit) and
# the blocks to run can be chosen.
# Blocks: (0) check: last-token random split, expected to reproduce the logged cell (88.9 qwen / 78.4 qwen3 / 84.0 olmo)
#         (1) last token, extrap + spanning pairs (vn:out --span)
#         (2) number tokens, random / extrap / objects (vn:none --split-feats)
#         (3) number tokens, extrap + spanning pairs (vn:out --split-feats --span)
set -e -o pipefail
cd ~/cse595
source ~/cse595/venv/bin/activate
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
P=$1; BLOCKS=${2:-"0 1 2 3"}; SEED0=${3:-0}; NSEEDS=${4:-5}
# 2026-12-03 (later): job 175552 (olmo, block 1 alone) ran ~50 min per 5000-step VN seed on gl3133 and could not
# finish five seeds in 4 h. Args 3 and 4 give the first seed and the number of seeds, so a missing tail can be
# run separately: "sbatch run_vnfill.sh olmo 1 4 1" runs seed 4 of block 1 only. Each seed is deterministic, so a
# seed run alone is identical to the same seed inside a five-seed run.
case $P in
  qwen)  LT_TR=qwen_orbit_feats.npy;      LT_TE=qwen_relatum_2000_feats.npy ;;
  qwen3) LT_TR=qwen3_orbit_feats.npy;     LT_TE=qwen3_relatum_2000_feats.npy ;;
  olmo)  LT_TR=olmo_num_orbit_feats.npy;  LT_TE=olmo_num_base_feats.npy ;;
  *) echo "usage: sbatch run_vnfill.sh qwen|qwen3|olmo"; exit 1 ;;
esac
NF_TR=${P}_num_orbit_numfeats.npy; NF_TE=${P}_num_base_numfeats.npy
TR=forest_c_orbit.jsonl; TE=forest_c_stage1.jsonl
for f in $TR $TE $LT_TR $LT_TE $NF_TR $NF_TE; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
echo "##### VNFILL $P blocks=$BLOCKS #####"
echo "node $(hostname) nproc $(nproc) OMP_NUM_THREADS=$OMP_NUM_THREADS"; python -c "import torch; print('torch', torch.__version__, 'threads', torch.get_num_threads())"
if [[ " $BLOCKS " == *" 0 "* ]]; then
echo "=== 0 check: last token, vn, random (expect the logged five-seed cell) ==="
python train_head.py --train $TR --train-feats $LT_TR --test $TE --test-feats $LT_TE \
                     --splits random --configs vn:none --seeds $NSEEDS --seed-start $SEED0 --steps 5000
fi
if [[ " $BLOCKS " == *" 1 "* ]]; then
echo "=== 1 last token: vn, extrap + span ==="
python train_head.py --train $TR --train-feats $LT_TR --test $TE --test-feats $LT_TE \
                     --splits extrap --configs vn:out --span --seeds $NSEEDS --seed-start $SEED0 --steps 5000
fi
SPL=""
[[ " $BLOCKS " == *" 2 "* || " $BLOCKS " == *" 2a "* ]] && SPL="$SPL random"
[[ " $BLOCKS " == *" 2 "* || " $BLOCKS " == *" 2b "* ]] && SPL="$SPL extrap"
[[ " $BLOCKS " == *" 2 "* || " $BLOCKS " == *" 2c "* ]] && SPL="$SPL objects"
if [ -n "$SPL" ]; then
echo "=== 2 number token: vn,$SPL ==="
python train_head.py --train $TR --train-feats $NF_TR --test $TE --test-feats $NF_TE \
                     --splits $SPL --configs vn:none --split-feats --seeds $NSEEDS --seed-start $SEED0 --steps 5000
fi
if [[ " $BLOCKS " == *" 3 "* ]]; then
echo "=== 3 number token: vn, extrap + span ==="
python train_head.py --train $TR --train-feats $NF_TR --test $TE --test-feats $NF_TE \
                     --splits extrap --configs vn:out --split-feats --span --seeds $NSEEDS --seed-start $SEED0 --steps 5000
fi
echo "##### DONE vnfill $P #####"

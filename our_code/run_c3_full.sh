#!/bin/bash
#SBATCH --job-name=c3full
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=c3full_%j.out
# The complete Stage 2 head table in ONE job, so that every cell comes from the same seeds and the same code:
#   sbatch run_c3_full.sh olmo [sets]      sets = quoted list from num lt corners, default all three; one job per set is
#                                          safest (2026-12-03: job 159948 hit the 4 h limit inside the first set, at
#                                          vnd3 seed 3, 4x slower than the earlier c3heads job: torch took 36 threads on 8 cores; now pinned. 4 h is the account cap)
#   eight heads (mlp:out, naive, frame, vn3, lie3, liefu3, vnd3, hyb3; readout + span1) x three feature sets
#   (digit tokens = clean, last token = noisy, corners rendering last token), xscenes split, 5 shared seeds, 2000 steps,
#   paired tests vs frame and vs mlp on each set. Fills the cells of the report table that the separate Stage 2 / 2b /
#   2c / 2d jobs never produced (naive and lie3 on corners; acc_out of liefu3 / vnd3 / hyb3 on clean features).
#   Needs the merged files of run_c3_heads.sh and run_c3c_heads.sh (forest_c3_orbit_all.jsonl, forest_c3c_orbit_all.jsonl,
#   ${P}_c3_all_{feats,numfeats}.npy, ${P}_c3c_all_feats.npy). Expected ~3 h (95 min for 6 heads x 2 sets before).
set -e -o pipefail
cd ~/cse595
source ~/cse595/venv/bin/activate
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8} MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
P=$1; SETS=${2:-"num lt corners"}
for f in forest_c3_orbit_all.jsonl ${P}_c3_all_feats.npy ${P}_c3_all_numfeats.npy forest_c3c_orbit_all.jsonl ${P}_c3c_all_feats.npy; do
  [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
mkdir -p dumps
CFG="mlp:out naive:readout frame:readout vn3:readout lie3:readout liefu3:readout vnd3:readout hyb3:readout"
VSF="naive:readout+span1 vn3:readout+span1 lie3:readout+span1 liefu3:readout+span1 vnd3:readout+span1 hyb3:readout+span1 mlp:out+span1"
VSM="frame:readout+span1 vn3:readout+span1 lie3:readout+span1 liefu3:readout+span1 vnd3:readout+span1 hyb3:readout+span1 naive:readout+span1"
echo "##### C3 FULL $P sets=$SETS #####"
echo "node $(hostname) nproc $(nproc) OMP_NUM_THREADS=$OMP_NUM_THREADS"; python -c "import torch; print('torch', torch.__version__, 'threads', torch.get_num_threads())"
echo "=== smoke (20 steps) ==="
python train_head3.py --train forest_c3_orbit_all.jsonl --train-feats ${P}_c3_all_feats.npy --splits xscenes \
    --configs naive:readout lie3:readout --seeds 1 --steps 20 --span
echo "=== smoke ok ==="
for SET in $SETS; do
  case $SET in
    num)     TRF=forest_c3_orbit_all.jsonl;  FF=${P}_c3_all_numfeats.npy; SPLIT="--split-feats"; NAME="digit tokens (clean)" ;;
    lt)      TRF=forest_c3_orbit_all.jsonl;  FF=${P}_c3_all_feats.npy;    SPLIT="";              NAME="last token (noisy)" ;;
    corners) TRF=forest_c3c_orbit_all.jsonl; FF=${P}_c3c_all_feats.npy;   SPLIT="";              NAME="corners rendering, last token" ;;
  esac
  echo "=== $P $NAME, xscenes, 5 seeds, eight heads ==="
  python train_head3.py --train $TRF --train-feats $FF --splits xscenes $SPLIT \
      --configs $CFG --span --seeds 5 --steps 2000 --dump dumps/c3full_${P}_$SET | tee c3full_${P}_$SET.txt
  echo "--- paired, baseline frame ---"
  python paired_compare.py --dump dumps/c3full_${P}_$SET --baseline frame:readout+span1 --heads $VSF --seeds 5 --out c3full_${P}_$SET.txt
  echo "--- paired, baseline mlp ---"
  python paired_compare.py --dump dumps/c3full_${P}_$SET --baseline mlp:out+span1 --heads $VSM --seeds 5 --out c3full_${P}_$SET.txt
done
echo "##### DONE c3 full $P $SETS #####"

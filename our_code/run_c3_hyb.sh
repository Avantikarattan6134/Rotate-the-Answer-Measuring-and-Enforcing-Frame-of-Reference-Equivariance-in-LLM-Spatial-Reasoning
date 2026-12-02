#!/bin/bash
#SBATCH --job-name=c3hyb
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=c3hyb_%j.out
# FoREST-C Stage 2c: can learned equivariant readouts beat the exact frame head?  sbatch run_c3_hyb.sh olmo
#   The VN heads lose to frame only in the locatum readout (d_err 17.5 vs 15.3 deg), while liefu3's relatum readout is
#   better than frame's on the up arrow (u_err 7.5 vs 8.4). hyb3 = liefu3's relatum side + frame's single-lift locatum
#   readout; vnd3 = vn3's relatum side + the same locatum readout (isolates the bracket). References trained in the same
#   job: frame, vn3, liefu3 (per-seed numbers are not comparable across jobs / nodes, see the Stage 2b note).
#   Needs forest_c3_orbit_all.jsonl, ${P}_c3_all_feats.npy and ${P}_c3_all_numfeats.npy written by run_c3_heads.sh.
#   Pre-registered rule (design note, Stage 2c): hyb3 is a result only if it beats frame on last-token accuracy by
#   >= 0.5 with p < 0.05 and an item-bootstrap win rate >= 0.95 on at least 3 of 5 seeds; reported either way.
set -e -o pipefail
cd ~/cse595
source ~/cse595/venv/bin/activate
P=$1
for f in forest_c3_orbit_all.jsonl ${P}_c3_all_feats.npy ${P}_c3_all_numfeats.npy forest_c3_orbit_rel.jsonl ${P}_c3_orbit_rel_feats.npy; do
  [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
mkdir -p dumps
echo "##### C3 HYB $P #####"
echo "=== selftest + smoke (20 steps, both new heads) ==="
python train_head3.py --selftest --train forest_c3_orbit_rel.jsonl --train-feats ${P}_c3_orbit_rel_feats.npy \
    --configs hyb3:readout vnd3:readout --seeds 1 --steps 20 --span
echo "=== smoke ok ==="
CFG="frame:readout vn3:readout liefu3:readout hyb3:readout vnd3:readout"
NEW="hyb3:readout+span1 vnd3:readout+span1"
for FEATS in lt num; do
  if [ $FEATS = lt ]; then FF=${P}_c3_all_feats.npy; SPLIT=""; NAME="last token"; else FF=${P}_c3_all_numfeats.npy; SPLIT="--split-feats"; NAME="number tokens"; fi
  echo "=== $P $NAME, xscenes, 5 seeds ==="
  python train_head3.py --train forest_c3_orbit_all.jsonl --train-feats $FF --splits xscenes $SPLIT \
      --configs $CFG --span --seeds 5 --steps 2000 --dump dumps/c3hyb_${P}_$FEATS | tee c3hyb_${P}_$FEATS.txt
  echo "--- paired, baseline frame ---"
  python paired_compare.py --dump dumps/c3hyb_${P}_$FEATS --baseline frame:readout+span1 --heads vn3:readout+span1 liefu3:readout+span1 $NEW --seeds 5 --out c3hyb_${P}_$FEATS.txt
  echo "--- paired, baseline liefu3 ---"
  python paired_compare.py --dump dumps/c3hyb_${P}_$FEATS --baseline liefu3:readout+span1 --heads $NEW --seeds 5 --out c3hyb_${P}_$FEATS.txt
  echo "--- paired, baseline vnd3 ---"
  python paired_compare.py --dump dumps/c3hyb_${P}_$FEATS --baseline vnd3:readout+span1 --heads hyb3:readout+span1 --seeds 5 --out c3hyb_${P}_$FEATS.txt
done
echo "##### DONE c3 hyb $P #####"

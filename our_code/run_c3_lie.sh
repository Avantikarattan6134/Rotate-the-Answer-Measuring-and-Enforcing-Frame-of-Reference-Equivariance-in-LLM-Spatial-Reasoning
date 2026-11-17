#!/bin/bash
#SBATCH --job-name=c3lie
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=c3lie_%j.out
# FoREST-C Stage 2b: can a Lie-bracket head beat vn3 (and close the gap to frame)?  sbatch run_c3_lie.sh olmo
#   Needs forest_c3_orbit_all.jsonl, ${P}_c3_all_feats.npy and ${P}_c3_all_numfeats.npy written by run_c3_heads.sh.
#   Heads: frame, vn3, lie3 (references on the same seeds: they must reproduce job 66250765 row for row) and the variants
#   lie3a (bracket weights active at init), liefu3 (front/up cross-bank bracket), lied3 (locatum bracket with the
#   relatum banks), lieonly3 (bracket as the only nonlinearity). Last token first (the noisy features, where the
#   vn3-frame gap is), number tokens second.
#   Pre-registered rule (design note, Stage 2b): a variant is a result only if it beats vn3 with p < 0.05 and an item
#   bootstrap win rate >= 0.95 on most seeds; its gap to frame is reported either way.
set -e -o pipefail
cd ~/cse595
source ~/cse595/venv/bin/activate
P=$1
for f in forest_c3_orbit_all.jsonl ${P}_c3_all_feats.npy ${P}_c3_all_numfeats.npy forest_c3_orbit_rel.jsonl ${P}_c3_orbit_rel_feats.npy; do
  [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
mkdir -p dumps
echo "##### C3 LIE $P #####"
echo "=== selftest + smoke (20 steps, every new head) ==="
python train_head3.py --selftest --train forest_c3_orbit_rel.jsonl --train-feats ${P}_c3_orbit_rel_feats.npy \
    --configs lie3a:readout liefu3:readout lied3:readout lieonly3:readout --seeds 1 --steps 20 --span
echo "=== smoke ok ==="
CFG="frame:readout vn3:readout lie3:readout lie3a:readout liefu3:readout lied3:readout lieonly3:readout"
NEW="lie3:readout+span1 lie3a:readout+span1 liefu3:readout+span1 lied3:readout+span1 lieonly3:readout+span1"
echo "=== $P last token, xscenes, 5 seeds ==="
python train_head3.py --train forest_c3_orbit_all.jsonl --train-feats ${P}_c3_all_feats.npy --splits xscenes \
    --configs $CFG --span --seeds 5 --steps 2000 --dump dumps/c3lie_${P}_lt | tee c3lie_${P}_lt.txt
echo "--- paired, baseline vn3 ---"
python paired_compare.py --dump dumps/c3lie_${P}_lt --baseline vn3:readout+span1 --heads $NEW frame:readout+span1 --seeds 5 --out c3lie_${P}_lt.txt
echo "--- paired, baseline frame ---"
python paired_compare.py --dump dumps/c3lie_${P}_lt --baseline frame:readout+span1 --heads vn3:readout+span1 $NEW --seeds 5 --out c3lie_${P}_lt.txt
echo "=== $P number tokens, xscenes, 5 seeds ==="
python train_head3.py --train forest_c3_orbit_all.jsonl --train-feats ${P}_c3_all_numfeats.npy --splits xscenes --split-feats \
    --configs $CFG --span --seeds 5 --steps 2000 --dump dumps/c3lie_${P}_num | tee c3lie_${P}_num.txt
echo "--- paired, baseline vn3 ---"
python paired_compare.py --dump dumps/c3lie_${P}_num --baseline vn3:readout+span1 --heads $NEW frame:readout+span1 --seeds 5 --out c3lie_${P}_num.txt
echo "--- paired, baseline frame ---"
python paired_compare.py --dump dumps/c3lie_${P}_num --baseline frame:readout+span1 --heads vn3:readout+span1 $NEW --seeds 5 --out c3lie_${P}_num.txt
echo "##### DONE c3 lie $P #####"

#!/bin/bash
#SBATCH --job-name=c3cheads
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=c3cheads_%j.out
# FoREST-C Stage 2d heads on the "corners" features from run_c3c_feats.sh:
#   sbatch --dependency=afterok:<feats job> run_c3c_heads.sh olmo
#   The relatum's frame is never stated; it is a linear combination of three stated corner arrows (f ~ c1 + c2,
#   l ~ c1 + c3, u ~ -(c2 + c3)). frame's single lift must learn that combination inside a free MLP; the VN heads read
#   K arrows and combine them with equivariant linear layers, which express it exactly. Heads: mlp:out (no structure),
#   frame, vn3, liefu3, hyb3, vnd3 (readout + span1), 5 shared seeds, last-token features only; paired vs frame, vs mlp,
#   vs vnd3. Pre-registered rule (design note, Stage 2d): a VN head is a result only if it beats frame by >= 2 points
#   with p < 0.05 and an item-bootstrap win >= 0.95 on at least 3 of 5 seeds.
set -e -o pipefail
cd ~/cse595
source ~/cse595/venv/bin/activate
P=$1
for O in rel pitch loc scene; do
  for f in forest_c3c_orbit_$O.jsonl ${P}_c3c_orbit_${O}_feats.npy; do
    [ -f "$f" ] || { echo "missing $f"; exit 1; }; done; done
mkdir -p dumps
echo "##### C3C HEADS $P (corners rendering) #####"
echo "=== selftest + smoke ==="
python c3_data.py
python train_head3.py --selftest --train forest_c3c_orbit_rel.jsonl --train-feats ${P}_c3c_orbit_rel_feats.npy \
    --configs hyb3:readout frame:readout --seeds 1 --steps 20 --span
echo "=== smoke ok ==="
echo "=== merge orbits ==="
python merge_orbits.py --distinct-scenes --out forest_c3c_orbit_all.jsonl --feats-out ${P}_c3c_all_feats.npy \
    forest_c3c_orbit_rel.jsonl ${P}_c3c_orbit_rel_feats.npy forest_c3c_orbit_pitch.jsonl ${P}_c3c_orbit_pitch_feats.npy \
    forest_c3c_orbit_loc.jsonl ${P}_c3c_orbit_loc_feats.npy forest_c3c_orbit_scene.jsonl ${P}_c3c_orbit_scene_feats.npy
CFG="mlp:out frame:readout vn3:readout liefu3:readout hyb3:readout vnd3:readout"
echo "=== $P last token, xscenes, 5 seeds ==="
python train_head3.py --train forest_c3c_orbit_all.jsonl --train-feats ${P}_c3c_all_feats.npy --splits xscenes \
    --configs $CFG --span --seeds 5 --steps 2000 --dump dumps/c3c_${P}_lt | tee c3c_${P}_lt.txt
echo "--- paired, baseline frame ---"
python paired_compare.py --dump dumps/c3c_${P}_lt --baseline frame:readout+span1 --heads vn3:readout+span1 liefu3:readout+span1 hyb3:readout+span1 vnd3:readout+span1 mlp:out+span1 --seeds 5 --out c3c_${P}_lt.txt
echo "--- paired, baseline mlp ---"
python paired_compare.py --dump dumps/c3c_${P}_lt --baseline mlp:out+span1 --heads frame:readout+span1 vn3:readout+span1 hyb3:readout+span1 --seeds 5 --out c3c_${P}_lt.txt
echo "--- paired, baseline vnd3 ---"
python paired_compare.py --dump dumps/c3c_${P}_lt --baseline vnd3:readout+span1 --heads hyb3:readout+span1 liefu3:readout+span1 --seeds 5 --out c3c_${P}_lt.txt
echo "##### DONE c3c heads $P #####"

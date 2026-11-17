#!/bin/bash
#SBATCH --job-name=c3heads
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=c3heads_%j.out
# FoREST-C Stage 2 heads on the frozen features from run_c3_feats.sh:  sbatch [--dependency=afterok:<feats job>] run_c3_heads.sh olmo
#   Merge the four orbit files (distinct scenes) into one training file; xscenes split (test = scenes % 5 == 0, train =
#   the rest with theta < 270); consistency pairs from the training scenes; 5 shared seeds; paired tests vs frame and
#   vs mlp. Number-token features (clean) first, last-token features (noisy) second.
#   Heads: mlp:out, naive:readout (coordinate-wise subtraction, exact only at psi = 0), frame:readout (exact R^T d),
#   vn3:readout (vnhyb recipe in 3-D), lie3:readout (+ Lie bracket), vnall3:readout (locatum bank mixed too, ablation).
#   Decision gate (design note, Stage 2): pass if frame or a VN head reaches >= 95 six-way accuracy on number tokens and
#   beats naive on the naive_wrong items.
set -e -o pipefail
cd ~/cse595
source ~/cse595/venv/bin/activate
P=$1
for O in rel pitch loc scene; do
  for f in forest_c3_orbit_$O.jsonl ${P}_c3_orbit_${O}_numfeats.npy ${P}_c3_orbit_${O}_feats.npy; do
    [ -f "$f" ] || { echo "missing $f"; exit 1; }; done; done
mkdir -p dumps
echo "##### C3 HEADS $P #####"
echo "=== selftests ==="
python c3_data.py
python train_head3.py --selftest --train forest_c3_orbit_rel.jsonl --train-feats ${P}_c3_orbit_rel_numfeats.npy --split-feats \
    --configs lie3:readout naive:readout --seeds 1 --steps 20 --span --dump dumps/smoke_c3
python paired_compare.py --dump dumps/smoke_c3 --baseline naive:readout+span1 --heads lie3:readout+span1 --seeds 1 --boot 100
echo "=== selftests ok ==="
echo "=== merge orbits ==="
python merge_orbits.py --distinct-scenes --out forest_c3_orbit_all.jsonl --feats-out ${P}_c3_all_numfeats.npy \
    forest_c3_orbit_rel.jsonl ${P}_c3_orbit_rel_numfeats.npy forest_c3_orbit_pitch.jsonl ${P}_c3_orbit_pitch_numfeats.npy \
    forest_c3_orbit_loc.jsonl ${P}_c3_orbit_loc_numfeats.npy forest_c3_orbit_scene.jsonl ${P}_c3_orbit_scene_numfeats.npy
python merge_orbits.py --distinct-scenes --out forest_c3_orbit_all.jsonl --feats-out ${P}_c3_all_feats.npy \
    forest_c3_orbit_rel.jsonl ${P}_c3_orbit_rel_feats.npy forest_c3_orbit_pitch.jsonl ${P}_c3_orbit_pitch_feats.npy \
    forest_c3_orbit_loc.jsonl ${P}_c3_orbit_loc_feats.npy forest_c3_orbit_scene.jsonl ${P}_c3_orbit_scene_feats.npy
CFG="mlp:out naive:readout frame:readout vn3:readout lie3:readout vnall3:readout"
CMP="naive:readout+span1 vn3:readout+span1 lie3:readout+span1 vnall3:readout+span1 mlp:out+span1"
echo "=== $P number tokens, xscenes, 5 seeds ==="
python train_head3.py --train forest_c3_orbit_all.jsonl --train-feats ${P}_c3_all_numfeats.npy --splits xscenes --split-feats \
    --configs $CFG --span --seeds 5 --steps 2000 --dump dumps/c3_${P}_num | tee c3_${P}_num.txt
echo "--- paired, baseline frame ---"
python paired_compare.py --dump dumps/c3_${P}_num --baseline frame:readout+span1 --heads $CMP --seeds 5 --out c3_${P}_num.txt
echo "--- paired, baseline mlp ---"
python paired_compare.py --dump dumps/c3_${P}_num --baseline mlp:out+span1 --heads frame:readout+span1 vn3:readout+span1 lie3:readout+span1 --seeds 5 --out c3_${P}_num.txt
echo "=== $P last token, xscenes, 5 seeds ==="
python train_head3.py --train forest_c3_orbit_all.jsonl --train-feats ${P}_c3_all_feats.npy --splits xscenes \
    --configs $CFG --span --seeds 5 --steps 2000 --dump dumps/c3_${P}_lt | tee c3_${P}_lt.txt
echo "--- paired, baseline frame ---"
python paired_compare.py --dump dumps/c3_${P}_lt --baseline frame:readout+span1 --heads $CMP --seeds 5 --out c3_${P}_lt.txt
echo "--- paired, baseline mlp ---"
python paired_compare.py --dump dumps/c3_${P}_lt --baseline mlp:out+span1 --heads frame:readout+span1 vn3:readout+span1 lie3:readout+span1 --seeds 5 --out c3_${P}_lt.txt
echo "##### DONE c3 heads $P #####"

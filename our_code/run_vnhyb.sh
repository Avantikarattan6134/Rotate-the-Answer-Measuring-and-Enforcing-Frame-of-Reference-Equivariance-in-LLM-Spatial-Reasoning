#!/bin/bash
#SBATCH --job-name=vnhyb
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=vnhyb_%j.out
# The final head comparison of the report, runnable with the code in this repository:  sbatch run_vnhyb.sh olmo
#   mlp:out (baseline), decomp:readout (recommended head) and vnhyb:readout (the VN head) on the joint relatum +
#   locatum orbit, xscenes split, consistency pairs from training scenes, 15 shared seeds; last-token features first,
#   number-token features (control) second. Paired t-test over seeds + item-level paired bootstrap against mlp and
#   against decomp; deviation percentiles and bin-flip split.
#   The numbers logged in forest_c_design.md (waves 4d, 5, 5b) were produced by run_paired.sh, run_vn5.sh and
#   run_vh15.sh, which also ran the ablation heads; those scripts and the full train_head.py are in the repository
#   history (commit e339c73). Training is deterministic per seed, so this script reproduces the same rows.
set -e -o pipefail
cd ~/cse595
source ~/cse595/venv/bin/activate
P=$1
RL=forest_c_orbit_rl.jsonl; LTRL=${P}_num_orbit_rl_feats.npy; NFRL=${P}_num_orbit_rl_numfeats.npy
for f in $RL $LTRL $NFRL; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
mkdir -p dumps
CFG="mlp:out decomp:readout vnhyb:readout"
echo "##### VNHYB $P #####"
echo "=== $P last token, mlp vs decomp vs vnhyb, 15 seeds ==="
python train_head.py --train $RL --train-feats $LTRL --test $RL --test-feats $LTRL --splits xscenes \
    --configs $CFG --span --seeds 15 --steps 2000 --dump dumps/vnhyb_${P}_lt | tee vnhyb_${P}_lt.txt
echo "--- paired, baseline mlp ---"
python paired_compare.py --dump dumps/vnhyb_${P}_lt --baseline mlp:out+span1 --heads decomp:readout+span1 vnhyb:readout+span1 --seeds 15
echo "--- paired, baseline decomp ---"
python paired_compare.py --dump dumps/vnhyb_${P}_lt --baseline decomp:readout+span1 --heads vnhyb:readout+span1 --seeds 15 --out vnhyb_${P}_lt.txt
python dev_percentiles.py --dump dumps/vnhyb_${P}_lt --heads mlp:out+span1 decomp:readout+span1 vnhyb:readout+span1 --seeds 15

echo "=== $P number token, mlp vs decomp vs vnhyb, 15 seeds (control) ==="
python train_head.py --train $RL --train-feats $NFRL --test $RL --test-feats $NFRL --splits xscenes \
    --configs $CFG --split-feats --span --seeds 15 --steps 2000 --dump dumps/vnhyb_${P}_num | tee vnhyb_${P}_num.txt
echo "--- paired, baseline mlp ---"
python paired_compare.py --dump dumps/vnhyb_${P}_num --baseline mlp:out+span1 --heads decomp:readout+span1 vnhyb:readout+span1 --seeds 15
echo "--- paired, baseline decomp ---"
python paired_compare.py --dump dumps/vnhyb_${P}_num --baseline decomp:readout+span1 --heads vnhyb:readout+span1 --seeds 15 --out vnhyb_${P}_num.txt
python dev_percentiles.py --dump dumps/vnhyb_${P}_num --heads mlp:out+span1 decomp:readout+span1 vnhyb:readout+span1 --seeds 15
echo "##### DONE vnhyb $P #####"

#!/bin/bash
#SBATCH --job-name=vt15
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=vt15_%j.out
# Follow-ups to the paired comparison (wave 4d):  sbatch run_vt15.sh olmo
#   1. Deviation percentiles (median, p90, p99, share > 45 deg, bin flips split by deviation size) for every head of
#      the wave-4d job, from its per-item dumps (dumps/paired_olmo_lt, dumps/paired_olmo_num).
#   2. vntrust vs decomp with 15 shared seeds on the last token and on the number token, paired t-test and item
#      bootstrap (paired_compare.py), to settle the +0.7-point edge seen at five seeds.
set -e -o pipefail
cd ~/cse595
source ~/cse595/venv/bin/activate
P=$1
RL=forest_c_orbit_rl.jsonl; LTRL=${P}_num_orbit_rl_feats.npy; NFRL=${P}_num_orbit_rl_numfeats.npy
for f in $RL $LTRL $NFRL dumps/paired_${P}_lt_xscenes_mlp_out+span1_0.npz dumps/paired_${P}_num_xscenes_mlp_out+span1_0.npz; do
  [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
ALL="mlp:out+span1 decomp:readout+span1 decompk:readout+span1 vnmix:readout+span1 vntrust:readout+span1 vnk:readout+span1"
echo "##### VT15 $P #####"
echo "=== deviation percentiles, wave-4d dumps, last token ==="
python dev_percentiles.py --dump dumps/paired_${P}_lt --heads $ALL --seeds 5
echo "=== deviation percentiles, wave-4d dumps, number token ==="
python dev_percentiles.py --dump dumps/paired_${P}_num --heads $ALL --seeds 5
echo "=== $P last token, decomp vs vntrust, 15 seeds ==="
python train_head.py --train $RL --train-feats $LTRL --test $RL --test-feats $LTRL --splits xscenes \
    --configs decomp:readout vntrust:readout --span --seeds 15 --steps 2000 --dump dumps/vt15_${P}_lt | tee vt15_${P}_lt.txt
echo "--- paired, baseline decomp ---"
python paired_compare.py --dump dumps/vt15_${P}_lt --baseline decomp:readout+span1 --heads vntrust:readout+span1 --seeds 15 --out vt15_${P}_lt.txt
python dev_percentiles.py --dump dumps/vt15_${P}_lt --heads decomp:readout+span1 vntrust:readout+span1 --seeds 15
echo "=== $P number token, decomp vs vntrust, 15 seeds ==="
python train_head.py --train $RL --train-feats $NFRL --test $RL --test-feats $NFRL --splits xscenes \
    --configs decomp:readout vntrust:readout --split-feats --span --seeds 15 --steps 2000 --dump dumps/vt15_${P}_num | tee vt15_${P}_num.txt
echo "--- paired, baseline decomp ---"
python paired_compare.py --dump dumps/vt15_${P}_num --baseline decomp:readout+span1 --heads vntrust:readout+span1 --seeds 15 --out vt15_${P}_num.txt
python dev_percentiles.py --dump dumps/vt15_${P}_num --heads decomp:readout+span1 vntrust:readout+span1 --seeds 15
echo "##### DONE vt15 $P #####"

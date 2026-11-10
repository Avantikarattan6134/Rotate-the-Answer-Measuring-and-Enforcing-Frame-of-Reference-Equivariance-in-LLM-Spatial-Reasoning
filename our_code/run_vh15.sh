#!/bin/bash
#SBATCH --job-name=vh15
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=vh15_%j.out
# Wave 5b, confirmation of the wave-5 result:  sbatch run_vh15.sh olmo
#   1. vn5 heads vs the MLP, paired over the 5 wave-4d seeds. Training is deterministic per seed (the vn5 decomp rows
#      equal the wave-4d ones), so the wave-4d mlp dumps are copied under the vn5 prefix and compared directly.
#   2. decomp vs vntrust vs vnhyb at 15 shared seeds, last token then number token, paired t-test + item bootstrap,
#      percentiles. Rule fixed in advance: vnhyb is reported as matching decomp if |d acc| <= 0.5; its equivariance
#      edge is a claim if eq_dev and eq_err90 are both lower with p < 0.05 at 15 seeds.
set -e -o pipefail
cd ~/cse595
source ~/cse595/venv/bin/activate
P=$1
RL=forest_c_orbit_rl.jsonl; LTRL=${P}_num_orbit_rl_feats.npy; NFRL=${P}_num_orbit_rl_numfeats.npy
for f in $RL $LTRL $NFRL dumps/paired_${P}_lt_xscenes_mlp_out+span1_0.npz dumps/vn5_${P}_lt_xscenes_decomp_readout+span1_0.npz; do
  [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
echo "##### VH15 $P #####"
echo "=== vn5 heads vs mlp (wave-4d mlp dumps, same seeds) ==="
for s in 0 1 2 3 4; do
  cp -n dumps/paired_${P}_lt_xscenes_mlp_out+span1_$s.npz dumps/vn5_${P}_lt_xscenes_mlp_out+span1_$s.npz
  cp -n dumps/paired_${P}_num_xscenes_mlp_out+span1_$s.npz dumps/vn5_${P}_num_xscenes_mlp_out+span1_$s.npz
done
echo "--- last token ---"
python paired_compare.py --dump dumps/vn5_${P}_lt --baseline mlp:out+span1 \
    --heads decomp:readout+span1 vntrust:readout+span1 vnk:readout+span1 vnhyb:readout+span1 vnhybb:readout+span1 vnk:readout+bin1+span1 --seeds 5
echo "--- number token ---"
python paired_compare.py --dump dumps/vn5_${P}_num --baseline mlp:out+span1 \
    --heads decomp:readout+span1 vnk:readout+span1 vnhyb:readout+span1 --seeds 5

CFG="decomp:readout vntrust:readout vnhyb:readout"
echo "=== $P last token, decomp vs vntrust vs vnhyb, 15 seeds ==="
python train_head.py --train $RL --train-feats $LTRL --test $RL --test-feats $LTRL --splits xscenes \
    --configs $CFG --span --seeds 15 --steps 2000 --dump dumps/vh15_${P}_lt | tee vh15_${P}_lt.txt
echo "--- paired, baseline decomp ---"
python paired_compare.py --dump dumps/vh15_${P}_lt --baseline decomp:readout+span1 --heads vntrust:readout+span1 vnhyb:readout+span1 --seeds 15 --out vh15_${P}_lt.txt
echo "--- paired, baseline vntrust ---"
python paired_compare.py --dump dumps/vh15_${P}_lt --baseline vntrust:readout+span1 --heads vnhyb:readout+span1 --seeds 15 --out vh15_${P}_lt.txt
python dev_percentiles.py --dump dumps/vh15_${P}_lt --heads decomp:readout+span1 vntrust:readout+span1 vnhyb:readout+span1 --seeds 15

echo "=== $P number token, decomp vs vntrust vs vnhyb, 15 seeds ==="
python train_head.py --train $RL --train-feats $NFRL --test $RL --test-feats $NFRL --splits xscenes \
    --configs $CFG --split-feats --span --seeds 15 --steps 2000 --dump dumps/vh15_${P}_num | tee vh15_${P}_num.txt
echo "--- paired, baseline decomp ---"
python paired_compare.py --dump dumps/vh15_${P}_num --baseline decomp:readout+span1 --heads vntrust:readout+span1 vnhyb:readout+span1 --seeds 15 --out vh15_${P}_num.txt
python dev_percentiles.py --dump dumps/vh15_${P}_num --heads decomp:readout+span1 vntrust:readout+span1 vnhyb:readout+span1 --seeds 15
echo "##### DONE vh15 $P #####"

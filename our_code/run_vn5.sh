#!/bin/bash
#SBATCH --job-name=vn5
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=vn5_%j.out
# Wave 5, fixes aimed at the wave-4e diagnosis (VN mixing blurs the beta readout and pushes predictions toward bin
# boundaries):  sbatch run_vn5.sh olmo
#   Fix 1  vnhyb  = VN mixing + trust on the theta bank, trust only on the beta bank; vnhybb = mirror control.
#   Fix 2  (separate beta trust weights from B B^T) is already how every trust head works: nothing to run.
#   Fix 3  +bin1  = 4-way cross-entropy on the bin (logits kappa * <u, centre>, kappa 4) added to the cosine loss.
#   Fix 4  (per-bank layers) deferred: the wave-2 sweep puts theta and beta at the same best layers (18-22).
#   Same fixed protocol as waves 4d/4e: joint relatum + locatum orbit, xscenes split, pairs from training scenes,
#   seeds 0-4 shared by every head, paired t-test over seeds + item-level paired bootstrap, baseline decomp:readout.
#   Block 1 last-token (noisy) features, the case the fixes target. Block 2 number-token control (fewer heads, last
#   so a time-out loses only the control).
set -e -o pipefail
cd ~/cse595
source ~/cse595/venv/bin/activate
P=$1
RL=forest_c_orbit_rl.jsonl; LTRL=${P}_num_orbit_rl_feats.npy; NFRL=${P}_num_orbit_rl_numfeats.npy
for f in $RL $LTRL $NFRL; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
mkdir -p dumps
HEADS="decomp:readout vntrust:readout vnk:readout vnhyb:readout vnhybb:readout decomp:readout+bin1 vnk:readout+bin1 vnhyb:readout+bin1"
CMP="vntrust:readout+span1 vnk:readout+span1 vnhyb:readout+span1 vnhybb:readout+span1 decomp:readout+bin1+span1 vnk:readout+bin1+span1 vnhyb:readout+bin1+span1"
echo "##### VN5 $P #####"
echo "=== smoke test ==="
python train_head.py --train $RL --train-feats $LTRL --test $RL --test-feats $LTRL --splits xscenes \
    --configs vnhyb:readout+bin1 vnhybb:readout --span --seeds 1 --steps 20 --dump dumps/smoke5_$P
python paired_compare.py --dump dumps/smoke5_$P --baseline vnhybb:readout+span1 --heads vnhyb:readout+bin1+span1 --seeds 1 --boot 100
echo "=== smoke ok ==="

echo "=== $P last token, joint pairs, five seeds, paired ==="
python train_head.py --train $RL --train-feats $LTRL --test $RL --test-feats $LTRL --splits xscenes \
    --configs $HEADS --span --seeds 5 --steps 2000 --dump dumps/vn5_${P}_lt | tee vn5_${P}_lt.txt
echo "--- paired, baseline decomp:readout (the bar) ---"
python paired_compare.py --dump dumps/vn5_${P}_lt --baseline decomp:readout+span1 --heads $CMP --seeds 5 --out vn5_${P}_lt.txt
echo "--- paired, baseline decomp:readout+bin1 (does the VN keep an edge once decomp also gets the bin loss?) ---"
python paired_compare.py --dump dumps/vn5_${P}_lt --baseline decomp:readout+bin1+span1 \
    --heads vnk:readout+bin1+span1 vnhyb:readout+bin1+span1 --seeds 5 --out vn5_${P}_lt.txt
echo "--- paired, bin loss within a head ---"
python paired_compare.py --dump dumps/vn5_${P}_lt --baseline vnk:readout+span1 --heads vnk:readout+bin1+span1 --seeds 5 --out vn5_${P}_lt.txt
python paired_compare.py --dump dumps/vn5_${P}_lt --baseline vnhyb:readout+span1 --heads vnhyb:readout+bin1+span1 --seeds 5 --out vn5_${P}_lt.txt
echo "--- paired, hybrid vs its parents ---"
python paired_compare.py --dump dumps/vn5_${P}_lt --baseline vntrust:readout+span1 --heads vnhyb:readout+span1 vnhybb:readout+span1 --seeds 5 --out vn5_${P}_lt.txt
python paired_compare.py --dump dumps/vn5_${P}_lt --baseline vnk:readout+span1 --heads vnhyb:readout+span1 vnhybb:readout+span1 --seeds 5 --out vn5_${P}_lt.txt
echo "--- deviation percentiles and bin-flip split ---"
python dev_percentiles.py --dump dumps/vn5_${P}_lt --heads decomp:readout+span1 $CMP --seeds 5

echo "=== $P number token, joint pairs, five seeds, paired (control) ==="
NHEADS="decomp:readout vnk:readout vnhyb:readout decomp:readout+bin1 vnhyb:readout+bin1"
NCMP="vnk:readout+span1 vnhyb:readout+span1 decomp:readout+bin1+span1 vnhyb:readout+bin1+span1"
python train_head.py --train $RL --train-feats $NFRL --test $RL --test-feats $NFRL --splits xscenes \
    --configs $NHEADS --split-feats --span --seeds 5 --steps 2000 --dump dumps/vn5_${P}_num | tee vn5_${P}_num.txt
echo "--- paired, baseline decomp:readout ---"
python paired_compare.py --dump dumps/vn5_${P}_num --baseline decomp:readout+span1 --heads $NCMP --seeds 5 --out vn5_${P}_num.txt
python dev_percentiles.py --dump dumps/vn5_${P}_num --heads decomp:readout+span1 $NCMP --seeds 5
echo "##### DONE vn5 $P #####"

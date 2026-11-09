#!/bin/bash
#SBATCH --job-name=paired
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=paired_%j.out
# One fixed protocol, paired comparison of the heads:  sbatch run_paired.sh olmo
#   Same test items (joint relatum + locatum orbit, xscenes split: 1452 test items, 425 out of range), same pairs
#   (relatum + locatum pairs from the training scenes), same seed list (0-4) for every head, so seed s has the same
#   split and initialisation everywhere. Every run dumps its per-item correctness; paired_compare.py then reports
#   per-seed paired differences (paired t-test over seeds) and an item-level paired bootstrap within each seed.
#   Block 1: last-token (noisy) features. Block 2: number-token (clean) features, same protocol, as the control.
set -e -o pipefail
cd ~/cse595
source ~/cse595/venv/bin/activate
P=$1
RL=forest_c_orbit_rl.jsonl; LTRL=${P}_num_orbit_rl_feats.npy; NFRL=${P}_num_orbit_rl_numfeats.npy
for f in $RL $LTRL $NFRL; do [ -f "$f" ] || { echo "missing $f (run_vnk4.sh builds $LTRL)"; exit 1; }; done
HEADS="mlp:out decomp:readout decompk:readout vnmix:readout vntrust:readout vnk:readout"
CMP="decomp:readout+span1 decompk:readout+span1 vnmix:readout+span1 vntrust:readout+span1 vnk:readout+span1"
mkdir -p dumps
echo "##### PAIRED $P #####"
echo "=== smoke test ==="
python train_head.py --train $RL --train-feats $LTRL --test $RL --test-feats $LTRL --splits xscenes \
    --configs vnk:readout --span --seeds 1 --steps 20 --dump dumps/smoke_$P
python paired_compare.py --dump dumps/smoke_$P --baseline vnk:readout+span1 --heads vnk:readout+span1 --seeds 1 --boot 100
echo "=== smoke ok ==="
echo "=== $P last token, relatum + locatum pairs, five seeds, paired ==="
python train_head.py --train $RL --train-feats $LTRL --test $RL --test-feats $LTRL --splits xscenes \
    --configs $HEADS --span --seeds 5 --steps 2000 --dump dumps/paired_${P}_lt | tee paired_${P}_lt.txt
echo "--- paired tests, baseline mlp:out ---"
python paired_compare.py --dump dumps/paired_${P}_lt --baseline mlp:out+span1 --heads $CMP --seeds 5 --out paired_${P}_lt.txt
echo "--- paired tests, baseline decomp:readout ---"
python paired_compare.py --dump dumps/paired_${P}_lt --baseline decomp:readout+span1 \
    --heads decompk:readout+span1 vnmix:readout+span1 vntrust:readout+span1 vnk:readout+span1 --seeds 5 --out paired_${P}_lt.txt
echo "=== $P number token, relatum + locatum pairs, five seeds, paired (control) ==="
python train_head.py --train $RL --train-feats $NFRL --test $RL --test-feats $NFRL --splits xscenes \
    --configs $HEADS --split-feats --span --seeds 5 --steps 2000 --dump dumps/paired_${P}_num | tee paired_${P}_num.txt
echo "--- paired tests, baseline mlp:out ---"
python paired_compare.py --dump dumps/paired_${P}_num --baseline mlp:out+span1 --heads $CMP --seeds 5 --out paired_${P}_num.txt
echo "--- paired tests, baseline decomp:readout ---"
python paired_compare.py --dump dumps/paired_${P}_num --baseline decomp:readout+span1 \
    --heads decompk:readout+span1 vnmix:readout+span1 vntrust:readout+span1 vnk:readout+span1 --seeds 5 --out paired_${P}_num.txt
echo "##### DONE paired $P #####"

#!/bin/bash
#SBATCH --job-name=vnk4
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=vnk4_%j.out
# Data-side test of the beta-bank collapse:  sbatch run_vnk4.sh olmo
#   With relatum-only pairs the beta arrows are only asked to stay identical (dbe = 0), which a collapsed bank
#   satisfies. Relatum + locatum pairs (dbe != 0 on the locatum pairs) give the beta arrows a rotating target too.
#   Prediction: vnk / vnmix stop collapsing on the last token. Needs the wave-2 locatum-orbit features (olmo).
set -e
cd ~/cse595
source ~/cse595/venv/bin/activate
P=$1
TR=forest_c_orbit.jsonl; LOC=forest_c_orbit_loc.jsonl; RL=forest_c_orbit_rl.jsonl
LT=${P}_num_orbit_feats.npy; LTL=${P}_num_orbit_loc_feats.npy; LTRL=${P}_num_orbit_rl_feats.npy; NFRL=${P}_num_orbit_rl_numfeats.npy
for f in $TR $LOC $RL $LT $LTL $NFRL; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
echo "##### VNK4 $P #####"
if [ ! -f "$LTRL" ]; then
  python merge_orbits.py --out forest_c_orbit_rl_lt.jsonl --feats-out $LTRL $TR $LT $LOC $LTL
  cmp -s $RL forest_c_orbit_rl_lt.jsonl && echo "rl item files identical" || { echo "ERROR: rl item files differ"; exit 1; }
fi
echo "=== smoke test ==="
python train_head.py --train $RL --train-feats $LTRL --test $RL --test-feats $LTRL --splits xscenes \
    --configs vnk:readout --span --seeds 1 --steps 20
echo "=== smoke ok ==="
echo "=== $P relatum + locatum pairs, last token, three seeds ==="
python train_head.py --train $RL --train-feats $LTRL --test $RL --test-feats $LTRL --splits xscenes \
    --configs mlp:out decomp:readout decompk:readout vnmix:readout vnk:readout vnlin:readout --span --seeds 3 --steps 2000
echo "=== $P relatum + locatum pairs, number token, three seeds ==="
python train_head.py --train $RL --train-feats $NFRL --test $RL --test-feats $NFRL --splits xscenes \
    --configs decomp:readout decompk:readout vnmix:readout vnk:readout --split-feats --span --seeds 3 --steps 2000
echo "##### DONE vnk4 $P #####"

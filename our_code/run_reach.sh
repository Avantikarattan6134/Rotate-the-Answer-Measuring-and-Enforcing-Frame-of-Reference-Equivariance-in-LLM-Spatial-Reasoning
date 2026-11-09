#!/bin/bash
#SBATCH --job-name=reach
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:30:00
#SBATCH --output=reach_%j.out
# How far can the unlabelled pairs reach?  sbatch run_reach.sh qwen | olmo | qwen3
# xscenes split on the relatum orbit, number-token features. Held-out theta range widened: train theta < 270, < 180, < 90.
# Pairs restricted to turns of at most 45, 90 or 180 deg (45 = adjacent rotations only: the anchor must be passed
# along in hops). acc_q prints the accuracy per 90-deg quarter of theta on the held-out scenes.
set -e
cd ~/cse595
source ~/cse595/venv/bin/activate
P=$1
TR=forest_c_orbit.jsonl; F=${P}_num_orbit_numfeats.npy
[ -f "$F" ] || { echo "missing $F"; exit 1; }
echo "##### REACH $P #####"
echo "=== smoke test ==="
python train_head.py --train $TR --train-feats $F --test $TR --test-feats $F --splits xscenes \
    --configs decomp:readout --split-feats --span --cut 90 --max-turn 45 --seeds 1 --steps 20
echo "=== smoke ok ==="
for CUT in 270 180 90; do
  echo "=== $P number token: train theta < $CUT, no pairs ==="
  python train_head.py --train $TR --train-feats $F --test $TR --test-feats $F --splits xscenes \
      --configs mlp:none decomp:none --split-feats --cut $CUT --seeds 3 --steps 2000
  for TURN in 45 90 180; do
    echo "=== $P number token: train theta < $CUT, pairs turning at most $TURN deg ==="
    python train_head.py --train $TR --train-feats $F --test $TR --test-feats $F --splits xscenes \
        --configs mlp:out decomp:readout --split-feats --span --cut $CUT --max-turn $TURN --seeds 3 --steps 2000
  done
done
echo "##### DONE reach $P #####"

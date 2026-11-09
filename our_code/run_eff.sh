#!/bin/bash
#SBATCH --job-name=eff
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:30:00
#SBATCH --output=eff_%j.out
# Data efficiency + Fourier check:  sbatch run_eff.sh qwen | olmo | qwen3
#   Fourier / digit structure of the number-token features (numpy, all three models' files that exist)
#   xscenes split, number tokens: labelled fraction {0.05, 0.1, 0.25, 1} x unlabelled pairs {0, 100, 1000, all},
#   mlp with answer consistency vs decomp with readout consistency, 3 seeds
set -e
cd ~/cse595
source ~/cse595/venv/bin/activate
P=$1
TR=forest_c_orbit.jsonl; F=${P}_num_orbit_numfeats.npy
[ -f "$F" ] || { echo "missing $F"; exit 1; }
echo "##### EFF $P #####"
for Q in qwen qwen3 olmo; do
  [ -f ${Q}_num_orbit_numfeats.npy ] && python analyze_fourier.py --data $TR --feats ${Q}_num_orbit_numfeats.npy --label $Q
done
echo "=== smoke test ==="
python train_head.py --train $TR --train-feats $F --test $TR --test-feats $F --splits xscenes \
    --configs decomp:readout --split-feats --span --label-frac 0.05 --n-pairs 100 --seeds 1 --steps 20
echo "=== smoke ok ==="
for LAB in 0.05 0.1 0.25 1.0; do
  for NP in 0 100 1000 all; do
    if [ "$NP" = "all" ]; then NPF=""; else NPF="--n-pairs $NP"; fi
    echo "=== $P number token: labelled fraction $LAB, pairs $NP ==="
    python train_head.py --train $TR --train-feats $F --test $TR --test-feats $F --splits xscenes \
        --configs mlp:out decomp:readout --split-feats --span --label-frac $LAB $NPF --seeds 3 --steps 2000
  done
done
echo "##### DONE eff $P #####"

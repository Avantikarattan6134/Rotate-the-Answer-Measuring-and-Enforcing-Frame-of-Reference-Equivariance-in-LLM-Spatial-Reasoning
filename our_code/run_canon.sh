#!/bin/bash
#SBATCH --job-name=canon
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=canon_%j.out
# Levers 1 and 2 on the xscenes split (train: other scenes, theta < 270; test: held-out scenes, all theta).
#   eq=readout : consistency on the theta/beta readouts over unlabelled rotations of training scenes (Lever 1)
#   --canon    : test-time canonicalisation of theta into [180, 270) via the orbit sibling (Lever 2)
set -e
cd ~/cse595
source ~/cse595/venv/bin/activate
TR=forest_c_orbit.jsonl

echo "=== smoke test ==="
python train_head.py --train $TR --train-feats qwen_num_orbit_numfeats.npy --test $TR --test-feats qwen_num_orbit_numfeats.npy \
    --splits xscenes --configs decomp:readout --split-feats --span --canon --seeds 1 --steps 20
python train_lift.py --train $TR --train-feats qwen_rich_orbit_richfeats.npz --test $TR --test-feats qwen_rich_orbit_richfeats.npz \
    --splits xscenes --heads vnprod --canon --seeds 1 --steps 20
echo "=== smoke ok ==="

grid () {   # $1 = label, $2 = features file, $3 = extra flags for train_head
  echo "=== $1: no consistency ==="
  python train_head.py --train $TR --train-feats $2 --test $TR --test-feats $2 --splits xscenes \
      --configs mlp:none decomp:none vn:none $3 --seeds 3 --steps 2000
  echo "=== $1: no consistency + canon ==="
  python train_head.py --train $TR --train-feats $2 --test $TR --test-feats $2 --splits xscenes \
      --configs mlp:none decomp:none vn:none $3 --canon --seeds 3 --steps 2000
  echo "=== $1: consistency over rotations of training scenes (span) ==="
  python train_head.py --train $TR --train-feats $2 --test $TR --test-feats $2 --splits xscenes \
      --configs mlp:out decomp:out decomp:readout vn:out $3 --span --seeds 3 --steps 2000
  echo "=== $1: consistency + canon ==="
  python train_head.py --train $TR --train-feats $2 --test $TR --test-feats $2 --splits xscenes \
      --configs mlp:out decomp:out decomp:readout vn:out $3 --span --canon --seeds 3 --steps 2000
}

grid "qwen number token" qwen_num_orbit_numfeats.npy --split-feats
grid "qwen last token"   qwen_orbit_feats.npy ""
grid "olmo number token" olmo_num_orbit_numfeats.npy --split-feats

echo "=== qwen rich: decomp1, vnprod ==="
python train_lift.py --train $TR --train-feats qwen_rich_orbit_richfeats.npz --test $TR --test-feats qwen_rich_orbit_richfeats.npz \
    --splits xscenes --heads decomp1 vnprod --seeds 3 --steps 2000
echo "=== qwen rich: decomp1, vnprod + canon ==="
python train_lift.py --train $TR --train-feats qwen_rich_orbit_richfeats.npz --test $TR --test-feats qwen_rich_orbit_richfeats.npz \
    --splits xscenes --heads decomp1 vnprod --canon --seeds 3 --steps 2000
echo "##### DONE canon #####"

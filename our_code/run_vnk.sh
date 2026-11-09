#!/bin/bash
#SBATCH --job-name=vnk
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:30:00
#SBATCH --output=vnk_%j.out
# Fixing the VN head:  sbatch run_vnk.sh qwen | olmo
#   decompk = K nonlinear lifted arrows per angle, plain average, exact product (the "K readouts, averaged" baseline)
#   vnk     = same lifts + VN mixing within each bank (identity init) + Gram-matrix trust weights (equivariant pooling)
#   eq=readout now trains every lifted arrow to rotate with the scene (theta arrows by dth, beta arrows by dbe)
# Blocks: number tokens (final layer) with / without pairs; the hard case (theta < 90 anchor, 45-deg pairs) where the
# single-readout decomp fell into the clamped basin; for olmo also five concatenated layers as the lift input.
set -e
cd ~/cse595
source ~/cse595/venv/bin/activate
P=$1
TR=forest_c_orbit.jsonl; F=${P}_num_orbit_numfeats.npy
[ -f "$F" ] || { echo "missing $F"; exit 1; }
echo "##### VNK $P #####"
echo "=== smoke test ==="
python train_head.py --train $TR --train-feats $F --test $TR --test-feats $F --splits xscenes \
    --configs vnk:readout decompk:none --split-feats --span --seeds 1 --steps 20
echo "=== smoke ok ==="
echo "=== $P number token: no pairs ==="
python train_head.py --train $TR --train-feats $F --test $TR --test-feats $F --splits xscenes \
    --configs mlp:none decomp:none decompk:none vnk:none --split-feats --seeds 3 --steps 2000
echo "=== $P number token: pairs from the training scenes ==="
python train_head.py --train $TR --train-feats $F --test $TR --test-feats $F --splits xscenes \
    --configs mlp:out decomp:readout decompk:readout vnk:readout vnk:out --split-feats --span --seeds 3 --steps 2000
echo "=== $P number token: hard case, train theta < 90, pairs turning at most 45 deg ==="
python train_head.py --train $TR --train-feats $F --test $TR --test-feats $F --splits xscenes \
    --configs decomp:readout decompk:readout vnk:readout --split-feats --span --cut 90 --max-turn 45 --seeds 3 --steps 2000
echo "=== $P number token: K = 32 ==="
python train_head.py --train $TR --train-feats $F --test $TR --test-feats $F --splits xscenes \
    --configs decompk:readout vnk:readout --split-feats --span --K 32 --seeds 3 --steps 2000
L=${P}_num_orbit_layers_alllayers.npz
if [ -f "$L" ]; then
  echo "=== $P number tokens, layers 16 20 24 28 32 concatenated: no pairs ==="
  python train_head.py --train $TR --train-feats $L --test $TR --test-feats $L --layers 16 20 24 28 32 --splits xscenes \
      --configs mlp:none decomp:none decompk:none vnk:none --split-feats --seeds 3 --steps 2000
  echo "=== $P number tokens, layers 16 20 24 28 32 concatenated: pairs ==="
  python train_head.py --train $TR --train-feats $L --test $TR --test-feats $L --layers 16 20 24 28 32 --splits xscenes \
      --configs mlp:out decomp:readout decompk:readout vnk:readout --split-feats --span --seeds 3 --steps 2000
  echo "=== $P number tokens, layers 16 20 24 28 32: hard case ==="
  python train_head.py --train $TR --train-feats $L --test $TR --test-feats $L --layers 16 20 24 28 32 --splits xscenes \
      --configs decomp:readout decompk:readout vnk:readout --split-feats --span --cut 90 --max-turn 45 --seeds 3 --steps 2000
fi
echo "##### DONE vnk $P #####"

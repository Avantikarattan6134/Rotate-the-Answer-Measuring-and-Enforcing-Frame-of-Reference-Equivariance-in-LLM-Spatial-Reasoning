#!/bin/bash
#SBATCH --job-name=vnk3
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=vnk3_%j.out
# The beta-bank collapse of vnk on noisy (last-token) features:  sbatch run_vnk3.sh qwen | olmo
#   Architecture-side candidates:
#     vnlin = VNLinear mixing without the VNReLU, + trust      vnkn = vnk with every mixed arrow renormalised before pooling
#   For olmo the last-token block also carries the wave-4b ablation heads, because run_vnk2.sh olmo hit its time
#   limit before reaching the last token (the number-token ablation completed and is logged).
#   The data-side candidate (relatum + locatum pairs) is in run_vnk4.sh.
set -e
cd ~/cse595
source ~/cse595/venv/bin/activate
P=$1
TR=forest_c_orbit.jsonl
case $P in
  qwen) NUM=qwen_num_orbit_numfeats.npy; LT=qwen_orbit_feats.npy; LTHEADS="vnlin:readout vnkn:readout" ;;
  olmo) NUM=olmo_num_orbit_numfeats.npy; LT=olmo_num_orbit_feats.npy
        LTHEADS="mlp:out decomp:readout decompk:readout vnmix:readout vntrust:readout vnk:readout vnk:out vnlin:readout vnkn:readout" ;;
  *) echo "unknown model $P"; exit 1 ;;
esac
for f in $NUM $LT; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
echo "##### VNK3 $P #####"
echo "=== smoke test ==="
python train_head.py --train $TR --train-feats $LT --test $TR --test-feats $LT --splits xscenes \
    --configs vnlin:readout vnkn:readout --span --seeds 1 --steps 20
echo "=== smoke ok ==="
echo "=== $P last token: pairs, five seeds, collapse fixes ==="
python train_head.py --train $TR --train-feats $LT --test $TR --test-feats $LT --splits xscenes \
    --configs $LTHEADS --span --seeds 5 --steps 2000
echo "=== $P number token: pairs, five seeds, collapse fixes ==="
python train_head.py --train $TR --train-feats $NUM --test $TR --test-feats $NUM --splits xscenes \
    --configs vnlin:readout vnkn:readout --split-feats --span --seeds 5 --steps 2000
echo "##### DONE vnk3 $P #####"

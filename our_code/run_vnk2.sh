#!/bin/bash
#SBATCH --job-name=vnk2
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:30:00
#SBATCH --output=vnk2_%j.out
# Three checks on the vnk result:  sbatch run_vnk2.sh qwen | olmo
#   1. five seeds (mean +- std) for every head
#   2. last-token features, where the readouts are noisy and there is room to improve
#   3. ablation: vnmix = VN mixing only (plain average), vntrust = trust weights only (no mixing), vnk = both
set -e
cd ~/cse595
source ~/cse595/venv/bin/activate
P=$1
TR=forest_c_orbit.jsonl
case $P in
  qwen) NUM=qwen_num_orbit_numfeats.npy; LT=qwen_orbit_feats.npy ;;
  olmo) NUM=olmo_num_orbit_numfeats.npy; LT=olmo_num_orbit_feats.npy ;;
  *) echo "unknown model $P"; exit 1 ;;
esac
for f in $NUM $LT; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
echo "##### VNK2 $P #####"
echo "=== smoke test ==="
python train_head.py --train $TR --train-feats $LT --test $TR --test-feats $LT --splits xscenes \
    --configs vnmix:readout vntrust:readout --span --seeds 1 --steps 20
echo "=== smoke ok ==="
echo "=== $P number token: pairs, five seeds, ablation ==="
python train_head.py --train $TR --train-feats $NUM --test $TR --test-feats $NUM --splits xscenes \
    --configs mlp:out decomp:readout decompk:readout vnmix:readout vntrust:readout vnk:readout --split-feats --span --seeds 5 --steps 2000
echo "=== $P last token: no pairs ==="
python train_head.py --train $TR --train-feats $LT --test $TR --test-feats $LT --splits xscenes \
    --configs mlp:none decomp:none decompk:none vnk:none --seeds 3 --steps 2000
echo "=== $P last token: pairs, five seeds, ablation ==="
python train_head.py --train $TR --train-feats $LT --test $TR --test-feats $LT --splits xscenes \
    --configs mlp:out decomp:readout decompk:readout vnmix:readout vntrust:readout vnk:readout vnk:out --span --seeds 5 --steps 2000
echo "##### DONE vnk2 $P #####"

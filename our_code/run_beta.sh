#!/bin/bash
#SBATCH --job-name=beta
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=beta_%j.out
# Second rotation fixes beta + layer sweep:  sbatch --dependency=afterok:<feats2 job> run_beta.sh olmo | qwen | qwen3
#   locatum orbit (beta turns): hold out beta >= 270 on held-out scenes; locatum pairs train the beta readout
#   relatum+locatum joint orbit: hold out theta >= 270 or beta >= 270; both kinds of pairs (and mixed pairs)
#   relatum+scene joint orbit: whole-scene turns leave the answer fixed (no signal for the answer-level loss)
#       but turn both readouts (signal for the readout-level loss)
#   layer sweep on the all-layer features of the relatum orbit
set -e
cd ~/cse595
source ~/cse595/venv/bin/activate
P=$1
case $P in
  qwen)  LT=qwen_orbit_feats.npy ;;
  qwen3) LT=qwen3_orbit_feats.npy ;;
  olmo)  LT=olmo_num_orbit_feats.npy ;;
  *) echo "unknown model $P"; exit 1 ;;
esac
TR=forest_c_orbit.jsonl; LOC=forest_c_orbit_loc.jsonl; SC=forest_c_orbit_scene.jsonl
NF=${P}_num_orbit_numfeats.npy; NFL=${P}_num_orbit_loc_numfeats.npy; NFS=${P}_num_orbit_scene_numfeats.npy
LTL=${P}_num_orbit_loc_feats.npy
for f in $NF $NFL $NFS $LTL $LOC $SC; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
echo "##### BETA $P #####"
echo "=== joint orbit files ==="
python merge_orbits.py --out forest_c_orbit_rl.jsonl --feats-out ${P}_num_orbit_rl_numfeats.npy $TR $NF $LOC $NFL
python merge_orbits.py --out forest_c_orbit_rs.jsonl --feats-out ${P}_num_orbit_rs_numfeats.npy $TR $NF $SC $NFS
echo "=== smoke test ==="
python train_head.py --train $LOC --train-feats $NFL --test $LOC --test-feats $NFL --splits xscenes \
    --configs decomp:readout --split-feats --span --cut-var beta --seeds 1 --steps 20
python train_head.py --train forest_c_orbit_rl.jsonl --train-feats ${P}_num_orbit_rl_numfeats.npy \
    --test forest_c_orbit_rl.jsonl --test-feats ${P}_num_orbit_rl_numfeats.npy --splits xscenes \
    --configs decomp:readout --split-feats --span --cut-var both --seeds 1 --steps 20
echo "=== smoke ok ==="

block () {   # $1 label, $2 items, $3 feats, $4 cut-var, $5 extra flags
  echo "=== $1: no pairs ==="
  python train_head.py --train $2 --train-feats $3 --test $2 --test-feats $3 --splits xscenes \
      --configs mlp:none decomp:none --cut-var $4 $5 --seeds 3 --steps 2000
  echo "=== $1: pairs from the training scenes ==="
  python train_head.py --train $2 --train-feats $3 --test $2 --test-feats $3 --splits xscenes \
      --configs mlp:out decomp:out decomp:readout --cut-var $4 $5 --span --seeds 3 --steps 2000
}
block "$P locatum orbit, number token, beta >= 270 held out" $LOC $NFL beta --split-feats
block "$P locatum orbit, last token, beta >= 270 held out"   $LOC $LTL beta ""
block "$P relatum+locatum joint, number token, theta or beta >= 270 held out" forest_c_orbit_rl.jsonl ${P}_num_orbit_rl_numfeats.npy both --split-feats
block "$P relatum+scene joint, number token, theta or beta >= 270 held out"   forest_c_orbit_rs.jsonl ${P}_num_orbit_rs_numfeats.npy both --split-feats

echo "=== $P layer sweep (xscenes, theta >= 270 held out) ==="
python layer_sweep.py --data $TR --feats ${P}_num_orbit_layers_alllayers.npz --seeds 1 --steps 1500
echo "##### DONE beta $P #####"

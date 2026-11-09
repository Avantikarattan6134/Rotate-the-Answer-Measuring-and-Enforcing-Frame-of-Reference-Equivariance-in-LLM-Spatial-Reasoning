#!/bin/bash
#SBATCH --job-name=final
#SBATCH --account=cse595f26_class
#SBATCH --partition=standard
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=final_%j.out
# Final-table runs, 5 seeds, one model per job:  sbatch run_final.sh qwen | qwen3 | olmo
set -e
cd ~/cse595
source ~/cse595/venv/bin/activate
P=$1
case $P in
  qwen)  LT_TR=qwen_orbit_feats.npy;      LT_TE=qwen_relatum_2000_feats.npy;  RICH=qwen_rich ;;
  qwen3) LT_TR=qwen3_orbit_feats.npy;     LT_TE=qwen3_relatum_2000_feats.npy; RICH=qwen3_rich ;;
  olmo)  LT_TR=olmo_num_orbit_feats.npy;  LT_TE=olmo_num_base_feats.npy;      RICH=olmo_num ;;
  *) echo "unknown model $P"; exit 1 ;;
esac
TR=forest_c_orbit.jsonl; TE=forest_c_stage1.jsonl
echo "##### FINAL $P #####"
echo "=== last token: mlp, decomp (2000 steps) ==="
python train_head.py --train $TR --train-feats $LT_TR --test $TE --test-feats $LT_TE \
                     --splits random extrap objects --configs mlp:none decomp:none --seeds 5 --steps 2000
echo "=== last token: vn (5000 steps) ==="
python train_head.py --train $TR --train-feats $LT_TR --test $TE --test-feats $LT_TE \
                     --splits random extrap objects --configs vn:none --seeds 5 --steps 5000
echo "=== last token: extrap + span ==="
python train_head.py --train $TR --train-feats $LT_TR --test $TE --test-feats $LT_TE \
                     --splits extrap --configs mlp:out decomp:out --span --seeds 5 --steps 2000
echo "=== number token: decomp, mlp ==="
python train_head.py --train $TR --train-feats ${P}_num_orbit_numfeats.npy --test $TE --test-feats ${P}_num_base_numfeats.npy \
                     --splits random extrap objects --configs decomp:none mlp:none --split-feats --seeds 5 --steps 2000
echo "=== number token: extrap + span ==="
python train_head.py --train $TR --train-feats ${P}_num_orbit_numfeats.npy --test $TE --test-feats ${P}_num_base_numfeats.npy \
                     --splits extrap --configs decomp:out mlp:out --split-feats --span --seeds 5 --steps 2000
echo "=== scenes: equivariance error ==="
python train_head.py --train $TR --train-feats $LT_TR --test $TR --test-feats $LT_TR \
                     --splits scenes --configs mlp:none decomp:none vn:none --seeds 5 --steps 2000
echo "=== rich: vnprod, digits ==="
if [ "$P" = "olmo" ]; then HEADS="decomp1 vnprod"; else HEADS="decomp1 vnprod digits digitpos"; fi
python train_lift.py --train $TR --train-feats ${RICH}_orbit_richfeats.npz --test $TE --test-feats ${RICH}_base_richfeats.npz \
                     --splits random extrap objects --heads $HEADS --seeds 5 --steps 2000
if [ "$P" != "olmo" ]; then
echo "=== rich: digits, theta-only classifier ==="
python train_lift.py --train $TR --train-feats ${RICH}_orbit_richfeats.npz --test $TE --test-feats ${RICH}_base_richfeats.npz \
                     --splits random extrap objects --heads digits digitpos --seeds 5 --steps 2000 --digit-src theta
fi
echo "##### DONE $P #####"

# Rotate the Answer: Measuring and Enforcing Frame-of-Reference Equivariance in LLM Spatial Reasoning

CSE 595 (NLP, Fall 2026) final project, Topic 5: spatial reasoning. This repository holds
component A4, **FoREST-C**, an extension of the FoREST benchmark
([Premsri & Kordjamshidi, EMNLP 2025](https://github.com/HLR/FoREST)) from four discrete
frame-of-reference classes to continuous relatum facing and locatum bearing, plus probe heads
trained on frozen LLM features (Qwen2.5, OLMo-2) that read the relative bearing
`beta_rel = (beta - theta) mod 360` out of those features.

The upstream FoREST repository is not included. Clone it next to `our_code/` as `FoREST/`
if you want to re-run the scoring against the original benchmark.

## Layout

| path | contents |
|---|---|
| `our_code/forest_c_design.md` | the design note and lab log: geometry, every experiment wave, every number with the job output it came from |
| `our_code/forest_c_generator.py` | FoREST-C scene and item generator (relatum orbit, locatum orbit, joint orbit) |
| `our_code/forest_c3_generator.py`, `c3_data.py`, `train_head3.py` | Stage 2 (FoREST-C3, SO(3)): generator with relatum yaw + pitch, six bins in the relatum's own frame and four orbit kinds; pair rotations and metrics; probe heads `mlp`, `naive` (coordinate-wise angle subtraction, exact only at pitch 0), `frame` (two readouts + Gram-Schmidt + exact R^T d), `vn3` (vnhyb recipe in 3-D), `lie3` (+ Lie bracket), `vnall3`, and the Stage 2b bracket ablations `lie3a` / `liefu3` / `lied3` / `lieonly3` |
| `our_code/forest_c_llm.py` | zero-shot and chain-of-thought LLM evaluation, scoring and feature extraction (Stage 1 four-way, Stage 2 six-way) |
| `our_code/train_head.py` | probe heads on frozen features: `mlp`, `decomp` (two readouts + exact subtraction) and `vnhyb` (the VN head of the report: K lifted arrows per angle, VN mixing on the theta bank, Gram-matrix trust pooling on both); answer-level and readout-level consistency losses, optional bin loss (`+bin<lambda>`); per-item dumps. The ablation heads compared in the design note (`decompk`, `vnk`, `vnmix`, `vntrust`, `vnlin`, `vnkn`, `vnhybb`) are kept out of the repository; they are in the history at commit e339c73 |
| `our_code/vn_head.py`, `train_lift.py` | Vector Neuron head and the lifted-arrow experiments |
| `our_code/paired_compare.py` | paired t-test and item-level paired bootstrap between heads over shared seeds |
| `our_code/dev_percentiles.py` | equivariance-deviation percentiles and bin-flip analysis from the dumps |
| `our_code/patch_theta.py`, `forest_c_compose.py`, `train_compose.py`, `lora_consistency.py`, `layer_sweep.py`, `merge_orbits.py` | activation patching, composition, LoRA consistency fine-tune, layer sweep, orbit merging |
| `our_code/run_*.sh` | the Slurm job scripts run on Great Lakes, one per experiment wave; `run_vnhyb.sh` reproduces the final mlp vs decomp vs vnhyb comparison at 15 seeds. `run_c3_feats.sh` and `run_c3_heads.sh` are the Stage 2 pair (features on GPU, heads on CPU); `run_c3_lie.sh` is the Stage 2b bracket sweep (CPU). The wave 4-5 ablation scripts (`run_vnk*.sh`, `run_paired.sh`, `run_vt15.sh`, `run_vn5.sh`, `run_vh15.sh`) are in the history at commit e339c73 |
| `our_code/results/` | the raw job outputs those scripts produced |
| `our_code/*.jsonl` | generated FoREST-C item files: Stage 1 (`forest_c_*.jsonl`) and Stage 2 (`forest_c3_stage2.jsonl` base set, `forest_c3_orbit_{rel,pitch,loc,scene}.jsonl`) |
| `proposal/` | the project proposal (ACL style) |
| `report/` | the A4 section of the final report |

Feature arrays (`*.npy`, `*.npz`) and per-item dumps are not committed; they are rebuilt on the
cluster by the `run_*.sh` scripts.

## Running

The heads train on CPU in a few minutes per configuration. Example, from `our_code/`:

```bash
python train_head.py --train forest_c_orbit_rl.jsonl --train-feats olmo_num_orbit_rl_feats.npy \
    --test forest_c_orbit_rl.jsonl --test-feats olmo_num_orbit_rl_feats.npy --splits xscenes \
    --configs mlp:out decomp:readout vnhyb:readout --span --seeds 5 --steps 2000 --dump dumps/run
python paired_compare.py --dump dumps/run --baseline decomp:readout+span1 --heads vnhyb:readout+span1 --seeds 5
```

Feature extraction needs a GPU and the model weights; see `run_olmo.sh` and `run_feats2.sh`.

## Status

All experiment waves (1 through 5b) are complete and logged in `our_code/forest_c_design.md`. Final head story: `decomp` with the readout loss is the recommended head; `vnhyb` (VN mixing on the theta bank only, trust on both) matches its accuracy at 15 seeds and is reliably more equivariant.

Stage 2 (FoREST-C3: yaw + pitch, SO(3), six bins) is complete on OLMo-2 (jobs 66227686 and 66250765, logged in the design note under "Stage 2 results"). Zero-shot OLMo-2 answers "Below" on ~90% of items (16.8 six-way). The `frame` head reads the answer out of the number-token features at 99.7 and out of the last token at 77.9, beating the free MLP (96.0 / 70.4, p < 0.001) and the planar coordinate-wise shortcut (74.0 / 60.7); the VN heads tie `frame` on clean features and lose on noisy ones, and the Lie-bracket head equals `vn3`. Stage 2b (job 66259349, "Stage 2b results" in the design note) tried four more bracket placements (active init, cross-bank bracket on the frame arrows, bracket on the locatum bank, bracket as the only nonlinearity); none beats `vn3` under the pre-registered rule, and the only consistent effect is a 0.9 degree smaller up-arrow error for the cross-bank bracket, which does not reach the six-way answer.
The report is in progress.

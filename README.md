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
| `our_code/forest_c_llm.py` | zero-shot and chain-of-thought LLM evaluation and scoring |
| `our_code/train_head.py` | probe heads on frozen features: `mlp`, `decomp` (two readouts + exact subtraction) and `vnhyb` (the VN head of the report: K lifted arrows per angle, VN mixing on the theta bank, Gram-matrix trust pooling on both); answer-level and readout-level consistency losses, optional bin loss (`+bin<lambda>`); per-item dumps. The ablation heads compared in the design note (`decompk`, `vnk`, `vnmix`, `vntrust`, `vnlin`, `vnkn`, `vnhybb`) are kept out of the repository; they are in the history at commit e339c73 |
| `our_code/vn_head.py`, `train_lift.py` | Vector Neuron head and the lifted-arrow experiments |
| `our_code/paired_compare.py` | paired t-test and item-level paired bootstrap between heads over shared seeds |
| `our_code/dev_percentiles.py` | equivariance-deviation percentiles and bin-flip analysis from the dumps |
| `our_code/patch_theta.py`, `forest_c_compose.py`, `train_compose.py`, `lora_consistency.py`, `layer_sweep.py`, `merge_orbits.py` | activation patching, composition, LoRA consistency fine-tune, layer sweep, orbit merging |
| `our_code/run_*.sh` | the Slurm job scripts run on Great Lakes, one per experiment wave; `run_vnhyb.sh` reproduces the final mlp vs decomp vs vnhyb comparison at 15 seeds. The wave 4-5 ablation scripts (`run_vnk*.sh`, `run_paired.sh`, `run_vt15.sh`, `run_vn5.sh`, `run_vh15.sh`) are in the history at commit e339c73 |
| `our_code/results/` | the raw job outputs those scripts produced |
| `our_code/*.jsonl` | generated FoREST-C item files (stage 1, relatum orbit, test splits) |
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
The report is in progress.

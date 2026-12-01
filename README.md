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
| `our_code/forest_orbits.py`, `forest_qa_llm.py`, `probe_qa.py` | A1 on FoREST proper: orbit construction and the gold group action (every perspective conversion is a reflection, the transport along an orbit a rotation), equivariance error, D4 fit, FoREST accuracy and R%/I% bias; runner with the paper's QA prompt (one-word or CoT instruction, 0 or 4 shots); linear probes held out by scene |
| `our_code/forest_c_llm.py` | zero-shot and chain-of-thought LLM evaluation, scoring and feature extraction (Stage 1 four-way, Stage 2 six-way) |
| `our_code/train_head.py` | probe heads on frozen features: `mlp`, `decomp` (two readouts + exact subtraction) and `vnhyb` (the VN head of the report: K lifted arrows per angle, VN mixing on the theta bank, Gram-matrix trust pooling on both); answer-level and readout-level consistency losses, optional bin loss (`+bin<lambda>`); per-item dumps. The ablation heads compared in the design note (`decompk`, `vnk`, `vnmix`, `vntrust`, `vnlin`, `vnkn`, `vnhybb`) are kept out of the repository; they are in the history at commit e339c73 |
| `our_code/vn_head.py`, `train_lift.py` | Vector Neuron head and the lifted-arrow experiments |
| `our_code/paired_compare.py` | paired t-test and item-level paired bootstrap between heads over shared seeds |
| `our_code/dev_percentiles.py` | equivariance-deviation percentiles and bin-flip analysis from the dumps |
| `our_code/patch_theta.py`, `forest_c_compose.py`, `train_compose.py`, `lora_consistency.py`, `layer_sweep.py`, `merge_orbits.py` | activation patching, composition, LoRA consistency fine-tune, layer sweep, orbit merging |
| `our_code/lora_forest.py`, `run_a3.sh` | A3 on FoREST proper: LoRA with the consistency loss on the C4 orbits of the C-split QA files, scene partitions (in-distribution / held-out objects / held-out first-person wording), labels withheld at one orientation; six conditions (base, sup, sup+cons, cons, supall, supall+cons) |
| `our_code/forest_extract_llm.py`, `score_extract.py`, `a2_ctx_leak.py` | A2 on FoREST: extraction-then-rotate. The LLM fills six fields (locatum, relatum, stated relation, context perspective, relatum facing, question perspective; `--context-only` drops the question and the last field) and the verified gold action rotates them; the scorer grades each field against the dataset, puts extract+rotate next to the one-word answers per class and attributes every error to the wrong field(s); the leak check pairs the shared C-split contexts across the two question files |
| `our_code/qa_departures.py` | ladder verification: per-orientation departure rate from the stated relation word and what the departed answer is (opposite word, facing word, gold, other) for any `forest_qa_llm.py` prediction file; output for the six CoT / few-shot runs in `our_code/results/qa_departures_ladder.txt` |
| `our_code/run_*.sh` | the Slurm job scripts run on Great Lakes, one per experiment wave; `run_vnhyb.sh` reproduces the final mlp vs decomp vs vnhyb comparison at 15 seeds. `run_c3_feats.sh` and `run_c3_heads.sh` are the Stage 2 pair (features on GPU, heads on CPU); `run_c3_lie.sh` is the Stage 2b bracket sweep (CPU). `run_qa.sh olmo|qwen [qa|cot] [0|4]` is the A1 job on the FoREST QA files (GPU); `run_a2.sh olmo|qwen|qwen3|llama|gemma [ctx]` the A2 extraction job. `run_a3.sh olmo|qwen|qwen3 A|B|all` the A3 LoRA job (GPU, two halves of three conditions each). The wave 4-5 ablation scripts (`run_vnk*.sh`, `run_paired.sh`, `run_vt15.sh`, `run_vn5.sh`, `run_vh15.sh`) are in the history at commit e339c73 |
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

A1 (orbit equivariance on FoREST itself, job 66284489, design note section 10): OLMo-2-7B zero-shot copies the stated relation on every orientation (D4 identity at 94-100% agreement), so its equivariance error is 98-100 on the classes whose answer must move along the orbit and 0-4 on those whose answer must not, its 61 / 65 accuracy equals the copy baseline, and FoREST's R%/I% bias flips from 99% R to 99% I between the camera and relatum files. Linear probes on the last token recover relation and orientation at ~100 and the composed answer at 55-72 on the moving classes (text: 25). Two follow-ups (jobs 66313163, 66313446): Qwen2.5-7B replicates the copy result with more noise (moving classes 27-31, identity best at 31 of 32 cells) and a stronger probe (72-87 on the moving classes); the paper's chain-of-thought prompt on OLMo-2 moves the answers but mostly not by the gold action (moving classes 27-31, invariant classes down 10-25 points, total accuracy down 7-28), which the orbit metric separates where accuracy only shows a drop. Prompting ladder (jobs 66381682, 66381683; design note section 11): the paper's four worked examples leave OLMo-2's one-word answer on the stated word (moving classes 25-27, identity at all 32 cells, totals within 1.2 of the copy baseline) while the probe improves (80 -> 85); zero-shot chain of thought on Qwen2.5-7B repeats OLMo's accuracy pattern (moving classes 32-41, invariant down 13-23, A-split 70 / 83) by a different wrong operation, the opposite word (D4 best element rot180 at 7 of 16 moving cells) instead of the facing word. Qwen2.5-7B with the same four one-word examples (job 66387547) is NOT a copier: it applies an orientation-triggered substitution (opposite word at "facing away", swapped sides at left / right, copy at "facing toward") to every class, so the moving classes stay at 21-33 while the invariant ones fall (C-split 47.3 / 60.1, A-split 58.9 / 71.4) and its probes do not move (88 / 94); the pre-registered copier prediction failed. OLMo-2 with the paper's four worked chain-of-thought examples (job 66387548) gains 0-9 points on the moving classes (30.5-37.1) and loses another 8-25 on the invariant ones (60-70; C-split 49.6 / 51.8, A-split 67.4 / 78.9), with equivariance error on the invariant classes up to 40-58; the examples teach the form of a conversion sentence, not the group action. Qwen2.5-7B four-shot chain of thought (job 66411230) reaches the ladder's best moving-class numbers, 41.7 / 44.3 on the camera file (chance 25), with the opposite word still the best D4 element at every "facing away" cell. Ladder summary (design note section 11): across all eight prompt configurations the moving classes stay at 21-44 while every configuration that moves the answer loses 10-40 points on the invariant classes, so total accuracy falls with each rung; the rotator reaches 53-99 on the same classes.

A2 (extraction-then-rotate, jobs 66338206 and 66338207, design note section 11): with the rotation taken out of the model's hands, the same two frozen models become equivariant on the relatum-question file (OLMo 61.4 -> 93.3, Qwen 60.9 -> 82.6; the D4 fit picks the gold reflection at every moving cell, equivariance error 7-36 instead of 93-98), so the models can read the scene they cannot rotate. On the camera-question file the decomposition gains 2-3 points only: both models extract the context perspective as "camera" on about 91-94% of the contexts that say "from the car's perspective" whenever the question asks from the observer, while reading the identical contexts correctly (89-92%) under relatum questions, a one-directional leak of the question frame into the extracted context frame. Qwen adds a second failure: on frame-mismatch items it negates the stated relation word (90% of its wrong words are the opposite word), the move that also dominated OLMo's chain-of-thought departures. Context-only extraction (jobs 66365007, 66365008; the LLM never sees the question) removes the leak: the extracted fields become identical across the two question files, and Qwen2.5-7B then reads every field at 96-100 and reaches 95.6 / 96.6 on the C-split (text 60.9 / 62.9) with the gold reflection at every moving cell and equivariance error 10-20, so for Qwen the whole gap to near-perfect answers is rotation plus question-induced interference. OLMo-2 reaches 79.3 / 82.8 the same way (text 61.4 / 65.0) because it reads one of FoREST's two relatum-frame phrasings, "relative to the car", as the camera frame 94% of the time while reading "from the car's perspective" correctly 99.8% of the time. On the A-split, where no frame phrase exists, both models' extract+rotate is 100 / 100 with the R/I bias flip gone.
The report is in progress.

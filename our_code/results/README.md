# Index of result files

Every file here is either a condensed Slurm job output (`*.out`, progress bars and loading messages stripped), a
per-item prediction file (`*.jsonl`, one row per item in the `forest_qa_llm.py` format: `id`, `data`, `pred`, `raw`,
plus `partition` for A3), a summary (`*.json`), or a local score (`*.txt`). "Section" refers to `../forest_c_design.md`,
where each job's pre-registered predictions and their scoring are recorded. The cluster's job numbering restarted at
the end of November, so November jobs have 8-digit ids (65xxxxxx, 66xxxxxx) and the jobs from 2026-11-30 on have short
ids (2358 to 101751). Feature arrays (`*.npy`, `*.npz`) present locally are not committed.

## A1: orbit equivariance on FoREST (section 10) and the prompting ladder (section 11)

| file | script | model, prompt, shots | date | section |
|---|---|---|---|---|
| `qa_66284489_olmo.out`, `olmo_qa_*.jsonl` | `run_qa.sh olmo qa 0` | OLMo-2-7B, one-word, 0 (+ features, probes) | 2026-11-17 | 10, A1 results |
| `qa_66313163_olmo_cot.out`, `olmo_cot_*.jsonl` | `run_qa.sh olmo cot 0` | OLMo-2-7B, CoT, 0 | 2026-11-17 | 10, follow-ups |
| `qa_66313446_qwen.out`, `qwen_qa_*.jsonl` | `run_qa.sh qwen qa 0` | Qwen2.5-7B, one-word, 0 (+ probes) | 2026-11-17 | 10, follow-ups |
| `qa_66381682_qwen_cot.out`, `qwen_cot_*.jsonl` | `run_qa.sh qwen cot 0` | Qwen2.5-7B, CoT, 0 | 2026-11-18 | 11, ladder rungs 1-2 |
| `qa_66381683_olmo_qa4.out`, `olmo_qa4_*.jsonl` | `run_qa.sh olmo qa 4` | OLMo-2-7B, one-word, 4 | 2026-11-18 | 11, ladder rungs 1-2 |
| `qa_66387547_qwen_qa4.out`, `qwen_qa4_*.jsonl` | `run_qa.sh qwen qa 4` | Qwen2.5-7B, one-word, 4 | 2026-11-18 | 11, rung 3 |
| `qa_66387548_olmo_cot4.out`, `olmo_cot4_*.jsonl` | `run_qa.sh olmo cot 4` | OLMo-2-7B, CoT, 4 | 2026-11-18 | 11, rung 4 |
| `qa_66411230_qwen_cot4.out`, `qwen_cot4_*.jsonl` | `run_qa.sh qwen cot 4` | Qwen2.5-7B, CoT, 4 | 2026-11-18 | 11, rung 5 |
| `qa_66158_qwen3.out`, `qwen3_qa_*.jsonl` | `run_qa.sh qwen3 qa 0` | Qwen3-8B (thinking off), one-word, 0 (+ probes) | 2026-12-02 | 13, Q1 |
| `qa_161264_gemma.out` | `run_qa.sh gemma` | Gemma-3-12B-it, one-word, 0 (+ probes); predictions `gemma_qa_*.jsonl` still on the cluster | 2026-12-03 | Results of the 2026-12-03 GPU jobs; GM1, GM2 |
| `qa_161266_llama.out` | `run_qa.sh llama` | Llama-3.1-8B-Instruct, one-word, 0 (+ probes); predictions `llama_qa_*.jsonl` still on the cluster | 2026-12-03 | Results of the 2026-12-03 GPU jobs; L1 |
| `qa_departures_ladder.txt` | `qa_departures.py` | per-item departure analysis of the six CoT / few-shot runs | 2026-11-19 | 11, ladder summary |

Each `*_total.jsonl` group has four files: `A-split_QA_camera`, `A-split_QA_relatum`, `C-split_QA_camera`,
`C-split_QA_relatum`. Re-score with `python -I ../forest_orbits.py --data ../../FoREST/Dataset --no-selfcheck --preds <file>`.

## A2: extraction-then-rotate (section 11)

| file | script | model, variant | date | section |
|---|---|---|---|---|
| `a2_66338206_olmo_ext.out`, `olmo_ext_*.jsonl` | `run_a2.sh olmo` | OLMo-2-7B, six fields (question visible) | 2026-11-17 | 11, A2 results OLMo |
| `a2_66338207_qwen_ext.out`, `qwen_ext_*.jsonl` | `run_a2.sh qwen` | Qwen2.5-7B, six fields | 2026-11-17 | 11, A2 results Qwen |
| `a2_66365007_olmo_extctx.out`, `olmo_extctx_*.jsonl` | `run_a2.sh olmo ctx` | OLMo-2-7B, context only (five fields) | 2026-11-18 | 11, context-only OLMo |
| `a2_66365008_qwen_extctx.out`, `qwen_extctx_*.jsonl` | `run_a2.sh qwen ctx` | Qwen2.5-7B, context only | 2026-11-18 | 11, context-only Qwen |
| `a2_66159_qwen3_extctx.out`, `qwen3_extctx_*.jsonl` | `run_a2.sh qwen3 ctx` | Qwen3-8B, context only | 2026-12-02 | 13, Q2 |

The `*_ext*_*.jsonl` rows carry the extracted fields and the rotator's answer; `python -I ../score_extract.py` re-scores
the fields and the error attribution; `python -I ../a2_ctx_leak.py <relatum file> <camera file>` re-runs the leak check.

## A3: LoRA with the orbit-consistency term on FoREST (section 12)

| file | script | model, conditions | date | section |
|---|---|---|---|---|
| `a3_2358_olmo_A.out` | `run_a3.sh olmo A` | OLMo-2, base / sup / sup+cons, labels withheld at "right" | 2026-11-30 | 12, jobs A and B |
| `a3_2359_olmo_B.out` | `run_a3.sh olmo B` | OLMo-2, cons / supall / supall+cons | 2026-11-30 | 12, jobs A and B |
| `a3_4099_olmo_C_labfront.out` | `run_a3.sh olmo C front` | OLMo-2, sup / sup+cons with labels at "front" only | 2026-11-30 | 12, job C |
| `a3_12536_qwen_C_labfront.out` | `run_a3.sh qwen C front` | Qwen2.5, labels at "front" only | 2026-12-01 | 12, Qwen replication |
| `a3_12537_qwen_A.out` | `run_a3.sh qwen A` | Qwen2.5, base / sup / sup+cons | 2026-12-01 | 12, Qwen replication |
| `a3_65410_olmo_W_labfront.out` | `run_a3.sh olmo W front 0.1,0.3,3,10` | OLMo-2, consistency-weight sweep, labels at "front" | 2026-12-02 | 12, weight sweep |
| `a3_100875_olmo_W_seeds.out` | `run_a3.sh olmo W front 1,10 1,2` | OLMo-2, weights 1 and 10 at seeds 1 and 2 | 2026-12-02 | 12, seed check |
| `a3_160509_qwen_B.out` | `run_a3.sh qwen B` | Qwen2.5, cons / supall / supall+cons | 2026-12-03 | Results of the 2026-12-03 GPU jobs; QB1-QB3 |
| `a3_160510_qwen_W_seeds.out` | `run_a3.sh qwen W front 1,10 1,2` | Qwen2.5, weights 1 and 10 at seeds 1 and 2 | 2026-12-03 | Results of the 2026-12-03 GPU jobs; QS1-QS3 |
| `a3_{olmo,qwen}_<condition>.json`, `_preds.jsonl` | written by `lora_forest.py` | per-condition summaries and predictions (`partition` field: indist / object / template / both / A-split) | | 12 |

Condition names: `base`, `sup`, `sup+cons`, `cons`, `supall`, `supall+cons` (labels withheld at "right" for `sup*`);
`labfront_sup`, `labfront_sup+cons` (labels at "front" only); `labfront_w<weight>_sup+cons` (sweep, seed 0);
`labfront_w<weight>_s<seed>_sup+cons` (seed check). Re-score a partition with
`python -I ../forest_orbits.py ... --subset --partition template,both --preds <preds.jsonl>`.

## Section 13: Gemini and the stratified subset

| file | produced by | contents | date |
|---|---|---|---|
| `gemini_subset.json` | `gemini_subset.py` (seed 0) | 1,000 item ids: 250 complete orbits, 62-63 per file, classes in proportion | 2026-11-30 |
| `gemini35lite_nothink_strict.jsonl`, `_score.txt` | `gemini_qa.py --max-tokens 16` | Gemini 3.5 Flash Lite, no thinking, the paper's 16-token protocol (197 non-answers) | 2026-11-30 to 12-01 |
| `gemini35lite_nothink.jsonl`, `_score.txt` | `gemini_qa.py --redo-nonanswer --max-tokens 512` | same run with the non-answers re-queried at 512 tokens; the G1 file | 2026-12-02 |
| `gemini35lite_think.jsonl`, `_score.txt` | `gemini_qa.py --thinking low --max-tokens 1024` | Gemini 3.5 Flash Lite, thinking on (low); the G2 / G3 file, 1,000 rows, complete 2026-12-04 (three daily quotas; 15 network-error rows re-queried in a last pass) | 2026-12-02 to 12-04 |
| `gemini36flash_nothink.jsonl` | `gemini_qa.py` | 16-row smoke test from the 2026-11-30 key check (Gemini 3.6 Flash answered; the run was not continued because the daily quota was given to 3.5 Flash Lite); not used in any table | 2026-11-30 |
| `subset_rescore_{olmo,qwen,qwen3}_{qa,extctx}.txt` | `forest_orbits.py --subset` | the open models' one-word and context-only extract+rotate rows re-scored on the subset (the rows Gemini is compared with) | 2026-12-02 |

## A4 Stage 1: FoREST-C, planar (sections 7-8)

| file | script | contents | date | section |
|---|---|---|---|---|
| `qwen3_65583890.out`, `qwen3_65584900.out` | Nov 6 scripts | Qwen3-8B first zero-shot and CoT runs on FoREST-C | 2026-11-06 | 8, Qwen3 first attempts |
| `qwen3_relatum_2000.jsonl`, `qwen3_cot_relatum_2000.jsonl`, `qwen3_cotbins_relatum_2000.jsonl`, `qwen3_num_relatum_2000.jsonl`, `qwen3_numrule_relatum_2000.jsonl` | `forest_c_llm.py` | Qwen3-8B on the 2,000-item base set: one-word, CoT, CoT + bin ranges, degrees binned in code, degrees + operation hint (21.5 Qwen2.5 one-word; 46.8 / 72.2 / 67.5 / 87.7) | 2026-11-06 to 11-07 | 8, zero-shot ladder |
| `qwen3_num_base.jsonl`, `qwen3_num_orbit.jsonl`, `qwen3_rich_*.jsonl`, `qwen3_orbit.jsonl` | `run_numfeats.sh`, `run_rich.sh` | item files behind the number-token and rich digit-token features (arrays not committed) | 2026-11-07 | 8 |
| `headolmo_65618727.out` | `run_head_olmo.sh` | OLMo-2 Stage 1 heads, 3 seeds | 2026-11-07 | 8, OLMo third family |
| `final_65619637_qwen.out`, `final_65619639_qwen3.out`, `final_65619640_olmo.out` | `run_final.sh` | five-seed tables, three models, last-token and number-token features | 2026-11-07 | 8, final tables |
| `vnfill_159841_qwen.out`, `vnfill_159842_qwen3.out` | `run_vnfill.sh` | wave-1 VN head on the Stage 1 cells it was never run on (extrap + pairs, number tokens), 5 seeds | 2026-12-03 | Stage 1 fill results, part 1 |
| `vnfill_159843_olmo_timeout.out` | `run_vnfill.sh olmo` | OLMo: two seeds of the check block only, then the 3 h limit (torch at 36 threads on 8 cores); the two seeds reproduce the logged cell; rerun as job 175552 | 2026-12-03 | Results of the 2026-12-03 GPU jobs, last paragraph |
| `canon_65626033.out` | `run_canon.sh` | levers 1 (readout consistency) and 2 (test-time canonicalisation) | 2026-11-07 | 8, levers |
| `reach_65636888_qwen.out`, `reach_65636890_olmo.out` | `run_reach.sh` | reach of the consistency pairs | 2026-11-07 | 8, wave 2 |
| `eff_65636889_qwen.out` | `run_eff.sh` | data efficiency of the spanning pairs | 2026-11-07 | 8, wave 2 |
| `feats2_65636887_olmo.out`, `beta_65636891_olmo.out` | `run_feats2.sh`, `run_beta.sh` | locatum-orbit features; the second rotation fixes beta; layer sweep | 2026-11-07 | 8, wave 2 |
| `patch_65636892_olmo.out` | `run_patch.sh` | activation patching of the theta token | 2026-11-07 | 8, wave 2 |
| `compose_65645441_olmo.out` | `run_compose.sh` | composition of two rotations | 2026-11-07 | 8, wave 3 |
| `lora_65647039_olmo.out` | `run_lora.sh` | LoRA + consistency on FoREST-C (sup 79.6 -> sup+cons 92.2; the A3 recipe, first run) | 2026-11-07 | 8, wave 3 |
| `vnk_65654283_qwen.out`, `vnk_65654284_olmo.out` | wave 4 scripts (history, f45a229) | the lifted-arrow VN head | 2026-11-07 to 11-08 | 8, wave 4 |
| `vnk2_65666493_qwen.out`, `vnk2_65666494_olmo_partial.out` | wave 4b | three checks before claiming the result (OLMo job hit its time limit) | 2026-11-08 | 8, wave 4b |
| `vnk3_qwen.out`, `vnk3_65699080_olmo.out`, `vnk4_65699081_olmo.out` | wave 4c | architecture-side and data-side fixes | 2026-11-08 | 8, wave 4c |
| `paired_65701326_olmo.out` | `run_paired.sh` | fixed-protocol paired comparison of the heads | 2026-11-08 | 8, wave 4d |
| `vt15_65704399_olmo.out` | `run_vt15.sh` | deviation percentiles, vntrust at 15 seeds | 2026-11-08 | 8, wave 4e |
| `vn5_65854556_olmo.out` | `run_vn5.sh` | wave-5 fixes (vnhyb introduced) | 2026-11-10 | 8, wave 5 |
| `vh15_65867889_olmo.out` | `run_vh15.sh` | the 15-seed confirmation: decomp vs vntrust vs vnhyb, and the VN heads vs the mlp | 2026-11-10 | 8, wave 5b |

## A4 Stage 2: FoREST-C3, SO(3) (the "Stage 2" sections)

| file | script | contents | date | section |
|---|---|---|---|---|
| `c3feats_66227686_olmo.out` | `run_c3_feats.sh olmo` | generation, zero-shot six-way, features | 2026-11-16 | Stage 2 results, part 1 |
| `c3heads_66250765_olmo.out` | `run_c3_heads.sh olmo` | mlp / naive / frame / vn3 / lie3 / vnall3, number tokens and last token, decision gate | 2026-11-16 | Stage 2 results, part 2 |
| `c3lie_66259349_olmo.out` | `run_c3_lie.sh olmo` | Stage 2b: four more bracket placements (lie3a, liefu3, lied3, lieonly3) | 2026-11-17 | Stage 2b results |
| `c3hyb_100876_olmo.out` | `run_c3_hyb.sh olmo` | Stage 2c: hyb3 and vnd3 (single-lift locatum readout) | 2026-12-02 | Stage 2c results |
| `c3cfeats_101750_olmo.out` | `run_c3c_feats.sh olmo` | Stage 2d: corners rendering, generation, zero-shot, features | 2026-12-02 | Stage 2d results, part 1 |
| `c3cheads_101751_olmo.out` | `run_c3c_heads.sh olmo` | Stage 2d: the heads on the corners rendering | 2026-12-02 | Stage 2d results, part 2 |
| `c3full_175553_olmo_num.out` | `run_c3_full.sh olmo num` | the single-job Stage 2 table, digit-token set: eight heads, five seeds, paired tests vs frame and vs mlp | 2026-12-03 | Stage 2 full table, part 1 |
| `c3full_210960_olmo_corners.out` | `sbatch --exclude=gl3133,gl3048 run_c3_full.sh olmo corners` | the single-job Stage 2 table, corners set complete: eight heads, five seeds, paired tests vs frame and vs mlp; every logged cell reproduced, lie3 cell new | 2026-12-04 | Stage 2 full table, part 4 |
| `c3full_175555_olmo_corners.out` | `run_c3_full.sh olmo corners` | the single-job Stage 2 table, corners set: mlp, naive, frame (5 seeds) and vn3 seeds 0-2, then the 4 h limit on a slow node (gl3048); mlp and frame reproduce Stage 2d; naive fills its cell | 2026-12-03 | Stage 2 full table, part 3 |
| `vnfill_175552_olmo_block1.out` | `run_vnfill.sh olmo "1 2 3"` | OLMo VN head: block 1 (last token, extrap + span), block 2 (number tokens: random, extrap, objects) and block 3 seeds 0-3, then the 4 h limit (gl3133, ~10 min a run); every row equals 182140-182143 | 2026-12-03 | Stage 1 fill results, part 2 |
| `vnfill_182140_olmo_2a.out` | `run_vnfill.sh olmo 2a` | OLMo VN head, number tokens, random split, 5 seeds (2.5 min) | 2026-12-03 | Stage 1 fill results, part 2 |
| `vnfill_182141_olmo_2b.out` | `run_vnfill.sh olmo 2b` | OLMo VN head, number tokens, strict extrapolation, 5 seeds | 2026-12-03 | Stage 1 fill results, part 2 |
| `vnfill_182142_olmo_2c.out` | `run_vnfill.sh olmo 2c` | OLMo VN head, number tokens, objects split, 5 seeds | 2026-12-03 | Stage 1 fill results, part 2 |
| `vnfill_182143_olmo_3.out` | `run_vnfill.sh olmo 3` | OLMo VN head, number tokens, extrap + spanning pairs, 5 seeds | 2026-12-03 | Stage 1 fill results, part 2 |
| `c3full_175554_olmo_lt.out` | `run_c3_full.sh olmo lt` | the single-job Stage 2 table, last-token set: eight heads, five seeds, paired tests vs frame and vs mlp; every logged cell reproduced | 2026-12-03 | Stage 2 full table, part 2 |
| `c3full_159948_olmo_timeout.out` | `run_c3_full.sh olmo` | the single-job Stage 2 table: digit-token set up to vnd3 seed 3, then the 4 h limit (same thread cause); rerun per set as jobs 175553-175555 | 2026-12-03 | Results of the 2026-12-03 GPU jobs, last paragraph |

# Rotate the Answer: fine-tuning results

This document summarizes the **new local fine-tuning pilots**. Fine-tuning improved the small Qwen pilot, but the 7B base experiment did **not establish a reliable improvement** over its original checkpoint.

## Models and training

We trained **LoRA adapters**: small additional weights, with the original model weights frozen. There were **27 completed runs**: three models, three training methods, and three random seeds (0, 1, 2).

- **Latest experiment:** `Qwen/Qwen2.5-7B`, the pretrained **base** checkpoint, using plain completion prompts.
- **Earlier pilot:** `Qwen/Qwen2.5-0.5B-Instruct`, using chat prompts.
- **Earlier pilot:** `allenai/OLMo-2-0425-1B-Instruct`, using chat prompts. Its released name is 1B; the loaded model has about 1.48 billion parameters.

Every run used 60 optimizer updates, 240 example presentations including repeats, LoRA rank 8, and learning rate 0.0001. The Qwen 7B adapter trained 5,046,272 parameters. The three methods were:

1. **Front-only:** train on the front-facing version of each selected question.
2. **Rotations:** train on front-facing and rotated versions, with the correct answer labels.
3. **Rotations + consistency:** use the same augmented batches, plus a Jensen–Shannon loss encouraging the predicted answer distributions to follow the known rotation mapping; its weight was fixed at 1.

## Data and evaluation

Training used **FoREST C-split**, which explicitly states the frame of reference and has one intended answer. Both camera and reference-object perspectives were included, from `C-split_QA_camera_total.json` and `C-split_QA_relatum_total.json`. These pilots did not fine-tune on A-split.

For each seed, the training pool contained 256 questions: 64 groups of the same question under four orientations, drawn from 59–62 distinct physical scenes. All orientations and both perspectives of a scene stayed in the same partition. Training and evaluation scenes did not overlap.

The main test used held-out scenes with the training object/wording distribution: **128 observations per seed, 384 pooled observations from 65 unique physical scenes**. Repeated scenes across seeds are not independent examples. Separate tests withheld objects (sheep, chair, horse), first-person wording (`me`/`my`), or both; their scores are included in the supporting CSV.

The original and adapted models answered exactly the same test questions within each model experiment. Scoring selected the most likely of **front, back, left, right**. The figures below are restricted four-choice accuracy; they do not measure free-form generation.

## Results

Main held-out accuracy (%); “Original” means the checkpoint before our LoRA training.

| Model | Original | Front-only | Rotations | Rotations + consistency |
|---|---:|---:|---:|---:|
| Qwen 7B base | 61.72 | 58.59 | 61.20 | 62.24 |
| Qwen 0.5B Instruct | 47.92 | 57.03 | 58.07 | 57.55 |
| OLMo 1B Instruct | 57.29 | 58.07 | 60.16 | 60.94 |

## Simple interpretation

- **Qwen 7B base:** rotations + consistency increased accuracy by **0.52 percentage points**. The 95% confidence interval for the change is **−1.29 to +2.32 points**, so the improvement is inconclusive. Front-only training reduced accuracy. The consistency term added 1.04 points over rotations alone, but did not establish a gain over the original checkpoint.
- **Qwen 0.5B Instruct:** rotations increased accuracy by **10.16 points** (95% interval **+4.95 to +15.98**). Fine-tuning helped on this test; adding consistency did not improve accuracy beyond rotations alone.
- **OLMo 1B Instruct:** rotations + consistency increased accuracy by **3.65 points** (95% interval **−0.25 to +7.93**). This improvement is also inconclusive.

For Qwen 7B, overall accuracy hides a persistent difficulty on questions whose answer must change with orientation:

| Qwen 7B case type | Original | Rotations + consistency |
|---|---:|---:|
| Answer must change | 24.48% | 26.04% |
| Answer stays fixed | 98.96% | 98.44% |

Four-choice chance is 25%. The 7B model therefore still performs near chance on the cases that require an answer transformation. **This pilot does not demonstrate reliable learned rotation reasoning.** Consistency means answers follow the required mapping across orientations; a model can start from a wrong direction and remain consistent but incorrect.

These are short 60-update pilots, not convergence studies. Confidence intervals resample whole physical scenes (4,000 paired bootstrap samples), keeping repeated observations together; they do not estimate uncertainty from retraining. Model family, base/Instruct status, prompts, and precision differ across models, so this is not a controlled comparison of model size.

## Supporting files

[PDF version](report/finetuning_results.pdf) · [Results CSV](our_code/results/finetuning_summary/metrics.csv) · [Experiment metadata and source hashes](our_code/results/finetuning_summary/summary.json)

All reported numbers come from saved experiment outputs. The CSV includes every training method and all four test partitions; validation is excluded. The JSON records checkpoint revisions, training budgets, confidence intervals, and hashes of the source results. These files summarize the new pilots separately from the repository’s earlier experiments.

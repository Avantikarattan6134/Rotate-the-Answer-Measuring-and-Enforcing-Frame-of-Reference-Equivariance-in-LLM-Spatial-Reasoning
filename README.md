# Rotate the Answer: Measuring and Enforcing Frame-of-Reference Equivariance in LLM Spatial Reasoning

CSE 595 (NLP, Fall 2026) final project, Topic 5: spatial reasoning and perspective taking. Anchor paper:
FoREST ([Premsri & Kordjamshidi, EMNLP 2025](https://github.com/HLR/FoREST)).

A perspective shift in a frame-of-reference (FoR) question is a group action: with the relatum facing one of
four directions, the four answers {front, left, back, right} are the orientations of a square, and converting a
camera-frame relation into the relatum's own frame is an element of the dihedral group D4. A correct reasoner is
*equivariant*: rotate the scene and the answer rotates with it. This repository measures how far LLMs are from that,
locates the failure, and tests three ways of enforcing the symmetry (a deterministic rotator, a consistency-regularised
LoRA, and equivariant heads on frozen features for a continuous-orientation extension of the benchmark).

Everything here was run between 2026-11-03 and 2026-12-04 on Great Lakes (one GPU at a time) and on a laptop (Gemini free
tier). Every number in this file is traced to a job output in `our_code/results/` and to a dated entry in the lab log
`our_code/forest_c_design.md`; the section numbers below refer to that log. Every experiment was pre-registered in the
log before the job was submitted and scored afterwards, failures included (see "Pre-registration record").

The upstream FoREST repository is not included. Clone it next to `our_code/` as `FoREST/` to re-run anything that reads
the original benchmark.

---

## Research questions and answers

| | Question (from the proposal) | Answer (where it is shown) |
|---|---|---|
| RQ1 | How far are LLMs from FoR equivariance, measured directly? | All the way. On FoREST, OLMo-2-7B and Qwen2.5-7B zero-shot copy the stated relation word at every orientation: equivariance error 98-100 on the classes whose answer must move with the orientation and 0-4 on the classes whose answer must not. Their 61-65 accuracy is the copy baseline (62.5 / 65.5), and FoREST's R%/I% bias statistic flips from 99% R to 99% I between the two question files, because copying is scored as a different reading in each. No prompt in an eight-configuration ladder moves the moving classes above 44 (chance 25), and every prompt that moves the answer at all loses 10-40 points on the invariant classes. Llama-3.1-8B and Gemma-3-12B (zero-shot, added 2026-12-03) are at chance on the moving classes too (22-31) and 8-32 points below the copy baseline on the invariant ones: partial copiers that answer the opposite word on the relatum file's relative classes. (A1, sec. 10-11) |
| RQ2 | Is the failure in reading the scene or in rotating it? | Rotating. Asked to fill five fields from the context alone, the same frozen models read the scene at 93-100 per field and a deterministic rotator then gives 95.6 / 96.6 (Qwen2.5), 100 / 100 (Qwen3-8B) and 79.3 / 82.8 (OLMo-2, which misreads one frame phrase) on the C-split, against 61-65 end to end. The last-token hidden state carries the relation and the orientation linearly at 99.7-100 and the composed answer at 55-87 on the moving classes. (A2, sec. 11; probes in sec. 10) |
| RQ3 | Can equivariance be enforced by training on the discrete group, and does it generalise? | Yes, with one cost. LoRA with an orbit-consistency term takes a model labelled at ONE orientation from 0 / 0 to 100 / 100 at the three unlabelled orientations, on seen and held-out objects, on both models. Every model that fully learns the conversion (by labels or by the term) also applies it to first-person-wording items whose answer should be copied: 96.7 for labels alone against 49-93 over nine runs (mean 75, SD 13), a seed effect, not a weight effect. (A3, sec. 12) |
| RQ4 | With continuous orientation (SO(2), then SO(3)), can an equivariant head on LLM features succeed where prompting fails? | Yes for the decomposition, no for the neuron type. On FoREST-C the one-word models are at chance (21-23 four-way, 13-17 six-way) while a head that reads the stated angles out of the frozen features and composes them exactly reaches 99-100 (number tokens) and 78-94 (last token). Vector-Neuron and Lie-Neuron layers never beat the exact composition; within the equivariant family the VN trust gate (SO(2)) and the Lie bracket (SO(3), implicit frame) buy consistency along the orbit, and the bracket is worth +2.2 points only when the frame must be assembled from stated parts. (A4, sec. 1-8 and the Stage 2 sections) |

---

## Results at a glance

All FoREST numbers are accuracy (%) on the C-split QA files unless stated. "Moving" = the two classes whose gold answer
changes along the orientation orbit (relatum-perspective file: external and internal relative; camera-perspective file:
external and internal intrinsic); "invariant" = the other two, whose gold answer is the stated word. Chance on a moving
class is 25; the copy baseline is 25 on moving and 100 on invariant classes.

### 1. FoREST, end-to-end text answers vs. the rotator (sec. 11, ladder summary; jobs in the table)

| model | prompt | shots | moving (rel: ext / int; cam: ext / int) | invariant (rel; cam) | all C (rel / cam) | A-split (rel / cam) | job |
|---|---|---|---|---|---|---|---|
| OLMo-2-7B | one-word | 0 | 25.4 / 25.4; 25.4 / 25.4 | 97.0 / 100; 97.0 / 100 | 61.4 / 65.0 | 97.0 / 98.7 | 66284489 |
| OLMo-2-7B | one-word | 4 | 26.9 / 25.4; 25.1 / 25.0 | 98.0 / 98.6; 97.4 / 99.4 | 62.4 / 64.3 | 89.7 / 96.1 | 66381683 |
| OLMo-2-7B | CoT | 0 | 31.5 / 29.7; 30.4 / 27.5 | 73.5 / 85.9; 81.2 / 89.4 | 53.1 / 58.2 | 69.6 / 82.8 | 66313163 |
| OLMo-2-7B | CoT | 4 | 33.8 / 37.1; 30.5 / 36.9 | 65.7 / 60.4; 70.0 / 64.2 | 49.6 / 51.8 | 67.4 / 78.9 | 66387548 |
| Qwen2.5-7B | one-word | 0 | 27.4 / 27.5; 29.6 / 30.7 | 94.1 / 97.1; 90.6 / 95.1 | 60.9 / 62.9 | 93.0 / 94.6 | 66313446 |
| Qwen2.5-7B | one-word | 4 | 30.7 / 21.1; 33.3 / 27.3 | 61.9 / 88.9; 81.9 / 94.1 | 47.3 / 60.1 | 58.9 / 71.4 | 66387547 |
| Qwen2.5-7B | CoT | 0 | 32.3 / 33.6; 38.6 / 41.4 | 71.0 / 75.0; 77.7 / 75.0 | 52.0 / 59.7 | 70.3 / 82.9 | 66381682 |
| Qwen2.5-7B | CoT | 4 | 36.7 / 35.7; 41.7 / 44.3 | 72.6 / 72.7; 65.4 / 58.5 | 54.6 / 54.2 | 61.0 / 74.5 | 66411230 |
| Qwen3-8B (no thinking) | one-word | 0 | 25.9 / 27.0; 26.4 / 30.9 | 59.9 / 82.8; 50.8 / 66.0 | 44.3 / 40.9 | 43.3 / 60.1 | 66158 |
| Gemma-3-12B-it | one-word | 0 | 25.7 / 22.3; 26.4 / 24.2 | 81.3 / 89.5; 86.6 / 91.6 | 53.8 / 59.1 | 64.2 / 95.2 | 161264 |
| Llama-3.1-8B-Instruct | one-word | 0 | 30.8 / 27.7; 26.4 / 26.2 | 73.9 / 83.0; 67.6 / 72.5 | 52.7 / 48.9 | 55.0 / 80.1 | 161266 |
| copy baseline (answer = the stated relation) | copy | - | 25 everywhere | 100 everywhere | 62.5 / 65.5 | 100 / 100 | - |
| OLMo-2-7B | extract + rotate (context only) | 2 | 96.4 / 66.6; 64.9 / 52.9 | 66.0 / 64.6; 100 / 94.5 | 79.3 / 82.8 | 100 / 100 | 66365007 |
| Qwen2.5-7B | extract + rotate (context only) | 2 | 98.7 / 97.1; 93.3 / 87.5 | 93.4 / 87.3; 100 / 100 | 95.6 / 96.6 | 100 / 100 | 66365008 |
| Qwen3-8B | extract + rotate (context only) | 2 | 100 / 100; 100 / 100 | 100 / 100; 100 / 100 | 100 / 100 | 100 / 100 | 66159 |

The D4 fit names the operation each text configuration applies: the identity (copy) for OLMo one-word at 0 and 4 shots;
the facing word (swap L/R at the side orientations) for OLMo CoT; the opposite word (rot180 at "facing away") for every
Qwen2.5 configuration except zero-shot one-word, and for Qwen3-8B, Gemma-3 and Llama-3.1 zero-shot (Llama also swaps
left and right on the camera file). None is the gold reflection at more than 2 of 16 moving cells. Linear probes on the
last token recover relation and orientation at 99.6-100 on all five models and the composed answer at 55-72 (OLMo),
72-87 (Qwen2.5), 85-87 (Qwen3), 72-85 (Gemma), 61-82 (Llama) on the moving classes.

### 2. Gemini and the open models on the same 1,000-item stratified subset (sec. 13)

250 complete orbits, `results/gemini_subset.json`; sampling error about +-5 points per file. Gemini 3.5 Flash Lite,
paper's prompt, temperature 0, 16-token non-answers re-queried at 512 tokens (strict-protocol file kept alongside).

| run | C relatum moving (ext / int) | invariant (ext / int) | all | C camera moving (ext / int) | invariant (ext / int) | all | A rel / cam |
|---|---|---|---|---|---|---|---|
| OLMo-2 one-word | 25.0 / 25.0 | 96.3 / 100 | 60.9 | 25.0 / 25.0 | 100 / 100 | 63.1 | 96.8 / 99.2 |
| Qwen2.5 one-word | 33.3 / 31.2 | 95.4 / 100 | 64.5 | 31.5 / 25.0 | 92.0 / 93.8 | 61.9 | 96.4 / 94.0 |
| Qwen3-8B one-word, no thinking | 27.8 / 37.5 | 57.4 / 75.0 | 44.4 | 25.9 / 6.2 | 43.8 / 50.0 | 34.1 | 42.3 / 58.3 |
| Gemini 3.5 Flash Lite, no thinking | 46.3 / 43.8 | 85.2 / 93.8 | 66.1 | 44.4 / 37.5 | 93.8 / 75.0 | 67.9 | 89.5 / 98.0 |
| Gemini 3.5 Flash Lite, thinking (low) | 57.4 / 62.5 | 93.5 / 100 | 76.2 | 59.3 / 31.2 | 91.1 / 87.5 | 73.4 | 87.1 / 98.4 |
| OLMo-2 extract + rotate | 95.4 / 93.8 | 66.7 / 68.8 | 81.0 | 56.5 / 31.2 | 100 / 100 | 77.0 | 100 / 100 |
| Qwen2.5 extract + rotate | 99.1 / 100 | 99.1 / 81.2 | 98.0 | 100 / 93.8 | 100 / 100 | 99.6 | 100 / 100 |
| Qwen3-8B extract + rotate | 100 / 100 | 100 / 100 | 100 | 100 / 100 | 100 / 100 | 100 | 100 / 100 |

Gemini without thinking is a partial copier (best one-word answerer on the moving classes, worst-but-one on the invariant
ones) and 30-55 points below the extract-then-rotate pipelines. Its dominant rule on the relatum-perspective relative
items is "swap left and right at every orientation", the same rule the one-orientation LoRA learns from labels alone.
With thinking on (low) the moving classes rise 11-19 points on the relatum file and 15 on the camera external-intrinsic
class, and the invariant classes do not pay for it (91.1 / 87.5 against 93.8 / 75.0): G2 held in part (the rise, not the
predicted invariant drop). At the side orientations the thinking model turns the frame with the wrong handedness (best
element a rotation where the gold is a reflection). It stays 37-63 points under the extract-then-rotate pipelines (G3 held).

### 3. A3: LoRA with the orbit-consistency term on FoREST (sec. 12; OLMo jobs 2358, 2359, 4099, 65410, 100875; Qwen jobs 12536, 12537, 160509, 160510)

Moving-class accuracy at the orientation(s) that were never labelled (in-distribution partition, relatum / camera file)
and accuracy on the camera-perspective items of the held-out first-person wording ("from my perspective"), whose gold
answer is a copy.

| labels | condition | OLMo-2: unlabelled orient. | OLMo-2: first-person camera | Qwen2.5: unlabelled orient. | Qwen2.5: first-person camera |
|---|---|---|---|---|---|
| none | base (zero-shot) | 1.3 / 3.7 | 99.7 | 27-31 over all orientations (copier) | - |
| front only | sup | 0.4 / 0.0 | 96.7 | 1.3 / 2.7 | 87.7 |
| front only | sup + cons | **100 / 100** | 61.5 (seed 0; 49-93 over 9 runs, mean 75) | **100 / 100** | 52.7 (seed 0; 26.5-60.6 over 5 runs, mean 44.5) |
| front, left, back | sup | 86.7 / 95.6 | 93.3 | 100 / 100 | 28.6 |
| front, left, back | sup + cons | 100 / 100 | 39.5 | 100 / 100 | 47.9 |
| all four | sup | 100 / 100 | 100 | 100 / 100 | 25.8 |
| all four | sup + cons | 100 / 100 | 73.5 | 100 / 100 | 34.5 |
| none | cons only | 30.7 / 21.5 (chance everywhere) | 22.3 | 29.3 / 24.4 (chance everywhere) | 24.0 |

Held-out objects cost nothing (within 1 point of in-distribution in every condition). The D4 fit on the collapsed
first-person items shows exactly the relatum-perspective conversion applied where it should not be: the models learn a
lexical gate on the frame phrase ("camera / observer -> copy, anything else -> convert"), not the perspective relation.
A consistency-weight sweep (0.1 to 10) and a three-seed check at weights 1 and 10 show the unlabelled-orientation result
in nine of nine runs (>= 96) and the first-person cost in every run, with a run-to-run SD of about 13 points and no
relation to the weight. Qwen2.5 (2026-12-03): with every orientation labelled it collapses the first-person items
WITHOUT the term (25.8; OLMo 100) and the term raises them (34.5); its own seed check gives 100 at the unlabelled
orientations in four of four further runs and first-person values of 26.5-60.6 over five runs (mean 44.5, SD 12). The
gate is installed by whatever teaches the conversion most completely; on Qwen that is the labels themselves.

### 4. A4: FoREST-C, continuous orientation, heads on frozen features

**Stage 1 (planar, SO(2); sec. 7-8).** Relatum facing theta and locatum bearing beta stated as integer degrees; answer
beta' = (beta - theta) mod 360 as a 4-way bin and as an angle. Zero-shot one-word: Qwen2.5-7B 21.5, OLMo-2-7B 22.9
(chance 25; ignore-orientation baseline 23.3). Qwen3-8B with CoT 46.8, with the bin ranges stated 72.2, answering in
degrees and binned in code 67.5, with the subtraction rule stated in the prompt 87.7: when it subtracts it is exact, and
a quarter of the time it does not recognise that the facing must be applied. Heads on the frozen last-token state,
5 seeds (bin accuracy; `decomp` = two readouts + exact subtraction):

| features | split | mlp | decomp | VN (wave 1) |
|---|---|---|---|---|
| Qwen2.5 last token | random / objects / extrapolation (theta >= 270 unseen) | 90.9 / 86.9 / 59.4 | 92.7 / 88.7 / 50.0 | 88.9 / 82.3 / 51.8 |
| Qwen2.5 last token | extrapolation + unlabelled spanning pairs | 91.6 | 91.2 | 90.7 |
| Qwen2.5 number tokens | random / objects / extrap / extrap + pairs | 96.1 / 93.5 / 46.9 / 96.0 | 98.3 / 98.0 / 33.4 / 97.8 | 91.8 / 88.1 / 58.7 / 93.7 |
| Qwen3-8B last token | random / objects / extrap / extrap + pairs | 85.1 / 81.0 / 47.7 / 83.7 | 86.7 / 84.8 / 42.4 / 84.2 | 78.4 / 72.5 / 48.4 / 77.5 |
| Qwen3-8B number tokens | random / objects / extrap / extrap + pairs | 96.1 / 96.4 / 55.4 / 96.8 | 98.5 / 97.7 / 48.5 / 97.7 | 92.7 / 94.3 / 55.7 / 96.3 |
| OLMo-2 last token | random / objects / extrap / extrap + pairs | 88.2 / 78.0 / 55.0 / 85.0 | 89.0 / 79.4 / 36.5 / 85.7 | 84.0 / 65.8 / 55.7 / 81.9 |
| OLMo-2 number tokens | random / objects / extrap / extrap + pairs | 97.0 / 96.2 / 38.4 / 96.6 | 99.2 / 98.8 / 27.3 / 99.2 | 92.5 / 91.9 / 46.5 / 96.0 |

The VN column is the wave-1 VN head (`vn_head.py`, 5000 steps). Its cells for the spanning-pair split and the number-token
features were not part of the 2026-11-07 tables (the head had come out worst on last-token features, so the later splits
ran with `mlp` and `decomp` only) and were filled on 2026-12-03 by `run_vnfill.sh` with the same data, seeds and step
count (jobs 159841-159843; predictions V1-V4 in the design note). Readings: the spanning pairs work for the VN head too
(Qwen2.5 90.7 against 91.6 for the mlp; on Qwen3 the gap is 6 points, on OLMo-2 3 points with one seed at 72.2); on number tokens the VN head stays 3-5 points under
the mlp in range and never reaches `decomp`, but it is the best head on strict extrapolation there on all three models (58.7 / 55.7 / 46.5 against
46.9 / 55.4 / 38.4 for the mlp and 33.4 / 48.5 / 27.3 for `decomp`), which is still a failure of every head. The redesigned VN head
returned as `vnhyb` in waves 4-5b (below).

No head extrapolates to an unseen facing range (the LLM state does not factorise into a theta part and a beta part), and
a consistency loss on unlabelled orbit pairs that cross into the unseen range restores in-distribution accuracy; 3% of
those pairs (about 190) recover 60-75% of the gap. Test-time canonicalisation (predict on the orbit sibling whose facing is
in range, then rotate back) gives acc_out = acc_in and zero equivariance error for every head. The same consistency term
as a LoRA on OLMo-2 lifts out-of-range accuracy 52.8 -> 89.7 (eq_err 0.290 -> 0.126), ten points under the head on the
same features. The fixed VN head `vnhyb` (K lifted arrows per angle, VN mixing on the theta bank, Gram-matrix trust
pooling; waves 4-5b) matches `decomp` at 15 seeds (94.16 vs 94.01, p 0.5) and is reliably more equivariant (orbit
deviation 8.0 vs 9.6 degrees, bin-flip rate 0.074 vs 0.092, both p < 0.001); both beat the mlp by 4 points (p < 0.001).

**Stage 2 (yaw + pitch, SO(3), six bins; "Stage 2" sections).** OLMo-2 zero-shot is a constant "Below" (16.8 six-way,
both perspectives). Heads, 5 seeds, held-out scenes. All three columns are from the single-job reruns of 2026-12-03 (jobs 175553, 175554, 210960; all eight heads, same
five seeds), which reproduced every cell logged by the Stage 2, 2b, 2c and 2d jobs to the decimal; the lie3 corners cell
was run there for the first time:

| head | number tokens: acc / out-of-range / eq_dev deg | last token: acc / out-of-range / eq_dev deg | corners rendering (frame implicit), last token: acc / out / eq_dev |
|---|---|---|---|
| mlp (no structure) | 96.0 / 95.3 / 6.2 | 70.4 / 64.3 / 21.3 | 60.3 / 56.9 / 30.8 |
| naive (planar rule applied twice) | 74.0 / 73.9 / 29.2 | 60.7 / 57.1 / 32.5 | 58.8 / 53.6 / 36.3 |
| frame (two readouts, Gram-Schmidt, exact R^T d) | **99.7** / 99.7 / **2.5** | **77.9** / **73.5** / **14.7** | 77.7 / **77.8** / 21.3 |
| vn3 (VN mixing + trust, K = 8 lifts) | 99.5 / 99.5 / 2.6 | 75.5 / 69.1 / 17.2 | 74.3 / 68.4 / 24.3 |
| lie3 (vn3 + Lie bracket in the relatum mixers) | 99.4 / 99.6 / 2.8 | 75.8 / 69.9 / 17.0 | 75.4 / 69.3 / 24.2 |
| vnd3 (vn3 relatum side + single-lift locatum) | 99.6 / 99.5 / 2.5 | 77.2 / 72.8 / 15.2 | 76.4 / 70.6 / 23.5 |
| hyb3 (vnd3 + cross-bank Lie bracket) | 99.5 / 99.5 / 2.5 | 78.0 / 74.3 / 14.2 | **78.6** / 74.4 / **20.7** |

Decision gate for Stage 2 (pre-registered): frame >= 95 on number tokens and >= 20 points over naive on the items where
the planar rule fails: passed (99.7; +65 points, p 4e-7). The whole VN-vs-frame gap on noisy features was the K-lift
locatum readout (Stage 2c): with a single-lift locatum the VN relatum side ties frame exactly (p 0.82), and at equal
accuracy the cross-bank bracket makes the head more equivariant (eq_dev -0.9 deg, p 0.005). Five bracket placements
(Stage 2b) never beat vn3 on accuracy. On the corners rendering (Stage 2d: yaw and pitch never stated, the frame is a
linear combination of three stated corner directions) the exact head is unaffected (77.7), the mlp loses 17 points to it
(7.5 on the angle rendering), the planar rule (naive) is 1.6 points under the mlp (58.8, F2 held in part), hyb3 is the
best head but not significantly above frame (+0.9, p 0.14) and worse out of range,
and the bracket is worth +2.2 points over the same head without it (p < 0.001) through a 6-degree better up-arrow
readout; the in-mixer bracket (lie3, 75.4) is 1.1 above vn3 and 1.6 under the cross-bank one (F3 held). Verdict: structure
matters more when the frame is implicit, the neuron type does not beat the exact composition,
and the Lie bracket pays only as the layer that assembles the frame from parts.

---

## The four approaches

### A1: orbit equivariance on FoREST (`forest_orbits.py`, `forest_qa_llm.py`, `probe_qa.py`, `run_qa.sh`; sec. 10)

Every FoREST scene with an oriented relatum appears four times (relatum facing the camera / left / away / right) with
the same question, so the dataset has complete C4 orbits (2096 per C-split file, 920 per A-split file; scenes without an
orientation are singletons and are scored for accuracy only). Verified on all 94,464 ordered orbit pairs (0 violations):
the conversion from the camera-relative word to the relatum's frame is a *reflection* for every orientation (facing the
camera swaps left/right; facing away swaps front/back; facing left maps front<->left and back<->right; facing right
front<->right and back<->left), a convention of the camera-relative frame; the transport along an orbit, a product of two
reflections, is a rotation. Metrics: FoREST accuracy and R%/I%; equivariance error = fraction of ordered orbit pairs with
pred(d2) != T[d, d2] pred(d) (identity on invariant classes), independent of correctness, split by 90 / 180 degree
pairs; orbit consistency; D4 fit = which of the eight elements best explains the relation -> prediction map at each
orientation. Linear probes on the last-token feature (held out by scene) for relation, orientation and answer, scored
with the same orbit metrics. Models: OLMo-2-7B-Instruct, Qwen2.5-7B-Instruct, Qwen3-8B (thinking off); paper's prompts
(one-word and CoT, 0 and 4 shots, the paper's own examples).

### A2: extraction-then-rotate and the prompting ladder (`forest_extract_llm.py`, `score_extract.py`, `a2_ctx_leak.py`, `qa_departures.py`, `run_a2.sh`; sec. 11)

The LLM fills fields (locatum, relatum, stated relation, context perspective, relatum facing; a six-field variant also
asks the question perspective), two fixed examples, greedy; the verified gold action rotates them. Six-field finding:
both models read "from the car's perspective" as the camera frame on about 91-94% of the contexts whenever the question
asks from the camera, and correctly under relatum questions (a leak of the question into the context frame); Qwen also
negates the relation word on frame-mismatch items (90% of its wrong words are the opposite word). Context-only
extraction (the LLM never sees the question) removes both: the extracted fields become identical across the two question
files, and the residual is one phrase for OLMo ("relative to the car", read as the camera frame 94% of the time, against
0.2% for "from the car's perspective"). The ladder (eight prompt configurations) and the per-item departure analysis
(`results/qa_departures_ladder.txt`) are in the table above.

### A3: equivariance-regularised LoRA on FoREST (`lora_forest.py`, `run_a3.sh`; sec. 12)

LoRA r = 16 on q/k/v/o, 600 steps, lr 1e-4, loss on the next-token logits restricted to the four answer words, plus a
consistency term that ties the answer distribution at one orientation to the transported distribution at another
orientation of the same scene (the 6 pairs of every training orbit per perspective, 10,908 pairs; the action of a pair is
read from the frame phrase and the question perspective, never from the answer). Scenes partitioned once (train /
in-distribution / held-out objects {sheep, chair, horse} / held-out first-person wording / both); A-split evaluated
whole. Conditions: base, sup, sup+cons, cons, supall, supall+cons, with labels withheld at one orientation (right) or at
three (front only). Weight fixed at 1.0 a priori, then swept (0.1, 0.3, 3, 10) and seed-checked (weights 1 and 10 at
three seeds). The prior FoREST-C version of the same recipe is wave 3 of A4.

### A4: FoREST-C (`forest_c_generator.py`, `forest_c3_generator.py`, `c3_data.py`, `forest_c_llm.py`, `train_head.py`, `train_head3.py`, `vn_head.py`, `train_lift.py`, `lora_consistency.py`, `paired_compare.py`; sec. 1-8 and Stage 2)

Generator with the same object lists and template style as FoREST, balanced bins, 3-degree margin from bin boundaries,
20/20 hand-validated items (`validation_20.jsonl`). Stage 1: relatum facing and locatum bearing as integer degrees, four
templates, orbit sets (relatum turns, locatum turns, joint turns). Stage 2 (FoREST-C3): relatum yaw and pitch (no roll),
locatum bearing and elevation, six bins in the relatum's own frame ("above" is the relatum's own up), four orbit kinds
with the exact group actions (g on the frame, H on the locatum, Q on the answer); 36% of items are ones where the planar
coordinate-wise rule gives the wrong bin. `--render corners` states three corner directions instead of the yaw and
pitch. Features: last-token hidden state and the digit tokens of the stated numbers. Heads (all exactly equivariant from
the lifts onward, checked by `--selftest`): mlp, decomp / frame, VN variants with K lifted arrows per angle, VN
mixing, Gram-matrix trust pooling, and Lie-bracket layers (so(3) bracket = cross product; zero in so(2)). Losses:
cosine on the answer, cosine on the readouts, consistency on orbit pairs at the answer or at the readouts. Comparisons by
paired t-test over shared seeds plus item-level paired bootstrap; claims require p < 0.05 and a bootstrap win rate
>= 0.95 on most seeds. Per-seed numbers are not comparable across jobs (CPU-level non-determinism across nodes), so every
comparison is within a job.

---

## Pre-registration record

Every job was preceded by written predictions in the lab log and scored on return. Counts of scored predictions and how
they fared (a prediction with several clauses is counted once, by its overall verdict):

| part | predictions | held | partly | failed | notes on the failures |
|---|---|---|---|---|---|
| A1 (sec. 10) | 13 | 6 | 5 | 2 | OLMo was a pure copier (25.4), worse than the predicted 35-50; the answer probe reached 55-72, not > 85 |
| A2 and ladder (sec. 11) | 29 | 9 | 14 | 6 | the camera-file question leak was not predicted; OLMo's context-only extraction fell on one frame phrase; Qwen four-shot one-word is not a copier (it applies a wrong rule) |
| A3 (sec. 12) | 17 (P1-P15 less the exploratory P7, S1-S3) | 8 | 4 | 5 | labels at three orientations already give the fourth (P2); the term alone collapses to chance (P4); the term is not inert when everything is labelled (P5); the first-person cost is not a monotone function of the weight (P13, P14) |
| A4 Stage 2, 2b, 2c, 2d | 27 (gate, 12, 5, 4, 5) | 17 | 2 | 8 | VN heads do not tie frame on noisy features (readout gap); no bracket placement beats vn3; hyb3 does not beat frame on either rendering; the corners rendering did not lower frame |
| Section 13 | 5 (Q1, Q2, G1-G3) | 2 | 2 | 1 | Qwen3-8B is not a copier; thinking raises Gemini's moving classes by 11-19 points without the predicted invariant cost (G2 in part) |
| Dec 3 fill-in (sec. 14: V1-V4, F1-F3, QB1-QB3, QS1-QS3, L1, GM1, GM2) | 16 | 9 | 4 | 3 | Qwen with every orientation labelled collapses the first-person items without the term (QB1) and the term raises them (QB2); Llama is a partial copier, not a copier (L1); the VN head reproduces across nodes (V1); the spanning pairs restore its own ceiling, not the mlp's (V2 in part); in range it is under the mlp and on strict extrapolation from digit tokens the best head on all three models (V3, V4 in part); naive on corners is under the mlp by 1.6, not 2-20 (F2 in part); the single-job Stage 2 table reproduces every logged cell to the decimal (F1); lie3 on corners sits in the VN band, 1.1 above vn3 and 1.6 under liefu3 (F3) |

Totals: 107 predictions, 51 held, 31 held in part, 25 failed.

The failed predictions are reported in the log and in the report with the same prominence as the ones that held.

## What was proposed and not done

Llama-3.1-8B and Gemma-3-12B beyond the zero-shot rung (no CoT, few-shot or extract+rotate for these two); Gemini Pro
(outside the free tier); Qwen3-8B with thinking on; the paper's Spatial-Guided prompting; GPT-4o from the released outputs
(the scorer reproduces the paper's numbers, `score_forest.py`, kept local); roll and a 26-bin answer set for Stage 2; a
Qwen2.5 replication of the Stage 1 `vnhyb` head; a third dataset.

---

## Repository layout

| path | contents |
|---|---|
| `our_code/forest_c_design.md` | the lab log: geometry, every experiment with its pre-registered predictions, every number with the job output it came from, dated |
| `our_code/results/` | condensed job outputs, prediction files and scores; indexed in `our_code/results/README.md` |
| `our_code/forest_orbits.py`, `forest_qa_llm.py`, `probe_qa.py`, `qa_departures.py` | A1: orbits, gold action, metrics, D4 fit, subset / partition scoring; QA runner (paper's prompts); linear probes; departure analysis |
| `our_code/forest_extract_llm.py`, `score_extract.py`, `a2_ctx_leak.py` | A2: extraction runner (six-field and context-only), field scorer with error attribution, cross-file leak check |
| `our_code/lora_forest.py` | A3: LoRA with the orbit-consistency term on FoREST, scene partitions, label masks, summaries and prediction files |
| `our_code/gemini_qa.py`, `gemini_subset.py`, `gemini_smoke_test.py` | section 13: resumable Gemini runner (key from the environment only), stratified subset builder |
| `our_code/forest_c_generator.py`, `forest_c3_generator.py`, `c3_data.py` | A4: Stage 1 and Stage 2 generators (incl. `--render corners`), pair rotations and metrics |
| `our_code/forest_c_llm.py` | A4: zero-shot / CoT evaluation and feature extraction on FoREST-C (four-way and six-way) |
| `our_code/train_head.py`, `vn_head.py`, `train_lift.py`, `train_head3.py` | A4: Stage 1 heads (`mlp`, `decomp`, `vnhyb`; ablation variants are in the history at e339c73), VN layers, lifted-arrow experiments, Stage 2 heads (`mlp`, `naive`, `frame`, `vn3`, `lie3`, `vnall3`, `trust3`, `lie3a`, `liefu3`, `lied3`, `lieonly3`, `hyb3`, `vnd3`) |
| `our_code/paired_compare.py`, `dev_percentiles.py`, `summarize_final.py` | paired tests over shared seeds, deviation percentiles, table summaries |
| `our_code/lora_consistency.py`, `patch_theta.py`, `forest_c_compose.py`, `train_compose.py`, `layer_sweep.py`, `merge_orbits.py`, `analyze_*.py`, `equivariance.py` | A4 waves 2-3: LoRA on FoREST-C, activation patching, composition, layer sweep, orbit merging, zero-shot analyses |
| `our_code/run_*.sh` | the Slurm scripts, one per experiment wave (see the results index for which script produced which file) |
| `our_code/*.jsonl` | generated FoREST-C item files (Stage 1 `forest_c_*.jsonl`; Stage 2 `forest_c3_stage2.jsonl` and `forest_c3_orbit_{rel,pitch,loc,scene}.jsonl`); the hand-validated sample `validation_20.jsonl` |
| `proposal/` | the project proposal (ACL review format) |
| `report/` | the final report (ACL final format) and the triage of the proposal reviews against the record (`REVIEWER_CONCERNS.md`) |

Not committed: feature arrays (`*.npy`, `*.npz`), per-item dumps, model weights, the FoREST clone, the course PDFs.
The feature arrays are rebuilt by the `run_*.sh` scripts.

## Reproducing

Cluster jobs (Great Lakes, Slurm; one GPU partition job and concurrent CPU jobs), from `our_code/`:

```bash
sbatch run_qa.sh olmo qa 0            # A1: paper's one-word prompt, four QA files, orbit metrics, probes (GPU, ~30 min)
sbatch run_qa.sh qwen cot 4           # ladder rung: Qwen2.5, CoT, four shots
sbatch run_a2.sh qwen ctx             # A2: context-only extraction + rotator + scorer (GPU, ~1 h)
sbatch run_a3.sh olmo C front         # A3: labels at the front orientation only, sup and sup+cons (GPU, ~1 h)
sbatch run_a3.sh olmo W front 0.1,0.3,3,10 1,2   # A3: weight sweep at seeds 1 and 2
sbatch run_c3_feats.sh olmo           # A4 Stage 2: generate, zero-shot, features (GPU, ~15 min)
sbatch --dependency=afterok:<id> run_c3_heads.sh olmo   # A4 Stage 2 heads (CPU, ~1.5 h)
sbatch run_c3c_feats.sh olmo && sbatch --dependency=afterok:<id> run_c3c_heads.sh olmo   # Stage 2d corners
sbatch run_vnhyb.sh olmo              # Stage 1: mlp vs decomp vs vnhyb at 15 seeds
```

Local scoring of any prediction file against FoREST (stdlib only; the FoREST files are untrusted input, hence `-I`):

```bash
python -I forest_orbits.py --data ../FoREST/Dataset --no-selfcheck --preds results/olmo_qa_C-split_QA_relatum_total.jsonl
python -I forest_orbits.py --data ../FoREST/Dataset --no-selfcheck --subset --preds results/gemini35lite_nothink.jsonl
python -I score_extract.py --data ../FoREST/Dataset results/qwen_extctx_C-split_QA_camera_total.jsonl
```

Gemini (laptop, free tier, key in `GEMINI_API_KEY`, resumable across the daily quota):

```bash
python gemini_qa.py --data ../FoREST/Dataset --subset results/gemini_subset.json --model gemini-3.5-flash-lite --max-tokens 16 --out results/gemini35lite_nothink_strict
python gemini_qa.py ... --thinking low --max-tokens 1024 --retries 500 --out results/gemini35lite_think
```

Heads on frozen features train on CPU in minutes; example in `run_vnhyb.sh` and `run_c3_heads.sh`.

## Status (2026-12-04)

All experiments are complete and logged, the Gemini thinking-on file included (G2 held in part, G3 held). Next:
final report (`report/`), presentation (Dec 6), submission (Dec 16).

# FoREST-C: continuous-orientation frame-of-reference benchmark (design note)

Owner: Member 4 (A4). Companion generator: `forest_c_generator.py`. Head: `vn_head.py`.

## 1. Geometry (Stage 1, planar)

Top-down view. Camera at the origin looking along +y. Angles are measured
counter-clockwise (seen from above) from +y, i.e. from "straight away from
the camera".

| symbol | meaning | range |
|---|---|---|
| `theta` | relatum facing direction in the camera frame | [0, 360) |
| `beta`  | bearing of the locatum from the relatum, camera frame | [0, 360) |
| `beta_rel` | bearing of the locatum in the **relatum's own** frame | [0, 360) |

Relatum frame: its facing direction is 0 degrees, left is 90.

**Core identity:**  `beta_rel = (beta - theta) mod 360`.

Sanity checks against FoREST's conventions:

- relatum facing the camera (`theta=180`), locatum to the camera's left
  (`beta=90`): `beta_rel = 270` = relatum's **right**. Matches FoREST.
- relatum facing the camera, locatum closer to the camera than the relatum
  (`beta=180`, "in front of" from the camera): `beta_rel = 0` = relatum's
  **front**. Matches FoREST ("front of the car facing the observer").
- relatum facing away (`theta=0`), locatum closer to camera (`beta=180`):
  `beta_rel = 180` = **back**. Matches FoREST.

4-way bins (both frames): front [-45,45), left [45,135), back [135,225),
right [225,315). FoREST is the special case theta, beta in {0,90,180,270}.

## 2. Group structure and what "equivariant" means here

- Rotate the whole scene (equivalently, move the camera) by `alpha`:
  `beta -> beta+alpha`, `theta -> theta+alpha`, so `beta_rel` is
  **invariant**. The relatum-frame answer must not change.
- Rotate only the relatum by `alpha`: `beta_rel -> beta_rel - alpha`. The
  answer rotates by `-alpha`. This is the equivariance we test and train.
- Group: SO(2). Its Lie algebra is 1-dimensional and abelian, so the Lie
  bracket is zero. Vector Neurons (2-D vector features, VN-linear + VN-ReLU)
  apply; Lie-bracket nonlinearities do **not** help at this stage.

## 3. Stage 2 (SO(3), only after Stage 1 works)

Add relatum pitch `phi` (nose up/down) and, optionally, roll. Locatum
position becomes a unit vector in the camera frame; the relatum frame is
`R(theta, phi)^T v`. Answers: 6-way bins {front, back, left, right, above,
below} plus the unit vector. so(3) is non-abelian, so Lie Neurons' bracket
nonlinearity is now informative. Text phrasing needs care ("tilted 20
degrees nose-down") and a small human sanity check (10-20 items) before
any model is run on it.

## 4. Model: equivariant head on frozen LLM features

```
text --> frozen LLM (Llama-3.1-8B) --> h in R^d  (last-token hidden state)
      --> learned linear map  h -> K vectors in R^2   (Stage 1) or R^3 (Stage 2)
      --> VN layers (Stage 1) / Lie-Neuron layers (Stage 2)
      --> output unit vector (sin, cos) of beta_rel  (+ bin via arctan2)
```

The head is equivariant by construction with respect to the rotation
acting on the projected vectors. The projection from text is *not*
automatically equivariant, so training uses orbit augmentation: for each
item, its rotated versions with the same (rotated) label. The experiment
is whether the inductive bias of the head makes the projection learn the
symmetry with less data and extrapolate to unseen angle ranges.

Comparisons (same frozen LLM, same training data):
1. unconstrained MLP head (control)
2. VN / Lie-Neuron head (ours)
3. exact rotator on LLM-extracted (theta, beta) from A2 (upper bound)
4. LoRA + consistency regularizer from A3

## 5. Evaluation splits

- **interpolation**: train on angles multiple of 15, test on multiples of 5
  that were never seen
- **extrapolation**: train on theta in [0,270), test on [270,360)
- **held-out objects**: whole relatum/locatum nouns unseen in training
- **equivariance error**: angular deviation between `f(rotate(x))` and
  `rotate(f(x))`, averaged over sampled alpha

Metrics: mean absolute angular error (degrees), 4-way bin accuracy
(comparable to FoREST), equivariance error.

## 6. Risks

- Continuous bearings in text are unnatural. Keep the precise definition in
  the instruction block once, and keep context sentences short. Offer a
  "clock-face" phrasing variant ("at the dog's 2 o'clock") as a more natural
  alternative and report both.
- LLMs may fail to parse degrees at all. That is a result; report it as
  the zero-shot baseline before the head is trained.
- Stage 2 slips: ship Stage 1 only, say so in the report.

## 7. Stage 1 generator: status and validation log

Generator `forest_c_generator.py` (numpy only). Sampling: `theta` on a
5-degree grid; `beta_rel` drawn uniformly inside one of the four bins so
bins are balanced; `beta = (beta_rel + theta) mod 360`; items with `beta`
or `beta_rel` within 3 degrees of a bin boundary are resampled. Relata are
objects with an intrinsic front (dog, car, truck, chair, person, horse,
bus, bicycle); locata have none (ball, box, tree, rock, cone, bucket).
"camera" was removed from the relata because the observer is also called
the camera, which made the questions ambiguous. Four context templates,
one instruction block, two questions per scene (camera view, relatum view).

Automated checks on `--n 2000 --seed 0` (2026-11-03): bin_relatum counts
front 489 / left 491 / back 507 / right 513; needs_shift fraction 0.767;
`beta_rel == (beta - theta) mod 360` for every item.

Human validation (2026-11-03, Member 4): `--n 20 --seed 7 --out
validation_20.jsonl`. Each item sketched top-down from the camera's view,
relatum-frame answer decided by eye before reading the label.
Agreement: 20/20. Two items were within 5 degrees of a bin edge (ids 10
and 12) and still agreed. Milestone "Stage 1 data validated" (Nov 9) met.

Baseline that any method must beat: answering every relatum-view question
with the camera-view answer scores about 23% (1 - needs_shift fraction).

## 8. Results log (every number points to a file on Great Lakes, ~/cse595/)

| date | model | setting | n | acc | shift | no-shift | unparsed | source |
|---|---|---|---|---|---|---|---|---|
| 2026-11-04 | Qwen2.5-7B-Instruct | zero-shot, relatum question, greedy, bf16, A40 | 100 (first 100 of seed-0 set) | 22.0 | 20.7 | 27.8 | 0.0 | `llm_65341821.out`, `qwen_relatum_100.jsonl` |
| 2026-11-04 | Qwen2.5-7B-Instruct | zero-shot, camera question, greedy, bf16, A40 | same 100 | 30.0 | 30.5 | 27.8 | 0.0 | `llm_65341946.out`, `qwen_camera_100.jsonl` |
| 2026-11-04 | Qwen2.5-7B-Instruct | zero-shot, relatum question, greedy, bf16, A40 | 2000 (full seed-0 set) | 21.5 | 21.3 | 22.1 | 0.0 | `llm_65342076.out`, `qwen_relatum_2000.jsonl`; features `qwen_relatum_2000_feats.npy` (2000 x 3584, 28 MB) |
| 2026-11-04 | Qwen2.5-7B-Instruct | zero-shot, relatum question, orbit set (500 scenes x 8 rotations, seed 1, 3900 items after edge drops) | 3900 | 19.8 | 19.0 | 22.1 | 0.0 | `llm_65358001.out`, `qwen_orbit.jsonl`; features `qwen_orbit_feats.npy` (54 MB) |
| 2026-11-06 | Qwen3-8B (thinking off) | chain-of-thought prompt, `Answer: <word>` tag, 1024 tokens, greedy, A40 | 2000 | 46.8 | 46.0 | 49.4 | 0.0 | `qwen3cot_65592782.out`, `qwen3_cot_relatum_2000.jsonl` |
| 2026-11-06 | Qwen3-8B (thinking off) | chain-of-thought + explicit bin ranges in prompt (`--cot --bins`), batch 16, 1024 tokens, greedy, A40 | 2000 | 72.2 | 68.5 | 84.5 | 0.2 | `qwen3cotbins_65596609.out`, `qwen3_cotbins_relatum_2000.jsonl` |
| 2026-11-06 | Qwen3-8B (thinking off) | chain-of-thought, answer as degrees, binned in code (`--numeric`), 1024 tokens, greedy, A40 | 2000 | 67.5 | 60.8 | 89.7 | 0.1 | `qwen3num_65599284.out`, `qwen3_num_relatum_2000.jsonl`; angular error mean 39.5, median 0.0, within 10 deg 61.3% |
| 2026-11-07 | Qwen3-8B (thinking off) | as above + one-sentence operation hint (`--numeric --rule`) | 2000 | 87.7 | 84.5 | 98.1 | 0.0 | `qwen3numrule_65599285.out`, `qwen3_numrule_relatum_2000.jsonl`; angular error mean 14.7, median 0.0, within 10 deg 85.0% |

Notes: on the full set 1993/2000 answers are left or right (right 1119,
left 874); front 4, back 3. The camera
question needs no perspective shift, so the model fails to map a bearing in
degrees to a direction at all; the FoR-shift failure sits on top of that.
To do for a fair baseline: prompt variants that (a) state the bin ranges
explicitly and (b) allow chain-of-thought (max_new_tokens ~256, parse the
last direction word). Both to be run on the same 100 before the full set.
Reference points: ignore-orientation baseline 23.3, chance 25.0.
Compute: Great Lakes `spgpu` partition (A40 48 GB); the `gpu` partition's
V100 16 GB cannot hold the 7B model in bf16 and needs the cu126 torch wheel.
Course scratch is at its file-count limit (1,048,297 / 1,048,576), so venv
and HF cache live in home.

### Number-token features (2026-11-07, `numfeats_65601502.out`, `headnum_65601503.out`)

`--numfeats` in `forest_c_llm.py`: final-layer state at the token of the
last digit of theta and of beta (one-word prompt), saved as (n, 2, d):
`qwen_num_{base,orbit}_numfeats.npy`, `qwen3_num_{base,orbit}_numfeats.npy`.
`train_head.py --split-feats`: decomp reads theta from the theta-token half
and beta from the beta-token half; mlp reads the concatenation. 3-seed
means, bin acc / MAE (decomp: theta / beta readout MAE):

| split | Qwen2.5 decomp | Qwen2.5 mlp | Qwen3 decomp | Qwen3 mlp |
|---|---|---|---|---|
| random | 98.3 / 3.5 (0.8 / 3.3) | 96.2 / 5.9 | 98.4 / 3.2 (0.7 / 3.1) | 95.9 / 5.5 |
| objects | 98.0 / 4.3 (1.5 / 4.1) | 93.4 / 7.2 | 97.7 / 4.1 (1.6 / 3.8) | 96.6 / 5.7 |
| extrap, strict | 33.5 / 65.4 (69.5 / 6.6) | 46.7 / 54.3 | 48.7 / 51.5 (54.1 / 5.3) | 54.6 / 47.1 |
| extrap + span (out) | **98.0 / 4.1** (3.3 / 4.8) | 95.7 / 6.1 | **97.7 / 3.6** (1.9 / 3.8) | 97.0 / 5.3 |

Readings: (1) reading each angle at its own digit token instead of the
last token halves the error and gives near-perfect in-range accuracy
(last-token decomp: 92.0 / 8.3). (2) On strict extrap the factorisation
now holds: beta readout unaffected (5-7 deg), theta readout fails (54-70
deg). The failure is isolated to the representation of a facing value
outside the trained range. (3) Exact subtraction passes the theta error
straight through, so decomp is below the MLP on strict extrap (the MLP
hedges, decomp trusts a confidently wrong readout). (4) With unlabeled
spanning orbit pairs + output consistency, extrapolation is restored to
the in-range ceiling on both models (98.0 / 97.7 vs 91.4 / 83.0 on last-
token features): the strongest result in the project.

### Shape of the theta-readout failure (2026-11-07, `headtheta_65603120.out`, `analyze_theta.py`)

Mean theta-readout prediction per 10-degree slice of unseen true theta
(270-359), 3 seeds, decomp on number-token features:

| true theta | Qwen2.5 mean pred (circ sd) | Qwen3 mean pred (circ sd) |
|---|---|---|
| 270-279 | 233 (11) | 246 (13) |
| 290-299 | 245 (3) | 259 (3) |
| 310-319 | 234 (4) | 252 (8) |
| 330-339 | 243 (6) | 264 (4) |
| 350-359 | 246 (5) | 263 (4) |

The readout CLAMPS: every unseen facing is mapped, with small spread, to
the edge of the trained range (~235-265), regardless of its value. It
does not wrap at 100 (the pred-(true-100) column runs 58 -> -9, never
flat at 0). A ReLU readout off-distribution projects onto the nearest
trained region; it has learned a local map of the seen range, not a
global periodic structure. This does not rule out a helix in the number
features (Kantamneni & Tegmark 2025), only that a learned angular readout
does not exploit one. The compositional digit lift (`train_lift.py`,
heads `digits` / `digitpos`) is the direct test: a shared per-digit
classifier composed in code extrapolates iff digit identity is encoded
position-independently.

### Rich digit-token features: VN product and compositional digit lift (2026-11-07, `rich_65604236.out`, `headrich_65604242.out`)

`--richfeats`: state at EVERY digit token of theta and beta (Qwen tokenises
digits singly) at layers [L/2, 3L/4, L] = [14, 21, 28] (Qwen2.5) /
[18, 27, 36] (Qwen3), (n, 2, 3 slots, 3 layers, d) float16. Heads in
`train_lift.py`: decomp1 (one readout per number, last digit, final layer =
earlier decomp --split-feats); vnprod (3 readouts per number, one per
depth, VNLinear mixing within the theta bank and within the beta bank,
all 4x4 complex products, VNLinear to one arrow; aux cosine loss on every
readout); digits (one shared 10-way classifier on every present digit
token, layers concatenated, integer composed in code, exact subtraction;
trained by cross-entropy on the digits only); digitpos (one classifier
per slot). 3-seed means, bin acc / MAE:

| head | Qwen2.5 random | Qwen2.5 objects | Qwen2.5 extrap strict | Qwen3 random | Qwen3 objects | Qwen3 extrap strict |
|---|---|---|---|---|---|---|
| decomp1 | 98.3 / 3.5 | 98.0 / 4.3 | 33.5 / 65.4 | 98.4 / 3.2 | 97.7 / 4.1 | 48.7 / 51.5 |
| vnprod | 99.0 / 2.5 | 99.1 / 2.9 | 43.6 / 56.8 | 99.2 / 2.6 | 98.8 / 3.0 | 56.6 / 46.3 |
| digits | 100 / 0.0 | 100 / 0.0 | **100 / 0.0** | 100 / 0.1 | 100 / 0.0 | **99.6 / 0.4** |
| digitpos | 100 / 0.0 | 100 / 0.0 | 100 / 0.0 | 100 / 0.1 | 100 / 0.0 | 99.6 / 0.4 |

Per-digit accuracy of the classifier is 100% on every slot and split for
both models (Qwen3 extrap: 2 beta values wrong, theta exact 100%).

Readings: (1) A compositional lift (digit classifier + composition in
code) followed by the exact difference is an equivariant head on LLM
features that extrapolates perfectly with NO unlabeled data: equivariance
error 0 by construction, strict extrap 100 / 99.6 (vs 33.5 / 48.7 for the
best learned readout, 57.7 / 48.4 for the last-token MLP). The lift is
the whole problem; once it is exact the geometry is trivial. This is A2's
extraction-then-rotate decomposition performed on hidden states instead
of generated text, and it closes the gap the CoT models leave (87.7).
(2) vnprod (multi-depth readouts, within-bank VN mixing, products):
best learned head in range, +0.7-1.1 points over decomp1, MAE 2.5 vs 3.5;
on strict extrap it hedges to 44 / 57 but still clamps (theta readout
MAE unchanged at 68 / 55). (3) CAVEAT on digits/digitpos extrapolation:
beta is unrestricted on the extrap split and the classifier reads both
numbers, so a '3' in the hundreds slot WAS seen in training (inside beta).
The transfer shown is across sentence role (bearing -> facing), not
across digit position. Position transfer is tested by `--digit-src theta`
(classifier trained on theta's digits only: hundreds slot then holds only
1, 2 in training; '3' seen in tens/ones): `run_head_digits.sh`, pending.
Expected: shared `digits` transfers, per-slot `digitpos` cannot.
(4) Caveat for the report: the digits head uses the LLM only to read
digits; it is a probe + calculator. State it as the end of the spectrum
"learned angular lift (clamps) -> compositional lift (exact)", not as a
reasoning result about the LLM.

### Position transfer of the digit lift (2026-11-07, `headdigits_65618709.out`, `--digit-src theta`)

Digit classifier trained on theta's digit tokens only. On the extrap
split the hundreds slot then holds only 1 and 2 in training; the digit
3 is seen in the tens and ones slots only. 3-seed means, Qwen2.5 / Qwen3:

| | digits (shared across slots) | digitpos (one per slot) |
|---|---|---|
| extrap: theta hundreds-digit acc | **100 / 100** | 35.9 / 35.9 (= fraction of test items with theta in 270-299: every 3 misread) |
| extrap: theta tens-digit acc | 74.1 / 65.4 | 76.0 / 75.7 |
| extrap: theta ones-digit acc | 100 / 100 | 100 / 100 |
| extrap: theta exact | 74.1 / 65.4 | 23.5 / 21.4 |
| extrap: bin acc / MAE | **91.7 / 8.6**, **88.0 / 11.7** | 34.4 / 71.2, 43.9 / 59.9 |
| random: bin acc / MAE | 98.6 / 2.2, 98.6 / 2.0 | 97.7 / 3.0, 98.6 / 2.2 |

(beta_exact is 28-30% / 19% in this run because the classifier never
trained on beta tokens; its beta errors are small, one digit off, hence
the random-split bin acc stays 98.6. Not a claim; ignore.)

Readings: (1) digit identity at the FIRST digit token transfers across
slots perfectly: the shared classifier reads a 3 in the hundreds slot it
never saw there; the per-slot control fails on exactly the items whose
hundreds digit is 3. (2) Later digit tokens encode the running number:
the tens digit after an unseen hundreds digit drops to 65-74%, although
the tens slot saw every digit 0-9 in training. The lift is compositional
at the first digit and contextual afterwards (consistent with a helix
built token by token). (3) Net: strict extrap with no unlabeled data and
no 3-in-hundreds anywhere in training = 91.7 / 88.0, vs 33-57 for every
learned readout and 57.7 / 48.4 for the last-token MLP; with the
hundreds context available through beta (previous section) it is 100 /
99.6. Report both numbers with their conditions.

### OLMo-2-7B-Instruct, third family (2026-11-07, `olmo_65618726.out`, `headolmo_65618727.out`; local copy `results/headolmo_65618727.out`)

One-word zero-shot relatum question: 22.9 on the base set (shift 20.6,
no-shift 30.3), 22.0 on the orbit set; the model answers only "left" or
"back" (right and front never). Same failure as Qwen2.5 (21.5, left/right
only). Heads, 3-seed means (bin acc / MAE deg), full run 3 h 50 min:

| features | split | mlp | decomp | vn | vnprod |
|---|---|---|---|---|---|
| last token | random | 88.5 / 11.4 | 88.9 / 11.2 (theta 7.3, beta 8.6) | 84.3 / 14.9 | |
| last token | extrap strict | 54.2 / 41.7 | 35.8 / 65.5 (theta 66.3, beta 24.6) | 53.6 / 43.6 | |
| last token | extrap + span | 84.9 / 12.8 | 86.0 / 13.3 (theta 22.8, beta 25.1) | | |
| last token | objects | 77.6 / 20.3 | 78.8 / 18.8 | 62.2 +- 5.5 / 38.6 | |
| number token | random | 96.8 / 4.7 | 99.2 / 2.3 (theta 0.5, beta 2.2) | | 99.6 / 1.8 |
| number token | extrap strict | 37.9 / 63.2 | 27.7 / 72.3 (theta 73.8, beta 2.8) | | 26.1 +- 4.7 / 75.4 |
| number token | objects | 96.3 / 5.6 | 98.8 / 2.6 | | 99.0 / 2.4 |

(vnprod and decomp1 use the rich file; decomp1 equals the number-token
decomp row exactly, as it should. OLMo's tokenizer keeps a number in one
token, so the rich file has one digit slot and the digit-lift heads do
not apply.)

Same pattern as both Qwen models, with every effect in the same
direction: number-token features beat last-token features by about ten
points in range (99.2 vs 88.9); strict extrapolation fails through the
theta readout alone (73.8 deg vs 2.8 for beta on number tokens); spanning
pairs restore most of the last-token loss (35.8 -> 86.0); the VN head is
the worst last-token head and collapses on the object split (62.2, seed
spread 5.5), and vnprod buys nothing on extrapolation (26.1 +- 4.7, worse
than decomp1). Two differences from Qwen: last-token objects transfer is
weaker (77-79 vs 87-89), and the beta readout on last-token extrap is
hurt less (24.6 vs 48.3 for Qwen2.5), i.e. OLMo's last token keeps the
camera bearing more separably. The five-seed OLMo table is job 65619640.

### Final five-seed table, Qwen2.5-7B-Instruct (2026-11-07, `final_65619637.out`, local copy `results/final_65619637_qwen.out`)

`run_final.sh qwen`; mean +- sd over seeds 0-4 (population sd). Every
number below is the five-seed version of a row already logged above; none
moved by more than one seed-sd from the 3-seed value.

Last-token features (bin acc / MAE deg):

| split | mlp | decomp | vn (5000 steps) |
|---|---|---|---|
| random | 90.9 +- 0.8 / 9.2 | 92.7 +- 0.4 / 8.4 (theta 5.4, beta 6.8) | 88.9 +- 0.9 / 10.9 |
| extrap (theta >= 270 held out) | 59.4 +- 1.8 / 49.0 | 50.0 +- 1.8 / 57.5 (theta 46.8, beta 48.3) | 51.8 +- 3.3 / 54.1 |
| extrap + spanning pairs (eq=out) | 91.6 +- 1.2 / 9.6 | 91.2 +- 0.6 / 10.0 (theta 35.0, beta 35.0) | - |
| objects (horse, bicycle) | 86.9 +- 0.8 / 13.1 | 88.7 +- 1.1 / 12.3 | 82.3 +- 1.8 / 16.4 |

Note the decomp + span row: bin accuracy is restored (91.2) while both
readouts are still 35 deg off on average. The spanning pairs fix the
*difference* theta - beta, not the two readouts separately, which is what
the eq=out loss asks for.

Number-token features (theta digit token | beta digit token, last layer):

| split | decomp | mlp |
|---|---|---|
| random | 98.3 +- 0.2 / 3.4 (theta 0.8, beta 3.3) | 96.1 +- 0.2 / 5.9 |
| extrap strict | 33.4 +- 1.0 / 65.3 (theta 69.5, beta 6.6) | 46.9 +- 1.2 / 53.9 |
| extrap + spanning pairs | 97.8 +- 0.5 / 4.0 (theta 3.4, beta 4.9) | 96.0 +- 1.0 / 6.1 |
| objects | 98.0 +- 0.4 / 4.3 | 93.5 +- 0.5 / 7.2 |

Equivariance error of the heads, held-out scenes (full orbits in test,
1170 pairs at 90-deg multiples): mlp eq_err90 0.153 +- 0.016 (eq_dev
13.9 deg), decomp 0.103 +- 0.014 (10.8 deg), vn 0.189 +- 0.021 (17.5 deg);
zero-shot 0.823, gold 0. Accuracy on the same split: mlp 89.6, decomp
92.5, vn 87.1.

Rich digit-token features (3 digit slots x 3 layers [14, 21, 28]):

| split | decomp1 | vnprod | digits (shared) | digitpos (per slot) |
|---|---|---|---|---|
| random | 98.3 +- 0.2 | 99.0 +- 0.2 / 2.6 | 100.0 / 0.0 | 100.0 / 0.0 |
| extrap strict | 33.4 +- 1.0 | 42.5 +- 3.6 / 57.2 (theta 68.9, beta 6.7) | 100.0 / 0.0 | 100.0 / 0.0 |
| objects | 98.0 +- 0.4 | 98.8 +- 0.5 / 3.1 | 100.0 / 0.1 (beta exact 99.9) | 100.0 / 0.0 |

Digit classifier trained on theta digits only (`--digit-src theta`), so
the hundreds digit 3 is never a training label:

| split | digits (shared) | digitpos (per slot) |
|---|---|---|
| random | 98.6 +- 0.2 (theta exact 100, beta exact 28.8) | 97.6 +- 0.2 (beta exact 19.0) |
| extrap strict | 91.0 +- 1.2 (theta exact 70.3 +- 5.8; hund 100, tens 70.3, ones 100) | 34.6 +- 1.1 (hund 35.9, tens 75.6, ones 100) |
| objects | 98.4 +- 0.1 | 97.6 +- 0.1 |

Both the shared and the per-slot classifier reach 100 on every split when
beta digits are in the labels; the difference appears only when the
hundreds digit 3 is unseen: the shared classifier transfers it perfectly
from the ones/tens slots (position-independent digit identity), the
per-slot one cannot (35.9 = chance among the three seen hundreds digits).
The remaining theta error on extrap is entirely the tens digit after an
unseen hundreds digit (70.3 +- 5.8, the only entry with real seed spread).

### Final five-seed tables, Qwen3-8B and OLMo-2-7B-Instruct (2026-11-07, `final_65619639.out`, `final_65619640.out`; local copies `results/final_65619639_qwen3.out`, `results/final_65619640_olmo.out`)

Same protocol as the Qwen2.5 table above (mean +- population sd over seeds 0-4).
Bin accuracy; MAE and readout errors in deg where informative.

| features / split | model | mlp | decomp | vn or vnprod | digits lift |
|---|---|---|---|---|---|
| last token, random | Qwen3 | 85.1 +- 1.5 | 86.7 +- 0.3 (theta 8.3, beta 10.5) | vn 78.4 +- 3.0 | |
| | OLMo | 88.2 +- 0.4 | 89.0 +- 0.5 (theta 7.3, beta 8.6) | vn 84.0 +- 1.9 | |
| last token, extrap strict | Qwen3 | 47.7 +- 1.5 | 42.4 +- 2.1 (theta 60.1, beta 29.6) | vn 48.4 +- 2.4 | |
| | OLMo | 55.0 +- 2.1 | 36.5 +- 1.8 (theta 66.4, beta 24.8) | vn 55.7 +- 3.8 | |
| last token, extrap + span | Qwen3 | 83.7 +- 0.7 | 84.2 +- 0.6 (theta 21.7, beta 23.9) | | |
| | OLMo | 85.0 +- 0.9 | 85.7 +- 0.9 (theta 21.5, beta 23.8) | | |
| last token, objects | Qwen3 | 81.0 +- 2.2 | 84.8 +- 0.8 | vn 72.5 +- 2.4 | |
| | OLMo | 78.0 +- 2.5 | 79.4 +- 1.5 | vn 65.8 +- 4.0 | |
| number token, random | Qwen3 | 96.1 +- 0.4 | 98.5 +- 0.2 (theta 0.7, beta 3.1) | vnprod 99.2 +- 0.1 | 100.0 |
| | OLMo | 97.0 +- 0.2 | 99.2 +- 0.2 (theta 0.5, beta 2.2) | vnprod 99.6 +- 0.2 | n/a |
| number token, extrap strict | Qwen3 | 55.4 +- 2.5 | 48.5 +- 2.4 (theta 54.4, beta 5.3) | vnprod 55.0 +- 3.0 | 99.6 +- 0.0 |
| | OLMo | 38.4 +- 1.9 | 27.3 +- 2.5 (theta 74.1, beta 2.8) | vnprod 25.3 +- 4.4 | n/a |
| number token, extrap + span | Qwen3 | 96.8 +- 0.3 | 97.7 +- 0.3 (theta 1.7, beta 3.7) | | |
| | OLMo | 96.6 +- 0.6 | 99.2 +- 0.2 (theta 1.0, beta 2.7) | | |
| number token, objects | Qwen3 | 96.4 +- 0.6 | 97.7 +- 0.2 | vnprod 98.8 +- 0.2 | 100.0 |
| | OLMo | 96.2 +- 0.6 | 98.8 +- 0.3 | vnprod 99.3 +- 0.3 | n/a |
| digits, theta-only labels, extrap | Qwen3 | | | | shared 87.7 +- 0.5 (tens 65.7 +- 4.0); per-slot 43.9 +- 0.6 (hund 35.9) |

Equivariance error on held-out scenes (eq_err90, 1170 pairs; zero-shot 0.823):

| model | mlp | decomp | vn |
|---|---|---|---|
| Qwen2.5 | 0.153 +- 0.016 | 0.103 +- 0.014 | 0.189 +- 0.021 |
| Qwen3 | 0.238 +- 0.011 | 0.174 +- 0.017 | 0.367 +- 0.011 |
| OLMo-2 | 0.188 +- 0.008 | 0.155 +- 0.012 | 0.269 +- 0.041 |

Every ordering from the Qwen2.5 table holds on both other models: decomp >
mlp > vn in range and on the equivariance metric; mlp > decomp on strict
extrapolation with a learned angular lift (the decomp theta readout clamps:
54-74 deg error while beta stays at 3-5 deg on number tokens); spanning
pairs restore 97-99 on number tokens; vnprod is the best learned head in
range (99.2 / 99.6) and no better than decomp1 out of range; the digit
lift extrapolates (99.6 on Qwen3, the 0.4 being two beta values; not
testable on OLMo, one token per number). Qwen3 has the weakest last-token
features of the three (85-87 in range vs 88-93) but number-token features
as good as the others. The Qwen3 theta-only digit lift reaches 87.7 vs
91.0 for Qwen2.5, again limited by the tens digit after an unseen
hundreds digit.

### Levers 1 and 2: readout consistency and test-time canonicalisation (2026-11-07, `canon_65626033.out`, complete; local copy `results/canon_65626033.out`)

Split `xscenes`: train on the theta < 270 items of 400 scenes (2340),
test on all 8 rotations of the other 100 scenes (780 items, 195 with
theta >= 270), so the test side has full orbits (equivariance error
measurable) and out-of-range theta (clamp measurable), and the orbit
sibling used for canonicalisation is never a training item.

- Lever 1, `eq=readout` (decomp only): over same-scene pairs (x, y) of
  *training* scenes, all rotations, no labels: theta readout of y must
  equal theta readout of x rotated by +d, beta readout of y must equal
  that of x. The pairs reach theta >= 270 through the unlabelled side.
  `eq=out` is the older version with the loss on the final answer; it is
  the fair version of the lever for the mlp and vn heads, which have no
  readouts.
- Lever 2, `--canon`: at test time, predict on the same-scene item whose
  theta is 180 + (theta mod 90) (always in the training range) and
  subtract theta_y - theta_sib. The 90-deg group action lives in the
  wrapper, not in the head. Equivariance error at 90-deg multiples is 0
  by construction, for every head including the mlp.

All numbers: 3 seeds, mean +- population sd; acc_in / acc_out = bin
accuracy on test items with theta < 270 / >= 270; eq_err90 on 1170
same-scene 90-deg pairs; theta_mae in deg on the decomp theta readout.
Means produced by `summarize_final.py results/canon_65626033.out`.

Qwen2.5-7B number-token features:

| head | lever | acc_in | acc_out | eq_err90 | theta_mae |
|---|---|---|---|---|---|
| mlp | none | 95.4 +- 0.2 | 43.2 +- 2.3 | 0.311 +- 0.013 | |
| decomp | none | 97.6 +- 1.1 | 26.0 +- 2.1 | 0.385 +- 0.008 | 18.1 |
| vn | none | 87.9 +- 2.2 | 52.7 +- 1.9 | 0.341 +- 0.020 | |
| mlp | 2: canon | 96.9 +- 1.1 | 96.9 +- 1.1 | 0.000 | |
| decomp | 2: canon | 97.6 +- 1.2 | 97.6 +- 1.2 | 0.000 | 0.9 |
| vn | 2: canon | 87.9 +- 2.8 | 87.9 +- 2.8 | 0.000 | |
| mlp | 1: eq=out | 95.3 +- 0.2 | 94.9 +- 0.0 | 0.071 +- 0.003 | |
| decomp | 1: eq=out | 98.1 +- 0.5 | 95.7 +- 0.8 | 0.029 +- 0.002 | 1.3 |
| decomp | 1: eq=readout | 97.7 +- 0.5 | 96.7 +- 0.6 | 0.024 +- 0.004 | 0.7 |
| vn | 1: eq=out | 86.9 +- 2.1 | 87.9 +- 0.2 | 0.205 +- 0.029 | |
| mlp | 1+2 | 96.6 +- 0.5 | 96.6 +- 0.5 | 0.000 | |
| decomp | 1 (out) + 2 | 98.1 +- 0.7 | 98.1 +- 0.7 | 0.000 | 0.7 |
| decomp | 1 (readout) + 2 | 97.1 +- 0.2 | 97.1 +- 0.2 | 0.000 | 0.8 |
| vn | 1+2 | 89.2 +- 2.2 | 89.2 +- 2.2 | 0.000 | |

Qwen2.5-7B last-token features:

| head | lever | acc_in | acc_out | eq_err90 | theta_mae |
|---|---|---|---|---|---|
| mlp | none | 91.1 +- 0.7 | 53.5 +- 1.4 | 0.294 +- 0.005 | |
| decomp | none | 91.8 +- 0.7 | 48.0 +- 4.6 | 0.319 +- 0.026 | 15.3 |
| vn | none | 87.1 +- 0.8 | 48.0 +- 1.2 | 0.357 +- 0.016 | |
| mlp | 2: canon | 90.9 +- 1.3 | 90.9 +- 1.3 | 0.000 | |
| decomp | 2: canon | 91.3 +- 1.7 | 91.3 +- 1.7 | 0.000 | 6.5 |
| vn | 2: canon | 87.4 +- 2.2 | 87.4 +- 2.2 | 0.000 | |
| mlp | 1: eq=out | 91.2 +- 0.4 | 89.7 +- 1.5 | 0.133 +- 0.009 | |
| decomp | 1: eq=out | 92.6 +- 1.2 | 90.1 +- 3.4 | 0.115 +- 0.020 | 14.6 +- 3.7 |
| decomp | 1: eq=readout | 92.2 +- 0.9 | 92.8 +- 0.8 | 0.102 +- 0.014 | 5.2 +- 0.0 |
| vn | 1: eq=out | 87.6 +- 0.7 | 86.3 +- 1.4 | 0.176 +- 0.009 | |
| mlp | 1+2 | 91.8 +- 1.4 | 91.8 +- 1.4 | 0.000 | |
| decomp | 1 (out) + 2 | 92.6 +- 0.5 | 92.6 +- 0.5 | 0.000 | 6.3 |
| decomp | 1 (readout) + 2 | 92.3 +- 1.1 | 92.3 +- 1.1 | 0.000 | 6.5 |
| vn | 1+2 | 87.5 +- 1.7 | 87.5 +- 1.7 | 0.000 | |

OLMo-2-7B number-token features:

| head | lever | acc_in | acc_out | eq_err90 | theta_mae |
|---|---|---|---|---|---|
| mlp | none | 97.4 +- 0.6 | 33.0 +- 2.4 | 0.359 +- 0.010 | |
| decomp | none | 99.2 +- 0.3 | 17.4 +- 2.8 | 0.416 +- 0.014 | 19.2 |
| vn | none | 91.4 +- 1.2 | 44.5 +- 2.7 | 0.353 +- 0.018 | |
| mlp | 2: canon | 98.3 +- 1.0 | 98.3 +- 1.0 | 0.000 | |
| decomp | 2: canon | 99.5 +- 0.0 | 99.5 +- 0.0 | 0.000 | 0.4 |
| vn | 2: canon | 91.8 +- 1.7 | 91.8 +- 1.7 | 0.000 | |
| mlp | 1: eq=out | 96.2 +- 0.7 | 97.2 +- 0.2 | 0.052 +- 0.011 | |
| decomp | 1: eq=out | 99.2 +- 0.1 | 99.3 +- 0.6 | 0.009 +- 0.004 | 0.5 |
| decomp | 1: eq=readout | 99.6 +- 0.3 | 99.8 +- 0.2 | 0.005 +- 0.004 | 0.3 |
| vn | 1: eq=out | 88.6 +- 3.4 | 91.8 +- 1.8 | 0.162 +- 0.037 | |
| mlp | 1+2 | 96.1 +- 1.2 | 96.1 +- 1.2 | 0.000 | |
| decomp | 1 (out) + 2 | 99.7 +- 0.2 | 99.7 +- 0.2 | 0.000 | 0.4 |
| decomp | 1 (readout) + 2 | 100.0 +- 0.0 | 100.0 +- 0.0 | 0.000 | 0.3 |
| vn | 1+2 | 89.1 +- 3.2 | 89.1 +- 3.2 | 0.000 | |

Qwen2.5-7B rich digit-token features (train_lift.py, 3 slots x 3 layers):

| head | lever | acc_in | acc_out | eq_err90 |
|---|---|---|---|---|
| decomp1 | none | 97.6 +- 1.1 | 26.0 +- 2.1 | 0.385 +- 0.008 |
| vnprod | none | 99.5 +- 0.2 | 39.0 +- 1.5 | 0.310 +- 0.007 |
| decomp1 | 2: canon | 97.6 +- 1.2 | 97.6 +- 1.2 | 0.000 |
| vnprod | 2: canon | 99.5 +- 0.0 | 99.5 +- 0.0 | 0.000 |

decomp1 here is seed-for-seed identical to the train_head decomp rows
above (same features, same seeds), a useful cross-check of the two
scripts. The `theta_mae=90.0` printed on the rich `+canon` rows is a
reporting artefact: train_lift shifts the final prediction back by
theta_y - theta_sib but not the theta readout it reports, and the four
possible shifts {0, 90, 180, 270} average to exactly 90 deg of angular
error. The prediction shift itself is right (acc_out = acc_in, beta_mae
unchanged). Lever 1 was not run on the rich heads (no theta readout to
rotate in vnprod).

Headline comparison, no wrapper, the fair version of Lever 1 for each
head (mlp: consistency on the answer; decomp: consistency on the
readouts):

| features | mlp acc_out / eq_err90 | decomp acc_out / eq_err90 / theta_mae |
|---|---|---|---|
| Qwen2.5 number token | 94.9 / 0.071 | 96.7 / 0.024 / 0.7 |
| Qwen2.5 last token | 89.7 / 0.133 | 92.8 / 0.102 / 5.2 |
| OLMo-2 number token | 97.2 / 0.052 | 99.8 / 0.005 / 0.3 |

Reading:

1. Lever 2 does exactly what it must: acc_out = acc_in and eq_err90 = 0
   for every head on every feature set, 12 of 12 blocks. It therefore
   ranks heads by in-range accuracy (decomp >= mlp > vn everywhere,
   vnprod best on rich features) and cannot by itself show that
   structure helps: the mlp gets the same guarantee from the wrapper.
   Combining the two levers adds nothing over Lever 2 alone (all
   differences within one sd), as expected, since canonicalisation
   already removes the out-of-range inputs that Lever 1 fixes.
2. Lever 1 is the real result and it holds on all three feature sets.
   With no wrapper and no out-of-range label, the decomp theta readout
   learns theta >= 270 from unlabelled rotations of training scenes:
   theta_mae 18.1 -> 0.7 (Qwen2.5 number token), 15.3 -> 5.2 (last
   token), 19.2 -> 0.3 (OLMo). Out-of-range accuracy goes 26.0 -> 96.7,
   48.0 -> 92.8, 17.4 -> 99.8. On every feature set the decomp head
   with readout consistency beats the mlp with answer consistency on
   acc_out and eq_err90 at once (and on acc_in on two of three), which
   reverses the mlp > decomp ordering seen on strict extrapolation
   without the lever. OLMo number token is the cleanest case: 99.6 in,
   99.8 out, eq_err90 0.005 vs mlp 96.2 / 97.2 / 0.052.
3. Readout consistency vs answer consistency on the decomp head:
   readout wins on acc_out and eq_err90 on all three feature sets, and
   is far more stable on the weak last-token lift (theta_mae 5.2 +- 0.0
   vs 14.6 +- 3.7, where one eq=out seed left theta at 19.7). The
   answer-level loss can be satisfied by compensating errors in the two
   readouts; the readout-level loss cannot.
4. Where the lift is weak (last token) the residual error is in beta
   (beta_mae 7.8 with the lever vs 3.9 on number tokens), which no
   rotation-consistency lever can touch: beta is invariant under turning
   the relatum, so the pairs carry no signal about it. eq_err90 stays at
   0.10 there for the same reason.
5. The vn head is last everywhere, with or without levers, as before;
   with eq=out its eq_err90 (0.16-0.21) is also the worst of the three.

### Wave 2 (planned 2026-11-07): second rotation, reach of the pairs, data efficiency, mechanistic checks

Seven follow-ups were proposed after the lever result. Items 1, 3, 4 and 6
are implemented below (code written and smoke-tested locally; cluster jobs
to submit); items 2 (composition), 5 (LoRA with a consistency loss on the
model's own answer distribution) and 7 (surface-form robustness) follow in
wave 3 once these are in.

Code changes (all backward compatible: every earlier command reproduces its numbers):

- `forest_c_generator.py --orbit-kind relatum|locatum|scene`: besides the
  relatum turn (theta + alpha), the locatum can move round the relatum
  (beta + alpha, answer rotates by +alpha) or the whole scene can turn
  (both + alpha, answer fixed). `forest_c_orbit.jsonl` is `--n 500 --seed 1
  --orbit 8` (verified: regenerated byte-identical); `forest_c_orbit_loc.jsonl`
  (3816 items) and `forest_c_orbit_scene.jsonl` (3916) use the same seed, so
  all three share the same 500 scenes and their alpha = 0 items.
- `train_head.py`: pairs now carry (dth, dbe) = (theta_y - theta_x,
  beta_y - beta_x); the answer moves by dbe - dth, the theta readout by
  dth, the beta readout by dbe (`eq=out` and `eq=readout` use these; the
  relatum-orbit numbers are unchanged). New flags: `--cut-var theta|beta|both`
  and `--cut C` (training range [0, C) of the held-out angle(s); extrap and
  xscenes splits, acc_in / acc_out and `--canon` follow it), `--max-turn T`
  (pairs may differ by at most T deg), `--label-frac f` (fraction of the
  labelled items, per seed), `--n-pairs N` (subsample the pairs). xscenes rows
  also print `acc_q=` accuracy per 90-deg quarter of the held-out angle.
- `merge_orbits.py`: concatenates orbit files sharing their scenes
  (drops duplicate alpha = 0 items), so one scene holds relatum turns and
  locatum moves together (pairs of mixed kind get both dth and dbe != 0).
- `forest_c_llm.py --alllayers k`: saves [theta token, beta token, last
  token] at every k-th layer and the last, `<out>_alllayers.npz` float16.
- `analyze_fourier.py` (numpy): per number token, CV R^2 of linear
  decoding of cos/sin(2 pi angle / P) for P in {360, 180, 120, 90, 100,
  50, 20, 10}; linear extrapolation of the angle from theta < 270 (linear
  version of the clamp); variance of the features explained by the 360
  family vs the digit cycles (100, 10); linear digit decodability.
- `layer_sweep.py`: per saved layer, decomp on the number tokens (theta
  MAE in / out of range, beta MAE, acc_in, acc_out, eq_err90) and mlp /
  decomp on the last token, xscenes split.
- `patch_theta.py`: activation patching of the theta digit tokens at
  layer l from a same-scene donor with theta + 90 (or + 180); reads whether
  the model's answer follows the donor's gold bin and whether a decomp
  probe on the final-layer theta token follows the donor's theta.

Jobs (scripts take the model as argument; `olmo` first because its weights
are on the cluster, Qwen2.5 was deleted for space):

| script | partition, time | what | output |
|---|---|---|---|
| `run_feats2.sh <m>` | spgpu, 3.5 h | locatum + scene orbit features (number + last token), all-layer features of the relatum orbit | `feats2_<id>.out`, `<m>_num_orbit_loc_*`, `<m>_num_orbit_scene_*`, `<m>_num_orbit_layers_alllayers.npz` |
| `run_reach.sh <m>` | standard, 3.5 h | item 3: cut 270 / 180 / 90 x pairs turning <= 45 / 90 / 180, mlp:out vs decomp:readout, 3 seeds, acc per quarter | `reach_<id>.out` |
| `run_eff.sh <m>` | standard, 3.5 h | `analyze_fourier.py` on all available number-token files; item 4: label fraction {0.05, 0.1, 0.25, 1} x pairs {0, 100, 1000, all} | `eff_<id>.out` |
| `run_beta.sh <m>` (afterok feats2) | standard, 4 h | item 1: locatum orbit with beta >= 270 held out (number and last token); relatum+locatum joint and relatum+scene joint with theta or beta >= 270 held out; layer sweep | `beta_<id>.out` |
| `run_patch.sh <m>` | spgpu, 1 h | item 6c: patching at every 2nd layer, shifts 90 and 180, 200 pairs each | `patch_<id>.out`, `patch_<m>_90.json`, `patch_<m>_180.json` |

Expectations to check against: (1) locatum pairs fix the beta readout
out of range the way relatum pairs fixed theta, and the whole-scene orbit
trains the readouts (readout loss) but not the answer (answer loss); (3)
with pairs limited to 45-deg turns the anchor has to be passed along in
hops, so accuracy per quarter should fall with distance from the training
range if the hops lose precision; (4) decomp + readout pairs should match
the mlp with far fewer labels; (6) the number token should show strong
digit-cycle structure and a weaker, non-extrapolating period-360 direction
(linear readout clamps too), theta should be cleanest in the middle
layers, and patching should move the probe before it moves the answer.

### Wave 2 results, part 1: reach of the pairs, data efficiency, Fourier check (2026-11-07, `reach_65636888.out`, `eff_65636889.out`; local copies `results/reach_65636888_qwen.out`, `results/eff_65636889_qwen.out`)

All Qwen2.5-7B number-token features, xscenes split, 3 seeds, 2000 steps.
mlp = answer-level consistency (`mlp:out`), decomp = readout-level
consistency (`decomp:readout`), pairs from all rotations of the training
scenes. acc_q = accuracy per 90-deg quarter of theta on the held-out
scenes (quarter 0 = [0, 90) ... quarter 3 = [270, 360)).

**Item 3: how far do the pairs reach?** Training range narrowed to
theta < 270, < 180, < 90; pairs limited to turns of at most 45, 90 or
180 deg (45 = adjacent rotations only, so the anchor must be passed along
in hops: 3 hops to reach [270, 360) from [0, 180), 6 hops from [0, 90)).

| train range | pairs | mlp acc_out (eq_err90) | decomp acc_out (eq_err90, theta_mae) | decomp acc_q |
|---|---|---|---|---|
| < 270 (2340 labelled) | none | 43.2 (0.311) | 26.0 (0.385, 18.1) | 97.8/97.4/97.6/26.0 |
| | <= 45 | 92.5 (0.076) | 96.2 +- 1.2 (0.023, 0.6) | 97.6/98.1/97.9/96.2 |
| | <= 90 | 93.2 (0.085) | 96.4 +- 0.4 (0.028, 0.6) | 97.6/97.1/97.9/96.4 |
| | <= 180 | 94.9 (0.071) | 96.7 +- 0.6 (0.024, 0.7) | 98.0/98.1/97.1/96.7 |
| < 180 (1560) | none | 22.2 (0.665) | 14.0 (0.718, 55.3) | 97.2/97.8/28.0/0.0 |
| | <= 45 | 94.2 (0.069) | 96.3 +- 0.4 (0.038, 0.7) | 96.9/97.4/97.1/95.6 |
| | <= 90 | 94.7 (0.081) | 96.2 +- 0.6 (0.031, 0.7) | 97.8/97.1/96.9/95.4 |
| | <= 180 | 94.5 (0.086) | 96.9 +- 0.6 (0.029, 0.7) | 97.6/97.8/97.3/96.6 |
| < 90 (780) | none | 12.9 (0.914) | 11.7 (0.927, 81.7) | 96.9/29.4/0.0/5.6 |
| | <= 45 | 83.2 +- 2.7 (0.204) | **10.7 +- 0.6 (0.951, 80.2)**, all 3 seeds | 95.9/14.5/0.0/17.6 |
| | <= 90 | 95.0 (0.075) | 66.1 +- 42.0: seeds 0 and 2 at 94.5 / 97.1 (eq 0.06 / 0.02, theta 0.7), seed 1 failed (6.7, 0.968, 84.5) | |
| | <= 180 | 94.7 (0.080) | 95.8 +- 1.4 (0.031, 0.7) | 97.4/95.7/96.2/95.6 |

Reading. (a) With half the circle labelled (< 180) the pairs reach the
whole circle at every turn limit, including adjacent-only pairs: 94-97
in the far quarter, flat across quarters, no fall-off with distance. (b)
With a quarter labelled (< 90) there is a limit, and it is sharper for
the structured head: adjacent-only pairs (6 hops) leave the decomp theta
readout at 80 deg error on all three seeds (eq_err90 0.95, in-range
accuracy intact at 95.9), while the mlp gets 83 with a degraded
equivariance error of 0.20; with turns up to 90 deg (3 hops) two decomp
seeds succeed completely and one fails completely; with direct pairs
(<= 180) both heads are back at 95-96. The readout consistency loss
has a bad basin when the labelled anchor is small and the chain of hops
is long: the readout stays clamped and the optimiser does not escape in
2000 steps. The answer-level loss on the mlp degrades gracefully
instead. (c) Where the anchor is large enough (< 180 or < 270) the decomp
head needs no long turns at all: 45-deg pairs give 96.2-96.3, the same
as all pairs. Summary for the report: the pairs pass the anchor along
over at least 3 hops; over 6 hops the structured head needs a larger
anchor, longer turns, or (untested) more steps or a curriculum.

**Item 4: data efficiency.** Training range theta < 270 (2340 labelled
items at fraction 1.0; 117-135 at 0.05); pairs subsampled to 0, 100,
1000 or all (~11,000). acc_in / acc_out:

| labels | pairs | mlp | decomp |
|---|---|---|---|
| 5% | 0 | 55.4 / 22.1 | 85.6 / 28.7 |
| 5% | 100 | 51.1 / 35.2 | 84.6 / 80.3 |
| 5% | 1000 | 54.4 / 50.4 | 87.5 / 86.3 |
| 5% | all | 79.6 +- 6.5 / 76.9 +- 6.5 | 91.0 +- 1.8 / 90.1 +- 2.8 |
| 10% | 0 | 69.7 / 28.5 | 91.4 / 32.0 |
| 10% | 100 | 63.2 / 35.5 | 90.3 / 85.1 |
| 10% | 1000 | 77.8 / 72.1 | 94.4 / 93.1 |
| 10% | all | 92.5 / 90.6 | 95.3 / 93.7 |
| 25% | 0 | 85.5 / 36.4 | 95.1 / 31.0 |
| 25% | 100 | 83.5 / 51.0 | 93.8 / 89.0 |
| 25% | 1000 | 89.8 / 87.4 | 96.0 / 94.2 |
| 25% | all | 94.3 / 92.0 | 97.1 / 95.9 |
| 100% | 0 | 95.4 / 43.2 | 97.6 / 26.0 |
| 100% | 100 | 93.7 / 71.8 | 96.8 / 91.6 |
| 100% | 1000 | 94.5 / 93.1 | 97.8 / 96.2 |
| 100% | all | 95.3 / 94.9 | 97.7 / 96.7 |

eq_err90 with all pairs: mlp 0.105 / 0.081 / 0.081 / 0.071, decomp
0.042 / 0.042 / 0.025 / 0.024 (5 / 10 / 25 / 100 % labels).

Reading. (a) The decomposition itself is label-efficient before any
pairs: with ~125 labelled items the two readouts of directly stated
quantities reach 85.6 in range where the mlp reaches 55.4. (b) Headline
numbers: decomp with 10% of the labels and all pairs (95.3 / 93.7)
matches the mlp with 100% of the labels and all pairs (95.3 / 94.9);
decomp with 5% labels and 100 pairs (80.3 out of range) beats the mlp
with 20x the labels and the same 100 pairs (71.8). (c) The pairs also
regularise the label-starved mlp in range (55 -> 80 at 5% labels), with
high seed variance (+- 6.5). (d) The remaining decomp error at few
labels is beta (beta_mae 9.4 at 5% vs 3.9 at 100%), which relatum pairs
cannot teach; theta is at 0.7 deg already at 5%.

**Item 6b: Fourier / digit structure of the number tokens**
(`analyze_fourier.py`, all three models, numpy ridge, 5-fold CV by scene).

- Linear decodability of cos/sin(2 pi angle / P): R^2 >= 0.998 for every
  period on the theta token (72 distinct values in 3584-4096 dims, so any
  function of the number is linearly decodable and the test is
  uninformative there) and 0.80-0.99 on the beta token (267 values). The
  digits are linearly decodable at 100 / 100 / 100 % (hundreds / tens /
  ones) on both tokens for all three models: the number token holds the
  exact digit identity.
- Linear extrapolation (fit cos/sin of the angle on theta < 270, read
  back with atan2): in range 0.1-0.5 deg, out of range 60-81 deg (Qwen2.5
  70.5 theta / 63.0 beta, Qwen3 59.6 / 65.5, OLMo 81.5 / 79.3 at lambda
  10); mean predicted angle on [270, 360) is 231-253 deg against the true
  315. A **linear** readout clamps exactly like the MLP readout did:
  there is no single direction with period 360 that spans the circle;
  the in-range fit uses directions that stop at the edge of the range.
- Variance explained (CV R^2 of the features regressed on functions of
  the angle), theta token: one-hot of the angle 0.76 / 0.82 / 0.79
  (Qwen2.5 / Qwen3 / OLMo), the 360-family of harmonics 0.24 / 0.38 /
  0.31, digit cycles (100, 50, 33, 25) 0.07-0.12, period 10 0.06-0.08,
  all low-frequency designs together 0.40-0.56. About 80% of the
  variance of the token is a function of the number, but only half of
  that is smooth in the angle or in the digit cycles; the rest is
  categorical, digit-identity-like. Beta token: one-hot overfits (267
  values; the ceiling is not meaningful); 360-family 0.18-0.26.

Picture for the report (to be completed with 6a and 6c): the number
token carries the digits exactly plus a weak, piecewise period-360
component; an angle readout fitted on three quarters of the circle,
linear or not, has nothing to continue along in the fourth quarter.
That is why the clamp appears, and why either the digit lift (exact) or
unlabelled rotations (anchoring the fourth quarter) are needed.

### Wave 2 results, part 2: reach on OLMo, new orbit features, activation patching (2026-11-07, `reach_65636890.out`, `feats2_65636887.out`, `patch_65636892.out`; local copies in `results/`)

**Item 3 on OLMo-2 number tokens** (same grid as the Qwen2.5 table above;
acc_out, 3 seeds, eq_err90 in brackets):

| train range | pairs | mlp | decomp |
|---|---|---|---|
| < 270 | none | 33.0 (0.359) | 17.4 (0.416, theta 19.2) |
| | <= 45 | 96.2 (0.057) | 99.8 (0.008, theta 0.4) |
| | <= 90 | 96.3 (0.051) | 99.3 (0.007) |
| | <= 180 | 97.2 (0.052) | 99.8 (0.005) |
| < 180 | none | 16.2 (0.719) | 11.6 (0.751, theta 56.9) |
| | <= 45 | 96.3 (0.052) | seeds 0, 1: 99.5 / 100.0; seed 2 failed (2.8, eq 0.829, theta 62.7) |
| | <= 90 | 96.5 (0.052) | 99.5 (0.004) |
| | <= 180 | 96.9 (0.052) | 99.6 (0.006) |
| < 90 | none | 13.9 (0.920) | 11.0 (0.930, theta 81.1) |
| | <= 45 | seeds 0, 2: 97.8 / 95.7; seed 1 degraded (69.6, eq 0.331) | seed 0: 99.8 (0.005); seeds 1, 2 failed (11.3 / 10.6, eq 0.95, theta 80) |
| | <= 90 | 97.1 (0.041) | 99.0 (0.008, theta 0.6), all seeds |
| | <= 180 | 96.9 (0.045) | 99.4 (0.005) |

Same picture as Qwen2.5, with the failure now visibly probabilistic:
with adjacent-only pairs the decomp readout loss fails on 1 of 3 seeds
at 3 hops (< 180) and 2 of 3 at 6 hops (< 90), and when it does not
fail it is at 99.5-100. The mlp answer loss also has one degraded seed
at 6 hops (69.6). With turns up to 90 deg every seed of both heads
succeeds even from a 90-deg anchor (decomp 99.0, mlp 97.1), so the
practical rule is: pairs should include turns of at least 90 deg, or
the anchor should cover half the circle. OLMo features are cleaner
than Qwen2.5 throughout (decomp 99-100 vs 96-97 when the pairs work).

**New feature files (OLMo-2, `run_feats2.sh olmo`).** Locatum orbit
`forest_c_orbit_loc.jsonl` (3816 items) and whole-scene orbit
`forest_c_orbit_scene.jsonl` (3916), same 500 scenes as the relatum
orbit (seed 1), with number-token and last-token features
(`olmo_num_orbit_loc_*`, `olmo_num_orbit_scene_*`); all-layer features
of the relatum orbit `olmo_num_orbit_layers_alllayers.npz` (3900, 3, 17,
4096) float16, 1.6 GB, layers 0, 2, ..., 32. OLMo zero-shot on the new
orbits: 21.7 (locatum) and 23.5 (scene), answering only left / back as
on the relatum orbit (22.0). Home quota after this job: 73.2 / 80 GiB.

**Item 6c: activation patching (OLMo-2, 200 pairs per shift).** Pairs
of same-scene held-out items with theta_d = theta_r + 90 (or + 180);
the donor's residual-stream states at the theta digit token(s) are
written into the recipient's forward pass at layer l (0 = embeddings,
32 = final). Probe = decomp head trained on the saved number-token
features of the training scenes (theta MAE 0.5 deg on held-out scenes).

| | shift 90 | shift 180 |
|---|---|---|
| base model answer = recipient gold | 18.0 | 29.0 |
| base model answer = donor gold | 21.5 | 25.5 |
| patched answer = donor gold, any layer | 20.5-22.5 | 23.5-26.0 |
| patched answer unchanged from base, layer 0 / 8 / 16 / 32 | 85.5 / 91.5 / 97.5 / 100 | 73.0 / 85.5 / 96.0 / 100 |
| probe theta after patch, error to donor theta, every layer | 0.5 | 0.5 |
| probe theta after patch, error to recipient theta | 89.8 | 179.5 |
| probe beta after patch | 2.0-2.7 (base 2.1 / 1.9) | |

Reading. The probe follows the patch perfectly at every layer, from the
embeddings to the final state, and beta is untouched: the facing angle
is present, localised at its own token, and carried intact through the
whole stack. The model's answer never follows: at no layer does the
patched answer match the donor's gold above the base rate, and the
answer is unchanged in 85.5% of cases even when the theta token is
replaced at the embedding layer, which is the same as editing the
digits in the prompt (the remaining 14.5% change without moving toward
the donor's answer). OLMo-2's zero-shot answer is therefore nearly
independent of theta, consistent with its confusion matrix (left and
back only, 22% accuracy, below chance). This is the cleanest statement
of the project's premise: the information is in h, exactly readable by
a two-line probe, and the model does not use it. The sensitivity of the
answer to the theta token decays with depth (unchanged 85.5 -> 100%
from layer 0 to 32), so whatever little the model reads from that token
it reads early. Replicating on Qwen2.5 (zero-shot 46.8, so an answer
that does depend on theta) would show at which layer the model reads
theta; this needs the Qwen2.5 weights back on the cluster.

### Wave 2 results, part 3: the second rotation fixes beta; layer sweep (2026-11-07, `beta_65636891.out`; local copy `results/beta_65636891_olmo.out`)

OLMo-2 features, xscenes-style splits on the new orbits, 3 seeds, 2000
steps, pairs from all items of the training scenes. acc_in / acc_out,
eq_err90 in brackets, decomp readout errors theta / beta in deg.

**Item 1a: locatum orbit (the box moves, theta fixed), beta >= 270 held out.**

| features | head | no pairs | locatum pairs |
|---|---|---|---|
| number token | mlp | 96.1 / 30.2 (0.382) | 96.1 / 94.5 (0.070) |
| number token | decomp, eq=out | 99.4 / 21.9 (0.394; theta 1.2, beta 19.1) | 99.2 / 99.7 (0.008; theta 1.2, beta 1.4) |
| number token | decomp, eq=readout | | 99.6 / 99.8 (0.004; theta 1.2, beta 1.4) |
| last token | mlp | 86.5 / 62.4 (0.282) | 87.6 / 84.5 (0.176) |
| last token | decomp, eq=out | 85.9 / 27.3 (0.426; theta 21.5, beta 23.5) | 84.4 / 80.2 (0.157; theta 17.0, beta 7.9) |
| last token | decomp, eq=readout | | 83.0 / 81.4 (0.127; theta 16.5, beta 4.9) |

The mirror image of Lever 1: with beta held out the *beta* readout
clamps (19.1 deg, theta untouched at 1.2) and locatum pairs fix it (1.4
deg, 99.8 out of range), exactly as relatum pairs fixed theta. Each
readout is repaired by the rotation that acts on it. On the last token
the same holds for beta (23.5 -> 4.9 with readout consistency, vs 7.9
with answer consistency), while theta, which the locatum orbit never
moves, stays at 16.5-17; there the mlp is slightly ahead on accuracy
(84.5 vs 81.4) and behind on equivariance error (0.176 vs 0.127), so on
the weak last-token lift the picture is mixed as before.

**Item 1b: joint orbits, theta >= 270 or beta >= 270 held out
(number token).** relatum+locatum: 7216 items, 3184 labelled, 1452 test
(703 out of range); relatum+scene: 7316 / 3254 / 1472 (670).

| orbit | head | no pairs | pairs |
|---|---|---|---|
| relatum + locatum | mlp | 96.8 / 33.1 (0.481) | 97.2 / 98.3 (0.036) |
| | decomp, eq=out | 99.9 / 31.6 (0.470; theta 23.2, beta 20.1) | 99.7 / 99.9 (0.004; 0.6, 1.3) |
| | decomp, eq=readout | | 99.7 / 99.8 (0.005; 0.4, 1.2) |
| relatum + scene | mlp | 97.6 / 33.0 (0.487) | 97.5 / 97.5 (0.039) |
| | decomp, eq=out | 99.9 / 31.5 (0.486; theta 18.9, beta 20.5) | 100.0 / 99.9 (0.000; 0.6, 1.2) |
| | decomp, eq=readout | | 100.0 / 100.0 (0.000; 0.3, 1.1) |

Both readouts clamp when both ranges are held out (23 / 20 deg) and
both are repaired at once by the mixed pairs; the decomp head reaches
99.8-100 with eq_err90 0.000-0.005 on 4716-6002 pairs, the mlp 97.5-98.3
with 0.036-0.039. Caveat on the relatum+scene block: the joint file also
contains mixed pairs between a relatum-turned item and a scene-turned
item of the same scene (dth = alpha' - alpha, dbe = alpha'), which move
the answer, so this block does not isolate the pure whole-scene pairs
(answer invariant) as intended; a `--pair-kinds` filter would be needed
for that test. Not run.

**Item 6a: layer sweep (OLMo-2, relatum orbit, theta >= 270 held out, 1
seed, 1500 steps; `layer_sweep.py`).** Number tokens -> decomp (split
readouts); last token -> mlp and decomp.

| layer | num decomp: theta in / out, beta, acc_in / acc_out, eq90 | last mlp: acc_in / acc_out | last decomp: theta, beta |
|---|---|---|---|
| 0 (embeddings) | 0.2 / 67.9, 1.6, 100.0 / 25.6, 0.372 | 26.3 / 21.0 | 90.0, 82.7 |
| 2 | 0.1 / 66.1, 1.1, 99.5 / 26.2, 0.372 | 67.7 / 21.0 | 40.7, 35.0 |
| 4 | 0.2 / 64.9, 1.2, 99.7 / 28.7, 0.360 | 66.8 / 26.2 | 36.9, 38.5 |
| 8 | 0.2 / 80.8, 1.6, 99.5 / 11.3, 0.446 | 77.9 / 28.2 | 25.7, 28.0 |
| 12 | 0.4 / 82.0, 2.9, 98.5 / 15.9, 0.433 | 83.6 / 48.2 | 21.2, 21.5 |
| 16 | 0.4 / 89.8, 2.9, 99.3 / 10.3, 0.454 | 86.5 / 66.2 | 19.0, 16.9 |
| 18 | 0.2 / 83.3, 2.4, 99.5 / 14.9, 0.426 | 89.9 / 61.5 | 18.0, 11.0 |
| 20 | 0.2 / 72.7, 2.2, 100.0 / 24.1, 0.379 | 89.4 / 67.7 | 18.9, 11.9 |
| 22 | 0.2 / 71.9, 2.3, 99.7 / 25.6, 0.374 | 89.1 / 64.6 | 18.3, 11.2 |
| 26 | 0.3 / 75.7, 2.1, 99.7 / 19.0, 0.407 | 89.6 / 57.9 | 19.4, 11.7 |
| 32 (final) | 0.4 / 76.0, 2.6, 99.0 / 18.5, 0.412 | 86.5 / 50.3 | 22.5, 13.0 |

Reading. (a) Number tokens: theta and beta are read exactly (0.1-0.4 /
1.1-2.9 deg) at every depth, the embedding layer included (OLMo spells
a number as one token, so the embedding is a lookup table), and the
out-of-range clamp is present at every depth too (65-90 deg, worst in
the middle layers 8-16, mildest at the embeddings and around layer 20).
No layer develops a representation of the number that continues round
the circle; the clamp is a property of how numbers are stored, not of
one depth. (b) Last token: it carries nothing at layer 0 (26 = chance),
picks the angles up through the stack, peaks at layers 18-22 (acc_in
89.9, acc_out 67.7, theta 18, beta 11) and then loses part of it again
towards the output (final layer 86.5 / 50.3, theta 22.5, beta 13.0). The
final layer, which all last-token experiments in this project use, is
not the best layer for the last token: about layer 20 would add 3 points
in range and 17 out of range. The number-token results are unaffected
(final-layer number tokens read theta at 0.4 deg). Worth one sentence in
the report; redoing the last-token baselines at layer 20 is optional.

Wave 2 is complete with this job. Disk after wave 2: 73.2 / 80 GiB; the
all-layer file (1.6 GB) can be deleted now that the sweep is logged.

### Wave 3 (written 2026-11-07, not yet submitted): composition and an equivariant LLM

- Item 2, composition. `forest_c_compose.py` makes two-step items: R faces
  theta, M is turned gamma counter-clockwise from R's heading (M faces
  theta + gamma, never stated), L is at camera bearing beta from M; asked
  in M's frame, so beta_rel = beta - theta - gamma. 4000 items, seed 1,
  balanced bins. `forest_c_llm.py --numfeats` saves the theta, gamma and
  beta tokens (n, 3, d) for such items. `train_compose.py`: mlp on the
  three tokens vs decomp2 (a learned phi readout from the theta and gamma
  tokens jointly, exact subtraction of beta) vs decomp3 (three readouts,
  two exact products). Splits: random; combo:0,2 and combo:0,1,2 = train
  on items whose quarter difference (q_theta - q_gamma) mod 4 is in the
  set, test on the others, so each readout sees its whole range but the
  theta/gamma combinations are new. Job `run_compose.sh <m>` (spgpu,
  2.5 h): generation, zero-shot answers, features, heads.
- Item 5, equivariant LLM. `lora_consistency.py`: LoRA (r 16, q/k/v/o)
  on the relatum orbit; labelled items = training scenes with theta <
  270 (cross-entropy on the four answer-word logits); consistency = KL
  between the answer distribution of y and that of x shifted by -d/90
  bins over same-scene pairs of training scenes with d a multiple of 90
  (both directions, stop-gradient target). Modes base / sup / sup+cons /
  cons; 600 steps of 8 labelled items + 8 pairs. Evaluation on held-out
  scenes: acc_in, acc_out, eq_err90 of the model's own answers
  (restricted argmax over the four words), plus the 2000-item base set.
  Job `run_lora.sh <m>` (spgpu, 3 h; needs `pip install peft`).
- Item 7 (surface forms) not yet written.

### Wave 3 results, part 1: composition (2026-11-07, `compose_65645441.out`; local copy `results/compose_65645441_olmo.out`)

OLMo-2 number-token features at the theta, gamma and beta tokens of the
4000 two-step items (`forest_c_compose.jsonl`, seed 1). Zero-shot OLMo-2
on the two-step question: 25.7 (chance; answers left or back only, as
on the one-step task). Heads, 3 seeds, 2000 steps, bin accuracy (MAE in
deg; readout errors in deg):

| split | n_train / n_test | mlp | decomp2 (phi from [theta, gamma] tokens, exact minus beta) | decomp3 (three readouts, two exact products) |
|---|---|---|---|---|
| random | 3200 / 800 | 87.4 +- 0.6 (12.3) | 99.1 +- 0.1 (2.9; phi 2.7, beta 1.1) | 99.8 +- 0.0 (1.5; theta 0.5, gamma 0.8, beta 1.2) |
| combo:0,2 (half the theta x gamma quarter combinations in training) | 1951 / 2049 | 64.4 +- 3.8 (33.9) | 67.2 +- 4.1 (32.1; phi 32.2, beta 1.2) | 99.2 +- 0.2 (2.1; theta 0.6, gamma 1.5, beta 1.4) |
| combo:0,1,2 (three quarters; test = the fourth) | 2966 / 1034 | 55.4 +- 6.6 (45.9) | 51.4 +- 3.0 (51.1; phi 51.2, beta 1.2) | 99.5 +- 0.1 (1.7; theta 0.5, gamma 1.1, beta 1.1) |

Reading. (a) In distribution the ordering is the one-step ordering,
widened: mlp 87.4 < decomp2 99.1 < decomp3 99.8. (b) On unseen
combinations of the two facing angles the mlp collapses to 55-64 and so
does decomp2, whose learned phi readout has to compose theta and gamma
inside one network and does not generalise (phi error 32-51 deg while
its beta readout stays at 1.2). decomp3 is unaffected: 99.2-99.5, every
readout within 1.7 deg. The structure composes; a learned map does not,
and putting the exact subtraction only at the last step (decomp2) is not
enough: the equivariant arithmetic has to sit at every composition.
(c) The combo:0,1,2 split is harder than combo:0,2 for the learned heads
(the held-out combination is a single quarter difference, so every test
item is maximally far from the training combinations), which is the
expected direction for a memorised joint map. Gap on the hardest split:
decomp3 99.5 vs mlp 55.4, by far the largest in the project.

### Wave 3 results, part 2: making the LLM itself equivariant (2026-11-07, `lora_65647039.out`; local copy `results/lora_65647039_olmo.out`)

OLMo-2-7B-Instruct, LoRA r = 16 on q/k/v/o (16.8 M trainable parameters,
0.23%), 600 steps, lr 1e-4, 8 labelled items + 8 pairs per step
(`lora_consistency.py`). Labels: the theta < 270 rotations of the 400
training scenes (2340 items). Pairs: 4680 same-scene pairs of training
scenes with a 90-deg-multiple turn, all theta, no labels. Loss on the
next-token logits restricted to the four answer words (bare tokens
front / left / back / right, chosen by the base model's preference).
Test: the 100 held-out scenes, all 8 rotations (780 items, 195 with
theta >= 270), plus the 2000-item base set. Accuracy = restricted argmax
over the four words. One seed.

| condition | held-out acc | acc_in | acc_out | eq_err90 (1170 pairs) | base set acc (in / out) |
|---|---|---|---|---|---|
| base model | 22.9 | 21.0 | 28.7 | 0.915 | 22.9 (21.3 / 27.6) |
| sup (labels only) | 79.6 | 88.5 | 52.8 | 0.290 | 80.3 (89.3 / 54.4) |
| sup + cons | **92.2** | 93.0 | **89.7** | **0.126** | 91.5 (93.1 / 86.7) |
| cons only (no labels) | 22.7 | 20.2 | 30.3 | 0.889 | 26.6 |

Reading. (a) Supervised LoRA on three quarters of the circle teaches
the answer in range (88.5) and clamps out of range (52.8), with an
equivariance error of 0.29: the model, like the probe, learns the
mapping where it has labels. (b) Adding the consistency loss on the
answer distribution over unlabelled rotated pairs lifts out-of-range
accuracy 52.8 -> 89.7 and halves the equivariance error (0.290 ->
0.126), with in-range accuracy up as well (88.5 -> 93.0); the base set
replicates (80.3 -> 91.5). The information that the probes read out of
h can be taught to the model's own output with 600 LoRA steps and no
out-of-range label. (c) Consistency alone has the trivial solution: the
loss goes to 0.000 within 50 steps and nothing is learned (22.7,
eq_err90 0.889), because a bin-permutation-invariant (near-uniform)
answer distribution is perfectly consistent. The labels are what pin
the solution; the pairs then extend it. (d) The fine-tuned model is
far less equivariant than the head on the same features (0.126 vs
0.005 for decomp with readout consistency), and its out-of-range
accuracy is 10 points lower (89.7 vs 99.8): moving the constraint from
a two-readout head into 7B parameters through 4 attention matrices per
layer is much less sample-efficient than putting it where the geometry
is. Base-set zero-shot references for OLMo-2 (one-word, free
generation): 22.0 on the orbit set; restricted argmax here 22.9.
Costs: 7-20 min per condition on one A40-class GPU.

Wave 3 items 2 and 5 are done on OLMo-2. Item 7 (surface-form
robustness) is not written. Qwen2.5 replications (patching with a model
whose answer depends on theta; composition; LoRA) need the Qwen2.5
weights back on the cluster: home quota 73.4 / 80 GiB as of the end of
2026-11-07, Qwen3 blobs (~16 GB) deletable (`~/hf/hub/blobs` is a flat
blob store; resolve the symlinks under
`models--Qwen--Qwen3-8B/snapshots` to find them).

### Wave 4 (written 2026-11-07, to submit): fixing the VN head

Diagnosis of the VN head's losses so far (last in every table): (1) its
input arrows came from one linear projection of h, which does not
rotate with the scene, so the equivariance constraint matched nothing
real; (2) all nonlinear work had to happen inside the equivariant layers,
after the constraint. Recipe (user's, implemented in `train_head.py`):

- `Lift(d, K)`: a 2-layer MLP per angle (width 256) mapping the theta
  token state to K unit arrows and the beta token state to K unit arrows
  (normalised, so arrows cannot shrink to zero). The nonlinear work
  happens before any equivariant layer.
- `eq=readout` now applies to every lifted arrow: theta arrows of y must
  equal those of x rotated by dth, beta arrows by dbe. For the decomp
  head (K = 1 arrow per angle) this is exactly the earlier readout loss.
- `decompk`: plain average of the K arrows per angle, normalised, exact
  product. This is the "K readouts, averaged" baseline the comparison
  needs.
- `vnk`: same lifts, then VNLinear + VNReLU mixing within the theta bank
  and within the beta bank (never across them), initialised as identity /
  pass-through so it starts exactly as decompk; then trust weights per
  arrow from the bank's Gram matrix (invariant under a common rotation),
  softmax, weighted average (still equivariant), zero-initialised so it
  starts as the plain average. The trust weights are the one thing a
  plain MLP cannot do while staying exactly equivariant: down-weight,
  per item, the arrows that disagree with the rest.
- `--K` (default 8), `--layers` to concatenate several layers of an
  `_alllayers.npz` at the two tokens (different views for the lifts).

Comparisons: vnk vs mlp (structure vs none), vnk vs decomp (do K arrows
help), vnk vs decompk (does the learned mixing + trust help on its
own). Job `run_vnk.sh <m>` (standard, 3.5 h): number tokens with /
without pairs (mlp, decomp, decompk, vnk; vnk also with the answer-level
loss), the hard case (theta < 90 anchor, 45-deg pairs) where the
single-readout decomp fell into the clamped basin on 3 / 3 (Qwen) and
2 / 3 (OLMo) seeds, K = 32, and for OLMo the five layers 16-32
concatenated as lift input (needs `olmo_num_orbit_layers_alllayers.npz`,
still on disk).

### Wave 4 results, part 1: the fixed VN head on Qwen2.5 (2026-11-07, `vnk_65654283.out`; local copy `results/vnk_65654283_qwen.out`)

Qwen2.5-7B-Instruct number-token features (3900 x 7168), xscenes split,
train theta < 270 on 400 scenes, test all 8 turns of 100 held-out scenes
(780 items, 195 out of range), 2000 steps, 3 seeds, means. K = 8 arrows
per angle unless stated. Equivariance over 1170 90-deg pairs of the test
scenes; eq_dev is the mean angular deviation of the answer arrow from the
rotated one.

| block | head | eq | acc | acc_in | acc_out | eq_dev (deg) | eq_err90 |
|---|---|---|---|---|---|---|---|
| no pairs | mlp | none | 82.4 | 95.4 | 43.2 | 27.4 | 0.311 |
| no pairs | decomp | none | 79.7 | 97.6 | 26.0 | 31.1 | 0.385 |
| no pairs | decompk | none | 79.5 | 97.0 | 27.0 | 31.5 | 0.385 |
| no pairs | vnk | none | 78.9 | 96.5 | 26.1 | 31.6 | 0.388 |
| pairs (span) | mlp | out | 95.2 | 95.3 | 94.9 | 7.7 | 0.071 |
| pairs (span) | decomp | readout | 97.5 | 97.7 | 96.7 | 3.3 | 0.024 |
| pairs (span) | decompk | readout | 96.8 | 97.0 | 95.9 | 3.3 | 0.027 |
| pairs (span) | **vnk** | **readout** | **97.9** | **98.1** | **97.2** | **2.0** | **0.019** |
| pairs (span) | vnk | out | 95.7 | 95.7 | 95.7 | 4.3 | 0.038 |
| old VN head (canon job, same features) | vn | out | 87.2 | 86.9 | 87.9 | 18.2 | 0.205 |
| hard case (theta < 90, turns <= 45) | decomp | readout | 32.0 | 95.9 | 10.7 | 100.0 | 0.951 |
| hard case | decompk | readout | 52.4 (+-19) | 96.7 | 37.6 (+-25) | 67.2 | 0.651 |
| hard case | vnk | readout | 25.1 | 81.0 | 6.4 | 102.8 | 0.995 |
| K = 32, pairs | decompk | readout | 97.3 | 97.9 | 95.6 | 3.3 | 0.027 |
| K = 32, pairs | vnk | readout | 76.3 (+-15) | 76.4 | 76.1 | 1.4 | 0.011 |

Reading.

1. The recipe works where the old head failed. On the main setting
   (pairs from the training scenes, arrow-level readout loss) vnk is the
   best head on every column: acc 97.9 vs decomp 97.5 vs mlp 95.2,
   acc_out 97.2 vs 96.7 vs 94.9, eq_err90 0.019 vs 0.024 vs 0.071. The
   old VN head on the same features sat at 87.2 / 0.205, last in every
   table; moving the nonlinearity in front of the equivariant layers
   (the lifts) and training every arrow to rotate takes it from last to
   first. The accuracy gain over decomp is within seed noise (acc_out per
   seed 97.9 / 96.9 / 96.9 vs 96.9 / 97.4 / 95.9); the equivariance gain
   is not: eq_dev 1.9 / 2.0 / 2.2 deg vs 3.6 / 2.9 / 3.4 on every seed.
2. The gain is from the mixing + trust, not from K. decompk (the same K
   = 8 lifted arrows, plainly averaged) is slightly *worse* than the
   single-readout decomp (96.8 / 95.9 / 0.027 vs 97.5 / 96.7 / 0.024), at
   K = 8 and at K = 32 alike. So "more readouts, averaged" buys nothing;
   the learned per-item down-weighting of disagreeing arrows (the one
   thing a plain MLP cannot do while staying exactly equivariant) is what
   vnk adds. vnk vs decompk: 97.9 / 97.2 / 0.019 vs 96.8 / 95.9 / 0.027.
3. The arrow-level loss matters for vnk too: with the answer-level loss
   (vnk:out) it drops to 95.7 / 0.038, i.e. to mlp level, confirming the
   lever-1 finding that the constraint has to be placed on the readouts.
4. Without pairs every head clamps alike (acc_out 26-27 for the three
   lifted heads, 43 for mlp), as before: the structure does not
   extrapolate on its own, the rotation pairs do.
5. The hard case (anchor theta < 90, pairs turning at most 45 deg) is
   NOT rescued, and the trust weighting makes it worse. decomp falls
   into the clamped basin on 3 / 3 seeds (theta_mae 80, eq_err90 0.95,
   as in wave 2); decompk escapes partially on 1 / 3 seeds (seed 1:
   theta_mae 24, acc_out 72.1) and fails on the other two; vnk collapses
   on 3 / 3 seeds to theta_mae 90.0 +- 0.1 with acc_in 81, which is
   exactly what a constant theta readout at the training-range mean
   (~45 deg) gives (MAE 90 over uniform theta; a 45-deg constant is
   within 45 deg of every training theta, so about 80% of in-range bins
   are right). The extra flexibility opens an easier basin: meet the
   label loss with a constant pooled arrow and ignore the 45-deg pair
   loss. Pairs still need turns >= 90 deg or an anchor covering half the
   circle; no head architecture fixes that.
6. K = 32 breaks vnk: theta stays exact (2.2 deg) but the beta bank
   collapses to varying degrees (beta_mae 42.8 / 11.4 / 14.9), while
   eq_err90 is the lowest seen (0.011): the pooled beta arrow is
   perfectly equivariant and wrong. decompk at K = 32 is fine (97.3). The
   likely cause (untested) is optimisation: the trust nets take a K x K
   = 1024-entry Gram matrix with no normalisation, and the beta bank,
   whose pairs carry no beta signal when only the relatum turns, has
   nothing to pin it; dividing the Gram by K or lowering the trust-net lr
   would be the first fix. K = 8 is the setting to report.

Net: vnk at K = 8 with the arrow-level loss is the best head on Qwen
number tokens by a small margin in accuracy and a clear one in
equivariance (eq_dev 2.0 vs 3.3 deg), decompk shows the margin is the
mixing + trust rather than the extra arrows, and the head is less robust
than decomp (hard case, K = 32). OLMo run (65654284, incl. the five-layer
input) logged in part 2 below.

### Wave 4 results, part 2: the fixed VN head on OLMo-2, incl. five concatenated layers (2026-11-08, `vnk_65654284.out`; local copy `results/vnk_65654284_olmo.out`)

Same protocol as part 1 on OLMo-2-7B-Instruct number-token features
(3900 x 8192 at the final layer; 3900 x 40960 for layers 16, 20, 24, 28,
32 concatenated at both tokens). 3 seeds, means; K = 8 unless stated.

| block | head | eq | acc | acc_in | acc_out | eq_dev (deg) | eq_err90 |
|---|---|---|---|---|---|---|---|
| final layer, no pairs | mlp | none | 81.3 | 97.4 | 33.0 | 31.8 | 0.359 |
| final layer, no pairs | decomp | none | 78.8 | 99.2 | 17.4 | 34.3 | 0.416 |
| final layer, no pairs | decompk | none | 78.6 | 99.1 | 17.3 | 34.9 | 0.419 |
| final layer, no pairs | vnk | none | 78.7 | 98.9 | 18.1 | 34.5 | 0.416 |
| final layer, pairs | mlp | out | 96.5 | 96.2 | 97.2 | 6.0 | 0.052 |
| final layer, pairs | decomp | readout | 99.7 | 99.6 | 99.8 | 1.5 | 0.005 |
| final layer, pairs | decompk | readout | 98.8 | 98.8 | 99.0 | 1.6 | 0.006 |
| final layer, pairs | **vnk** | **readout** | **99.9** | **99.9** | **100.0** | **1.1** | **0.001** |
| final layer, pairs | vnk | out | 99.0 | 98.9 | 99.2 | 2.0 | 0.006 |
| old VN head (canon job, same features) | vn | out | 89.4 | 88.6 | 91.8 | 15.0 | 0.162 |
| final layer, hard case | decomp | readout | 55.2 (1 / 3 seeds escape) | 99.2 | 40.6 | 67.1 | 0.633 |
| final layer, hard case | decompk | readout | 53.2 (1 / 3 partial) | 99.0 | 37.9 | 69.3 | 0.663 |
| final layer, hard case | vnk | readout | 25.0 (3 / 3 collapse) | 81.5 | 6.2 | 102.9 | 0.997 |
| final layer, K = 32 | decompk | readout | 99.0 | 98.9 | 99.2 | 1.4 | 0.005 |
| final layer, K = 32 | vnk | readout | 87.1 (+-10) | 90.5 | 76.9 | 7.9 | 0.086 |
| 5 layers, no pairs | mlp | none | 83.3 | 98.5 | 37.3 | 29.9 | 0.328 |
| 5 layers, no pairs | decomp / decompk / vnk | none | 78.8 / 78.7 / 79.3 | 98.9-99.3 | 16.9-20.0 | 33-35 | 0.40-0.42 |
| 5 layers, pairs | mlp | out | 98.4 | 98.3 | 98.7 | 4.8 | 0.026 |
| 5 layers, pairs | decomp | readout | 99.2 | 99.2 | 99.2 | 1.3 | 0.005 |
| 5 layers, pairs | decompk | readout | 99.4 | 99.4 | 99.3 | 1.5 | 0.007 |
| 5 layers, pairs | **vnk** | **readout** | **99.9** | **99.9** | **100.0** | **0.8** | **0.001** |
| 5 layers, hard case | decomp / decompk / vnk | readout | 55.0 / 48.9 / 24.7 | 98.8 / 99.3 / 81.0 | 40.5 / 32.1 / 6.0 | 67 / 72 / 103 | 0.63 / 0.71 / 1.00 |

Reading.

1. Replicates Qwen, with a larger ceiling effect. vnk with the arrow-
   level loss is the best head: 99.9 / 100.0 out of range / eq_dev 1.1
   deg / eq_err90 0.001 (two of three seeds are exactly 100.0 and 0.000),
   vs decomp 99.7 / 99.8 / 1.5 / 0.005 and mlp 96.5 / 97.2 / 6.0 / 0.052.
   The old VN head on these features: 89.4 / 0.162. decompk is again a
   little worse than decomp (98.8 / 0.006), so again the gain is the
   mixing + trust, not K. The per-seed eq_dev is lower for vnk on every
   seed (1.2 / 0.7 / 1.3 vs 1.4 / 1.3 / 1.7).
2. On OLMo the answer-level loss already works well for vnk (99.0 /
   0.006, vs 95.7 / 0.038 on Qwen), i.e. the lift is good enough here
   that the constraint's placement matters less; the readout placement is
   still better.
3. Five concatenated layers help the MLP (96.5 -> 98.4, eq 0.052 ->
   0.026: different views of the number help an unstructured head) and
   do nothing for the structured heads, which are at the ceiling with
   the final layer alone (decomp 99.7 -> 99.2, vnk 99.9 -> 99.9, eq_dev
   1.1 -> 0.8). The ordering mlp < decompk ~ decomp < vnk is the same at
   both inputs. The 1.6 GB all-layer file can now be deleted.
4. The hard case is unchanged by the head and by the layers: decomp
   escapes the clamped basin on 1 / 3 seeds (as in wave 2: 2 / 3
   failures on OLMo), decompk partially on 1 / 3, vnk collapses on 3 / 3
   seeds to the constant theta readout (theta_mae 90.0, acc_in 81) seen
   on Qwen, at the final layer and with five layers alike. The reach
   limit of the pairs (turns >= 90 deg or an anchor covering half the
   circle) is a property of the loss landscape, not of the features or
   the head.
5. K = 32 again destabilises the beta bank (beta_mae 12.4 / 5.0 / 19.8
   across seeds; eq_err90 up to 0.167 on one seed here, unlike the
   "equivariant and wrong" Qwen case), while decompk at K = 32 is fine.
   Report K = 8.

Wave 4 verdict (both model families). The VN-head recipe (nonlinear
lifts to K unit arrows per angle, every arrow trained to rotate with the
scene, VN mixing within banks, Gram-matrix trust weights) turns the
worst head into the best one on the number-token features of both
models: Qwen 97.9 / 97.2 / 0.019, OLMo 99.9 / 100.0 / 0.001, vs decomp
97.5 / 96.7 / 0.024 and 99.7 / 99.8 / 0.005 and vs the old VN head 87.2
/ 0.205 and 89.4 / 0.162. The controlled baseline decompk shows the
margin over decomp comes from the learned per-item trust weighting, not
from more arrows. The margin is small in accuracy (within seed noise on
Qwen, at the ceiling on OLMo) and consistent in equivariance (eq_dev
lower on every seed of both models). The head is less robust than decomp
in two regimes outside the main protocol: small-turn pairs with a
quarter-circle anchor (collapses to a constant theta readout) and K = 32
(beta bank unstable). All wave-4 jobs done; no jobs in flight.

### Wave 4b (written 2026-11-08, to submit): three checks before claiming the vnk result

User's checks: (1) mean +- std over seeds; (2) test where there is room
to improve (Qwen last token, decomp 92.8 out of range with the lever);
(3) ablate the trust weights from the mixing.

Std over the existing 3 seeds (pairs block, acc / acc_out / eq_dev /
eq_err90):

| model | head | acc | acc_out | eq_dev (deg) | eq_err90 |
|---|---|---|---|---|---|
| Qwen | decomp | 97.50 +- 0.66 | 96.73 +- 0.76 | 3.30 +- 0.36 | 0.024 +- 0.005 |
| Qwen | decompk | 96.77 +- 0.40 | 95.90 +- 0.50 | 3.30 +- 0.17 | 0.027 +- 0.002 |
| Qwen | vnk | 97.87 +- 0.31 | 97.23 +- 0.58 | 2.03 +- 0.15 | 0.019 +- 0.002 |
| OLMo | decomp | 99.67 +- 0.29 | 99.83 +- 0.29 | 1.47 +- 0.21 | 0.005 +- 0.005 |
| OLMo | decompk | 98.83 +- 0.61 | 99.00 +- 0.50 | 1.57 +- 0.21 | 0.006 +- 0.006 |
| OLMo | vnk | 99.90 +- 0.17 | 100.00 +- 0.00 | 1.07 +- 0.32 | 0.001 +- 0.002 |

So: the accuracy gap vnk - decomp (0.4 / 0.5 points on Qwen) is within
one std; the eq_dev gap (3.30 -> 2.03 deg on Qwen) is 3-4 std. The
honest claim as it stands: vnk matches the best single readout in
accuracy, is clearly more equivariant, and is robust to bad readouts
(decompk, which averages the same arrows, is worse than one readout).

New heads in `train_head.py` for the ablation: `vnmix` (lifts + VN
mixing within banks, plain average, no trust) and `vntrust` (lifts +
Gram-matrix trust weights, no mixing); `vnk` = both. Job `run_vnk2.sh
<m>` (standard, 2.5 h): number tokens with pairs, 5 seeds, all six heads
(mlp:out, decomp / decompk / vnmix / vntrust / vnk :readout); last-token
features (`qwen_orbit_feats.npy`, `olmo_num_orbit_feats.npy`) without
pairs (3 seeds) and with pairs (5 seeds, same six heads + vnk:out). On
the last token the two readouts share the same input vector (no
`--split-feats`), so the lifts must separate theta and beta from one
state; that is where the readouts are noisy and trust weighting has room
to help.

### Wave 4b results, part 1: the three checks on Qwen2.5 (2026-11-08, `vnk2_65666493.out`; local copy `results/vnk2_65666493_qwen.out`)

Five seeds, mean +- std. xscenes split, pairs from the training scenes,
K = 8. Ablation: decompk = lifts + plain average; vnmix = + VN mixing
(VNLinear + VNReLU within each bank), plain average; vntrust = lifts +
Gram-matrix trust weights, no mixing; vnk = mixing + trust.

**Number tokens (3900 x 7168, the two readouts see different tokens):**

| head | eq | acc | acc_out | eq_dev (deg) | eq_err90 | beta_mae |
|---|---|---|---|---|---|---|
| mlp | out | 95.10 +- 0.27 | 94.58 +- 1.02 | 8.00 +- 0.43 | 0.071 +- 0.003 | - |
| decomp | readout | **97.68 +- 0.55** | 96.70 +- 1.04 | 3.32 +- 0.36 | 0.026 +- 0.007 | 3.9 +- 0.5 |
| decompk | readout | 97.10 +- 0.58 | 96.10 +- 0.84 | 3.30 +- 0.19 | 0.028 +- 0.006 | 3.9 +- 0.3 |
| vnmix | readout | 94.96 +- 3.67 | 91.46 +- 7.63 | 4.08 +- 3.08 | 0.044 +- 0.036 | 6.3 +- 3.8 |
| vntrust | readout | 97.14 +- 0.47 | 96.30 +- 0.65 | 3.24 +- 0.19 | 0.028 +- 0.006 | 3.8 +- 0.3 |
| vnk | readout | 97.44 +- 0.66 | **96.90 +- 0.94** | **2.06 +- 0.13** | **0.018 +- 0.003** | 4.4 +- 0.9 |

**Last token (3900 x 3584, both readouts lift from the same vector):**

| head | eq | acc | acc_out | eq_dev (deg) | eq_err90 | beta_mae |
|---|---|---|---|---|---|---|
| mlp | none | 81.70 +- 0.98 | 53.50 +- 1.66 | 31.8 | 0.294 | - |
| decomp | none | 80.87 +- 2.02 | 48.03 +- 5.61 | 32.5 | 0.319 | 17.9 |
| vnk | none | 78.93 +- 2.76 | 43.23 +- 2.07 | 34.5 | 0.342 | 19.7 |
| mlp | out | 91.32 +- 0.68 | 90.14 +- 1.57 | 12.90 +- 0.61 | 0.130 +- 0.012 | - |
| decomp | readout | 92.72 +- 0.84 | **92.30 +- 1.32** | 10.64 +- 0.27 | 0.102 +- 0.014 | 7.6 +- 0.3 |
| decompk | readout | 92.72 +- 0.97 | 90.16 +- 2.27 | 10.52 +- 0.50 | 0.100 +- 0.012 | 8.5 +- 0.6 |
| vnmix | readout | 73.12 +- 10.55 | 53.04 +- 1.84 | 26.40 +- 2.60 | 0.277 +- 0.017 | 29.7 +- 8.9 |
| vntrust | readout | **92.82 +- 0.66** | 90.88 +- 0.86 | 10.72 +- 0.33 | 0.101 +- 0.007 | 8.3 +- 0.4 |
| vnk | readout | 57.54 +- 23.35 | 57.24 +- 23.60 | 7.62 +- 1.77 | 0.099 +- 0.018 | 46.2 +- 25.3 |
| vnk | out | 92.34 +- 0.41 | 90.46 +- 1.19 | 11.38 +- 0.37 | 0.111 +- 0.009 | 14.6 +- 0.4 |

Reading.

1. Check 1 (seeds). At five seeds the accuracy gap between vnk and
   decomp on number tokens is gone (97.44 +- 0.66 vs 97.68 +- 0.55;
   acc_out 96.90 +- 0.94 vs 96.70 +- 1.04). The equivariance gap stays:
   eq_dev 2.06 +- 0.13 vs 3.32 +- 0.36 deg (every vnk seed below every
   decomp seed), eq_err90 0.018 +- 0.003 vs 0.026 +- 0.007. The honest
   claim is the one the user anticipated: vnk matches the best single
   readout in accuracy and is more equivariant; it is NOT more accurate.
2. Check 3 (ablation). The equivariance gain comes from the VN mixing,
   not the trust weights: vnmix reaches eq_dev 1.8-1.9 deg on the three
   seeds where it does not collapse, while vntrust is identical to
   decompk on every column (97.14 vs 97.10, 3.24 vs 3.30 deg, 0.028 vs
   0.028). Trust weighting alone does nothing. What the trust weights do
   is stabilise the mixing: vnmix loses the beta readout on 2 of 5 seeds
   (beta_mae 9.1 and 11.5, acc_out 85.6 and 81.0), vnk on none of the
   five on these features. So vnk = mixing (gain) + trust (stabiliser);
   neither half alone is the head.
3. Check 2 (room to improve, last token). The prediction that trust
   weighting gives the largest gain where the readouts are noisy is
   falsified, in the strongest way: vnk with the arrow-level loss FAILS
   on the last token (57.5 +- 23.4, beta_mae 20-80 across seeds), and so
   does vnmix (73.1 +- 10.6, beta_mae 22-41); vntrust (92.8) and decompk
   (92.7) match decomp (92.7); vnk with the answer-level loss is fine
   but no better than mlp / decomp (92.3). decomp with the readout loss
   remains the best head on the last token on acc_out (92.3 vs 90.2 mlp)
   and eq_err90 (0.102 vs 0.130). The failure is always the beta bank
   (theta_mae 5.5-6.0 in every collapsed run, same as decomp), and it is
   equivariant while wrong (eq_dev 5.7-9.8 deg, the lowest in the
   table): the pooled beta arrow has stopped depending on beta.
4. Why always beta. With relatum-only pairs the beta arrows' consistency
   loss asks them to be IDENTICAL across a pair (dbe = 0), which any
   constant bank satisfies, so only the label loss on the pooled,
   normalised arrow pins the beta bank; the theta bank gets a rotating
   target from every pair and cannot collapse. The VN mixing adds a path
   to a degenerate bank (VNReLU can shrink arrows, VNLinear can make them
   cancel, and the normalised sum of a near-zero vector carries almost no
   gradient back), which the clean beta-token state on number tokens
   mostly avoids and the noisy last-token state does not. Hypothesis
   with two testable fixes, run as wave 4c: (a) architecture: `vnlin`
   (VNLinear mixing, no VNReLU, + trust) and `vnkn` (vnk with every
   mixed arrow renormalised before pooling); (b) data: relatum +
   locatum pairs (OLMo has the locatum-orbit features), where dbe != 0
   gives the beta arrows a rotating target too; prediction: no collapse.
5. Standing conclusion for the report unless 4c changes it. The
   recommended head is decomp with the readout-level consistency loss:
   best or tied-best accuracy on every feature set, never collapses, 2
   readouts. vnk is a more equivariant variant on clean number-token
   features (eq_dev 2.1 vs 3.3 deg, five seeds, both halves needed) with
   a documented failure mode on noisy features; the old VN head's
   deficit was the linear input projection (fixed by the lifts), not a
   lack of equivariant capacity.

### Wave 4b results, part 2: the number-token ablation on OLMo-2 (2026-11-08, `vnk2_65666494.out`, job hit its 2.5 h limit after the number-token block; local copy `results/vnk2_65666494_olmo_partial.out`)

Five seeds (vnk: 3, the job was cancelled during its 4th), mean +- std,
OLMo number tokens, pairs from the training scenes, K = 8. The last-token
blocks did not run; they are re-queued in `run_vnk3.sh olmo` (4 h).

| head | eq | acc | acc_out | eq_dev (deg) | eq_err90 | beta_mae |
|---|---|---|---|---|---|---|
| mlp | out | 96.94 +- 0.74 | 97.30 +- 0.42 | 5.78 +- 0.47 | 0.045 +- 0.014 | - |
| decomp | readout | 99.60 +- 0.22 | 99.80 +- 0.27 | 1.56 +- 0.24 | 0.006 +- 0.004 | 2.3 +- 0.4 |
| decompk | readout | 99.00 +- 0.51 | 99.20 +- 0.57 | 1.50 +- 0.19 | 0.008 +- 0.004 | 2.5 +- 0.3 |
| vnmix | readout | 98.14 +- 3.77 | 97.34 +- 5.95 | 1.54 +- 1.60 | 0.011 +- 0.020 | 3.4 +- 3.4 |
| vntrust | readout | 99.28 +- 0.20 | 99.40 +- 0.22 | 1.58 +- 0.28 | 0.007 +- 0.003 | 2.5 +- 0.2 |
| vnk (3 seeds) | readout | 99.90 +- 0.17 | 100.00 +- 0.00 | 1.07 +- 0.32 | 0.001 +- 0.002 | 1.9 +- 0.1 |

Same pattern as Qwen: vntrust = decompk (trust weights alone do
nothing); vnmix reaches the lowest eq_dev of all (0.8-0.9 deg) on 4 of 5
seeds and loses the beta readout on the 5th (seed 2: beta_mae 9.5,
acc_out 86.7), exactly the 1-in-5 / 2-in-5 instability seen on Qwen; vnk
(mixing + trust) has the gain without the collapse on the seeds run.
decomp 99.6 vs vnk 99.9 is within noise. The beta bank is again the
failing half (theta_mae 0.6 in the collapsed vnmix run).

### Wave 4c results, part 1: the two architecture-side fixes on Qwen2.5 (2026-11-08, `run_vnk3.sh qwen`; local copy `results/vnk3_qwen.out`)

Five seeds, mean +- std, pairs from the training scenes, K = 8. vnlin =
lifts + VNLinear mixing (no VNReLU) + trust; vnkn = vnk with every mixed
arrow renormalised to unit length before pooling. Reference rows from
wave 4b (same seeds, same features).

| features | head | acc | acc_out | eq_dev (deg) | eq_err90 | beta_mae |
|---|---|---|---|---|---|---|
| last token | decomp (ref) | 92.72 +- 0.84 | 92.30 +- 1.32 | 10.64 +- 0.27 | 0.102 +- 0.014 | 7.6 +- 0.3 |
| last token | vnk (ref) | 57.54 +- 23.35 | 57.24 +- 23.60 | 7.62 +- 1.77 | 0.099 +- 0.018 | 46.2 +- 25.3 |
| last token | vnlin | 61.90 +- 24.58 | 61.32 +- 24.23 | 7.76 +- 1.37 | 0.081 +- 0.017 | 42.6 +- 29.1 |
| last token | vnkn | 92.04 +- 0.47 | 89.84 +- 1.24 | 11.20 +- 0.82 | 0.111 +- 0.011 | 8.6 +- 0.6 |
| number token | decomp (ref) | 97.68 +- 0.55 | 96.70 +- 1.04 | 3.32 +- 0.36 | 0.026 +- 0.007 | 3.9 +- 0.5 |
| number token | vnk (ref) | 97.44 +- 0.66 | 96.90 +- 0.94 | 2.06 +- 0.13 | 0.018 +- 0.003 | 4.4 +- 0.9 |
| number token | vnlin | 95.68 +- 2.28 | 95.18 +- 2.51 | 2.22 +- 0.38 | 0.016 +- 0.003 | 5.8 +- 2.5 |
| number token | vnkn | 97.44 +- 0.49 | 96.50 +- 0.74 | 3.40 +- 0.32 | 0.026 +- 0.004 | 4.1 +- 0.5 |

Reading.

1. Removing the VNReLU does not stop the collapse: vnlin collapses on
   the last token on 5 / 5 seeds (beta_mae 15-75) and partially on 1 / 5
   number-token seeds (beta_mae 10.0). The VNReLU is not the culprit;
   the linear mixing is enough to shrink or cancel the beta arrows.
2. Renormalising every mixed arrow stops the collapse completely (vnkn
   last token 92.0 +- 0.5, beta_mae 8.6, no failed seed) and removes
   the equivariance gain with it: vnkn eq_dev 3.40 vs vnk 2.06 vs decomp
   3.32 deg on number tokens, 11.2 vs decomp 10.6 on the last token. vnkn
   is decomp with extra parameters.
3. So the gain and the instability are one mechanism. What the mixing
   adds over a plain average is the ability to change the arrows'
   magnitudes (shrink the arrows that disagree, i.e. a soft, unbounded
   trust weighting), which lowers the deviation of the pooled arrow on
   clean features and lets the beta bank shrink to nothing on noisy
   ones. Fix the magnitudes and the head is decompk; free them and it is
   vnk. The bounded version (softmax trust weights on the Gram matrix,
   vntrust) does neither, presumably because the Gram matrix of unit
   arrows carries too little signal for the trust net to act on.
4. Standing conclusion unchanged and now firmer: the recommended head is
   decomp with the readout-level consistency loss (best or tied-best
   accuracy on every feature set of both models, never collapses). The
   data-side test (relatum + locatum pairs, `run_vnk4.sh olmo`) is the
   one remaining way for vnk to keep its equivariance gain without the
   collapse; if the beta arrows get a rotating target the shrinking
   solution stops being free.

### Wave 4c results, part 2: the OLMo-2 last-token ablation and the two architecture-side fixes (2026-11-08, job 65699080 `run_vnk3.sh olmo`, 52 min; local copy `results/vnk3_65699080_olmo.out`)

Five seeds, mean +- std, OLMo last-token features (3900 x 4096), pairs
from the training scenes, K = 8. This is the block that the cancelled
job 65666494 never reached, plus vnlin / vnkn.

| features | head | eq | acc | acc_out | eq_dev (deg) | eq_err90 | beta_mae | collapsed seeds |
|---|---|---|---|---|---|---|---|---|
| last token | mlp | out | 86.88 +- 0.83 | 85.96 +- 1.30 | 16.10 +- 0.68 | 0.184 +- 0.009 | - | 0 / 5 |
| last token | decomp | readout | 88.12 +- 1.27 | 86.14 +- 2.23 | 12.18 +- 0.76 | 0.144 +- 0.013 | 10.3 +- 0.5 | 0 / 5 |
| last token | decompk | readout | 88.28 +- 1.60 | 85.84 +- 2.24 | 11.18 +- 0.52 | 0.132 +- 0.011 | 10.8 +- 1.3 | 0 / 5 |
| last token | vnmix | readout | 75.92 +- 18.61 | 66.06 +- 15.11 | 13.72 +- 3.79 | 0.158 +- 0.037 | 25.1 +- 23.1 | 1 / 5 full (seed 4, beta_mae 66), 4 / 5 weakened (acc_out 62-78) |
| last token | vntrust | readout | 88.40 +- 0.51 | 86.48 +- 1.00 | 10.88 +- 0.31 | 0.125 +- 0.008 | 10.9 +- 0.6 | 0 / 5 |
| last token | vnk | readout | 72.42 +- 17.94 | 73.24 +- 17.94 | 9.40 +- 1.26 | 0.106 +- 0.022 | 29.4 +- 19.5 | 3 / 5 (beta_mae 29, 59, 36) |
| last token | vnk | out | 87.52 +- 1.57 | 84.30 +- 2.26 | 12.46 +- 0.85 | 0.134 +- 0.024 | 11.9 +- 0.8 | 0 / 5 |
| last token | vnlin | readout | 47.46 +- 25.43 | 47.88 +- 25.64 | 8.60 +- 0.66 | 0.106 +- 0.006 | 58.6 +- 31.2 | 4 / 5 |
| last token | vnkn | readout | 88.46 +- 1.32 | 86.96 +- 1.84 | 11.50 +- 0.68 | 0.124 +- 0.012 | 11.0 +- 1.0 | 0 / 5 |
| number token | vnlin | readout | 99.60 +- 0.50 | 99.60 +- 0.55 | 0.92 +- 0.13 | 0.004 +- 0.004 | 1.9 +- 0.2 | 0 / 5 |
| number token | vnkn | readout | 99.24 +- 0.38 | 99.50 +- 0.61 | 1.58 +- 0.08 | 0.006 +- 0.002 | 2.6 +- 0.3 | 0 / 5 |

Reading.

1. The collapse replicates on the second model: vnk:readout loses the
   beta bank on 3 of 5 OLMo last-token seeds (Qwen: 5 of 5), vnlin on
   4 of 5, vnmix fully on 1 of 5 and partially on the other four (beta
   readout 13-17 deg instead of 10, acc_out 62-78). theta_mae is 7-9 on
   every one of these runs: the theta bank is always fine, the beta bank
   is always the failing half.
2. The ablation pattern also replicates: vntrust = decompk (88.4 vs 88.3,
   eq_dev 10.9 vs 11.2), vnk:out never collapses (87.5, the answer-level
   loss pins the beta readout), vnkn never collapses and has decomp
   equivariance (11.5 vs 12.2 deg). All stable heads sit within one std
   of each other in accuracy (88.1-88.5); the last-token OLMo features are
   simply weaker (number token 99-100).
3. On the clean OLMo number tokens vnlin does not collapse at all and has
   the lowest deviation of any head so far (0.92 deg vs vnk 1.07, decomp
   1.56) at decomp accuracy (99.6). So on clean features all three VN
   variants (vnk, vnlin, vnmix on 4/5 seeds) share the equivariance gain
   and the gain survives dropping the VNReLU; the instability is a
   property of noisy features, not of the nonlinearity.

### Wave 4c results, part 3: the data-side fix, relatum + locatum pairs on OLMo-2 (2026-11-08, job 65699081 `run_vnk4.sh olmo`, 25 min; local copy `results/vnk4_65699081_olmo.out`)

Setup. `merge_orbits.py` joined the relatum orbit (3900 items) with the
locatum orbit (3816, 3316 kept after de-duplication) into 7216 items on
500 scenes and the matching last-token feature matrix
`olmo_num_orbit_rl_feats.npy` (7216 x 4096); the merged item file is
byte-identical to the wave-2 `forest_c_orbit_rl.jsonl` (checked with
`cmp`), so the number-token rows below use the wave-2 features. The
xscenes split now has 4295 train / 1452 test items (425 out of range) and
4716 pairs, of which the locatum pairs have dbe != 0. Three seeds,
mean +- std, K = 8. Not directly comparable to the 780-item test set
above (different test items); the comparison is between heads within
the table.

| features | head | eq | acc | acc_out | eq_dev (deg) | eq_err90 | beta_mae | theta_mae | collapsed seeds |
|---|---|---|---|---|---|---|---|---|---|
| last token | mlp | out | 89.97 +- 0.99 | 89.70 +- 0.17 | 13.23 +- 1.03 | 0.146 +- 0.012 | - | - | 0 / 3 |
| last token | decomp | readout | 94.40 +- 0.52 | 93.90 +- 1.51 | 9.63 +- 0.50 | 0.087 +- 0.004 | 4.2 +- 0.4 | 6.2 +- 0.4 | 0 / 3 |
| last token | decompk | readout | 94.30 +- 0.78 | 93.83 +- 0.60 | 8.63 +- 0.61 | 0.086 +- 0.010 | 3.9 +- 0.5 | 5.5 +- 0.2 | 0 / 3 |
| last token | vnmix | readout | 92.73 +- 0.60 | 92.07 +- 1.71 | 7.10 +- 0.69 | 0.094 +- 0.011 | 6.8 +- 0.7 | 6.7 +- 0.6 | 0 / 3 |
| last token | vnk | readout | 92.17 +- 1.00 | 93.33 +- 1.16 | 6.77 +- 0.32 | 0.097 +- 0.004 | 7.1 +- 0.5 | 6.5 +- 0.2 | 0 / 3 |
| last token | vnlin | readout | 91.03 +- 2.51 | 91.03 +- 3.16 | 8.97 +- 2.80 | 0.115 +- 0.033 | 7.5 +- 1.6 | 6.6 +- 0.5 | 0 / 3 (seed 1 weaker: 88.2, dev 12.2) |
| number token | decomp | readout | 99.90 +- 0.10 | 99.93 +- 0.12 | 1.57 +- 0.06 | 0.002 +- 0.002 | 1.1 +- 0.1 | 0.4 +- 0.1 | 0 / 3 |
| number token | decompk | readout | 99.87 +- 0.15 | 100.00 +- 0.00 | 1.47 +- 0.06 | 0.003 +- 0.003 | 1.1 +- 0.0 | 0.4 +- 0.1 | 0 / 3 |
| number token | vnmix | readout | 99.87 +- 0.15 | 99.93 +- 0.12 | 0.97 +- 0.25 | 0.002 +- 0.002 | 1.8 +- 0.2 | 0.8 +- 0.2 | 0 / 3 |
| number token | vnk | readout | 99.97 +- 0.06 | 100.00 +- 0.00 | 0.93 +- 0.06 | 0.000 +- 0.001 | 2.0 +- 0.1 | 0.6 +- 0.1 | 0 / 3 |

Reading.

1. The prediction holds: with a rotating target for the beta arrows
   (locatum pairs, dbe != 0) no VN head collapses on the last token.
   vnk beta_mae 6.6-7.6 on all three seeds, vnmix 6.1-7.4, where the
   relatum-only pairs gave 29-66 on most seeds. vnmix also stops
   collapsing on the number token (0 / 3 vs 1 / 5 before). The collapse
   is therefore a property of the training signal, not an architecture
   bug: relatum-only pairs only ask the beta arrows to stay identical,
   which a shrunk bank satisfies for free, and the label loss alone is
   not enough to hold the bank up on noisy features.
2. The equivariance gain survives the fix on both feature sets: last
   token vnk 6.8 deg vs decomp 9.6 (-30%), number token 0.93 vs 1.57
   (-40%). eq_err90 does not follow on the last token (0.097 vs 0.087,
   within noise), because the deviation that remains is concentrated in
   the pairs that cross a bin boundary.
3. The price on noisy features is accuracy: vnk 92.2 +- 1.0 vs decomp
   94.4 +- 0.5 and beta_mae 7.1 vs 4.2. The mixing that rotates the
   pooled arrow more faithfully also blurs the beta readout. On clean
   features there is no price (99.97 vs 99.90, within noise).
4. Side result on data: adding the locatum turns lifts every head on the
   last token (decomp 88 -> 94, mlp 87 -> 90), with the caveat that the
   test set changed as well (1452 items including locatum turns, which
   are easier for the last-token features because the relatum facing is
   fixed across the orbit). The beta readout benefits most (10.3 -> 4.2
   deg), as in the wave-2 beta job (19 -> 1.4 deg on the number token).

Wave 4c verdict and the head for the report (final).

- Recommended head: decomp with the readout-level consistency loss.
  Best or tied-best accuracy on every feature set of both models, every
  pair type and every seed; never collapses; one readout per angle, so
  the equivariance argument is exact and the head is the smallest.
- vnk (lifts + VN mixing + trust): a more-equivariant variant. On clean
  (number-token) features it matches decomp in accuracy and cuts the
  deviation by 35-40% (Qwen 2.06 vs 3.32, OLMo 1.07 vs 1.56 with
  relatum pairs; 0.93 vs 1.57 with joint pairs). Its failure mode is now
  fully characterised: on noisy features with relatum-only pairs the
  beta bank shrinks to nothing (Qwen 5/5 seeds, OLMo 3/5), because the
  loss leaves the magnitude of the beta arrows free; fixing the
  magnitudes (vnkn) removes the gain, fixing the data (locatum pairs)
  removes the collapse and keeps the gain at a 2-point accuracy cost on
  noisy features and none on clean ones.
- The old VN head (87-89% at wave 1) failed for a different reason, the
  linear input projection; the nonlinear lifts fixed that, and the
  wave-4 architecture is the right form of the VN idea.
- Nothing left in flight. All waves (1, 2, 3, 4, 4b, 4c) complete and
  logged; the report comes next.

### Wave 4d (written 2026-11-08): one fixed protocol, paired comparison of the heads on noisy features

The user asked for a single protocol in which every head sees the same
test items, the same training pairs and the same seed list, compared
paired rather than by mean +- std alone. Pieces:

- `train_head.py --dump <prefix>` now also stores `correct` (per test
  item), `in_range` and `scene` in each `<prefix>_<split>_<head>_<tag>_<seed>.npz`
  (backup of the previous version in the scratchpad, `train_head.dump.bak.py`).
- `paired_compare.py`: for every head against a baseline, the per-seed
  paired difference in acc and acc_out (mean, sd, paired t-test over
  seeds; scipy if present, incomplete-beta fallback otherwise) and an
  item-level paired bootstrap within each seed (10 000 resamples of the
  test items, win rate of head over baseline, ties count half; >= 0.95
  or <= 0.05 = reliable). With `--out <job output>` it also runs the
  seed-level paired test on eq_dev and eq_err90, which need the pair
  structure and are read from the printed table. Tested on synthetic
  dumps (a +2-point effect is detected at 3 seeds, p = 0.025 and win
  rate 1.000; a +0.1-point effect is not, p = 0.18, win rates 0.85 /
  0.50 / 0.86).
- `run_paired.sh olmo` (3 h): joint relatum + locatum orbit
  (`forest_c_orbit_rl.jsonl`, 7216 items, xscenes split 4295 / 1452 test,
  425 out of range), pairs from the training scenes with dbe != 0 on the
  locatum pairs, seeds 0-4 for every head (the split and the pairs are
  deterministic, `torch.manual_seed(seed)` fixes the initialisation, so
  seed s is the same data everywhere), heads mlp:out, decomp, decompk,
  vnmix, vntrust, vnk (all :readout). Block 1 last-token features
  (`olmo_num_orbit_rl_feats.npy`, built by vnk4); block 2 the same on
  the number-token features as the clean control. Paired tests against
  mlp:out and against decomp:readout after each block. No new
  "beta-trust" head was added; vntrust (trust weights on both banks,
  no mixing) is the trust-only ablation already in the code.

Pre-registered expectations from wave 4c part 3 (3 seeds): on the last
token decomp beats mlp by about 4.4 points and vnk by about 2.2 points
in accuracy; vnk beats everyone on eq_dev (6.8 vs 9.6 vs 13.2 deg). The
paired test decides whether the 2.2-point decomp-over-vnk gap and the
2.8-deg vnk-over-decomp equivariance gap are reliable at five seeds.

### Wave 4d results: the fixed-protocol paired comparison on OLMo-2 (2026-11-08, job 65701326 `run_paired.sh olmo`, about 1 h; local copy `results/paired_65701326_olmo.out`; per-item dumps in `~/cse595/dumps/paired_olmo_*`)

Protocol as planned: joint relatum + locatum orbit, xscenes split (1452
test items, 425 out of range, 4716 pairs), seeds 0-4 shared by every
head, K = 8, 2000 steps. Paired t-test over the five seed differences;
item-level paired bootstrap (10 000 resamples) within each seed, win
rate of head over baseline, reliable at >= 0.95 or <= 0.05. The number
token block is the clean-feature control under the same protocol.

Last token (noisy features), five seeds, mean +- std:

| head | acc | acc_out | eq_dev (deg) | eq_err90 | d acc vs mlp (p) | d acc vs decomp (p) | boot wins vs decomp (5 seeds) |
|---|---|---|---|---|---|---|---|
| mlp:out | 90.22 +- 1.02 | 89.88 +- 0.71 | 13.06 +- 0.99 | 0.144 +- 0.015 | - | -4.04 (<0.001) | 0/5 |
| decomp | 94.26 +- 0.40 | 93.93 +- 1.19 | 9.50 +- 0.45 | 0.089 +- 0.006 | +4.04 +- 0.94 (<0.001) | - | - |
| decompk | 94.20 +- 0.69 | 93.65 +- 1.10 | 8.82 +- 0.52 | 0.085 +- 0.007 | +3.98 +- 1.31 (0.002) | -0.06 +- 0.61 (0.85) | 0.31 0.16 0.88 0.23 0.79 |
| vnmix | 92.62 +- 0.57 | 92.00 +- 1.23 | 6.94 +- 0.55 | 0.093 +- 0.008 | +2.40 +- 1.24 (0.012) | -1.64 +- 0.85 (0.013) | 0.00 0.05 0.12 0.08 0.00 |
| vntrust | 94.93 +- 0.53 | 94.16 +- 0.61 | 8.56 +- 0.47 | 0.079 +- 0.009 | +4.71 +- 0.97 (<0.001) | +0.67 +- 0.63 (0.075) | 0.56 0.94 0.98 0.99 0.45 |
| vnk | 92.07 +- 0.74 | 92.56 +- 1.46 | 6.78 +- 0.42 | 0.097 +- 0.003 | +1.85 +- 1.52 (0.053) | -2.19 +- 1.01 (0.008) | 0.00 0.15 0.00 0.00 0.00 |

Equivariance, last token, paired against decomp: eq_dev vnk -2.72 +- 0.83
(p 0.002), vnmix -2.56 (0.001), vntrust -0.94 (0.028), decompk -0.68
(0.059). eq_err90: no head differs from decomp (vntrust -0.011, p 0.086;
vnk +0.007, p 0.080). Against mlp every head is reliably better on acc,
eq_dev and eq_err90, except vnk on overall acc (+1.85, p 0.053, bootstrap
reliable on 3 of 5 seeds; its acc_out gain +2.68 is reliable, p 0.016).

Number token (clean control), five seeds:

| head | acc | acc_out | eq_dev (deg) | eq_err90 | d acc vs mlp (p) | d acc vs decomp (p) |
|---|---|---|---|---|---|---|
| mlp:out | 97.45 +- 0.35 | 97.88 +- 0.69 | 4.92 +- 0.29 | 0.040 +- 0.006 | - | -2.45 (<0.001) |
| decomp | 99.90 +- 0.08 | 99.95 +- 0.11 | 1.60 +- 0.12 | 0.002 +- 0.002 | +2.45 +- 0.37 (<0.001) | - |
| decompk | 99.86 +- 0.10 | 100.00 +- 0.00 | 1.50 +- 0.12 | 0.003 +- 0.002 | +2.41 (<0.001) | -0.04 (0.31) |
| vnmix | 99.86 +- 0.15 | 99.86 +- 0.21 | 1.00 +- 0.37 | 0.002 +- 0.002 | +2.41 (<0.001) | -0.04 (0.37) |
| vntrust | 99.86 +- 0.07 | 99.95 +- 0.11 | 1.60 +- 0.07 | 0.003 +- 0.002 | +2.41 (<0.001) | -0.04 (0.31) |
| vnk | 99.94 +- 0.06 | 100.00 +- 0.00 | 0.92 +- 0.04 | 0.001 +- 0.001 | +2.49 +- 0.33 (<0.001) | +0.04 (0.50) |

Equivariance, number token, paired against decomp: eq_dev vnk -0.68 +- 0.13
(p < 0.001), vnmix -0.60 (0.006), decompk -0.10, vntrust 0.00; eq_err90
all within 0.001 of each other (p 0.19-0.59). Bootstrap win rates vs
decomp are 0.16-0.97 on single seeds, 0.50 wherever both heads are
perfect out of range: no accuracy difference between any readout head
on clean features.

What is now claimable, with the paired evidence behind each claim.

1. decomp with the readout loss beats the MLP with the answer-level loss
   on both feature sets, in accuracy (+4.0 noisy, +2.5 clean, p < 0.001,
   bootstrap 1.000 on every seed), out-of-range accuracy (p 0.005 /
   0.002), eq_dev (p < 0.001) and eq_err90 (p 0.003 / < 0.001). This is
   the central result of the head study and it is solid.
2. vnk is reliably more equivariant than decomp in arrow deviation on
   both feature sets (-2.7 deg noisy, -0.7 deg clean, p <= 0.002), and the
   lower deviation does not translate into fewer bin flips: eq_err90 is
   tied with decomp on both feature sets. The gain is in the continuous
   quantity, not in the discrete one that FoREST scores.
3. On noisy features vnk is reliably less accurate than decomp (-2.2
   points, p 0.008, bootstrap win rate <= 0.15 on every seed), and its
   advantage over the MLP is not reliable at five seeds (p 0.053). On
   clean features it is tied with decomp (+0.04, p 0.50). So the honest
   claim from wave 4b stands and is now paired: VN mixing matches the
   best single readout on clean features, does not beat it, and costs
   accuracy on noisy features; what it buys is arrow-level equivariance.
4. vntrust (trust weights without mixing) is the best head on noisy
   features in every column (94.93, acc_out 94.16 with the smallest
   spread, eq_err90 0.079), but its edge over decomp is not reliable at
   five seeds (+0.67, p 0.075; bootstrap >= 0.94 on 3 of 5 seeds). With
   relatum-only pairs it was identical to decompk, so the trust weights
   only find a signal when the beta arrows get a rotating target. A
   candidate, not a claim: it would need more seeds or a second model.
5. decompk = decomp everywhere (p 0.85 / 0.31): K lifted arrows with a
   plain average add nothing over one readout per angle.

Head for the report, unchanged and now with paired statistics: decomp
with the readout-level consistency loss. vnk goes in the analysis as the
more-equivariant variant (claims 2-3 and the collapse story of wave 4c);
vntrust as a footnote-level observation (claim 4). Nothing in flight.

### Wave 4e (written 2026-11-08): three follow-ups to the paired comparison

The user asked for (1) paired tests against the MLP, (2) deviation
percentiles per head, (3) vntrust with 15 seeds.

1. Already in the wave-4d output: the first paired table after each
   block uses mlp:out as the baseline (the "d acc vs mlp (p)" column of
   the wave-4d tables above). No run needed.
2. `dev_percentiles.py`: rebuilds the same-scene test pairs from the
   per-item dumps (scene, theta, beta, pred_deg, exactly as
   `head_equivariance` / `make_pairs` do) and reports per head, pooled
   over seeds: mean (check against the printed eq_dev), median, p90,
   p99, share of pairs with deviation > 45 deg, and for the 90-degree
   pairs the bin-flip rate split by whether the deviation is above 45
   deg plus the share of all flips that come from such pairs. Tested on
   synthetic dumps (exact predictions give 0; N(0, 10) noise on every
   prediction gives the expected |N(0, 14.1)| distribution).
3. `run_vt15.sh olmo` (3 h): percentiles for all six wave-4d heads on
   both feature sets; then decomp vs vntrust with 15 shared seeds on
   the last token and on the number token (paired t-test + item
   bootstrap, baseline decomp), with percentiles for those runs too.
   Decision rule fixed in advance: vntrust over decomp is a claim if
   the 15-seed paired p is below 0.05 and the bootstrap win rate is at
   or above 0.95 on a clear majority of seeds; otherwise one sentence
   in future work.

### Wave 4e results: deviation percentiles and vntrust at 15 seeds (2026-11-08, job 65704399 `run_vt15.sh olmo`; local copy `results/vt15_65704399_olmo.out`)

Deviation distribution over the same-scene test pairs (9980 pairs per
seed, 4716 of them with a 90-degree expected shift), five wave-4d seeds
pooled, OLMo last token. The mean column reproduces the printed eq_dev.

| head | mean | median | p90 | p99 | pairs > 45 deg | flip rate (90-pairs) | flip rate, dev <= 45 | share of flips from dev > 45 |
|---|---|---|---|---|---|---|---|---|
| mlp:out | 13.06 | 10.22 | 27.61 | 50.83 | 1.78% | 0.144 | 0.133 | 9.3% |
| decomp | 9.48 | 7.64 | 19.91 | 35.66 | 0.23% | 0.089 | 0.088 | 2.1% |
| decompk | 8.82 | 7.11 | 18.44 | 33.12 | 0.18% | 0.086 | 0.085 | 0.9% |
| vntrust | 8.57 | 6.89 | 17.93 | 32.83 | 0.13% | 0.078 | 0.077 | 1.5% |
| vnmix | 6.96 | 5.39 | 14.77 | 28.49 | 0.11% | 0.093 | 0.092 | 1.0% |
| vnk | 6.80 | 5.25 | 14.41 | 28.45 | 0.10% | 0.097 | 0.096 | 0.6% |

Number token: medians 0.73-1.29 deg (mlp 3.99), p90 1.96-3.40 (mlp
10.31), no pair above 45 deg for any head, flip rates 0.001-0.003 (mlp
0.040), i.e. at the floor.

Why the lower deviation of vnk does not reduce bin flips. vnk's whole
distribution is tighter than decomp's (median 5.3 vs 7.6, p90 14.4 vs
19.9, p99 28 vs 36), not just its mean. But 98-99% of the bin flips of
every readout head occur on pairs whose deviation is below 45 deg, i.e.
on pairs where the two predictions straddle a bin boundary by a few
degrees. A flip therefore needs two things: an inconsistency (the
deviation) and a prediction close to a boundary (placement). For a
prediction placed uniformly at random the flip probability would be
dev / 90: decomp would flip 0.105 and does 0.089; vnk would flip 0.076
and does 0.097. So decomp's predictions sit further from the boundaries
than chance and vnk's sit closer: vnk's beta readout is less accurate
(beta_mae 7.1 vs 4.2) and its pooled arrow is more often near a bin
edge, which cancels the consistency gain. The VN mixing improves
consistency and worsens placement; eq_err90 sees the product. On clean
features both terms are at the floor and there is nothing to separate.

vntrust vs decomp at 15 shared seeds, paired (same protocol as wave 4d):

| features | head | acc | acc_out | eq_dev | eq_err90 | d acc (p) | bootstrap >= 0.95 | d eq_dev (p) | d eq_err90 (p) |
|---|---|---|---|---|---|---|---|---|---|
| last token | decomp | 94.01 +- 0.56 | 93.90 +- 1.16 | 9.58 +- 0.33 | 0.092 +- 0.008 | | | | |
| last token | vntrust | 94.63 +- 0.82 | 94.38 +- 1.08 | 8.73 +- 0.52 | 0.082 +- 0.010 | +0.62 +- 0.90 (0.018) | 6 / 15 seeds | -0.85 +- 0.58 (<0.001) | -0.010 +- 0.013 (0.012) |
| number token | decomp | 99.82 +- 0.11 | 99.98 +- 0.06 | 1.59 +- 0.13 | 0.003 +- 0.002 | | | | |
| number token | vntrust | 99.85 +- 0.10 | 99.92 +- 0.15 | 1.57 +- 0.10 | 0.003 +- 0.002 | +0.03 +- 0.13 (0.34) | 3 / 15 | -0.02 (0.55) | -0.001 (0.28) |

Verdict under the rule fixed in advance (p < 0.05 and bootstrap win
rate >= 0.95 on a clear majority of seeds). The accuracy edge on the
last token passes the seed test (p 0.018) and fails the per-seed
bootstrap: reliable on 6 of 15 seeds, below 0.5 on 6 others, and the
out-of-range edge is not significant (p 0.27). On the number token
there is nothing (p 0.34). So vntrust is not a claim; it is one
sentence in future work: trust weights without mixing gave a small,
seed-inconsistent accuracy gain (+0.6, p 0.018) and a reliable
equivariance gain (-0.85 deg, eq_err90 -0.010, p 0.012) on noisy
features with joint pairs, and nothing on clean features. The percentile
table shows the same picture: vntrust has decomp's placement (flip rate
given small deviation 0.077 vs 0.088) with a slightly tighter deviation
distribution.

Status after wave 4e: every question raised in waves 4-4e is answered
and logged; nothing in flight; head for the report decomp with the
readout loss, vnk as the more-equivariant variant with the collapse
story and the consistency-vs-placement explanation, vntrust in future
work. The report is next.

### Wave 5 (written 2026-11-10): fixes aimed at the wave-4e diagnosis

The user's recipe (pasted 2026-11-10): on noisy features the VN loses to
decomp because mixing blurs the beta readout (beta_mae 7.1 vs 4.2) and
that pushes predictions toward bin boundaries, so the lower deviation
does not turn into fewer bin flips. Four fixes were proposed; two are
already settled by the existing code and results.

1. Mix theta, leave beta alone. New head `vnhyb` in `train_head.py`:
   theta bank VN mixing (VNLinear + VNReLU, identity init) + trust, beta
   bank trust only, i.e. vnk's theta side with vntrust's beta side.
   Mirror control `vnhybb` (beta mixed, theta trust only) added so the
   claim "mixing helps theta and hurts beta" is tested from both sides.
   Implementation: the per-bank flags `mix_theta` / `mix_beta` replace
   the single `vn` flag in `make_k_head`; every other head is unchanged
   (vnk/vnmix/vnlin/vnkn mix both, vntrust neither).
2. Separate beta trust weights from B B^T. Already the case: every trust
   head has had `trust_b` on the beta bank's own Gram matrix since vnk
   was written (wave 4, `make_k_head`: `self.trust_t`, `self.trust_b`,
   pooled separately). Nothing to run; vnk's beta blur is not a
   missing-quality-control effect, which is consistent with vntrust
   (trust on both banks, no mixing) having decomp's beta_mae.
3. Bin-level loss. Config option `+bin<lambda>` on any config, flag
   `--kappa` (default 4): logits = kappa * <u, c_k> with the four bin
   centres c_k = (1,0), (0,1), (-1,0), (0,-1) in the arrow convention
   (CCW from +x, as `arrow_to_deg`), 4-way cross-entropy against the gold
   bin `bin_index(beta_rel)` (checked equal to `bin_of` on 720 headings),
   added as lambda * CE to the cosine loss. Turning u by 90 deg shifts
   the logits by exactly one bin (checked), so the extra loss is
   equivariant for 90-deg turns. Tag `readout+bin1+span1`. At kappa 4 a
   prediction at a bin centre has p 0.96 on its bin (CE 0.04) and a
   prediction on a boundary has p 0.5/0.5, so the gradient pushes
   predictions off the boundaries, which is exactly the placement term
   wave 4e found to dominate eq_err90.
4. Read beta from its own best layer. Deferred. (a) The K arrows are K
   lifts from one feature vector, not readouts of K layers, so "choose
   each bank's readouts from its own best layers" has no direct
   counterpart in the head. (b) The wave-2 layer sweep (item 6a) already
   measured beta MAE per layer on the last token: theta and beta peak at
   the same depth, layers 18-22 (theta 18.0, beta 11.0 at layer 18 vs
   22.5, 13.0 at the final layer), so per-bank layer selection would
   pick the same layers for both. (c) No all-layer file exists for the
   joint orbit's last token (the 1.6 GB relatum-orbit file covers 3900
   items at the theta/beta/last tokens); it would need a GPU extraction
   job. If anything, the open item is the one already noted in wave 2:
   re-run the last-token baselines at layer ~20, optional.

Job `run_vn5.sh olmo` (4 h), same fixed protocol as waves 4d/4e (joint
relatum + locatum orbit, xscenes, pairs from training scenes, seeds 0-4
shared by every head, paired t-test over seeds + item-level paired
bootstrap). Block 1, last token, 8 configs x 5 seeds: decomp, vntrust,
vnk, vnhyb, vnhybb (fix 1 separately), decomp+bin1, vnk+bin1 (fix 3
separately), vnhyb+bin1 (1 + 3 combined). Paired tests: every head vs
decomp (the bar); the +bin heads vs decomp+bin1 (does the VN keep an
edge once decomp also gets the bin loss?); bin loss within vnk and within
vnhyb; vnhyb / vnhybb vs vntrust and vs vnk (the two-sided attribution
of the mixing effect); deviation percentiles and the bin-flip split for
all 8. Block 2, number-token control, 5 configs x 5 seeds (decomp, vnk,
vnhyb, decomp+bin1, vnhyb+bin1), placed last so a time-out costs only
the control.

Decision rule, fixed in advance (as in wave 4e): a head is claimed better
than decomp on a metric if the 5-seed paired p is below 0.05 and the
item-bootstrap win rate is at or above 0.95 on a clear majority of seeds.

Predictions, written before the run. Fix 1: vnhyb's beta_mae returns to
vntrust's level (about 4-5 deg, from vnk's 7.1), its eq_dev lands between
vnk (6.8) and vntrust (8.6), and its accuracy is at or above vntrust's
(94.9) rather than vnk's (92.2). vnhybb (beta mixed) shows vnk's beta
blur (about 7 deg) and vnk's accuracy loss. If both hold, the mixing
effect is attributed: it helps the theta bank and hurts the beta bank.
If vnhyb instead inherits vnk's accuracy loss, the loss is in the theta
mixing or in the product, not in beta. Fix 3: the bin loss lowers
eq_err90 for every head it is added to (vnk+bin1 below vnk's 0.097,
toward or below decomp's 0.089) and raises accuracy by a few tenths; it
should help decomp too, so the honest comparison for a VN claim is
vnhyb+bin1 vs decomp+bin1, not vs decomp. On the number token everything
stays at the floor (99.8-99.9) and no fix can show anything.

Local checks 2026-11-10 (torch is blocked on the laptop, so no training
smoke test here; the job starts with a 20-step smoke test of
vnhyb:readout+bin1 and vnhybb:readout plus a paired_compare run, under
set -e): `py_compile` ok; bin_index == bin_of on 720 headings; argmax of
<u, centre> equals the gold bin off the boundaries; the 90-deg turn is a
one-bin cyclic shift of the logits; config parsing gives the intended
head / eq / lambda / tag; run_vn5.sh passes `bash -n`, LF endings.
Backup of the pre-patch file: scratchpad `train_head.vn5.bak.py`.

To upload: `train_head.py`, `run_vn5.sh`. Then `sbatch run_vn5.sh olmo`.

### Wave 5 results (2026-11-10, job 65854556 `run_vn5.sh olmo`, 53 min; local copy `results/vn5_65854556_olmo.out`)

Same protocol and seeds as wave 4d; the decomp rows reproduce wave 4d
exactly (94.26 +- 0.40, acc_out 93.93 +- 1.19), so training is
deterministic per seed and the wave-4d mlp dumps are valid pairs for
these heads. All differences below are paired over the 5 shared seeds.

OLMo last token (noisy features), joint pairs, 5 seeds:

| head | acc | acc_out | theta_mae | beta_mae | eq_dev | eq_err90 | d acc vs decomp (p) | bootstrap >= 0.95 | d eq_dev (p) | d eq_err90 (p) |
|---|---|---|---|---|---|---|---|---|---|---|
| decomp | 94.26 +- 0.40 | 93.93 +- 1.19 | 6.0 | 4.1 | 9.50 +- 0.45 | 0.089 +- 0.006 | | | | |
| vntrust | 94.93 +- 0.53 | 94.16 +- 0.61 | 5.6 | 3.7 | 8.56 +- 0.47 | 0.079 +- 0.009 | +0.67 (0.075) | 3/5 | -0.94 (0.028) | -0.011 (0.086) |
| vnk | 92.07 +- 0.74 | 92.56 +- 1.46 | 6.6 | 7.1 | 6.78 +- 0.42 | 0.097 +- 0.003 | -2.19 (0.008) | 0/5 | -2.72 (0.002) | +0.007 (0.080) |
| **vnhyb** (theta mixed, beta trust only) | 94.13 +- 0.28 | 93.98 +- 0.59 | 6.4 | 4.1 | 7.82 +- 0.26 | **0.072 +- 0.006** | -0.12 (0.649) | 0/5 (tie) | -1.68 (<0.001) | **-0.017 (0.026)** |
| vnhybb (beta mixed, theta trust only) | 93.90 +- 0.87 | 93.51 +- 1.14 | 5.9 | 6.5 | 7.88 +- 0.13 | 0.088 +- 0.007 | -0.36 (0.522) | 1/5 | -1.62 (0.003) | -0.001 (0.812) |
| decomp + bin1 | 91.21 +- 1.04 | 88.94 +- 2.04 | 8.0 | 5.9 | 12.58 +- 0.54 | 0.127 +- 0.007 | -3.04 (0.003) | 0/5 | +3.08 (<0.001) | +0.038 (<0.001) |
| vnk + bin1 | 94.06 +- 1.29 | 94.92 +- 1.65 | 6.2 | 5.4 | 7.30 +- 0.37 | 0.084 +- 0.011 | -0.19 (0.761) | 1/5 | -2.20 (<0.001) | -0.005 (0.317) |
| vnhyb + bin1 | 92.42 +- 1.14 | 91.53 +- 1.96 | 6.7 | 7.7 | 10.94 +- 1.12 | 0.107 +- 0.019 | -1.83 (0.026) | 0/5 | +1.44 (0.041) | +0.018 (0.116) |

Other paired tests from the same run. vnhyb vs vnk: +2.07 acc (p 0.005,
bootstrap >= 0.998 on 4/5 seeds), eq_dev +1.04 (p 0.018), eq_err90
-0.024 (p 0.003). vnhyb vs vntrust: -0.80 acc (p 0.027), acc_out -0.19
(0.73), eq_dev -0.74 (0.043), eq_err90 -0.006 (0.24). vnhybb vs vnk:
+1.83 acc (0.014). Bin loss within a head: vnk +2.00 (p 0.084, bootstrap
1.000 on 4/5 seeds and 0.014 on one), eq_err90 -0.013 (0.095); vnhyb
-1.71 (0.027), eq_dev +3.12 (0.004). vnk+bin1 vs decomp+bin1: +2.85
(<0.001, bootstrap >= 0.998 every seed), eq_dev -5.28, eq_err90 -0.043
(<0.001).

Deviation percentiles, 5 seeds pooled, last token (median / p90 / p99;
flip rate on 90-pairs): decomp 7.6 / 19.9 / 35.7, 0.089; vntrust 6.9 /
17.9 / 32.8, 0.078; vnk 5.3 / 14.4 / 28.5, 0.097; vnhyb 6.2 / 16.5 /
30.1, 0.072; vnhybb 6.2 / 16.7 / 31.4, 0.089; decomp+bin1 10.1 / 26.4 /
47.6, 0.127; vnk+bin1 5.7 / 15.4 / 29.5, 0.084; vnhyb+bin1 8.7 / 23.1 /
40.5, 0.107. Flips still come 96-99% from pairs with deviation <= 45.

Number token (clean), 5 seeds: decomp 99.90 / eq_dev 1.60 / eq_err90
0.002; vnk 99.94 / 0.92 / 0.001 (eq_dev -0.68, p < 0.001); vnhyb 99.77 /
1.46 / 0.004 (acc -0.14, p 0.022; eq_dev -0.14, p 0.108); decomp+bin1
97.78 / 5.42 / 0.034 (-2.12, < 0.001); vnhyb+bin1 97.49 / 6.52 / 0.038.
No pair above 45 deg for any head.

Predictions checked. (1) vnhyb's beta_mae returns to decomp's level:
yes, 4.1 (vnk 7.1). eq_dev between vnk and vntrust: yes, 7.82. Accuracy
at or above vntrust's: no, 94.13 vs 94.93 (p 0.027); at decomp's level:
yes (-0.12, p 0.65). (2) vnhybb shows the beta blur: yes, 6.5. Inherits
vnk's accuracy loss: no, -0.36 (p 0.52). So the attribution is sharper
than the recipe's: VN mixing blurs whichever bank it is applied to (theta
5.6 -> 6.4, beta 3.7 -> 6.5) and makes that bank more consistent; the
two one-bank gains in eq_dev (-1.68 and -1.62) add up to vnk's -2.72;
the 2-point accuracy loss of vnk appears only when BOTH banks are
blurred (answer MAE 9.2 vs 7.0-7.7 for the hybrids), not from the beta
blur alone. (3) The bin loss lowers eq_err90 for every head: no, the
opposite on sharp heads. With lambda 1, kappa 4 it costs decomp 3.0
points and 5.0 out of range, triples nothing but raises eq_dev from 9.5
to 12.6 and the flip rate from 0.089 to 0.127, and does the same to
vnhyb (-1.7, eq_dev +3.1) and to both heads on clean features (-2.1 to
-2.4). It helps only vnk, the one head with a blurred answer: +2.0
(p 0.084), beta_mae 7.1 -> 5.4, landing exactly at decomp (94.06 vs
94.26). Why the sign flips: the cross-entropy never saturates (p 0.965
at the bin centre still has gradient), so it keeps pulling every
prediction toward the centre of its bin regardless of the true angle;
items whose true angle is near a bin edge are warped most, the readouts
themselves get worse (decomp theta 6.0 -> 8.0, beta 4.1 -> 5.9), and
since the warp depends on where the true angle sits inside the bin,
same-scene pairs are warped differently and the deviation rises. A
sharp head has nothing to gain and everything to lose; for vnk the
extra gradient acts as a regulariser on the blurred beta bank. If the
idea is ever revisited it needs a loss that is zero inside a margin
(hinge on the distance to the nearest boundary) and a much smaller
weight; at lambda 1 it is a negative result.

Verdict under the pre-registered rule. No head beats decomp on accuracy
(vntrust +0.67 p 0.075 as in wave 4d). vnhyb ties decomp on accuracy
(-0.12 +- 0.56, p 0.65, acc_out +0.05) while being reliably more
equivariant: eq_dev -1.68 deg (p < 0.001, every seed) and eq_err90
-0.017 (p 0.026), the first head in the project whose consistency gain
shows up as fewer bin flips than decomp. The reason follows wave 4e: it
has vnk's tighter theta consistency with decomp's beta placement
(beta_mae 4.1), so the placement term no longer cancels the consistency
term. vnhyb vs vnk: +2.1 acc, -0.024 eq_err90, +1.0 eq_dev (vnk stays
the most consistent head but pays for it). On clean features vnhyb is
0.14 below decomp (p 0.022) and its eq_dev gain is not significant; vnk
remains the clean-feature equivariance winner (0.92 vs 1.60 deg).

For the report (A4 head story): recommended head decomp with the
readout loss (unchanged). The VN variant to present is vnhyb: VN mixing
only on the theta bank, Gram-matrix trust on both banks; same accuracy
as decomp on noisy features, lower deviation and fewer bin flips. vnk is
the ablation that shows why: mixing the beta bank too buys another 1 deg
of consistency at 2 points of accuracy. The bin loss is a one-sentence
negative result. Pending before the eq_err90 claim goes in the report:
the 5-seed p of 0.026 is one test among several in this run, so confirm
vnhyb vs decomp at 15 seeds (as was done for vntrust in wave 4e) with
`run_vh15.sh olmo`; the same job adds the paired test against the mlp
for the vn5 heads using the wave-4d mlp dumps.

### Wave 5b results: the 15-seed confirmation and the VN heads vs the mlp (2026-11-10, job 65867889 `run_vh15.sh olmo`, 62 min, 2.8 GB; local copy `results/vh15_65867889_olmo.out`; text `vh15_olmo_lt.txt`, `vh15_olmo_num.txt`; dumps `dumps/vh15_olmo_*`)

Protocol as pre-registered in wave 5b: decomp, vntrust and vnhyb (all
`readout+span1`) trained at 15 shared seeds on the joint orbit, xscenes
split, last token then number token; paired t-test over seeds and
item-level paired bootstrap against decomp, and against vntrust; deviation
percentiles pooled over the 15 seeds. Before that, the wave-5 heads were
paired against the mlp using the wave-4d mlp dumps copied under the vn5
prefix (training is deterministic per seed, checked: the vn5 decomp rows
equal the wave-4d rows digit for digit, and the vntrust-vs-decomp 15-seed
block below reproduces wave 4e exactly).

Reproduction check: seeds 0-4 of every head reproduce the wave-5 rows,
and the vntrust-vs-decomp 15-seed comparison (+0.62 +- 0.90, p 0.018,
bootstrap >= 0.95 on 6/15 seeds; eq_dev -0.85 p < 0.001; eq_err90 -0.010
p 0.012) is identical to wave 4e.

Part 1, the vn5 heads vs the mlp (5 seeds, last token; mlp 90.22 +- 1.02,
acc_out 89.88):

| head | acc | d vs mlp | p | acc_out | d_out | p | bootstrap (all) |
|---|---|---|---|---|---|---|---|
| decomp | 94.26 | +4.04 | <0.001 | 93.93 | +4.05 | 0.005 | 1.000 x 5 |
| vntrust | 94.93 | +4.71 | <0.001 | 94.16 | +4.28 | <0.001 | 1.000 x 5 |
| vnk | 92.07 | +1.85 | 0.053 | 92.56 | +2.68 | 0.016 | 0.62 .. 1.00 (3/5 >= 0.95) |
| vnhyb | 94.13 | +3.91 | <0.001 | 93.98 | +4.09 | <0.001 | 1.000 x 5 |
| vnhybb | 93.90 | +3.68 | 0.008 | 93.51 | +3.62 | 0.004 | >= 0.98 x 5 |
| vnk+bin1 | 94.06 | +3.84 | 0.004 | 94.92 | +5.04 | <0.001 | >= 0.998 x 5 |

Number token (mlp 97.45): decomp +2.45, vnk +2.49, vnhyb +2.31, all
p < 0.001, bootstrap 1.000 on every seed. So on noisy features the
original vnk does NOT reliably beat the mlp (p 0.053, bootstrap wins on
3/5 seeds), which is the wave-4d finding restated; vnhyb beats it by 3.9
points with p < 0.001 and bootstrap 1.000 on every seed, the same margin
as decomp. This is the "VN head that beats the MLP" for the report:
vnhyb vs mlp +3.9 (last token) / +2.3 (number token).

Part 2, decomp vs vntrust vs vnhyb at 15 seeds, last token:

| head | acc | d acc vs decomp | p | acc_out | eq_dev | d | p | eq_err90 | d | p |
|---|---|---|---|---|---|---|---|---|---|---|
| decomp | 94.01 +- 0.56 | | | 93.90 +- 1.16 | 9.58 +- 0.33 | | | 0.092 +- 0.008 | | |
| vntrust | 94.63 +- 0.82 | +0.62 +- 0.90 | 0.018 | 94.38 (+0.49, p 0.27) | 8.73 +- 0.52 | -0.85 | <0.001 | 0.082 +- 0.010 | -0.010 | 0.012 |
| vnhyb | 94.16 +- 0.85 | +0.15 +- 0.83 | 0.505 | 93.85 (-0.05, p 0.90) | 7.99 +- 0.59 | -1.59 | <0.001 | 0.074 +- 0.012 | -0.018 | <0.001 |

vnhyb vs vntrust: acc -0.47 +- 1.15 (p 0.135; the 5-seed p 0.027 of
wave 5 does not hold at 15 seeds), acc_out -0.53 (p 0.22); eq_dev -0.73
(p < 0.001); eq_err90 -0.008 (p 0.059).

Deviation percentiles, 15 seeds pooled (median / p90 / p99, flip rate,
share of flips from pairs with deviation > 45 deg): decomp 7.69 / 20.02 /
36.26, 0.092, 2.2%; vntrust 7.01 / 18.31 / 33.21, 0.082, 1.7%; vnhyb
6.32 / 16.90 / 31.08, 0.074, 1.6%. vnhyb's per-seed median is below
decomp's on 15/15 seeds (5.9-6.5 vs 7.3-8.2, except seed 14 at 7.7, still
below decomp's seed-14 7.8).

Verdict under the pre-registered rule (written before the run): (a)
|d acc| = 0.15 <= 0.5 and p 0.505, acc_out -0.05: vnhyb MATCHES decomp on
accuracy. (b) eq_dev -1.59 deg with p < 0.001 (lower on 15/15 seeds) and
eq_err90 -0.018 with p < 0.001 (lower on 14/15 seeds): the equivariance
edge is CONFIRMED and can be claimed. The 5-seed estimate (eq_dev -1.68,
eq_err90 -0.017) was accurate; only its p for eq_err90 (0.026) was
fragile, and 15 seeds fixed that.

One honest caveat to carry into the report: vnhyb's seed 14 trained to
a worse optimum (acc 91.3, theta_mae 8.5, beta_mae 5.3, eq_dev 10.0,
eq_err90 0.110, the only vnhyb seed worse than decomp on anything); the
other 14 seeds average 94.36. It is the mild form of the wave-4b/4c
collapse story (both banks blurred at once) and is included in every
number above; it is why vnhyb's std (0.85) is larger than decomp's
(0.56). With the pre-registered rule it changes nothing, but a reader
should know that the mixing head has a fatter lower tail across seeds.

vntrust at 15 seeds, same as wave 4e: +0.62 at p 0.018 but bootstrap
>= 0.95 on 6/15 seeds and acc_out p 0.27, so it still fails the
accuracy rule (seed-level mean gain, not an item-level win); its
equivariance edge is reliable but smaller than vnhyb's.

Number token, 15 seeds: decomp 99.82 +- 0.11, vntrust 99.85 (+0.03,
p 0.34), vnhyb 99.77 (-0.05, p 0.30); eq_dev 1.59 / 1.57 / 1.49 (vnhyb
-0.10, p 0.064); eq_err90 0.003-0.004 for all, floor. The wave-5 5-seed
"vnhyb -0.14 (p 0.022)" on clean features shrinks to -0.05 (p 0.30) at
15 seeds: three-way tie at the ceiling, as predicted.

Report story, now final for the A4 head section: (1) recommended head
decomp with the readout loss (beats mlp by 4.0 / 2.5 points, p < 0.001,
every seed); (2) the VN variant vnhyb (theta bank mixed + trusted, beta
bank trust only) matches decomp's accuracy at 15 seeds and is reliably
more equivariant: eq_dev 8.0 vs 9.6 deg and bin-flip rate 0.074 vs 0.092,
both p < 0.001; it beats the mlp by the same 3.9 points; (3) vnk is the
ablation (mixing both banks: -2.2 acc, no eq_err90 gain) and vnhybb the
mirror control (beta blur without the accuracy loss); (4) vntrust is a
near-miss on accuracy (+0.6, not item-robust), (5) the bin loss is a
one-sentence negative result. Caveat (seed 14) stated next to the std.
Qwen2.5 replication of vnhyb remains optional (the Qwen2.5 weights are
not on the cluster).

Nothing in flight. Next: the report.

Repository note (2026-11-10, user's decision): the GitHub repo carries only
the winning VN head. `train_head.py` there has `mlp`, `decomp`, `vnhyb`
(and the wave-1 `vn` baseline the wave-1 scripts need); the ablation
variants decompk / vnk / vnmix / vntrust / vnlin / vnkn / vnhybb and the
job scripts that ran them (run_vnk.sh, run_vnk2-4.sh, run_paired.sh,
run_vt15.sh, run_vn5.sh, run_vh15.sh) were removed from the tree in the
commit after e339c73 and live in the local, git-ignored folder
`our_code/ablations/` and in the history at e339c73. `run_vnhyb.sh`
(mlp vs decomp vs vnhyb, 15 seeds, both feature sets; not yet run) is the
reproduction script for the committed code; training is deterministic
per seed and the vnhyb module registers its parameters in the same order
as before, so it reproduces the logged rows. The result files and this
note stay in the repo as the record of the ablations.

## Stage 2: pitch, SO(3) and the Lie-bracket head (written 2026-11-16)

Decision (user, 2026-11-16, with Member 1's agreement that the user may
also take on A1 later): do Stage 2 of A4 before A1, since the report
presents the VN head that worked (vnhyb) and extending the same family to
a non-abelian group is a stronger story than the proposal's fallback
paragraph. One week, decision gate below; A1 and the report follow.

Geometry (`forest_c3_generator.py`). Camera frame right-handed: x away
from the camera (0 deg), y to the camera's left (90 deg, CCW seen from
above, as Stage 1), z up. Relatum: yaw theta in [0, 360) on a 5-deg grid
and pitch psi in [-60, 60] on a 5-deg grid (positive = tilted up), no
roll; its frame R(theta, psi) has columns front f, left l = u x f (always
horizontal), up u. Locatum: bearing beta (integer) and elevation phi
(integer, |phi| <= 80 so the bearing stays well defined). Answer: the
locatum direction in the relatum's frame, d_rel = R^T d, as relative
azimuth / elevation and as one of SIX bins by dominant component (front /
back by x, left / right by y, above / below by z). "Above" is the
relatum's own up, so a relatum tilted 60 deg up has its front bin
pointing into the sky; this is what makes the group SO(3) rather than
yaw-only and the report must say it plainly. Margin: directions within 3
deg of a bin boundary (plane |v_i| = |v_j|) in either frame are
resampled / dropped, as Stage 1's 3-deg margin. Scenes are balanced over
the six relatum-frame bins by sampling d_rel inside a target bin and
mapping back to camera-frame numbers; labels are recomputed from the
rounded numbers the text states (checked: d_rel identity on every item).

Why it is Stage 2 and not Stage 1 twice: yaw and pitch do not commute.
Subtracting coordinate-wise, (beta - theta, phi - psi), is exact iff
psi = 0; every item carries that naive answer (`bin_naive`,
`naive_wrong`). In the generated data 36% of items are naive_wrong (0%
at psi = 0, 37-46% at psi != 0). The "naive" head below is the Stage 1
decomp recipe applied twice and is the baseline that should fail on
exactly that subset; the exact frame product is what fixes it. Text:
signed numbers for tilt and elevation plus one instruction sentence
("positive values point upward, negative downward"); four context
templates; six-way question using "in front of / behind / to the left of
/ to the right of / above / below". Instruction and templates mirror
Stage 1.

Data (local, LF): `forest_c3_stage2.jsonl` 2000 base scenes; orbits
(distinct generator seeds, 3-deg-margin copies dropped):
`forest_c3_orbit_rel.jsonl` 3576 (500 scenes x 8 yaw turns of the
relatum), `forest_c3_orbit_pitch.jsonl` 3213 (500 x 7 pitch values
-60..60 step 20), `forest_c3_orbit_loc.jsonl` 3387 (500 x 8 yaw turns of
the locatum), `forest_c3_orbit_scene.jsonl` 2296 (300 x 8 joint yaw
turns; the answer is invariant, checked). Between two items of a scene
the relatum frame changes by g = R_b R_a^T, the locatum direction by
H = R_z(dbeta) (elevation never changes within a scene, asserted), the
answer by Q = R_b^T H R_a; `c3_data.make_pairs` returns all three per
pair (checked against the stored frames on 1253 pairs). Bin-preserving
pairs (Q a signed permutation, used for the bin-flip metric eq_err90):
100% of scene-orbit pairs (Q = I), 3% of relatum / locatum yaw pairs
(psi = 0 scenes at 90-deg turns), 0% of pitch pairs; eq_dev (angle
between pred_b and Q pred_a) uses every pair.

Features / zero-shot (`forest_c_llm.py`, Stage 2 branch switched on by a
`psi` field: six answers, "behind" mapped to back, one-word tail lists six
words, `number_token_positions3` = last-digit token of theta, psi, beta,
phi; pattern check passed on all 5213 base + pitch items, every
template). `run_c3_feats.sh olmo` (GPU, 4 h): smoke 32 items, then base
set relatum perspective (zero-shot six-way + last-token + 4-token
features), base set camera perspective (zero-shot only), then the four
orbits with features. `merge_orbits.py --distinct-scenes` offsets scene
ids instead of de-duplicating (the orbit files come from different seeds).

Heads (`train_head3.py`, numpy parts in `c3_data.py`): mlp (-> 3-vector);
naive (four 2-D angle arrows, coordinate-wise composition); frame (Stage
2 decomp: front and up readouts -> Gram-Schmidt frame R, locatum readout
d, answer R^T d, exact algebra); vn3 (vnhyb recipe in 3-D: K = 8 lifted
arrows per bank, VNLinear + VNReLU mixing with identity init on the two
relatum banks, Gram-matrix trust pooling on all three banks; the VN
layers are dimension-agnostic so `vn_head.py` is reused unchanged); lie3
(vn3 + a Lie-bracket layer x + W2 (x cross W1 x) in the relatum banks,
W2 zero-initialised; the so(3) bracket is the cross product, equivariant
under proper rotations, identically zero in so(2), which is why it only
appears in Stage 2); vnall3 (locatum bank mixed too, the vnk analogue,
ablation); trust3 (trust only). Losses: cosine on the answer; cosine
supervision of the readouts (front, up, d; naive: the four arrows);
consistency eq 'out' (answer moves by Q) for any head, eq 'readout'
(front / up banks turn by g, locatum bank by H; naive arrows turn by
their angle differences). Metrics: angular error, six-way acc, acc_in /
acc_out (theta >= 270 held out, xscenes split as Stage 1: test scenes
% 5 == 0), acc_nw / acc_ok (naive_wrong items vs the rest), readout
errors f_err / u_err / d_err, eq_dev, eq_err90 (bin flips over
bin-preserving pairs). Dumps carry correct / in_range / scene so
`paired_compare.py` works unchanged (its eq columns parse eq_dev /
eq_err90 from the printed rows). `train_head3.py --selftest` checks
(on the cluster, torch is blocked locally): VNLinear, VNReLU, LieBracket,
trust pooling and Gram-Schmidt commute with random proper rotations,
det R = +1, the composed answer is invariant under a joint rotation, and
the lie3 head is exactly invariant from the lifts onward. Local checks
done 2026-11-16: generator selftest (frames orthonormal det +1, bins,
naive == exact at psi = 0 off boundaries, scene-rotation invariance,
boundary distance), c3_data selftest (g / H / Q against stored frames,
gold predictions give eq_dev 0, noisy ones do not, split rule), the
naive arrow composition equals direction(beta - theta, phi - psi),
py_compile, bash -n, LF.

Job `run_c3_heads.sh olmo` (CPU, 4 h, afterok the features job):
selftests + 20-step smoke + paired_compare smoke; merge the four orbits
(number-token and last-token features); number tokens first: mlp:out,
naive:readout, frame:readout, vn3:readout, lie3:readout, vnall3:readout,
xscenes, pairs from training scenes, 5 shared seeds, paired vs frame and
vs mlp; then the same on the last token.

Decision gate, fixed before the run (deadline Nov 23). PASS if on
number-token features (xscenes, all test items) frame or a VN head
reaches >= 95 six-way accuracy AND beats naive on the naive_wrong items
by >= 20 points with paired p < 0.05 over the 5 seeds. FAIL -> Stage 2
is a short negative section (generator released, zero-shot numbers), and
A1 + the report take the remaining time. Claims between frame and the
VN heads need the usual rule (p < 0.05, item bootstrap >= 0.95 on most
seeds).

Predictions, written before the run. Zero-shot OLMo six-way: relatum
perspective near chance (Stage 1 OLMo zero-shot was 22.9 four-way),
camera perspective clearly better (no frame change needed). Number
tokens: frame >= 99 (Stage 1 decomp 99.9) with acc_nw = acc_ok; naive
acc_ok ~ 100 but acc_nw far below 50, overall near the 64% ceiling of
items where coordinate-wise subtraction is right (it may partly
compensate through non-literal readouts, so not exactly 0 on the
naive_wrong set); mlp 90-97 with the usual extrapolation loss out of
range; vn3 and lie3 tie frame on accuracy, vn3 lower eq_dev; no
prediction that the bracket helps on clean features. Last token: frame
80-90 (six-way, four angles, noisier than Stage 1's 94), mlp clearly
lower out of range, vn3 ties frame with lower eq_dev as in Stage 1; lie3
vs vn3 is the open question the bracket is there to answer. If naive is
NOT below frame on the naive_wrong items, the LLM features already
encode the composed direction and the decomposition story does not
transfer; that would be the main negative finding.

To upload: `forest_c3_generator.py`, `c3_data.py`, `train_head3.py`,
`forest_c_llm.py`, `merge_orbits.py`, `run_c3_feats.sh`,
`run_c3_heads.sh`, the five `forest_c3_*.jsonl` files. Then
`sbatch run_c3_feats.sh olmo`, then `sbatch --dependency=afterok:<id>
run_c3_heads.sh olmo`.

### Stage 2 results, part 1: zero-shot six-way (2026-11-16, job 66227686, `results/c3feats_66227686_olmo.out`)

Job: 11 min on one spgpu GPU for 14,472 prompts (smoke 64, base 2000 x 2
perspectives, orbits 3576 + 3213 + 3387 + 2296); all ten feature arrays
written, number-token features (n, 4, 4096) finite, last-token (n, 4096).

| set | n | acc | needs_shift | no shift | unparsed |
|---|---|---|---|---|---|
| base, relatum perspective | 2000 | 16.8 | 9.6 | 29.2 | 2.5 |
| base, camera perspective | 2000 | 16.4 | 8.6 | 29.9 | 2.6 |
| orbit rel | 3576 | 15.2 | 8.4 | 27.3 | 2.3 |
| orbit pitch | 3213 | 17.2 | 10.7 | 30.4 | 2.4 |
| orbit loc | 3387 | 17.3 | 9.5 | 28.5 | 2.6 |
| orbit scene | 2296 | 15.8 | 10.3 | 25.4 | 2.4 |

Chance for six balanced bins is 16.7. The confusion matrices are a single
column: OLMo-2-7B-Instruct answers "Below" on 1753/2000 relatum items and
1877/2000 camera items (raw generations checked by hand: the string is
literally `Below`, so this is the model's answer, not a parsing artefact;
the 2.5% unparsed are explanations such as "To determine the position of
the lamp relative" cut by the 8-token budget). The second most common
answer is "right" (176 relatum items), which is also the Stage 1 bias
direction. The camera-perspective prediction (clearly better than
relatum, since no frame change is needed) was wrong: the collapse is the
same in both perspectives, so it is not about perspective-taking at all.
The model does not do the six-way task in text when the context carries
four signed numbers; a plausible mechanism is recency over the option
list ("... above or below." is the last thing before the answer) plus
the word "elevation"/"tilt" priming the vertical axis, but the orbit
files cannot separate these and the design does not need to: the
zero-shot number is the floor against which the probe heads are read,
exactly as 22.9 (four-way) was in Stage 1. The "no shift" column
(items whose relatum bin equals the camera bin) is 25-30, above the
all-items number only because "below" is over-represented among
no-shift items (a locatum far below the relatum stays below under most
yaw/pitch changes).

Consequence for the probe story: the features are extracted from a model
whose text output is constant, so any geometry the Stage 2 heads recover
is latent in the number-token representations and unused by the model's
own answer, the same situation as Stage 1 OLMo (22.9 zero-shot, 99.9
decomp head). Heads job 66250765 (`run_c3_heads.sh olmo`) running.

### Stage 2 results, part 2: the heads and the decision gate (2026-11-16, job 66250765, `results/c3heads_66250765_olmo.out`)

Job: 95 min on 8 CPUs, MaxRSS 7.6 GB. Selftests passed on the cluster
(every layer equivariant to 1e-6, lie3 head invariant from the lifts).
Merged training file `forest_c3_orbit_all.jsonl`: 12,472 items from the
four orbit files, 1800 distinct scenes, 6.9 items per scene; naive_wrong
fraction 0.366. xscenes split: 7411 training items (scenes % 5 != 0 and
theta < 270), 2509 test items (616 out of range, 881 naive_wrong, 1648
same-scene pairs for the equivariance metrics). 5 shared seeds, 2000
steps, K = 8, width 256, eq-weight 1, spanning pairs. Number-token
features are the four digit tokens (theta | psi | beta | phi) concatenated
(16,384-d); last-token features are the 4096-d prompt-final state.

**Decision gate: PASSED.** On number-token features, all test items,
frame reaches 99.71 (>= 95) and beats naive on the naive_wrong items by
+65.2 points (99.56 vs 34.36, seed-level paired t = 62, p = 4e-7, every
seed >= +61.6); vn3 (99.53, +65.0) and lie3 (99.41, +64.9) pass the same
test independently. Computed from the acc_nw column of the per-seed rows
(the paired tables report acc and acc_out only). Stage 2 is a positive
result and goes into the report as the SO(3) section, not as future work.

Number-token features (clean), mean over 5 seeds, +- std where it matters:

| head | acc | acc_out | acc_nw | acc_ok | f / u / d err (deg) | eq_dev (deg) | eq_err90 |
|---|---|---|---|---|---|---|---|
| mlp:out | 95.99 +- 0.78 | 95.26 +- 1.32 | 95.40 | 96.32 | - | 6.22 | 0.054 |
| naive:readout | 74.04 +- 0.88 | 73.86 | 34.36 | 95.50 | - | 29.24 | 0.088 |
| frame:readout | **99.71** +- 0.07 | 99.71 | 99.56 | 99.80 | 1.2 / 1.1 / 2.1 | **2.46** | **0.005** |
| vn3:readout | 99.53 +- 0.25 | 99.51 | 99.40 | 99.62 | 1.2 / 1.2 / 2.3 | 2.60 | 0.006 |
| lie3:readout | 99.41 +- 0.13 | 99.58 | 99.28 | 99.46 | 1.4 / 1.2 / 2.4 | 2.80 | 0.008 |
| vnall3:readout | 99.27 +- 0.24 | 99.19 | 99.20 | 99.32 | 1.3 / 1.2 / 2.5 | 2.76 | 0.009 |

Paired vs frame (5 shared seeds, item bootstrap 10,000): naive -25.67 (p
< 0.001, bootstrap 0.000 every seed); mlp -3.71 (p < 0.001, 0.000 every
seed; acc_out -4.45, p 0.001); vn3 -0.18 (p 0.196, bootstrap win rates
0.24 / 0.74 / 0.03 / 0.50 / 0.00 = a tie); lie3 -0.29 (p 0.006 but
bootstrap < 0.13 on every seed, i.e. reliably a hair worse, not a claim
under the rule); vnall3 -0.43 (p 0.025). Equivariance: frame 2.46 deg,
vn3 +0.14 (p 0.226), lie3 +0.34 (p 0.005), vnall3 +0.30 (p 0.153), mlp
+3.76 (p < 0.001); eq_err90 frame 0.005, every structured head <= 0.009,
mlp 0.054 (p < 0.001), naive 0.088. Paired vs mlp: frame +3.71, vn3
+3.54, lie3 +3.42, all p < 0.001 with bootstrap 1.000 on every seed
(acc_out +4.3 to +4.5, p <= 0.004).

Last-token features (noisy):

| head | acc | acc_out | acc_nw | acc_ok | f / u / d err (deg) | eq_dev (deg) | eq_err90 |
|---|---|---|---|---|---|---|---|
| mlp:out | 70.35 +- 0.56 | 64.32 +- 1.20 | 74.46 | 68.12 | - | 21.32 | 0.231 |
| naive:readout | 60.70 +- 0.71 | 57.08 +- 1.55 | 31.72 | 76.38 | - | 32.46 | 0.242 |
| frame:readout | **77.86** +- 0.72 | **73.47** +- 0.61 | 77.48 | 78.08 | 9.5 / 8.2 / 15.2 | **14.70** | **0.181** |
| vn3:readout | 75.47 +- 0.92 | 69.12 +- 2.19 | 75.52 | 75.46 | 10.0 / 8.2 / 17.9 | 17.24 | 0.229 |
| lie3:readout | 75.77 +- 1.68 | 69.87 +- 2.65 | 75.88 | 75.68 | 10.2 / 8.7 / 17.4 | 16.96 | 0.229 |
| vnall3:readout | 75.07 +- 2.15 | 66.95 +- 6.79 | 75.32 | 74.90 | 9.4 / 8.3 / 18.2 | 17.72 | 0.225 |

Paired vs frame: naive -17.16 (p < 0.001); mlp -7.51 (p < 0.001, acc_out
-9.16); vn3 -2.39 (p 0.012, bootstrap <= 0.06 every seed; acc_out -4.35,
p 0.015); lie3 -2.10 (p 0.103, bootstrap 0.00 / 0.74 / 0.00 / 0.08 /
0.06); vnall3 -2.80 (p 0.047; acc_out -6.5 +- 7.1, seed 3 at 55.2 out of
range). Equivariance vs frame: vn3 +2.54 deg (p 0.005), lie3 +2.26 (p
0.004), vnall3 +3.02 (p 0.011), mlp +6.62 (p < 0.001); eq_err90 frame
0.181, every other head 0.225-0.242 (vn3 +0.048 p 0.008, lie3 +0.048 p
0.013, mlp +0.049 p 0.016). Paired vs mlp: frame +7.51, vn3 +5.12, lie3
+5.41, all p < 0.001, bootstrap 1.000 every seed on all items and >= 0.90
out of range; eq_dev vn3 -4.08 and lie3 -4.36 (p < 0.001) but eq_err90
tied with mlp (-0.001, p 0.9).

Reading.

1. The decomposition transfers to SO(3). A head that reads the relatum
   frame (two arrows, Gram-Schmidt) and the locatum direction and composes
   them exactly as R^T d is at 99.7 on clean features and 77.9 on the
   noisy last token, beating a free MLP by 3.7 and 7.5 points (bootstrap
   1.000 on every seed, both feature sets) and the coordinate-wise
   "naive" composition by 25.7 and 17.2. The gap to naive is exactly
   where the geometry says it should be: naive is at frame's level on the
   items where coordinate-wise subtraction gives the right bin (95.5 vs
   99.8 clean) and at 34 on the items where it does not (31.7 noisy),
   i.e. it recovers only a third of those by bending its readouts, and
   its overall 74.0 is 10 points above the literal ceiling of 63.4 for
   the same reason. Pitch is what makes the planar shortcut fail, and the
   frame head does not care (acc_nw = acc_ok on both feature sets).

2. In 3-D the Vector-Neuron heads do not improve on the exact frame head;
   on noisy features they are worse. vn3 (the vnhyb recipe: K = 8 lifted
   arrows per bank, VN mixing on the two relatum banks, Gram-matrix trust
   pooling on all three) ties frame on clean features (-0.18, p 0.20) with
   the same equivariance (+0.14 deg, p 0.23), and on the last token loses
   2.4 points (p 0.012), 4.4 out of range, and is LESS equivariant: eq_dev
   +2.5 deg (p 0.005) and eq_err90 +0.048 (p 0.008), exactly the two
   metrics on which vnhyb beat decomp in Stage 1 (-1.6 deg, -0.018, both
   p < 0.001 at 15 seeds). The Stage 1 claim does not transfer. The per-
   readout errors say where the loss is: f and u errors are equal (10.0 /
   8.2 vs 9.5 / 8.2) and the locatum readout is worse (d 17.9 vs 15.2),
   i.e. the trust-pooled K = 8 locatum arrows are noisier than frame's
   single readout, although vn3 does not mix that bank. Hypothesis, not
   tested: softmax-pooling several noisy arrows and renormalising shrinks
   the direction toward their mean and costs resolution on the sphere,
   where Stage 1's single angle per bank tolerated it. The cheap ablation
   (vn3 with frame's plain locatum readout) is listed under future work.

3. The Lie bracket does nothing measurable. lie3 = vn3 on both feature
   sets (clean 99.41 vs 99.53, eq_dev 2.80 vs 2.60; noisy 75.77 vs 75.47,
   16.96 vs 17.24; differences inside one std), with a higher seed
   variance (1.68 vs 0.92 on the last token). The bracket layer is
   zero-initialised and the loss has no reason to move it: with two
   relatum arrows already defining the frame, x cross W1 x adds no
   information the Gram-Schmidt step does not already extract. This is the
   open question Stage 2 was designed to answer, and the answer is no.

4. Mixing the locatum bank is the unstable choice again. vnall3 has the
   largest seed variance on the last token (acc_out 66.95 +- 6.79; seed 3
   at 55.2) and is the only structured head below frame on clean features
   with p < 0.05 and a one-sided bootstrap; the Stage 1 finding that the
   beta/locatum bank must not be mixed replicates in 3-D (no full
   collapse here because the training pairs include locatum orbits, which
   is the fix found in wave 4c).

5. Side observations. The MLP's six-way accuracy on clean features
   (96.0) is higher than its Stage 1 four-way number-token accuracy on
   OLMo (96.5 vs 99.9 decomp): the extra geometry costs the free head
   nothing more than before, but its extrapolation loss (acc_out 95.3)
   and its equivariance (6.2 deg, 0.054) stay where Stage 1 put them. On
   the last token the MLP is better on the naive_wrong items than on the
   rest (74.5 vs 68.1) while every structured head is flat; unexplained
   (the naive_wrong items are the large-|psi| ones, whose answers are
   more often above/below). eq_err90 on the last token is 0.18-0.24 for
   every head: with six bins and four noisy angles the flip rate is 2-3
   times Stage 1's, which is the Stage 2 version of "placement near the
   boundaries, not consistency" (wave 4e).

Predictions scored (written before the run, section above). Right:
zero-shot relatum near chance; frame >= 99 with acc_nw = acc_ok; naive
acc_nw far below 50 and overall near its ceiling with partial
compensation; mlp 90-97 with an extrapolation loss; vn3 ties frame on
clean accuracy; the bracket does not help on clean features; mlp clearly
lower out of range on the last token; naive far below frame on the
naive_wrong items (so the main negative finding did not happen). Wrong:
camera perspective better than relatum zero-shot (same collapse); frame
80-90 on the last token (77.9); vn3 lower eq_dev than frame (tie clean,
worse noisy); vn3 ties frame on the last token (-2.4). The lie3 vs vn3
question: tie.

Report story for Stage 2. (i) FoREST-C3 generator: yaw + pitch, six bins
in the relatum's own frame, 36.6% of items where the planar
coordinate-wise rule gives the wrong bin, four orbit kinds with the exact
group actions (g, H, Q) for consistency training and metrics. (ii) OLMo-2
zero-shot is a constant "Below" (16.8 six-way, both perspectives). (iii)
The frame head (two readouts + Gram-Schmidt + exact R^T d) reads the
answer out of the number-token features at 99.7 and out of the last
token at 77.9, beating the free MLP (p < 0.001, bootstrap 1.000) and the
planar shortcut by 17-26 points; the decomposition result of Stage 1 is
not a 2-D artefact. (iv) The VN heads tie the frame head on clean
features and lose on noisy ones, including on equivariance; the Lie
bracket adds nothing: in 3-D the exact composition is the whole story and
VN mixing is at best neutral. This is reported as the honest limit of
the VN line: the Stage 1 vnhyb gain (fewer flips at equal accuracy) is
real at 15 seeds but specific to the planar setting.

Future work (not run): vn3 with frame's plain locatum readout (isolates
the trust-pooling cost on d); last-token layer sweep for Stage 2 (Stage 1
peaked at layers 18-22, the last layer was never the best); Qwen2.5
replication (`run_c3_feats.sh qwen`, ~15 GB of weights); roll (full
SO(3) relatum pose) and a 26-bin answer set.

### Stage 2b plan: giving the Lie bracket a fair chance (written 2026-11-16, before the run)

The user's reading of the Stage 2 table is that lie3 is ahead of vn3 on
the last token (75.77 vs 75.47) and should be improved rather than
dropped. The per-seed differences lie3 - vn3 are -0.8 / +2.1 / -2.1 /
+1.5 / +0.9 (last token, mean +0.3, p about 0.7) and -0.1 / -0.4 / -0.1
/ -0.2 / 0.0 (number tokens, mean -0.16, p about 0.07): a tie by the
project's rule, and if anything vn3 ahead on clean features. But lie3 as
run was not a fair test of the bracket: the bracket weights are
zero-initialised and the layer sits inside the relatum mixers, where the
only thing it can compute is cross products of front arrows with up
arrows, i.e. the left axis that Gram-Schmidt extracts one step later.
The loss never had a reason to move it. Four variants, all exactly
equivariant (selftest extended), in `train_head3.py`:

| head | change from vn3 / lie3 | what it tests |
|---|---|---|
| lie3a | lie3 with bracket weights W2 ~ N(0, 0.1^2) at init | a bracket that has to be trained away rather than in |
| liefu3 | vn3 + cross-bank bracket between the relatum banks, F' = F + W2 (F x W1 U), U' = U + W2' (U x W1' F); both banks turn by g, so the readout consistency loss still applies | re-orthogonalising the frame arrows against each other before Gram-Schmidt |
| lied3 | vn3 + bracket of the locatum bank with the relatum banks, D' = D + W2 (D x W1 [F; U]), applied after the lifts (readout eq loss on the un-bracketed banks; only the joint rotation is a symmetry of this layer) | whether relatum context can denoise the locatum readout, where the noisy-feature loss sits (d_err 17.9 vs frame 15.2) |
| lieonly3 | relatum mixers = VNLinear + active LieBracket, no VNReLU | the bracket as the sole nonlinearity |

Older heads create their modules in the same order as before, so frame,
vn3 and lie3 on seeds 0-4 must reproduce job 66250765 row for row (a
built-in reproducibility check). Job `run_c3_lie.sh olmo` (CPU, 4 h):
selftest + 20-step smoke of the four new heads; last token first
(frame, vn3, lie3 + the four variants, 5 seeds, 2000 steps), paired vs
vn3 and vs frame; then the same on number tokens.

Pre-registered rule: a variant is a result only if it beats vn3 with
p < 0.05 and an item-bootstrap win rate >= 0.95 on most seeds (the rule
used for every head claim since wave 4d). Its gap to frame is reported
either way. Predictions: lie3a = lie3 within noise (an active bracket on
F x U is still redundant with Gram-Schmidt); liefu3 at most +0.5 on the
last token through a smaller u_err, not enough for the rule; lied3 no
accuracy gain and a worse eq_dev (d in the camera frame does not depend
on the relatum, so relatum context can only add noise, and the layer is
not equivariant under the pair action); lieonly3 below vn3 (a quadratic
nonlinearity alone is less expressive than VNReLU). Expected outcome: no
variant passes the rule and none reaches frame; if liefu3 does pass, the
interpretation is "the bracket helps as an orthogonalisation step on the
frame arrows", which is a frame-head improvement, not a VN one.

### Stage 2b results: no bracket placement beats vn3 (2026-11-17, job 66259349, `results/c3lie_66259349_olmo.out`)

Job: 2 h 55 min on 8 CPUs, 7.0 GB. Selftest passed for every new layer
and head (all equivariance / invariance errors below 2e-6, including the
CrossBracket and the per-head invariance-from-the-lifts loop); the
20-step smoke ran all four new heads. Then frame, vn3, lie3 and the four
variants, 5 seeds, 2000 steps, last token first, then number tokens.

Reproducibility check first. frame / vn3 / lie3 on seeds 0-4 did NOT
reproduce job 66250765 row for row: the mean angular errors agree to
within 0.4 deg (last token: frame 18.02 -> 18.06, vn3 20.24 -> 20.08,
lie3 19.88 -> 20.28; number tokens within 0.2), but individual seeds
differ by up to 1.9 deg (vn3 seed 4: 21.6 -> 19.7) and the accuracy
means moved by up to 0.3 points (frame 77.86 -> 78.09, vn3 75.47 ->
75.18, lie3 75.77 -> 75.46). The seeding is per (head, seed) at the top
of `train_and_eval` and everything downstream draws from the torch RNG,
so run order is not the cause; what remains is CPU-level floating-point
non-determinism across nodes (different BLAS kernel paths / thread
scheduling on a different standard node), amplified over 2000 Adam steps.
Consequence: per-seed numbers from different jobs are not comparable,
and the seeds are a sample of training runs, not fixed objects. All
comparisons below are within this job, where every head saw the same
code path on the same node; the Stage 2 conclusions are unchanged (the
mean-level differences are all inside one seed SD).

Last token (noisy features), xscenes test, 5 seeds, mean +- SD:

| head | acc | acc_out | acc_nw | f_err | u_err | d_err | eq_dev | eq_err90 |
|---|---|---|---|---|---|---|---|---|
| frame | 78.09 +- 0.83 | 74.64 +- 1.43 | 77.86 | 9.58 | 8.38 | 15.28 | 14.72 +- 0.22 | 0.181 +- 0.007 |
| vn3 | 75.18 +- 1.24 | 68.41 +- 1.82 | 75.06 | 10.02 | 8.38 | 17.66 | 17.02 +- 0.36 | 0.231 +- 0.019 |
| lie3 | 75.46 +- 0.55 | 68.28 +- 1.12 | 75.54 | 10.28 | 8.62 | 17.66 | 17.18 +- 0.64 | 0.228 +- 0.027 |
| lie3a | 75.39 +- 1.16 | 68.86 +- 1.64 | 75.18 | 9.98 | 8.32 | 17.24 | 17.00 +- 0.77 | 0.217 +- 0.017 |
| liefu3 | 76.50 +- 1.89 | 70.00 +- 2.28 | 76.36 | 9.58 | 7.46 | 17.16 | 16.18 +- 0.92 | 0.212 +- 0.026 |
| lied3 | 75.72 +- 0.67 | 69.29 +- 1.51 | 76.08 | 9.92 | 8.48 | 17.16 | 17.20 +- 0.30 | 0.241 +- 0.024 |
| lieonly3 | 75.66 +- 2.08 | 67.82 +- 5.08 | 75.76 | 10.46 | 8.50 | 18.00 | 18.26 +- 2.17 | 0.237 +- 0.036 |

Paired vs vn3 (item-level paired test over 2509 test items, 5 seeds;
bootstrap win rate per seed, all items): lie3 +0.29 p 0.685 (1/5 seeds
>= 0.95); lie3a +0.22 p 0.797 (2/5); liefu3 +1.32 +- 2.30 p 0.268 (2/5:
1.000 0.595 0.123 1.000 0.383); lied3 +0.54 p 0.480 (1/5); lieonly3
+0.48 p 0.644 (1/5). acc_out: liefu3 +1.59 p 0.165, lied3 +0.88 p 0.467,
the rest within +-0.6. eq_dev (seed-level): liefu3 -0.84 +- 0.77 p
0.072; lieonly3 +1.24 +- 1.96 p 0.229; the rest within +-0.2.

Paired vs frame: every variant is below frame on accuracy (liefu3 -1.59
+- 2.47 p 0.224 is the only one not significant at 0.05, because of its
seed spread; lie3 -2.62 p 0.004, lie3a -2.69 p 0.023, lied3 -2.37 p
0.004, lieonly3 -2.43 p 0.073), every variant is below frame on acc_out
(liefu3 -4.64 p 0.038 the smallest gap) and every variant is less
equivariant than frame (eq_dev +1.46 p 0.033 for liefu3, +2.3 to +3.5 for
the others, all p <= 0.033).

Number tokens (clean features): everything between 99.44 and 99.63, no
variant differs from vn3 (|d| <= 0.06, p >= 0.60; eq_dev 2.58-2.64 vs
2.64) and only lie3a (-0.18 p 0.030) is measurably below frame.

Verdict under the pre-registered rule: no variant is a result. None
beats vn3 at p < 0.05 and none has an item-bootstrap win on more than
2 of 5 seeds. The Lie-bracket line stops here: five placements of the
bracket (zero-init, active, cross-bank on the frame, on the locatum,
bracket-only) on two feature types give the same answer as the Stage 2
run, and the user's reading that lie3 is ahead of vn3 is a seed
fluctuation (lie3 - vn3 on the last token was +0.3 in job 66250765 and
+0.29 here, both p > 0.6, and the per-seed signs flip between jobs).

One measurable effect, reported because it is consistent and
mechanistically clean, not because it passes the rule: liefu3's
cross-bank bracket F' = F + W2 (F x W1 U), U' = U + W2' (U x W1' F)
lowers the up-readout error on every seed, u_err 8.38 -> 7.46 (per-seed
-0.8 / -1.1 / -0.7 / -0.9 / -1.1, seed-level paired p < 0.001), and it
takes u_err below frame's own 8.38 (p 0.002). f_err moves -0.44 (p
0.069), d_err does not move (p 0.44). So the bracket does exactly what
the Stage 2b plan said it would do if anything, re-orthogonalise the
frame arrows against each other, and the up arrow is the one that
benefits (F x U is the left axis, and U is the arrow whose readout
depends on the pitch sign, the hard part of the noisy features). The
reason this does not reach accuracy: the loss of the VN heads against
frame sits in the locatum readout (d_err 17.2-17.7 vs 15.3, p 0.023 for
liefu3), which no relatum-side bracket touches, and lied3, the variant
that gives the locatum bank relatum context, does not lower d_err
(17.16, p 0.245 vs vn3). The remaining gap to frame is a d-readout gap,
as the Stage 2 reading already said.

Predictions scored: (1) lie3a = lie3 within noise, correct (+0.22 vs
+0.29, both ties). (2) liefu3 at most +0.5 through a smaller u_err, not
enough for the rule: direction and mechanism correct (u_err is the
column that moves), size under-predicted (+1.32 mean) but the extra
comes with a 1.89 SD, so the inference ("not enough for the rule") was
right. (3) lied3 no accuracy gain, correct; worse eq_dev, wrong (+0.18,
p 0.56, not measurable: the layer being only joint-rotation equivariant
did not hurt, because the pairs that enter eq_dev are joint rotations
anyway). (4) lieonly3 below vn3, wrong on the mean (+0.48) but the
spread is the story: SD 2.08 on acc, 5.08 on acc_out, with seeds 0 and 4
at acc_out 63.5 / 61.4 and eq_dev 19.8 / 21.2, the vnall3 instability
pattern again. A quadratic nonlinearity alone trains less reliably than
VNReLU, which is a weaker claim than "less expressive". (5) Expected
outcome "no variant passes and none reaches frame": correct.

What goes in the report: Stage 2b is one paragraph in the ablation
section. The Lie bracket is not a free improvement over VN mixing at any
of five placements, on clean or noisy features; the one consistent
effect (cross-bank bracket, up-arrow error -0.9 deg on every seed) is a
frame-orthogonalisation effect that does not move the six-way answer,
because the accuracy gap to the exact frame head lies in the locatum
readout. The honest headline stays: decomposition (frame) is the result,
VN mixing ties it on clean features and loses to it on noisy ones, and
the Lie bracket adds nothing measurable at the answer level. Future
work, if any: a frame head with liefu3's cross-bank orthogonalisation
(frame + CrossBracket on K = 1 arrows is degenerate, so it would need
K > 1 lifts with frame's plain locatum readout), i.e. the "vn3 with
frame's locatum readout" ablation already listed, now with a specific
reason to expect the up arrow to improve.

### Jobs in flight 2026-11-07 (after cancelling duplicate scenes jobs 65603119, 65603168)

| job | script | output | status |
|---|---|---|---|
| 65601502 | `run_numfeats.sh` | `numfeats_65601502.out` | done |
| 65601503 | `run_head_numfeats.sh` | `headnum_65601503.out` | done |
| 65603097 | `run_head_scenes.sh` (--time 4h) | `headscenes_65603097.out` | done |
| 65603120 | `run_head_theta.sh` | `headtheta_65603120.out` | done |
| 65603211 | `run_olmo.sh` | `olmo_65603211.out` | FAILED: home quota (73/80 GiB; OLMo needs ~15 GB); head job dropped |
| 65604236 | `run_rich.sh` (Qwen2.5 + Qwen3 only) | `rich_65604236.out` | done |
| 65604242 | `run_head_rich.sh` (afterok 65604236) | `headrich_65604242.out` | done, logged above |
| 65618709 | `run_head_digits.sh` | `headdigits_65618709.out` | done, logged |
| 65618726 / 65618727 | `run_olmo.sh` -> `run_head_olmo.sh` (Qwen2.5 weights deleted first; home at 60/80 GiB) | `olmo_65618726.out` (done), `headolmo_65618727.out` (done, logged above) | OLMo pair: one-word preds + numfeats + richfeats + all heads |
| 65619637 | `run_final.sh qwen` | `final_65619637.out` | done, logged above (1 h 20 min) |
| 65619639 | `run_final.sh qwen3` | `final_65619639.out` | done, logged above |
| 65619640 | `run_final.sh olmo` (afterok 65618727) | `final_65619640.out` | done, logged above |
| 65626033 | `run_canon.sh` | `canon_65626033.out` | done, logged above: Levers 1 (eq=readout) and 2 (--canon) on the xscenes split, qwen num/last token, olmo num token, qwen rich decomp1/vnprod |
| 65636887 | `run_feats2.sh olmo` | `feats2_65636887.out` | done, logged above |
| 65636888 | `run_reach.sh qwen` | `reach_65636888.out` | done, logged above |
| 65636889 | `run_eff.sh qwen` | `eff_65636889.out` | done, logged above |
| 65636890 | `run_reach.sh olmo` | `reach_65636890.out` | done, logged above |
| 65636891 | `run_beta.sh olmo` (afterok 65636887) | `beta_65636891.out` | done, logged above |
| 65636892 | `run_patch.sh olmo` (afterok 65636887) | `patch_65636892.out` | done, logged above |
| 65645441 | `run_compose.sh olmo` | `compose_65645441.out` | done, logged above (wave 3, item 2) |
| 65645442 | `run_lora.sh olmo` | `lora_65645442.out` | FAILED at import: `equivariance.py` was never uploaded to the cluster; resubmit after scp |
| 65647039 | `run_lora.sh olmo` (after scp of equivariance.py) | `lora_65647039.out` | done, logged above (wave 3, item 5): sup 79.6 / 0.290 -> sup+cons 92.2 / 0.126 |
| 65654283 | `run_vnk.sh qwen` | `vnk_65654283.out` | done, logged above (wave 4, part 1): vnk:readout 97.9 / 97.2 / 0.019 best head; decompk no better than decomp; hard case and K = 32 not robust |
| 65654284 | `run_vnk.sh olmo` | `vnk_65654284.out` | done, logged above (wave 4, part 2): vnk:readout 99.9 / 100.0 / 0.001 best head at final layer and with 5 layers; 5 layers help mlp only; hard case and K = 32 as on Qwen |
| 65666493 | `run_vnk2.sh qwen` | `vnk2_65666493.out` | done, logged above (wave 4b, part 1): 5 seeds, last token, ablation; vnk = decomp in accuracy, more equivariant; gain from mixing, trust stabilises; vnk:readout collapses (beta bank) on the last token |
| 65666494 | `run_vnk2.sh olmo` | `vnk2_65666494.out` | TIME LIMIT (2.5 h) after the number-token block; that block logged above (wave 4b, part 2); last-token blocks moved into `run_vnk3.sh olmo` |
| (4c) | `run_vnk3.sh qwen` | `vnk3_<id>.out` | done, logged above (wave 4c, part 1): vnlin still collapses, vnkn never collapses but loses the equivariance gain (= decomp) |
| 65699080 / 65699081 | `run_vnk3.sh olmo`, `run_vnk4.sh olmo` | `vnk3_65699080.out`, `vnk4_65699081.out` | COMPLETED (52 min / 25 min), logged above (wave 4c parts 2 and 3): collapse replicates on OLMo last token (vnk 3/5 seeds); locatum pairs stop the collapse on every head and keep the equivariance gain (vnk 6.8 vs decomp 9.6 deg) at a 2-point accuracy cost on noisy features |
| 65701326 | `run_paired.sh olmo` | `paired_65701326.out`, `paired_olmo_lt.txt`, `paired_olmo_num.txt`, `dumps/paired_olmo_*` | COMPLETED, logged above (wave 4d): decomp > mlp reliable on both feature sets; vnk more equivariant (eq_dev) but 2.2 points less accurate on the last token (p 0.008), tied on number tokens; eq_err90 tied with decomp for every head; vntrust best on noisy features but p 0.075 |
| 65704399 | `run_vt15.sh olmo` | `vt15_65704399.out`, `vt15_olmo_lt.txt`, `vt15_olmo_num.txt`, `dumps/vt15_olmo_*` | COMPLETED, logged above (wave 4e): 98-99% of bin flips come from pairs with deviation < 45 deg (placement, not consistency); vntrust +0.62 over decomp at 15 seeds (p 0.018) but bootstrap-reliable on only 6/15 seeds and nothing on clean features: future work, not a claim |
| 65854556 | `run_vn5.sh olmo` | `vn5_65854556.out`, `vn5_olmo_lt.txt`, `vn5_olmo_num.txt`, `dumps/vn5_olmo_*` | COMPLETED 53 min, logged above (wave 5 results): vnhyb ties decomp on accuracy (94.13 vs 94.26) with eq_dev -1.68 (p < 0.001) and eq_err90 -0.017 (p 0.026); mixing blurs whichever bank it touches, vnk's accuracy loss needs both; bin loss lambda 1 is a negative result (-3.0 on decomp), helps only vnk |
| 65867889 | `run_vh15.sh olmo` | `vh15_65867889.out`, `vh15_olmo_lt.txt`, `vh15_olmo_num.txt`, `dumps/vh15_olmo_*` | COMPLETED 62 min, logged above (wave 5b results): vnhyb matches decomp at 15 seeds (+0.15, p 0.51) and is reliably more equivariant (eq_dev -1.59, eq_err90 -0.018, both p < 0.001) = claim confirmed; vnhyb beats mlp +3.9 (p < 0.001); vnk vs mlp only p 0.053; one bad vnhyb seed (14) noted |
| 66227686 | `run_c3_feats.sh olmo` | `c3feats_66227686.out` (saved as `results/c3feats_66227686_olmo.out`, progress counters stripped), `olmo_c3_base{,_cam}.jsonl`, `olmo_c3_base_{feats,numfeats}.npy`, `olmo_c3_orbit_{rel,pitch,loc,scene}_{feats,numfeats}.npy` | COMPLETED 11 min (2026-11-16): zero-shot six-way at chance, 16.8 relatum / 16.4 camera, 'Below' on ~90% of items; all ten feature arrays written, numfeats (n, 4, 4096) |
| 66250765 | `run_c3_heads.sh olmo` | `c3heads_66250765.out` (saved as `results/c3heads_66250765_olmo.out`), `c3_olmo_num.txt`, `c3_olmo_lt.txt`, `dumps/c3_olmo_*` | COMPLETED 95 min, MaxRSS 7.6 GB (2026-11-16), logged below (Stage 2 results, part 2): GATE PASSED; number tokens frame 99.71, vn3 99.53, lie3 99.41, mlp 95.99, naive 74.04 (34.4 on the naive_wrong items, frame +65.2, p 4e-7); last token frame 77.86 > vn3 75.47 = lie3 75.77 > mlp 70.35 > naive 60.70; in 3-D the VN heads are less equivariant than the exact frame head, the Lie bracket changes nothing |
| 66259349 | `run_c3_lie.sh olmo` | `c3lie_66259349.out` (saved as `results/c3lie_66259349_olmo.out`), `c3lie_olmo_lt.txt`, `c3lie_olmo_num.txt`, `dumps/c3lie_olmo_*` | COMPLETED 2 h 55 min, MaxRSS 7.0 GB (2026-11-17): Stage 2b bracket variants lie3a / liefu3 / lied3 / lieonly3 vs vn3 and frame, 5 seeds, paired. No variant passes the rule; liefu3 lowers u_err by 0.9 deg on every seed (p < 0.001) without a significant accuracy gain |
| 66283019 | `run_qa.sh olmo` | `qa_66283019.out`, `olmo_qa_{C,A}-split_QA_{relatum,camera}_total.jsonl`, `olmo_qa_C-split_*_feats.npy` | FAILED after 1 s (2026-11-17): the self-check asserted on the A-split camera file, whose candidate order is [intrinsic, relative]; fixed in forest_orbits.py (slot_of), no model run happened |
| 66284489 | `run_qa.sh olmo` | `qa_66284489.out` (saved as `results/qa_66284489_olmo.out`, progress counters stripped), `olmo_qa_{C,A}-split_QA_{relatum,camera}_total.jsonl` (saved under `results/`), `olmo_qa_C-split_*_feats.npy` | COMPLETED 26 min, MaxRSS 16.7 GB (2026-11-17): A1 zero-shot OLMo-2 on the four FoREST QA files (0 unparsed of 25,464), orbit metrics, linear probes. OLMo copies the stated relation: D4 identity at every orientation, eq_err 98 on moving classes / 2-4 on invariant ones; A-split bias flips with the file; answer probe 55-72 on moving classes |
| 66313163 | `run_qa.sh olmo cot` | `qa_66313163.out` (saved as `results/qa_66313163_olmo_cot.out`), `olmo_cot_{C,A}-split_*.jsonl` (saved under `results/`) | COMPLETED 1 h 15 min (2026-11-17): A1 follow-up, OLMo-2 zero-shot with the paper's CoT instruction. 6 unparsed of 25,464, mean 35-39 generated tokens. CoT LOWERS accuracy (C-split 53.1 / 58.2 vs 61.4 / 65.0 one-word; A-split 69.6 / 82.8 vs 97.0 / 98.7): invariant classes lose 10-25 points, moving classes gain 2-6 (27.5-31.5); eq_err on moving classes 77-94, on invariant classes 24-41 |
| 66313446 | `run_qa.sh qwen qa` | `qa_66313446.out` (saved as `results/qa_66313446_qwen.out`), `qwen_qa_*.jsonl` (saved under `results/`), `qwen_qa_C-split_*_feats.npy` | COMPLETED 23 min incl. the 15 GB download (2026-11-17; Qwen3-8B blobs, 19 GB, deleted first). Qwen2.5-7B one-word replicates the copy result with more noise: moving classes 27-31, eq_err 82-94, identity best at 15/16 orientations; invariant eq_err 6-18 (OLMo 0-4); answer probe 72-87 on moving classes (OLMo 55-72), probe eq_err 14-20 vs text 46-53 |
| 66338206 | `run_a2.sh olmo` | `a2_66338206.out` (saved as `results/a2_66338206_olmo_ext.out`), `olmo_ext_{C,A}-split_*.jsonl` (saved under `results/`) | COMPLETED 1 h 10 min (2026-11-17): A2 extraction-then-rotate, OLMo-2. Relatum-question file 61.4 -> 93.3 (moving classes 25 -> 82 / 96, D4 gold reflection at all 8 moving cells, eq_err 7-15); camera-question file 65.0 -> 67.5 only: context_perspective extracted as camera on ~91% of the relatum-perspective contexts when the question says observer (field acc 58.2 vs 94.5 on the same contexts in the relatum file). 99 / 96 / 3 / 0 unparsed |
| 66338207 | `run_a2.sh qwen` | `a2_66338207.out` (saved as `results/a2_66338207_qwen_ext.out`), `qwen_ext_*.jsonl` (saved under `results/`, via the Open OnDemand file browser) | COMPLETED 55 min (2026-11-17): A2, Qwen2.5-7B. Relatum file 60.9 -> 82.6 (moving 27 -> 75 / 81, gold reflection at all 8 moving cells, eq_err 36 / 26); camera file 62.9 -> 65.3, same context_perspective leak (56.6); second failure: relation field 88.8 on the relatum file (830 of 1456 errors), 95.4-100 on the camera files. 73 / 0 / 38 / 0 unparsed |
| 66344101, 66346495 | `run_a2.sh olmo ctx`, `run_a2.sh qwen ctx` (OLD script) | `a2_66344101.out`, `a2_66346495.out` (not saved) | COMPLETED 1 h 09 / 56 min (2026-11-18) but VOID as context-only runs: the patched `run_a2.sh` / `forest_extract_llm.py` had not reached the cluster (the scp upload failed silently during the Okta 'Push acknowledged' problem), so the old script ignored `ctx` and re-ran the six-field extraction. Outputs are bit-identical to 66338206 / 66338207 (every field accuracy, class accuracy and D4 count), which confirms the greedy extraction is deterministic. Context-only runs resubmitted as 66365007 / 66365008 after the upload was verified (`grep -c context-only` = 2) |
| 66365007 | `run_a2.sh olmo ctx` | `a2_66365007.out` (saved as `results/a2_66365007_olmo_extctx.out`), `olmo_extctx_*.jsonl` (saved under `results/`) | COMPLETED 51 min (2026-11-18): context-only extraction, OLMo-2. context_perspective now 78.7 / 76.8 on the two C-split files (six-field 58.2 / 94.5), identical 1409 frame errors on both; camera file 67.5 -> 82.8 (moving 30.5 / 32.0 -> 64.9 / 52.9), relatum file 93.3 -> 79.3; A-split 100 / 100, camera frame chosen on 100% of both files, bias flip gone. 51 / 53 unparsed |
| 66365008 | `run_a2.sh qwen ctx` | `a2_66365008.out` (saved as `results/a2_66365008_qwen_extctx.out`), `qwen_extctx_*.jsonl` (saved under `results/`) | COMPLETED 41 min (2026-11-18): context-only extraction, Qwen2.5. C-split 95.6 / 96.6 (six-field 82.6 / 65.3, text 60.9 / 62.9); fields 99.2-100 except frame 96.5 / 95.9; relation field 99.8 (six-field 88.8); 0 unparsed; gold reflection at all 8 moving cells on both files, moving eq_err 10-20; A-split 100 / 100 |
| 66381682 | `run_qa.sh qwen cot` | `qa_66381682.out` (saved as `results/qa_66381682_qwen_cot.out`), `qwen_cot_*.jsonl` (saved under `results/`) | COMPLETED 1 h 04 min (2026-11-18): ladder, Qwen2.5-7B zero-shot CoT. 0 unparsed, 48-55 generated tokens. C-split 52.0 / 59.7 (one-word 60.9 / 62.9): moving classes 32.3 / 33.6 (relatum) and 38.6 / 41.4 (camera), invariant classes down 13-23 points; moving eq_err 64-76, invariant eq_err 40-47; A-split 70.3 / 82.9 (OLMo CoT 69.6 / 82.8). D4 best element rot180 (the OPPOSITE word) at 7 of 16 moving cells |
| 66381683 | `run_qa.sh olmo qa 4` | `qa_66381683.out` (saved as `results/qa_66381683_olmo_qa4.out`), `olmo_qa4_*.jsonl` (saved under `results/`), `olmo_qa4_C-split_*_feats.npy` | COMPLETED 43 min (2026-11-18): ladder, OLMo-2 one-word with the paper's four examples. 0 unparsed. C-split 62.4 / 64.3 (zero-shot 61.4 / 65.0, copy baseline 62.5 / 65.5): moving classes 25.1-26.9, identity best at all 32 C-split cells, moving eq_err 90-100; A-split 96.1 / 89.7 with R% 100 / I% 96 (the bias flip sharpens; either-accuracy drops because of front->back and left->right departures that fit neither reading). Answer probe 85.2 / 87.2 (zero-shot 80.2 / 84.5), probe eq_err 25.3 / 23.8 vs text 46.2 / 52.5 |
| 66387547 | `run_qa.sh qwen qa 4` | `qa_66387547.out` (saved as `results/qa_66387547_qwen_qa4.out`), `qwen_qa4_*.jsonl` (saved under `results/`), `qwen_qa4_C-split_*_feats.npy` | COMPLETED 39 min (2026-11-18): ladder, Qwen2.5-7B one-word with the paper's four examples. 1 unparsed. PREDICTION FAILED: not a copier. C-split 47.3 / 60.1 (zero-shot 60.9 / 62.9, copy baseline 62.5 / 65.5): moving classes 21-33 (no gain), invariant classes ext intr 94.1 -> 61.9, ext rel 90.6 -> 81.9; A-split 58.9 / 71.4 (zero-shot 93.0 / 94.6). D4: rot180 (opposite word) at the "facing away" orientation of 7 cells (agreement 69-91), swap L/R at the side orientations of 12 cells; identity survives only at "facing toward" and the internal invariant cells. Probes unchanged (answer 88.3 / 94.4 vs 88.7 / 93.1 zero-shot; probe eq_err 21.2 / 11.3 vs text 59.5 / 49.0) |
| 66387548 | `run_qa.sh olmo cot 4` | `qa_66387548.out` (saved as `results/qa_66387548_olmo_cot4.out`), `olmo_cot4_*.jsonl` (saved under `results/`) | COMPLETED 3 h 00 min (2026-11-18; 69-73 generated tokens, twice the zero-shot CoT's): ladder, OLMo-2 CoT with the paper's four worked explanations. 261 unparsed of 25,464 (zero-shot CoT: 6). C-split 49.6 / 51.8 (zero-shot CoT 53.1 / 58.2, one-word 61.4 / 65.0): moving classes 33.8 / 37.1 (relatum) and 30.5 / 36.9 (camera), +0 to +9 over zero-shot CoT; invariant classes 60-70, another 8-25 below zero-shot CoT; A-split 67.4 / 78.9. Moving eq_err 74-83, invariant 40-58 (zero-shot CoT 24-41). Identity still best at 23 of 32 C-split cells, swap L/R at 8, rot180 at 1; gold agreement at moving cells 19-62 |
| 66411230 | `run_qa.sh qwen cot 4` | `qa_66411230.out` (saved as `results/qa_66411230_qwen_cot4.out`), `qwen_cot4_*.jsonl` (saved under `results/`) | COMPLETED 2 h 09 min (2026-11-18; 59-62 generated tokens): ladder, last rung, Qwen2.5-7B CoT with the paper's four worked explanations. 0 unparsed. C-split 54.6 / 54.2 (zero-shot CoT 52.0 / 59.7, one-word 60.9 / 62.9): moving classes 36.7 / 35.7 (relatum) and 41.7 / 44.3 (camera), +2 to +3 over zero-shot CoT, the highest end-to-end text numbers of the ladder; invariant classes 72.6 / 72.7 and 65.4 / 58.5 (camera file down 12-17 from zero-shot CoT); A-split 61.0 / 74.5. rot180 (opposite word) best at the back orientation of all 4 C-split moving cells (74.9-85.9) and of all 4 A-split cells; the gold element is best at camera ext intr / int intr right (30.0 / 35.9) |
| 2358 | `run_a3.sh olmo A` | `results/a3_2358_olmo_A.out`, `results/a3_olmo_{base,sup,sup+cons}.json`, `results/a3_olmo_<mode>_preds.jsonl` | COMPLETED 2026-11-30, 1:07:25; A3 on FoREST, base / sup / sup+cons; P1 holds, P2 fails, P3 partial (section 12) |
| 2359 | `run_a3.sh olmo B` | `results/a3_2359_olmo_B.out`, `results/a3_olmo_{cons,supall,supall+cons}.json` | COMPLETED 2026-11-30, 1:28:53; cons / supall / supall+cons; P4 and P5 FAIL (section 12) |
| 3348, 3349 | `HF_HOME=<class scratch>/hf run_qa.sh qwen3`, `run_a2.sh qwen3 ctx` | - | submitted and CANCELLED 2026-11-30: the class scratch allocation is full (mkdir: No space left on device), home has 1.4 GiB free, and both resident models (OLMo for A3, Qwen2.5 for the A3 replication) are still needed. Qwen3 dropped; the report states the storage block |
| 4099 | `run_a3.sh olmo C front` | `results/a3_4099_olmo_C_labfront.out`, `results/a3_olmo_labfront_{sup,sup+cons}.json`, `results/a3_olmo_labfront_<mode>_preds.jsonl` | COMPLETED 2026-11-30, 0:59:13; labels at the front orientation only (2299 items); P8 and P9 HOLD, P10 fails on the template camera file (section 12) |
| 12536 | `run_a3.sh qwen C front` | `results/a3_12536_qwen_C_labfront.out`, `results/a3_qwen_labfront_{sup,sup+cons}.json` | COMPLETED 2026-12-01, 0:50:21; Qwen2.5-7B replication of job C; P11 holds, P12 holds here (section 12) |
| 12537 | `run_a3.sh qwen A` | `results/a3_12537_qwen_A.out`, `results/a3_qwen_{base,sup,sup+cons}.json` | COMPLETED 2026-12-01, 0:59:14; Qwen2.5-7B replication of job A; P11 holds, P12 FAILS with the opposite sign: Qwen sup alone collapses the first-person camera items (section 12) |
| 64148 | `run_a3.sh olmo W front 0.1,0.3,3,10` | `a3_64148.out` | FAILED after 2 s (2026-12-01): the cluster still had the old script without mode W (usage message); resubmitted after the upload |
| 65410 | `run_a3.sh olmo W front 0.1,0.3,3,10` | `a3_65410.out`, `a3_olmo_labfront_w{0.1,0.3,3,10}_sup+cons.json` + `_preds.jsonl` | COMPLETED 2026-12-02 (2:37:15); consistency-weight sweep: P13 FAILED (weight 3 at 92-97), P14 FAILED (refutation clause fires at 0.3 and 10), P15 holds; scored under "Weight sweep results" after section 12's pre-registration; condensed log `results/a3_65410_olmo_W_labfront.out` |
| 66158 | `run_qa.sh qwen3` | `qa_66158.out` (saved as `results/qa_66158_qwen3.out`), `qwen3_qa_*.jsonl`, probes | COMPLETED 22 min incl. the 16 GB download (2026-12-02): Qwen3-8B one-word zero-shot, thinking disabled. Q1 FAILED: moving classes 25.9-30.9 as predicted but invariant classes 50.8-82.8 (not >= 88) and identity best at 6 of 16 moving cells (rot180 at 7); C-split 44.3 / 40.9, below the copy baseline 62.5 / 65.5. Probes: answer 85.3 / 87.5, relation 100, orientation 99.9; probe eq_err 24.6 / 22.4 vs text 59.5 / 69.4 |
| 66159 | `run_a2.sh qwen3 ctx` | `a2_66159.out` (saved as `results/a2_66159_qwen3_extctx.out`), `qwen3_extctx_*.jsonl` | COMPLETED 51 min (2026-12-02): Qwen3-8B context-only extract+rotate. Q2 HOLDS: 100.0 on every class of all four files (Qwen2.5: 87.5-98.7 on the moving classes), extraction 100 per field (context_perspective 98.7-100), 0 end-to-end errors |
| 100875 | `run_a3.sh olmo W front 1,10 1,2` | `a3_100875.out` (saved as `results/a3_100875_olmo_W_seeds.out`), `a3_olmo_labfront_w{1,10}_s{1,2}_sup+cons.json` + `_preds.jsonl` | COMPLETED 2:36:13 (2026-12-02 ~13:30): A3 seed check. S1 holds (unlabelled moving 100 in all four runs), S2 holds (template camera 61.5 / 86.1 / 92.5 at weight 1, 89.2 / 68.5 / 73.2 at weight 10: ranges overlap, the spread is seed noise), S3 holds (weight-10 relatum R% 95.1 / 88.6). Scored under "Seed check results" |
| 100876 | `run_c3_hyb.sh olmo` | `c3hyb_100876.out` (saved as `results/c3hyb_100876_olmo.out`), `c3hyb_olmo_lt.txt`, `c3hyb_olmo_num.txt`, dumps `dumps/c3hyb_olmo_*` | COMPLETED 1:34 (2026-12-02 ~13:00): Stage 2c. H1 FAILED (hyb3 ties frame: +0.14, p 0.82; readout predictions held: d_err 15.5 vs 15.2, u_err 7.5 vs 8.2), H2 holds (vnd3 between, closer to hyb3), H3 holds in substance (99.5-99.7; one pair p 0.025 at -0.11), H4 holds (hyb3 eq_dev 14.2 vs frame 14.7). Bracket vs no bracket at equal accuracy: eq_dev -0.9 (p 0.005), eq_err90 -0.013 (p 0.026) |
| 101750 | `run_c3c_feats.sh olmo` | `c3cfeats_101750.out`, `forest_c3c_*.jsonl`, `olmo_c3c_base.jsonl`, `olmo_c3c_orbit_{rel,pitch,loc,scene}_feats.npy` | COMPLETED 17 min (2026-12-02 ~13:55): Stage 2d corners rendering generated (base 2000, orbits 3643 / 3238 / 3374 / 2261, balanced bins, naive_wrong 0.35-0.40) and featurised. Z1 holds: zero-shot six-way 12.7 on the base set (chance 16.7), "Below" on every parsed item, 31% unparsed. Saved as `results/c3cfeats_101750_olmo.out` |
| 101751 | `run_c3c_heads.sh olmo` (afterok:101750) | `c3cheads_101751.out`, `c3c_olmo_lt.txt`, dumps `dumps/c3c_olmo_lt_*` | COMPLETED 41 min (2026-12-02 ~14:40): Stage 2d heads. C1 FAILED (frame 77.7, unchanged from the angle rendering), C2 FAILED (hyb3 +0.93 vs frame, p 0.14, bootstrap 2/5; acc_out -3.3), C3 holds (mlp -17.4), C4 holds for hyb3 only (eq_dev 20.7 vs 21.3, p 0.09). Bracket vs no bracket: +2.24 (p < 0.001, bootstrap 4/5), u_err 12.0 vs 18.1. Saved as `results/c3cheads_101751_olmo.out` |
| 159841 / 159842 / 159843 | `run_vnfill.sh qwen` / `qwen3` / `olmo` | `vnfill_<id>.out` (saved as `results/vnfill_159841_qwen.out`, `results/vnfill_159842_qwen3.out`) | qwen and qwen3 COMPLETED 2026-12-03 (~20 min each), scored under "Stage 1 fill results, part 1": V1 holds, V2 holds / fails (Qwen3), V3 partly, V4 holds / partly; olmo TIMEOUT after 3 h with two seeds of block 0 done (both reproduce the logged cell: 82.2 / 87.6; torch at 36 threads on 8 cores, see "Results of the 2026-12-03 GPU jobs"), saved as `results/vnfill_159843_olmo_timeout.out`, rerun as 175552 |
| 159948 | `run_c3_full.sh olmo` | `c3full_<id>.out`, `c3full_olmo_{num,lt,corners}.txt`, dumps `dumps/c3full_olmo_*` | TIMEOUT after 4 h at vnd3 seed 3 of the first (digit-token) set, same thread cause; saved as `results/c3full_159948_olmo_timeout.out`; rerun one set per job as 175553 / 175554 / 175555. Predictions F1-F3 below |
| 159949 -> 160509 | `run_a3.sh qwen B` (`HF_HOME=/tmp/arattan_hf`) | `a3_<id>.out`, `a3_qwen_{cons,supall,supall+cons}.json` + `_preds.jsonl` | COMPLETED 2026-12-03 (~1.3 h; saved as `results/a3_160509_qwen_B.out`): QB1 FAILS (supall first-person camera 25.8), QB2 FAILS (the term raises it to 34.5), QB3 holds. Scored under "Results of the 2026-12-03 GPU jobs" |
| 159950 -> 160510 | `run_a3.sh qwen W front 1,10 1,2` (`HF_HOME=/tmp/arattan_hf`) | `a3_<id>.out`, `a3_qwen_labfront_w{1,10}_s{1,2}_sup+cons.json` + `_preds.jsonl` | COMPLETED 2026-12-03 (~2.1 h; saved as `results/a3_160510_qwen_W_seeds.out`): QS1-QS3 hold; first-person camera 26.5 / 39.7 / 42.9 / 60.6. Scored under "Results of the 2026-12-03 GPU jobs" |
| 161264 / 161266 | `run_qa.sh gemma` / `run_qa.sh llama` (`HF_HOME=/tmp/arattan_hf`) | `qa_<id>.out`, `gemma_qa_*.jsonl`, `llama_qa_*.jsonl`, `*_feats.npy` | COMPLETED 2026-12-03 (saved as `results/qa_161264_gemma.out`, `results/qa_161266_llama.out`; token line "present", Gemma loaded on transformers 5.22.1): one-word zero-shot on the four QA files + orbit metrics + probes. L1 FAILS (Llama is a partial copier: invariants 68-83, rot180 / swap L/R best), GM1 holds, GM2 holds. Scored under "Results of the 2026-12-03 GPU jobs" |
| 175552 | `run_vnfill.sh olmo "1 2 3"` (threads pinned, block 0 skipped) | `vnfill_175552.out` | TIMEOUT 04:00:28 (gl3133, `threads 8`): block 1 complete, block 2 complete, block 3 seeds 0-3, i.e. 24 of 25 runs at ~10 min each; saved as `results/vnfill_175552_olmo_block1.out`. Every one of its 24 rows equals the same seed in 182140-182143 (different nodes) to the decimal |
| 175553 / 175554 / 175555 | `run_c3_full.sh olmo num` / `lt` / `corners` (threads pinned, one set per 4 h job) | `c3full_<id>.out`, `c3full_olmo_<set>.txt`, dumps `dumps/c3full_olmo_<set>` | 175553 COMPLETED 2026-12-03 ~12:20 (78 min, `threads 8`; saved as `results/c3full_175553_olmo_num.out`): digit-token set, every logged cell reproduced to the decimal, blanks filled (F1 holds on this set). 175554 COMPLETED 2026-12-03 ~13:55 (~95 min; saved as `results/c3full_175554_olmo_lt.out`): last-token set, every logged cell reproduced to the decimal (F1 holds on two of three sets). 175555 TIMEOUT 04:00:11 (gl3048, `threads 8`, ~18 min per head-seed against ~2 min in 175553 / 175554): corners set through mlp, naive, frame (5 seeds each) and vn3 seeds 0-2, no paired tests; saved as `results/c3full_175555_olmo_corners.out`. mlp and frame reproduce the Stage 2d cells to the decimal; naive 58.8 / 53.6 / 36.3 fills one blank (F2 in part). lie3, liefu3, vnd3, hyb3 and the paired tables need the resubmitted corners job (F1, F3) |
| 175552 (cont.) | | | still ~30 min per 5000-step VN run with `threads 8` (3 runs in 92 min), so the 25 runs cannot fit one 4 h job; block 2 split into 2a / 2b / 2c in `run_vnfill.sh`, and blocks "2a", "2b", "2c", "3" submitted as four more jobs (~2.5 h each). 175552 is left to finish block 1 (its block-2 part is redundant) |
| 182140 / 182141 / 182142 / 182143 | `run_vnfill.sh olmo 2a` / `2b` / `2c` / `3` | `vnfill_<id>.out` | submitted 2026-12-03 ~12:50; all four COMPLETED in 2:29 / 2:24 / 2:23 / 7:03 on gl3391 / gl3423 / gl3423 / gl3374, i.e. ~30 s per 5000-step run against ~10 min on gl3133 (175552) and ~30-50 min on gl3133 earlier in the day. Saved as `results/vnfill_18214{0,1,2,3}_olmo_{2a,2b,2c,3}.out`; OLMo VN cells filled, V1-V4 scored (part 2 below) |
| 210960 | `sbatch --exclude=gl3133,gl3048 run_c3_full.sh olmo corners` | `c3full_210960.out`, `c3full_olmo_corners.txt`, dumps `dumps/c3full_olmo_corners` | submitted 2026-12-03 ~21:00 after 175555 timed out on gl3048; landed on gl3409, 19 head-seeds in the first 18 min (~1 min a run); COMPLETED ~22:00 (saved as `results/c3full_210960_olmo_corners.out`): corners set complete, every logged cell reproduced to the decimal, lie3 75.4 / 69.3 / 24.2 filled. F1 HELD (all three sets), F3 HELD |

Disk: incomplete OLMo blobs deleted; `~/hf/hub/blobs` holds both Qwen
models (~31 GB), venv 8.9 GB, `.conda` 5.8 GB (ROB 498 env, keep).

Zero-shot rule run 65599285 done and logged above. Third model family
(Llama-3.1-8B if HF token present on the cluster, else OLMo-2-7B-Instruct)
not started; 5-seed final table waits for the number-token results.

## 9. Related work found 2026-11-04 (to read and add to references.bib)

No prior work found that (a) states FoR orientation as a continuous angle
in text or (b) trains an equivariant head on frozen LLM features.
Closest:
- Visuospatial perspective taking in multimodal LMs (arXiv 2603.23510):
  rotates the viewer continuously around a figure, finds "M-shaped"
  accuracy (good at shared/opposite viewpoints, collapse in between).
  Vision-only; predicts what our extrapolation split should show. Cite.
- SiT-Bench, "Can LLMs See Without Pixels?" (ACL Findings 2026,
  https://aclanthology.org/2026.findings-acl.90/): text-only, coordinate-aware
  descriptions, no FoR isolation. Cite as text-only spatial benchmark.
- MentalMap, "Do LLMs Build World Models From Text?" (arXiv 2605.28277):
  text-only viewpoint reasoning, multilingual, no continuous angle. Cite.
- QSTRBench (arXiv 2605.18380): qualitative spatial/temporal calculi. Optional.
- FoR-SALE (arXiv 2509.23452): FoR correction for text-to-image. Optional.
Already in references.bib: FoREST, COMFORT, SAGE, Uscidda et al., Yang et al.
viewpoint rotation, Vector Neurons, Lie Neurons.

### Equivariance error, zero-shot (2026-11-06, `equivariance.py` on `forest_c_orbit.jsonl` + `qwen_orbit.jsonl`)

Pairs from the same scene whose relatum turn is a multiple of 90 degrees
(5,850 pairs). Error = fraction where pred(y) != rotate(pred(x)).

| predictor | equivariance error |
|---|---|
| gold labels (self-check) | 0.000 |
| ignore-orientation baseline (camera answer) | 1.000 |
| Qwen2.5-7B zero-shot | 0.823 |
| expected for a left/right coin flip | 0.833 |

The coin-flip reference: of the 12 valid pairs per full orbit, 8 have a
90/270 turn (rotated bin is front/back, which the model never says, so
always inconsistent) and 4 have a 180 turn (consistent half the time).
Qwen matches that reference, i.e. its answers carry no rotation structure.

### Why left/right only? (2026-11-06, `analyze_preds.py` on the 2000-item zero-shot run)

P(answer = left) in 30-degree slices: by beta ranges 0.06-0.72, by theta
0.05-0.83, by beta_rel only 0.29-0.62 (nearly flat). The model reads both
numbers (roughly "left" when a number is in ~120-270, "right" near 0/360,
effects additive) but is almost insensitive to their difference, which is
the only quantity that determines the answer. Reads the digits, cannot
subtract, and never uses front/back. Report as a 3-curve figure.
Implication for A4: both angles are encoded in the hidden state, so a
trained readout has the information it needs.

### Head training, round 1 (2026-11-06, `train_head.py`, `head_65571217.out`)

Frozen Qwen2.5-7B last-token features (2000 x 3584), standardised with
train stats, cosine loss on the unit arrow, 2000 steps, Adam 1e-3, batch 128,
width 64 for both heads, 3 seeds. Mean over seeds; MAE in degrees.

| split | MLP MAE | MLP bin acc | VN MAE | VN bin acc | n test |
|---|---|---|---|---|---|
| random (80/20) | 12.8 | 87.7 | 18.3 | 81.7 | 400 |
| extrap (theta >= 270 held out) | ~58 | ~51 | 55.4 | 52.4 | 518 |
| objects (horse, bicycle held out) | 16.4 | 81.0 | 22.8 | 74.5 | 459 |

Reading: both heads far above the zero-shot LLM (21.5) -> the answer is
linearly-ish recoverable from hidden states the model cannot verbalise.
VN head is 5-6 points behind the MLP on random/objects and equal on
extrap: the equivariant trunk's symmetry does not transfer because the
text->vector projection is unconstrained. Next: equivariance loss on the
projected features using orbit pairs (`qwen_orbit_feats.npy`), then rerun.

### Head training, round 2: orbit augmentation + consistency losses (2026-11-06, `head_65581926.out`)

Train on the orbit set (500 scenes x 8 turns, 3900 items), test on the
base seed-0 set (no scene overlap). eq=out: cosine consistency between the
output arrow of y and the rotated arrow of x for same-scene pairs; eq=feat:
MSE between VN projected vectors of y and rotated vectors of x (VN only).
eq_weight 1.0, 2000 steps, 3 seeds, means:

| split | mlp:none | mlp:out | vn:none | vn:out | vn:feat |
|---|---|---|---|---|---|
| random acc / MAE | 90.4 / 9.8 | 91.6 / 8.9 | 85.3 / 14.2 | 88.3 / 12.2 | 84.2 / 15.4 |
| extrap acc / MAE | 57.3 / 52.1 | 55.7 / 54.1 | 52.2 / 52.8 | 51.9 / 56.2 | 58.9 / 41.4 |
| objects acc / MAE | 86.2 / 13.8 | 87.4 / 12.8 | 81.0 / 17.3 | 83.7 / 16.1 | 78.6 / 21.3 |

Findings: (1) orbit augmentation alone lifts every head (MLP random
87.7 -> 90.4, extrap 51 -> 57 vs round 1). (2) Only vn:feat moves
extrapolation MAE: 41.4 vs 52-56, seeds 40.1-42.6 vs 48-59 for the rest.
Output-level consistency (A3 analogue) does nothing for extrapolation.
(3) Partial: extrap bin accuracy within seed noise; vn:feat is worst on
random/objects (capacity cost). Next: eq_weight sweep {0.1, 1, 10}, 5 seeds
on extrap, 5000 steps for VN configs.

### Head training, round 3: weight sweep, 5 seeds, longer training (2026-11-06, `head3_65582876.out`)

Extrapolation split (train theta < 270 on orbit set, test theta >= 270 on base set), means:

| config | seeds | MAE | bin acc | per-seed MAE range |
|---|---|---|---|---|
| mlp:none | 5 | 51.0 | 57.7 | 45.9 - 58.6 |
| vn:feat, w=0.1 | 5 | 48.4 | 54.8 | 45.8 - 53.8 |
| vn:feat, w=1 (round 2) | 3 | 41.4 | 58.9 | 40.1 - 42.6 |
| vn:feat, w=10 | 5 | 42.9 | 57.7 | 38.6 - 46.3 |
| vn:none, 5000 steps | 3 | 51.2 | 54.2 | 47.7 - 56.2 |
| vn:feat, w=1, 5000 steps | 3 | 43.1 | 58.0 | 40.6 - 45.5 |

Random split, 5000 steps: vn:none 10.8 / 89.2 (MLP 2000 steps: 9.8 / 90.4),
vn:feat 13.7 / 86.2.

Findings: (1) dose-response: w=0.1 barely helps, w=1 and w=10 both give
~8-10 degrees lower extrapolation MAE than the MLP; effect saturates.
(2) Robust across 5 seeds (rough t ~ 3 for w=10 vs MLP). (3) Bin accuracy
does not move: the loss shrinks the size of errors, not their count.
Diagnose with an error histogram (fraction of errors > 90 deg). (4) The VN
head's gap to the MLP on the random split was under-training: at 5000
steps vn:none matches the MLP.

### Head training, round 4: spanning consistency pairs (2026-11-06, `head4_65585230.out`)

`--span`: consistency pairs drawn from the whole orbit file (features only,
labels never used); the label loss still sees only theta < 270. Adds 5,775
pairs that cross the 270 boundary to the 7,200 within-train pairs.
Extrapolation split, 5 seeds, means:

| config | MAE | bin acc | per-seed acc |
|---|---|---|---|
| mlp:none (round 3) | 51.0 | 57.7 | 53-61 |
| vn:feat (round 3) | 42.9 | 57.7 | 54-64 |
| vn:feat+span, w=1 | 19.9 | 80.6 | 79-83 |
| vn:out+span, w=1 | 14.8 | 85.0 | 78-88 |
| mlp:out+span, w=1 | 9.4 | 91.4 | 90-93 |
| vn:feat+span, w=10 | 25.9 | 73.2 | 54-81 (one seed diverged) |

Findings: (1) unlabeled rotated copies spanning the unseen range + a
consistency loss restore in-distribution accuracy (91.4 vs 90.4 random
split). (2) Architecture does not matter here: plain MLP + output-level
consistency is best; the equivariant head and feature-level loss are
slightly worse and less stable. (3) Semi-supervised caveat: test-range
features (not labels, not test items) are seen in training. Strict setting
numbers (round 3) stay in the table. (4) Implication for A3: consistency
on outputs over orbit pairs is the right lever; architecture-level
equivariance only helps when no unlabeled data exists (round 3, ~10 deg).

### Qwen3-8B, first attempts (2026-11-06, `qwen3_65583890.out`, `qwen3_65584900.out`)

- One-word prompt, 8 tokens, thinking off: 97.5% unparsed. Qwen3 ignores
  the one-word instruction and starts a prose explanation ("To determine
  whether the ball is to the ..."). Not a valid accuracy number.
- Free-form, 256 tokens, last-word parse: 27.4 (base) / 27.1 (orbit), but
  every inspected answer is truncated mid-reasoning, so the parsed word is
  not a conclusion. NOT a valid number; do not report.
- Raw texts show Qwen3 reasoning correctly in places (item 1: computes
  355-25=330, states the bin map correctly, heading to "right" = gold) and
  making the FoR error in others (item 2: treats the camera-frame bearing
  as if already in the horse's frame). Quotable examples for the report.
- Features from both runs are valid (last prompt token, before generation):
  `qwen3_relatum_2000_feats.npy` (2000 x 4096), `qwen3_orbit_feats.npy`.
- Next: `--cot --parse tag --max-new-tokens 1024` on the base set; answers
  without a final "Answer: <word>" line count as unparsed.

### Replication on Qwen3-8B features (2026-11-06, `headq3_65592790.out`; features 2000/3900 x 4096)

Same protocol as rounds 2 and 4, 2000 steps. Means (bin acc / MAE):

| split | mlp:none | vn:none | vn:feat | mlp:out+span | vn:out+span | vn:feat+span |
|---|---|---|---|---|---|---|
| random | 85.7 / 13.4 | 75.1 / 22.9 | 71.2 / 27.6 | - | - | - |
| extrap | 48.4 / 61.2 | 45.0 / 58.1 | 44.9 / 56.8 | 83.0 / 14.6 | 71.6 / 24.6 | 61.1 / 39.2 |
| objects | 80.7 / 18.6 | 67.1 / 31.4 | 56.9 / 44.1 | - | - | - |

Replicates on a second model: (1) heads far above zero-shot; (2) strict
extrapolation near chance for all heads; (3) unlabeled spanning pairs +
output consistency restore most of in-distribution accuracy (83.0 vs 85.7);
(4) the MLP beats both VN variants everywhere. The small strict-setting MAE
edge of vn:feat seen on Qwen2.5 (10 deg) shrinks to ~4 deg here and bin
accuracy is unchanged. Conclusion to write: symmetry is best injected via
orbit data + a consistency loss, not via an equivariant architecture; the
feature-level equivariance loss is a negative result. (VN rows are at
2000 steps; Qwen2.5 round 3 showed VN needs ~5000 steps to match the MLP in
distribution. Rerun VN at 5000 steps before finalising the table.)

### Qwen3-8B chain-of-thought (2026-11-06)

46.8 overall, every answer carries the tag. Confusion is asymmetric: gold
left 456/491 correct, right 308/513, back 162/507, front 10/489. "front"
is almost never produced; front and back items go to "left" (284, 277).
Item 0 raw text: computes 126-305 = -179 -> 181 correctly, then writes
"181 is slightly to the left of directly behind" and answers left instead
of back. The arithmetic is right; the mapping from angle to bin is wrong,
and the prompt never states the bin ranges. The `bins` prompt variant
(explicit ranges) is therefore the next baseline, and a regex check of
whether the correct beta_rel appears in the raw text separates arithmetic
accuracy from mapping accuracy (A2-style decomposition on A4 data).

### Qwen3 chain-of-thought: arithmetic vs mapping (2026-11-06, `analyze_cot.py` on `qwen3_cot_relatum_2000.jsonl`)

"Arithmetic ok" = the correct beta_rel (or beta_rel - 360) appears as a
number in the raw reasoning.

| | answer ok | answer wrong |
|---|---|---|
| arithmetic ok | 880 (44.0%) | 835 (41.8%) |
| arithmetic wrong | 56 (2.8%) | 229 (11.4%) |

85.8% of answers contain the correct relative bearing; only 46.8% end in
the correct word. The dominant failure (41.8% of all items) is mapping a
correct angle to the wrong bin, consistent with the asymmetric confusion
(front/back -> "left"). The perspective conversion itself succeeds far
more often than FoREST's discrete results would suggest for an 8B model;
the bin vocabulary is the weak link. Confirmed by the `--bins` run below.

### Qwen3 chain-of-thought + explicit bin ranges (2026-11-06, `qwen3cotbins_65596609.out`)

Same prompt plus one sentence stating the four ranges (front 315-45,
left 45-135, back 135-225, right 225-315). Overall 72.2 (from 46.8);
shift 68.5, no-shift 84.5; unparsed 0.2% (5 items).

| gold \ pred | left | right | front | back | none |
|---|---|---|---|---|---|
| left | 386 | 28 | 52 | 25 | 0 |
| right | 46 | 360 | 32 | 72 | 3 |
| front | 99 | 32 | 312 | 45 | 1 |
| back | 57 | 39 | 23 | 387 | 1 |

"front" is now produced (312/489 correct, from 10/489): the missing bin
word was a vocabulary/mapping problem, not a reasoning one. The remaining
gap to the 85.8% arithmetic ceiling (13.6 points) is mostly front -> left
(99) and right -> back (72), i.e. boundary and sign errors in the mapping
step that the ranges alone do not fix. The no-shift/shift gap (84.5 vs
68.5) reappears here: with the mapping mostly repaired, the perspective
shift becomes the visible error source again, as in FoREST.

### Qwen3 numeric answer, binned in code (2026-11-06, `qwen3num_65599284.out`)

Question reworded to "at what bearing in degrees is the box from the
truck?", answer tag `Answer: <number>`, bin assigned by the generator's
rule in code, so no word-mapping step. Accuracy 67.5 (shift 60.8,
no-shift 89.7), below the 72.2 of CoT + ranges. Angular error of the
model's own number: mean 39.5, median 0.0, 61.3% within 10 deg. Median 0
means the subtraction, when done, is exact; the mean is carried by a
minority of large, whole-frame errors (candidates: answering beta in the
camera frame, sign flip theta - beta, wrap error). The 85.8% "arithmetic
ok" from `analyze_cot.py` was therefore an overestimate: the correct
number appearing somewhere in the trace is not the number the model
commits to.

Error classes from `analyze_numeric.py` (tolerance 10 deg; first match
wins; the first version of the script had no `add` class, so its 9.1%
"other" is mostly `add`, see item 0: 305 + 126 = 431 -> 71):

| class | all | shift | no-shift | what the model did |
|---|---|---|---|---|
| exact | 61.2 | 58.7 | 69.5 | subtracted correctly |
| camera | 25.8 | 28.4 | 17.4 | reported beta unchanged (ignored the facing) |
| other (mostly add) | 9.1 | 9.1 | 9.0 | added theta + beta |
| neg/off180 | 1.9 | 2.1 | 1.5 | 180-degree camera-position confusion |
| sign | 1.3 | 1.2 | 1.7 | theta - beta |
| theta | 0.6 | 0.5 | 0.6 | reported the facing |

Reading: the arithmetic is exact when performed; the failure is the
choice of operation. One item in four never applies the facing (item 5
even computes 563 mod 360 = 203, discards it, and answers the raw 263);
one in eleven adds. The model knows the arithmetic and not the geometry
of "from X's own point of view". This is FoREST's FoR failure measured
as an operation choice on continuous angles. The `--rule` run (one
sentence stating the operation) tests whether it is a missing fact or a
missing ability: see next section.

### Qwen3 numeric + operation hint (2026-11-07, `qwen3numrule_65599285.out`)

Context gains one sentence: "in the first object's own frame, the bearing
is its camera-frame bearing minus the direction it faces; if negative add
360, if 360 or more subtract 360." Accuracy 87.7 (shift 84.5, no-shift
98.1), unparsed 0. Angular error mean 14.7, median 0.0, 85.0% within
10 deg. Error classes (`analyze_numeric.py`, with the `add` class):

| class | all | shift | no-shift |
|---|---|---|---|
| exact | 85.0 | 84.0 | 88.4 |
| camera | 11.4 | 12.4 | 8.4 |
| add | 3.4 | 3.5 | 3.2 |
| sign / other | 0.2 | | |

Reading: the operation choice was mostly a missing fact; stated once, the
model applies it on 85% of items. The residual 11.4% is a genuine
frame-identification failure: item 17 says the stated bearing "is already
given in the car's own frame of reference" and skips the subtraction,
with the rule in the context. `add` (3.4%) persists too. This is the
cleanest statement of the FoR failure in the project: not arithmetic,
not vocabulary, but deciding which frame a stated bearing lives in.

Consequence for the probe story: a well-prompted Qwen3 (87.7) is now level
with the frozen-feature heads in distribution (86-92), and unlike the
heads it extrapolates trivially (it computes). The heads' distinct claims
are therefore (a) the one-word model's hidden state already carries the
answer the model does not say (21.5 -> 90), (b) a readout does not
generalise across an unseen facing range while a symbolic step does, and
(c) unlabeled orbit consistency repairs the readout. Write it that way.

Final zero-shot ladder (same 2000 items, relatum question): Qwen2.5-7B
one-word 21.5 -> Qwen3-8B CoT 46.8 -> + ranges 72.2 -> degrees in code
67.5 -> + operation hint 87.7; probe 86-92.

Zero-shot ladder for the report (same 2000 items, relatum question):
Qwen2.5-7B one-word 21.5 -> Qwen3-8B CoT 46.8 -> Qwen3-8B CoT + ranges
72.2 -> frozen-feature probe 86-92 (random split). The prompt cannot
close the last 15-20 points; the probe reads them from the hidden state.

### Data efficiency of spanning pairs (2026-11-06, `headfrac_65595510.out`)

Extrapolation split, mlp:out, 3 seeds, bin accuracy (MAE). span-frac =
fraction of pairs touching an unlabeled (theta >= 270) item that are kept;
1.0 = ~6,250 such pairs, 0.03 = ~190.

| span-frac | Qwen2.5-7B | Qwen3-8B |
|---|---|---|
| 0 (no unlabeled; mlp:none, round 3 / Qwen3 run) | 57.7 (51) | 48.4 (61) |
| 0.03 | 82.6 (17.8) | 68.7 (29.6) |
| 0.1 | 87.9 (12.6) | 76.4 (20.7) |
| 0.3 | 90.3 (10.3) | 81.8 (16.4) |
| 1.0 (round 4 / Qwen3 run) | 91.4 (9.4) | 83.0 (14.6) |
| in-distribution reference (random split, mlp:none) | 90.4 | 85.7 |

About 190 unlabeled consistency pairs recover ~75% of the extrapolation
gap on Qwen2.5 and ~60% on Qwen3; 0.3 is within 1-4 points of the
in-distribution ceiling on both. Steep, saturating curve: figure for the
report (x = number of crossing pairs, log scale; y = bin acc; two models).

VN head at 5000 steps on Qwen3 features: random 78.0 / 20.4, objects
71.1 / 28.0. Still 8-10 points below the MLP, so unlike Qwen2.5 the gap
is not closed by longer training. Final table uses these 5000-step VN rows
for Qwen3.

### Decomposed head: two readouts + exact subtraction (2026-11-06, `headdecomp_65596782.out`)

`decomp`: plain MLP readouts for theta and beta (each a unit arrow,
supervised with the stated angles), answer = exact angle difference
(complex product). Equivariance by construction at the point where the
group acts. 2000 steps, 3 seeds, bin acc / MAE:

| split | Qwen2.5 decomp | Qwen2.5 MLP (ref) | Qwen3 decomp | Qwen3 MLP (ref) |
|---|---|---|---|---|
| random | 92.0 / 8.3 | 90.4 / 9.8 | 86.8 / 13.2 | 85.7 / 13.4 |
| objects | 89.0 / 12.0 | 86.2 / 13.8 | 84.3 / 17.1 | 80.7 / 18.6 |
| extrap, strict | 49.6 / 59.3 | 57.7 / 51.0 | 44.2 / 59.2 | 48.4 / 61.2 |
| extrap + span (out) | 91.3 / 10.3 | 91.4 / 9.4 | 85.1 / 14.1 | 83.0 / 14.6 |

Findings: (1) exact subtraction is the best head in distribution and on
held-out objects on both models (+1.6 to +3.6 points over the MLP): the
right-place architecture does help where the readouts are in range.
(2) It does NOT extrapolate: strict extrap is at the MLP level or below.
Since beta is always in range on this split, the failure must be the theta
readout on unseen theta >= 270, i.e. the LLM's representation of an angle
it has not seen in this role is not on the 360-degree circle. Consistent
with number features being periodic at 10/100, not 360 (Kantamneni &
Tegmark 2025, "Language models use trigonometry to do addition"; verify
and cite). (3) With spanning pairs it matches the MLP's recovery.
To isolate (2): report the theta and beta readout MAEs separately on the
extrap test set (beta should be ~10 deg, theta ~60).

### Decomp readouts separately (2026-11-06, `headdecomp2_65596989.out`)

MAE of the theta and beta readouts on the test set, 3-seed means:

| split | Qwen2.5 theta / beta | Qwen3 theta / beta |
|---|---|---|
| random | 5.1 / 6.9 | 8.0 / 10.6 |
| extrap (test theta >= 270) | 45.9 / 48.7 | 59.4 / 30.3 |

Prediction was theta fails, beta stays ~10. Wrong: on Qwen2.5 BOTH
readouts fail equally, although beta is fully in range. So the last-token
hidden state does not factorise into separate theta and beta subspaces: it
is a joint representation, and an unseen theta range moves the whole state
out of the region the readouts were fit on. On Qwen3 the beta readout
degrades less (30 vs 10) and theta more (59 vs 8), i.e. partial
factorisation. This explains why unlabeled spanning pairs work: they show
the readouts the geometry of that region relative to known ones.
The number-period hypothesis is therefore not tested by this run; testing
it needs features taken at the theta number token's position rather than
the last token (one-line change in forest_c_llm.py; optional follow-up).

## 10. A1: orbit equivariance on FoREST proper (started 2026-11-17)

Scope (proposal A1, taken over by the user after Stage 2b closed the Lie
line): build the orbits of FoREST itself, define the equivariance-error
metric on them, read which element of D4 a model applies for each
relatum orientation, and probe the hidden state of an open model for the
answer and its movement along the orbit. Code: `forest_orbits.py`
(stdlib only, run with `python -I`, since it reads the cloned FoREST
files), `forest_qa_llm.py` (zero-shot runner, paper's own QA instruction
folded into the user turn, greedy, 8 tokens, paper's `find_answer`
parser), `probe_qa.py` (linear probes on last-token features, held out
by scene), `run_qa.sh olmo|qwen` (one GPU job: smoke, four QA files,
metrics, probes).

### The orbits and the gold action (verified on every item, 2026-11-17)

Every FoREST scene with an oriented relatum appears four times (relatum
facing the camera / left / away / right), same spatial expression and
question, only the orientation sentence changes: C-split 2096 orbits
(8384 items) in each perspective file, A-split 920 orbits (3680 items);
the camera-perspective files add 728 (C) and 608 (A) singleton scenes
without orientation. Orbits are complete everywhere (no orbit of size
2 or 3).

Finding, from the gold tables and confirmed by `--selfcheck` on all
50,304 C-split and 44,160 A-split ordered orbit pairs (0 violations):
the conversion from a camera-relative word to the relatum's frame is a
REFLECTION for every orientation, not a rotation. Facing the camera
swaps left/right only (the locatum "in front of B" for the camera is on
B's camera side, which is B's own front), facing away swaps front/back
only, facing left maps front<->left and back<->right, facing right
front<->right and back<->left. The reason is a convention, not
geometry: the camera-relative frame ("in front of" = nearer the camera)
is the mirror image of an intrinsic frame facing the camera. The
transport along an orbit, M[d2] M[d]^-1, is a product of two
reflections and therefore a rotation, so the orbit is a C4 orbit as the
proposal said, while each individual perspective change is a mirror.
This is exactly the "rotation vs mirror convention" question of the
proposal, now with a concrete test: a model that applies the rotation of
the same angle instead of M[d] gets the 180-degree case (facing the
camera) wrong on front/back and the 90-degree cases wrong on two of four
words.

Which answers move: relatum question + relative context and camera
question + intrinsic context rotate (gold(d2) = T[d, d2] gold(d)); the
other two combinations are invariant along the orbit. The A-split has
both readings; candidate_answer is ordered [converting reading, copying
reading], i.e. [relative, intrinsic] in the relatum file but [intrinsic,
relative] in the camera file (found by the self-check on the cluster,
job 66283019 failed on this assertion after 1 s, no GPU time lost:
slot 0 rotates along every orbit in both files, slot 1 is invariant).
Metrics are reported per reading and for "either"; R% / I% use the
right slot per file.

### Metrics (fixed before the run)

acc as in FoREST (A-split: either candidate; R% / I% bias on items
where the readings differ). eq_err: fraction of ordered orbit pairs with
pred(d2) != A pred(d), A the transport or the identity as above,
independent of correctness, split into 90-degree and 180-degree pairs.
orbit_consistent: orbits whose four predictions fit one hypothesis. D4
fit: per orientation, the empirical relation -> prediction map against
the eight elements of D4 (best element, correct element, identity).
Baselines (printed by the self-check): "copy the stated relation" has
acc 25 / eq_err 100 on rotating classes and 100 / 0 on invariant ones,
62.5 overall on the C-split relatum file; a constant answer has acc 25
and eq_err 100 on rotating classes. Probe: multinomial logistic
regression on the last-token feature, scenes with number % 5 == 0 held
out (test orbits complete and unseen), targets answer / relation /
orientation, 5 seeds; the answer probe's predictions are scored with the
same orbit metrics as the text answers on the same test items.

Local checks 2026-11-17: gold self-check 0 violations on all four
files; a synthetic predictor (copy the relation, swap L/R when facing
the camera, 5% noise, 2% unparsed) is read back exactly (D4 fit: swap
L/R at front, identity elsewhere; eq_err 30 on rotating classes, 90 on
invariant ones where the swap breaks invariance); `probe_qa.py` run
end to end with a torch-free stand-in probe on one-hot features (probe
acc 97.9, eq_err 4.1 vs text 49.9).

### Predictions for OLMo-2-7B-Instruct zero-shot (written before job A1a)

1. Camera question + relative context (copy task): acc >= 90, eq_err
   < 10. Relatum question + intrinsic context (also a copy task): the
   same.
2. Relatum question + relative context: acc 35-50 (the paper's 70B
   models reach 50-60; OLMo-2 was at chance on FoREST-C numbers, but
   FoREST's orientation is a word). eq_err 55-80 on these classes. D4
   fit: identity is the best element at left / right / back (agreement
   > 60); at front, partial swap L/R (the "facing me" case is the one
   models know from text), so the 180-degree pairs show less error than
   the 90-degree pairs on the front-involving pairs. Camera question +
   intrinsic context: the same pattern, 5-10 points worse.
3. A-split bias: the paper reads a relative-assumption bias (R%) off
   the camera file. Prediction: OLMo's bias flips with the file, I% > 65
   on the relatum file and R% > 65 on the camera file, because copying
   the stated relation is scored as the intrinsic reading in one file
   and as the relative reading in the other. If this holds, the bias
   is partly a copying artefact, which is a point for the report.
4. Probes (C-split, last token): orientation and relation probes
   > 98; answer probe > 85 on the rotating classes; probe eq_err < 20
   where the text's is > 55. If the probe is also at the copy baseline,
   the orientation is not integrated anywhere in the last token and the
   Stage 1 "latent geometry" story does not carry to word-level
   orientation; that would be the surprising outcome.
5. Unparsed < 3% (8 tokens, "Answer: word." format).

### A1 results, OLMo-2-7B-Instruct zero-shot (2026-11-17, job 66284489, `results/qa_66284489_olmo.out`)

Job: 26 min on one spgpu GPU for the four files (8384 + 9112 + 3680 +
4288 = 25,464 prompts, 0 unparsed), features for the two C-split files,
metrics and probes. Self-check 0 violations on all four files on the
cluster copy of the data.

**C-split, zero-shot text answers** (paper prompt, greedy, 8 tokens):

| file | class | n | acc | eq_err (90 / 180 / all) | orbits consistent |
|---|---|---|---|---|---|
| relatum | external intrinsic (invariant) | 3680 | 97.1 | 4.1 / 3.0 / 3.7 | 93.7 |
| relatum | external relative (moves) | 3680 | 25.4 | 97.9 / 98.8 / 98.2 | 0.0 |
| relatum | internal intrinsic (invariant) | 512 | 100.0 | 0 / 0 / 0 | 100.0 |
| relatum | internal relative (moves) | 512 | 25.0 | 100 / 100 / 100 | 0.0 |
| relatum | all | 8384 | 61.4 (copy baseline 62.5) | | |
| camera | external intrinsic (moves) | 3680 | 25.4 | 98.4 / 99.6 / 98.8 | 0.0 |
| camera | external relative (invariant) | 4288 | 98.6 | 2.3 / 1.4 / 2.0 | 96.6 |
| camera | internal intrinsic (moves) | 512 | 25.0 | 100 / 100 / 100 | 0.0 |
| camera | internal relative (invariant) | 632 | 100.0 | 0 / 0 / 0 | 100.0 |
| camera | all | 9112 | 65.0 (copy baseline 65.5) | | |

D4 fit: the identity is the best element for every class at every
orientation (agreement 93.8-100). The correct reflection agrees 47.9-
50.2 at the front / back orientations, where it coincides with the
identity on two of the four words, and 0-2.7 at left / right. There is
no partial left/right swap when the relatum faces the camera (identity
97.6-99.1 there). OLMo-2-7B zero-shot is, to within 1-4 points, the
"copy the stated relation" predictor: the orientation sentence has no
effect on the answer, accuracy on a class equals the fraction of items
on which copying happens to be right (100 or 25), and the overall
numbers 61.4 / 65.0 are the copy baselines 62.5 / 65.5 minus noise.
The equivariance error reads this cleanly without reference to
correctness: 98-100 on the classes whose answer must move along the
orbit, 0-4 on those whose answer must not.

Where OLMo departs from copying (1.6-3.8% of the items per file),
the mechanism is lexical, checked on the prediction files
(`results/olmo_qa_*.jsonl`): 86-99% of the departures are items whose
relation is "back", and among those, every single departure is an item
whose context says "behind" (C-split: 207 / 207 departures on the
relatum file and 148 / 148 on the camera file come from the 470 / 470
"behind" items; the 578 / 687 items phrased "back of" / "at the back
of" have 0 departures). "Behind" is the one relation whose candidate
word is not a substring of the context. Without a word to copy the
answer drifts to another direction word in the text, mostly the facing
word: 35.3% of "behind" items depart when the relatum faces left or
right (where the context contains "left" / "right"), 8.7% when it faces
toward / away (no direction word in the orientation sentence), and the
drifted answer equals the facing word in 127 of 166 side-orientation
cases on the relatum file. So the zero-shot answer is a copy of a
direction word found in the context, preferring the one that names the
asked relation; the orientation sentence enters only as a source of
words. This is the "lexical shortcut" reading of the paper's FoR
results made explicit, and it predicts that a paraphrase of the
relation that avoids the candidate words would break the copy.

**A-split**: acc 98.7 (camera) and 97.0 (relatum), because copying is
always one of the two admissible readings. The FoREST bias statistic
flips with the file: R% 98.4 / 99.4 (Car / Cow) and I% 1.6 / 0.6 on the
camera file; R% 0.3 / 1.2 and I% 99.7 / 98.8 on the relatum file.
Prediction 3 confirmed: for a model that copies, R% / I% measures which
reading equals copying in the file at hand, not a frame preference.
Orbit consistency under "either" reading 90.7-96.0, eq_err 1.4-3.3.

**Probes** (linear, last-token feature, test = scenes with number % 5
== 0, 1628 / 1786 test items; the problem is convex and the probe
starts at zero, so the five seeds are identical and the SD is 0):

| file | relation probe | orientation probe | answer probe all | answer probe, moving classes | answer probe, invariant classes |
|---|---|---|---|---|---|
| relatum | 99.9 | 99.8 | 80.2 | ext rel 65.4, int rel 55.0 | ext intr 96.4, int intr 93.8 |
| camera | 99.7 | 99.9 | 84.5 | ext intr 72.4, int intr 64.6 | ext rel 96.3, int rel 89.5 |

Probe equivariance error on the moving classes 54.0 / 67.3 (relatum
file) and 44.4 / 59.7 (camera file) against 98-100 for the text; over
all test pairs 31.5 vs 50.9 and 27.4 vs 49.7. Probe D4 fit on the
moving classes: the correct reflection is the best element at the back
/ left / right orientations (agreement 62-81) and the identity is best
at front (73.0, correct swap L/R at 60-67). So the last-token state
holds both ingredients linearly (relation and orientation at ~100) and
their composition only in part: a linear readout gets 55-72 on the
classes that need the composition, far above the 25 of copying and far
below the ~100 of the ingredients. The FoREST-C Stage 1 finding (the
hidden state knows the geometry, the answer ignores it) carries over in
direction but not in strength: with a number-valued orientation and a
number-token feature the probe was at 99.9; with a word-valued
orientation and the last token it is at 55-72. (A nonlinear probe would
trivially compose two ~100 ingredients and would say nothing about the
model, so the linear probe is the right instrument here.)

**Predictions scored.** (1) Copy tasks acc >= 90, eq_err < 10: correct
(97-100 / 0-4). (2) Moving classes acc 35-50: wrong, 25.4 (worse than
predicted: pure copy). eq_err 55-80: wrong, 98 (worse). Identity best
at left / right / back: correct. Partial swap L/R at front: wrong,
none. Camera + intrinsic 5-10 points worse than relatum + relative:
wrong, identical (25.4 / 25.4). (3) Bias flips with the file, I% > 65
relatum / R% > 65 camera: correct, 99 / 99. (4) Relation and
orientation probes > 98: correct. Answer probe > 85 on moving classes:
wrong, 55-72. Probe eq_err < 20: wrong, 44-67; "far below the text's"
holds. (5) Unparsed < 3%: correct, 0.

**Report story for A1.** The orbit metric says in one number per class
what accuracy hides: OLMo-2-7B never moves its answer with the
relatum's orientation (eq_err 98-100 where it must, 0-4 where it must
not), so its 61-65 on FoREST is the copy baseline and its R%/I% bias is
an artefact of the file. The D4 fit names the element it applies: the
identity, everywhere. The probe says the ingredients are there and the
composition is half there, so the failure is between representation
and answer, as in Stage 1. Open: the same run on a second model
(Qwen2.5-7B, weights need re-downloading) and on the paper's CoT
prompt, where the 70B models of the paper do move; The "behind" check is done (above).


### A1 follow-ups: CoT prompt and a second model (plan, written 2026-11-17 before the jobs)

Two "other approaches" to the same four FoREST QA files, scored with
the same orbit metrics (`forest_orbits.py`), so that the copy result
is compared with the paper's own remedy (chain of thought) and checked
on a second 7B model.

**Code.** `forest_qa_llm.py` gained `--prompt qa|cot` (the paper's
`QA_prompt_COT` instruction, verbatim; "Explanation: ... Answer: x";
the parser takes the LAST "Answer:" because the explanation may itself
contain the word, otherwise it is the paper's `find_answer`) and
`--shots 0|4` (the paper's four examples, `QA_few_shot` for qa and
`QA_COT_ex` for cot, as user/assistant turns before the query; FoREST's
own open-source runner passes the plain `QA_few_shot` to the CoT
setting, we use the CoT examples). It also prints the mean number of
generated tokens. `run_qa.sh olmo|qwen [qa|cot] [0|4]`: cot mode uses
200 new tokens, batch 32, no features and no probes (the probe story
is from the one-word run; the last-prompt-token state under the CoT
instruction is a different object). Output prefixes `olmo_cot`,
`qwen_qa`. Smoke prints the first four raw outputs so a truncated or
unparsable explanation shows up before the full run.

**Jobs.** `run_qa.sh olmo cot` (OLMo-2-7B-Instruct, zero-shot CoT) and
`run_qa.sh qwen qa` (Qwen2.5-7B-Instruct, one-word, with features and
probes; weights ~15 GB re-download). Each 4 h wall; the account allows
one GPU at a time so they run one after the other.

**Predictions, OLMo-2 zero-shot CoT** (the paper's 70B models move
their answers under CoT; the 8B-class models in the paper gain little
and over-convert):
1. Unparsed 1-10% (truncated or missing "Answer:"), mean generated
   tokens 60-150.
2. Accuracy on the moving classes rises from 25.4 to 35-55; accuracy
   on the invariant classes falls from 97-100 to 80-95 (spurious
   conversions, where the explanation "applies" the orientation to a
   relation that does not need it).
3. eq_err on the moving classes falls from 98 to 60-90 and on the
   invariant classes rises from 0-4 to 10-30. The D4 best element is
   still the identity at most orientations but its agreement drops
   below 80; at "facing toward the camera" swap L/R appears as best or
   close second on at least one moving class.
4. A-split R%/I% leaves the 99/1 corner: the copying reading is chosen
   on 60-85% of items in both files, so the two files no longer give
   mirror-image biases.
5. Departures from copying are no longer confined to "behind" items
   (the CoT explanation moves "left/right/front" items too).

**Predictions, Qwen2.5-7B one-word** (replication of the copy result):
6. D4 identity is the best element at every orientation with agreement
   >= 85; moving-class accuracy 25-40; moving-class eq_err >= 80;
   invariant-class accuracy >= 90; unparsed < 3%.
7. A-split bias flips with the file as for OLMo (R% >= 85 camera, I% >=
   85 relatum).
8. Probes: relation and orientation >= 98; answer probe on the moving
   classes 50-80, below the ingredients.

If 2-3 hold, the report gains a paragraph: CoT buys partial movement at
the price of spurious movement, and the orbit metric separates the two
where accuracy averages them. If 6-8 hold, the copy result is a
property of 7B instruction-tuned models on this prompt, not of OLMo.

### A1 follow-up results (2026-11-17, jobs 66313163 `results/qa_66313163_olmo_cot.out` and 66313446 `results/qa_66313446_qwen.out`)

Both runs parsed cleanly: CoT 6 unparsed of 25,464 with 35-39
generated tokens on average (prediction 1 wrong in the safe direction:
the explanations are two sentences, not paragraphs); Qwen 0 unparsed.

**OLMo-2-7B zero-shot CoT (paper's `QA_prompt_COT`).** Accuracy by
class, one-word -> CoT:

| file | moving classes | invariant classes | all |
|---|---|---|---|
| C relatum | ext rel 25.4 -> 31.5, int rel 25.4 -> 29.7 | ext intr 97.0 -> 73.5, int intr 100 -> 85.9 | 61.4 -> 53.1 |
| C camera | ext intr 25.4 -> 30.4, int intr 25.4 -> 27.5 | ext rel 97.0 -> 81.2, int rel 100 -> 89.4 | 65.0 -> 58.2 |
| A relatum | Car 97 -> 78.7, Cow 97 -> 68.1 (either reading) | | 97.0 -> 69.6 |
| A camera | Car 99 -> 87.9, Cow 99 -> 80.2 (either reading) | | 98.7 -> 82.8 |

eq_err on the moving classes falls from 98-100 to 77.3 / 82.6
(relatum) and 86.9 / 94.0 (camera); on the invariant classes it rises
from 0-4 to 40.7 / 24.9 and 33.2 / 23.6. On the A-split the "either"
equivariance error, which is 0 for any consistent reading, is 20-39,
and only 11-47% of orbits are consistent under either reading, so CoT
answers are often neither the intrinsic nor the relative reading of the
orbit. The D4 fit keeps the identity as the best element at 29 of 32
(class, orientation) cells, with agreement falling from 94-100 to
37-96; the three exceptions are all swap L/R (relatum ext rel at back
and left, A-relatum Cow at left), not the gold element. Agreement with
the gold element on the moving classes is 35-56 at front / back and
10-22 at left / right. Copying alone agrees with the gold reflection at
front / back on exactly the 50% of items whose relation word is fixed
by that reflection (front / back at front, left / right at back), so
CoT's 35-46 at back is BELOW the copy freebie and its 55-56 at front is
level with it; only at the side orientations, where copying scores 0,
does CoT gain 10-22 points. The movement CoT buys is therefore mostly
movement in the wrong direction: the explanation "applies" the facing
word to the relation by association (smoke item FRCLTEXT000000_left:
"the box would appear to be to the right because the car is facing
left"), which lands on the right word in about one case in five.
Scoring the predictions: (2) moving classes 35-55: wrong, 27.5-31.5;
invariant 80-95: half right (73.5 / 81.2 / 85.9 / 89.4). (3) moving
eq_err 60-90: right for three of four classes (int intr 94.0);
invariant 10-30: right for three of four (ext intr 40.7); identity
still best with agreement < 80 at most cells: right; swap L/R at
front as best or close second: right (relatum ext rel front: identity
58.8, swap L/R 56.1; camera ext intr front: 89.7 / 55.1 so not there).
(4) copying reading on 60-85%: camera 85.5-90.4 (just above), relatum
67.7-84.1 (right); the mirror-image bias of the two files survives in
weakened form (R% 90 / 86 camera, I% 84 / 68 relatum). (5) departures
no longer confined to "behind": right, the count tables show front /
left / right items moving at every orientation (verified on the jsonl
below).

**Qwen2.5-7B-Instruct one-word (replication).** C-split acc 60.9 /
62.9 (copy baselines 62.5 / 65.5; OLMo 61.4 / 65.0). Moving classes
27.4 / 27.5 (relatum) and 29.6 / 30.7 (camera), eq_err 82.1 / 93.6 and
86.9 / 92.2; invariant classes 94.1 / 97.1 and 90.6 / 95.1 with eq_err
10.8 / 5.6 and 18.1 / 6.0 (OLMo 0-4): Qwen is a noisier copier. The
identity is the best D4 element at 15 of 16 C-split moving cells and
at every invariant cell (agreement 85-100 invariant, 53-94 moving); the
exception is relatum ext rel at back, where swap F/B edges the identity
56.0 vs 53.2 because "front" items with the relatum facing away are
answered "back" 171 / 230 times (the correct conversion) while "back"
items go to "front" only 72 / 230 times (copying 158). The orientation
sentence at that cell is "facing away from the camera / me / the
observer", which contains no direction word, so this is an "away ->
behind" association applied in one direction, not a copy of a word in
the text and not the inverse-closed reflection either. A-split: acc
93.0 / 94.6, R% 97.3 / 95.9 on the camera file and I% 91.9 / 87.2 on
the relatum file, the same flip as OLMo. Predictions: (6) identity best
everywhere: right at 31 / 32 cells; agreement >= 85: wrong on the
moving classes (53-94), right on the invariant ones; moving acc 25-40,
eq_err >= 80, invariant acc >= 90, unparsed < 3: all right. (7) right.
(8) relation / orientation probes 99.7-99.9: right. Answer probe on
the moving classes 72.0-87.4 (relatum ext rel 80.6, int rel 72.0;
camera ext intr 87.4, int intr 85.4): ABOVE the predicted 50-80 on
three of four, and above OLMo's 55-72 everywhere. Probe eq_err on the
moving classes 34.6 / 47.3 (relatum) and 23.1 / 26.4 (camera) vs text
82-94; over all test pairs text 46.0 / 53.0 vs probe 20.3 / 13.8. The
probe's D4 fit picks the correct reflection at back / left / right
with agreement 80-96 and at front (camera) 82.8; the identity wins only
at relatum front (75.3 vs swap L/R 69.7).

**What the two runs add to the A1 story.** (i) The copy result is a
property of 7B instruction-tuned models on FoREST's one-word prompt,
not of OLMo: Qwen2.5 copies with more noise and one asymmetric
association. (ii) Chain of thought, the paper's remedy, does not fix it
at 7B: it moves answers but mostly not along the gold action, so the
moving classes gain 2-6 points while the invariant classes lose 10-25
and total accuracy drops 7-28 points. The orbit metric shows this
directly (moving-class eq_err 77-94 AND invariant-class eq_err 24-41,
A-split "either" consistency 11-47%), where accuracy only shows a drop.
(iii) The representation-answer gap is larger on Qwen: a linear probe
on its last-token state applies the conversion at 72-87 (eq_err 14-20
overall) while its text sits at the copy baseline (eq_err 46-53).
Report: one paragraph each; the CoT paragraph is the strongest
argument for the orbit metric because accuracy alone would read as
"CoT hurts" while the metric says "CoT moves the answer, but not by the
group action".

**Verified on the prediction files (2026-11-17).** OLMo CoT departs
from copying on 38.6% (relatum) / 18.9% (camera) of C-split items,
spread over every relation phrase (31-50% relatum, 15-30% camera; the
one-word run: 22 / 15% for "behind", 0-1% for everything else), so
prediction 5 holds. The departures concentrate at the side
orientations (relatum 53.5 / 45.7% at left / right vs 29.1 / 26.0% at
back / front; camera 33.6 / 29.6 vs 7.6 / 8.9), and the departed answer
at a side orientation is the OPPOSITE side word 63-66% of the time and
the facing word 27-32%: "facing left" makes the explanation answer
"right" whatever the relation, which is the swap-L/R signature the D4
fit picked up and is the gold conversion for exactly one of the four
relations. Qwen one-word departs on 19.0 / 14.3% of items, mostly
"front" (40 / 26%) and "left" (18 / 17%) items, "behind" only 6%: its
noise is not the missing-word effect that drives OLMo's. At "facing
away" Qwen answers "back" to 255 / 524 (relatum) and 170 / 524 (camera)
"front" items but "front" to only 74 / 524 and 73 / 524 "back" items,
confirming the one-way association. Files: `results/olmo_cot_*.jsonl`,
`results/qwen_qa_*.jsonl`, `results/qa_66313163_olmo_cot.out`,
`results/qa_66313446_qwen.out`.

## 11. A2: extraction-then-rotate and the prompting ladder (taken over 2026-11-17 at the team's request)

Proposal A2 (Member 2's slot, reassigned to us): split the FoREST task
into *extraction* of the scene by the LLM and *rotation* by a
deterministic module that is equivariant by construction, so that
end-to-end accuracy vs extract+rotate accuracy says whether the failure
is in reading the scene or in rotating it (RQ2); plus the prompting
ladder (zero-shot, few-shot, CoT, SG) on more models. A1 already
answers RQ2 indirectly for the 7B models (relation and orientation
linearly recoverable at 99.7-99.9, text copies the relation word); A2
answers it with the model's own words.

**Code** (`forest_extract_llm.py`, `score_extract.py`, `run_a2.sh`).
The extraction prompt asks for six fields, one per line: locatum,
relatum, relation (the direction word as stated, without converting),
context_perspective (camera | relatum), relatum_facing (toward | away |
left | right | none), question_perspective (camera | relatum); two
fixed examples (FoREST's own few-shot contexts, not test items), greedy,
60 new tokens. The rotator is `forest_orbits.M`, the verified gold
action: copy when the two perspectives agree, apply the reflection
M[facing] when they differ (M[d] is an involution, so relatum -> camera
and camera -> relatum are the same map). The question perspective fed
to the rotator is the file's (the LLM's own field is scored, not used),
so the rotator's output depends on exactly three extracted fields:
relation, context_perspective, relatum_facing. Local check: the gold
fields of all 25,464 items pushed through the parser and rotator give
25,464 / 25,464 correct answers (relative reading on the A-split).
`score_extract.py` scores each field against the dataset (obj1, obj2,
relation, label -> frame, obj2_dir, file), prints extract+rotate vs
end-to-end accuracy per class, and attributes every extract+rotate
error to the field(s) that were wrong. `forest_orbits.py --preds` then
scores the rotated answers with the orbit metrics.

**Jobs.** `run_a2.sh olmo|qwen|qwen3|llama|gemma` (GPU, 3 h; smoke, four
files, scorer, orbit metrics). Ladder: `run_qa.sh qwen cot`, `run_qa.sh
olmo|qwen qa 4`, `run_qa.sh olmo|qwen cot 4`. Extra models need weights
(Qwen3-8B 16 GB, Llama-3.1-8B 16 GB, Gemma-3-12B 24 GB) and home is at
78 / 80 GiB after the Qwen2.5 download, so they wait on scratch space
(HF_HOME on the class scratch) or on deleting weights between jobs.
Gemini (proposal: Flash / Pro, thinking on / off) only on a stratified
1,000-item subset through the free tier, if a key is available.

**Predictions (written before the jobs).** For OLMo-2-7B and
Qwen2.5-7B on the C-split:
1. Extraction per field: locatum and relatum >= 97, relation >= 95,
   question_perspective >= 90, relatum_facing >= 90, context_perspective
   >= 80 (the hardest: "relative to observer" vs "from the bus's
   perspective" vs no phrase at all for the internal items).
2. Extract+rotate accuracy >= 70 on the moving classes (end to end:
   25-31) and >= 85 on the invariant classes; overall >= 80. The gap on
   the moving classes is >= 40 points: the model can read the scene it
   cannot rotate (RQ2 answer: rotation).
3. >= 60% of the extract+rotate errors attribute to context_perspective
   or relatum_facing, < 15% to relation.
4. Orbit metrics of extract+rotate: moving-class eq_err <= 30 and
   invariant-class eq_err <= 15 (field errors are item-local, so most
   pairs still transport correctly); the D4 best element on the moving
   classes is the gold reflection at every orientation.
5. A-split: with no perspective phrase in the context the extraction
   picks context_perspective = camera (relative) on >= 60% of items for
   both models; extract+rotate accuracy >= 90 under the either rule.
Ladder: 4-shot one-word stays a copier (moving classes <= 35); 4-shot
CoT improves on 0-shot CoT by <= 10 points on the moving classes and
still loses on the invariant ones; Qwen CoT behaves like OLMo CoT
(moving 27-35, invariant down 10-25).

### A2 results, OLMo-2-7B-Instruct (2026-11-17, job 66338206, `results/a2_66338206_olmo_ext.out`)

Smoke (32 items) parsed cleanly: the model writes the six lines in the
asked format ("context_perspective: observer" / "question_perspective:
car" normalised by the parser), mean 33 generated tokens. Unparsed
("no relation", the relation line holds no direction word): 99 / 96 /
3 / 0 on the four files (C relatum / C camera / A relatum / A camera).

**Per-field extraction accuracy** (gold: obj1, obj2, relation, frame
of the label, obj2_dir, file):

| file | locatum | relatum | relation | context_persp. | relatum_facing | question_persp. |
|---|---|---|---|---|---|---|
| C relatum | 100 | 100 | 98.1 | 94.5 | 95.1 | 84.2 |
| C camera | 100 | 100 | 98.9 | **58.2** | 93.7 | 100 |
| A relatum | 100 | 100 | 98.7 | (ambiguous) | 96.5 | 79.5 |
| A camera | 100 | 100 | 99.2 | 100 (488 singletons) | 94.1 | 100 |

A-split context_perspective choice: camera 3800 / 3800 on the camera
file; relatum 2566 vs camera 1114 on the relatum file.

**Extract+rotate vs end-to-end one-word text, C-split** (same model):

| file | class | n | extract+rotate | end-to-end | eq_err e+r (text) | D4 best e+r |
|---|---|---|---|---|---|---|
| relatum | external relative (moving) | 3680 | **95.9** | 25.4 | 6.9 (98) | gold reflection, all 4 orientations (94.6-98.2) |
| relatum | internal relative (moving) | 512 | **81.8** | 25.0 | 15.2 (98) | gold reflection, all 4 (81.7-98.2) |
| relatum | external intrinsic | 3680 | 93.5 | 97.1 | 12.2 (2) | identity (88.2-98.7) |
| relatum | internal intrinsic | 512 | 84.6 | 100 | 16.7 (0) | identity (87.5-95.0) |
| relatum | all | 8384 | **93.3** | 61.4 | | |
| camera | external intrinsic (moving) | 3680 | **30.5** | 25.4 | 95.4 (98) | identity (89.9-97.0) |
| camera | internal intrinsic (moving) | 512 | **32.0** | 25.0 | 90.8 (98) | identity (86.4-92.6) |
| camera | external relative | 4288 | 99.7 | 98.6 | 0.2 (0) | identity |
| camera | internal relative | 632 | 92.9 | 100 | 0.0 (0) | identity |
| camera | all | 9112 | **67.5** | 65.0 | | |

Orbit consistency of extract+rotate on the relatum file: 87.9 / 73.5%
of the moving-class orbits, 78.5 / 72.4% of the invariant ones (text:
0 / 100). A-split: camera file acc 99.3, R% 99.9-100, eq_err either
0-1.3; relatum file acc 99.1, I% 71.4 (Car) / 64.6 (Cow), eq_err either
20.3 / 23.9, orbits consistent 39 / 29% (the end-to-end bias flip, R on
the camera file and I on the relatum file, survives in the extraction).

**Error attribution** (which extracted field was wrong on the items the
rotator got wrong). Relatum file, 562 errors: context_perspective (+
question_perspective) 346, relation alone 91, relatum_facing alone 60,
mixed 65; any-relation 151 (26.9%), context_perspective or
relatum_facing involved 468 (83%). Camera file, 2965 errors:
context_perspective alone 2662, context_perspective + relatum_facing
198, any-relation 102 (3.4%); context_perspective involved 2898 (97.7%).
Rotator notes on the camera file: 8634 copied as "same frame", only 370
converted, although 4192 items (external + internal intrinsic) needed a
conversion.

**Scored predictions (section 11, written before the job).**
1. Fields: locatum, relatum, relation, relatum_facing as predicted
   (>= 97 / >= 95 / >= 90). question_perspective >= 90 holds on the
   camera files (100) and FAILS on the relatum files (84.2, 79.5): the
   model writes "camera" for a fifth of the relatum questions.
   context_perspective >= 80 holds on the relatum file (94.5) and FAILS
   on the camera file (58.2). HALF.
2. Moving classes >= 70 and gap >= 40 points: HOLDS on the relatum file
   (81.8 / 95.9, gaps 57 / 70), FAILS on the camera file (30.5 / 32.0,
   gaps 5-7). Invariant >= 85: 93.5 / 99.7 / 92.9 yes, internal intrinsic
   relatum 84.6 just under. Overall >= 80: 93.3 yes, 67.5 no. HALF.
3. >= 60% of errors to context_perspective or relatum_facing: 83% and
   97.7%, HOLDS. < 15% to relation: 3.4% on the camera file HOLDS, 26.9%
   (16.2% relation alone) on the relatum file FAILS; the 99 unparsed
   relation lines are most of it. MOSTLY.
4. Moving eq_err <= 30 and gold reflection at every orientation: HOLDS
   on the relatum file (6.9 / 15.2, 8 / 8 cells), FAILS on the camera
   file (95.4 / 90.8, identity at 8 / 8). Invariant eq_err <= 15: 12.2 /
   0.2 / 0.0 yes, internal intrinsic relatum 16.7 just over. HALF.
5. A-split camera chosen on >= 60%: camera file 100% HOLDS, relatum file
   30% FAILS (the model picks the question's frame). Accuracy >= 90
   under either: 99.1 / 99.3 HOLDS. HALF.

**What it says.** The rotator with the model's own fields does exactly
what A1 predicted on the relatum-question file: the same frozen model
whose text answers copy the relation word (eq_err 98) becomes
equivariant once the rotation is taken out of its hands (eq_err 7-15,
gold reflection at every orientation, 61.4 -> 93.3). So the model can
read the scene it cannot rotate; RQ2's answer is "rotation", for that
file. The camera-question file shows the limit of the decomposition:
the extracted context_perspective is "camera" on about 91% of the
contexts that say "from the car's perspective" when the QUESTION asks
from the camera, while the same wording is read as "relatum" on 93% of
the items when the question asks from the relatum (every one of the 8384 relatum-file items
reappears in the camera file with the identical context, checked
locally; the camera file has 728 more). The leak is one-directional: a
relatum question does not pull camera-perspective contexts to "relatum"
(external relative on the relatum file is 95.9 correct, i.e. the
context frame was read as camera). Our reading: the model treats the
word "camera" in the question as the answer to "whose perspective" and
does not re-read the context; the relatum questions ("from the car's
perspective") lack a cue word that matches the field's option list.
The A-split choices show the same leak: camera 100% under camera
questions, relatum 70% under relatum questions.

**Verified on the jsonl** (`python -I a2_ctx_leak.py results/olmo_ext_C-split_QA_{relatum,camera}_total.jsonl`,
8384 shared ids, identical contexts). Extracted context_perspective on
the SAME contexts: gold relatum frame -> relatum 91.9% under relatum
questions, 9.2% under camera questions (3467 of 4192 contexts flip to
camera); gold camera frame -> camera 97.0% under relatum questions,
100% under camera questions. Joint counts: 3467 relatum contexts read
relatum/camera (by question), 387 relatum/relatum, 338 camera/camera,
4066 camera contexts camera/camera, 126 relatum/camera. The other
fields barely depend on the question: relation identical across the two
files on 8202 / 8384 (97.8%), relatum_facing on 7762 / 8384 (92.6%).
The 99 / 96 unparsed items are internal-class items (101 of 195) and a
few external ones where the relation line says "inside" (173), "outside"
(10), "on", "none", "within", "next to": the model answers the
containment relation instead of the direction word, mostly for gold
front (69) and left (104).

### A2 follow-up: context-only extraction (plan, written 2026-11-17 before job `run_a2.sh olmo ctx`)

`forest_extract_llm.py --context-only` shows the model the context
alone and asks for five fields (question_perspective dropped from the
instruction, the two examples and the output); the question
perspective still comes from the file. The extraction is then the same
for the two C-split files on their shared contexts, so the question
cannot leak into any field. Job: `sbatch run_a2.sh olmo ctx`, prefix
`olmo_extctx`, ~1 h 10.

Predictions:
1. context_perspective accuracy on the camera file rises from 58.2 to
   >= 85 and lands within 5 points of the relatum file's (which stays
   within 3 points of 94.5).
2. Camera-file moving classes rise from 30.5 / 32.0 to >= 70; camera
   overall >= 85. Relatum file within 3 points of 93.3 either way.
3. Camera-file D4 best element becomes the gold reflection at all 8
   moving cells; moving eq_err <= 30; invariant eq_err stays <= 15.
4. A-split: the chosen context frame no longer depends on the question
   file; camera is chosen on >= 60% of items on BOTH files, so the R / I
   bias flip disappears from extract+rotate (I% on the relatum file
   falls from 65-71 to <= 40). Accuracy under either stays >= 97.
5. Unparsed stays about 100 per C-split file (the relation line is a
   context-reading failure, not a question effect).
If 1-3 hold, the camera-file failure of the six-field extraction is
question contamination of the context frame, not an inability to read
the frame; if they fail, the frame phrase itself is misread on the
camera file's contexts and the leak story is wrong.
Same job for Qwen2.5 (`run_a2.sh qwen ctx`, written after the Qwen
six-field results below, before the job): predictions 1-5 as for OLMo,
plus
6. Qwen's relation field, 88.8 on the C relatum file and 91.8 on the A
   relatum file against 95.4 / 100 on the camera files, is read from
   the same contexts, so under context-only it lands within 2 points of
   the camera-file values (>= 95) on both relatum files; the relatum
   file's extract+rotate rises above 90.

### A2 results, Qwen2.5-7B-Instruct (2026-11-17, job 66338207, `results/a2_66338207_qwen_ext.out`)

Same prompt, same rotator. Unparsed 73 / 0 / 38 / 0 (C relatum / C
camera / A relatum / A camera). Fields:

| file | locatum | relatum | relation | context_persp. | relatum_facing | question_persp. |
|---|---|---|---|---|---|---|
| C relatum | 100 | 100 | **88.8** | 90.9 | 99.8 | 99.1 |
| C camera | 100 | 100 | 95.4 | **56.6** | 96.8 | 89.4 |
| A relatum | 100 | 100 | **91.8** | (ambiguous: camera 2469 / relatum 1211) | 100 | 99.9 |
| A camera | 100 | 100 | 100 | 100 (singletons; camera 3747 / relatum 53) | 95.3 | 82.1 |

| file | class | n | extract+rotate | end-to-end | eq_err e+r (text) | D4 best e+r |
|---|---|---|---|---|---|---|
| relatum | external relative (moving) | 3680 | **75.4** | 27.4 | 35.9 (94) | gold reflection, all 4 (71.7-80.7) |
| relatum | internal relative (moving) | 512 | **81.4** | 27.5 | 25.5 (93) | gold reflection, all 4 (75.8-89.1) |
| relatum | external intrinsic | 3680 | 88.5 | 94.1 | 19.4 (6) | identity (79.2-96.8) |
| relatum | internal intrinsic | 512 | 93.9 | 97.1 | 10.9 (6) | identity (86.7-100) |
| relatum | all | 8384 | **82.6** | 60.9 | | |
| camera | external intrinsic (moving) | 3680 | **24.5** | 29.6 | 92.5 (92) | identity (79.9-95.4) |
| camera | internal intrinsic (moving) | 512 | **27.0** | 30.7 | 95.1 (92) | identity (86.7-99.2) |
| camera | external relative | 4288 | 99.9 | 90.6 | 0.3 (18) | identity |
| camera | internal relative | 632 | 100 | 95.1 | 0.0 (12) | identity |
| camera | all | 9112 | **65.3** | 62.9 | | |

A-split: camera file 100.0, R% 99.3-100, eq_err either 0-0.7; relatum
file 93.1, R% 57.5 (Car) / 73.8 (Cow), eq_err either 25.7 / 23.0, all
254 errors from the relation field.

Error attribution. Relatum file, 1456 errors: relation alone 830,
context_perspective alone 504, relation + context 84, other 38:
relation involved 918 (63%), context or facing involved 625 (43%).
Camera file, 3159 errors: context_perspective alone 2639, relation +
context 360, context + question_perspective 145: context involved 3154
(99.8%), relation involved 371 (11.7%). Rotator converted 241 of the
4192 camera-file items that needed it.

Scored predictions (section 11): 1 HALF (relation 88.8 / 91.8 on the
relatum files fails >= 95; context_perspective 56.6 on the camera file
fails >= 80; question_perspective 82.1 / 89.4 fails >= 90 on two
files). 2 HALF (relatum file: moving 75.4 / 81.4, gaps 48 / 54, overall
82.6; camera file: moving 24.5 / 27.0, BELOW the text answers, overall
65.3). 3 HALF (camera file 99.8% to context, relation 11.7%; relatum
file relation 63%, context/facing 43%). 4 MOSTLY FAILS on the numbers
but holds on the structure: relatum-file moving eq_err 35.9 / 25.5 (one
over 30), invariant 19.4 / 10.9 (one over 15), gold reflection at 8 / 8
moving cells; camera file identity at 8 / 8, eq_err 92-95. 5 HOLDS
(camera chosen on 87% and 67% of the A-split items; 100 / 93.1 under
either), unlike OLMo, whose relatum-file choice followed the question.

**What Qwen adds.** (i) The camera-file context_perspective leak is
shared by both models (58.2 and 56.6 on the same contexts; converted
370 and 241 of 4192), so it is a property of the task framing, not of
one model. (ii) Qwen has a second, model-specific failure: the relation
field, which should be the copied word, is wrong on 11.2% of the C
relatum file and 8.2% of the A relatum file but on 0-4.6% of the camera
files. The same contexts give different relation words depending on
the question. **Verified on the jsonl** (`a2_ctx_leak.py` on the two
Qwen C-split files): the relation word agrees across the two files on
only 7067 / 8384 shared contexts (84.3%; OLMo 97.8%). Of the 865 wrong
direction words on the relatum file, 778 (90%) are the OPPOSITE of the
stated word (left <-> right, front <-> back) and only 250 (28.9%) equal
the gold answer; 694 of them sit on external relative, i.e. on items
whose context frame differs from the question frame. The camera file
has 419 wrong words, 417 opposite, 391 of them on external intrinsic,
again the frame-mismatch class. So Qwen does not leave the relation
field alone when a conversion is due: it negates the word (the 180
degree turn) instead of applying the reflection, the same "opposite
side word" move that dominated OLMo's CoT departures (63-66% opposite,
A1 follow-ups). The negation is right only where the gold reflection
happens to flip that word (front/back at the back orientation,
left/right at the front orientation), hence 29% hits. Qwen's 73
unparsed relation lines are "none" (45) and "away" (28), 54 of them on
gold "behind" items: the behind mechanism of A1 again. Context frame
leak for Qwen on the same contexts: gold relatum frame read as relatum
88.8% under relatum questions, 5.7% under camera questions (3485 of
4192 contexts flip); gold camera frame read as camera 93.0% / 100%.
(iii) Qwen's A-split frame choice
does not follow the question (camera 87% / 67%), so its extract+rotate
has the relative bias on both files where its text had the flip (R%
97 / I% 92 end to end).

### A2 context-only results, OLMo-2-7B-Instruct (2026-11-18, job 66365007, `results/a2_66365007_olmo_extctx.out`)

Note on jobs 66344101 / 66346495 (2026-11-17): the `ctx` argument was
ignored because the patched scripts had not reached the cluster (silent
scp failure during the Okta login problem); both re-ran the six-field
extraction and reproduced 66338206 / 66338207 bit for bit, a free
determinism check. The real context-only runs are 66365007 (OLMo) and
66365008 (Qwen).

Smoke 32 / 32 (six-field: 29 / 32), mean 27 generated tokens (33).
Unparsed 51 / 53 / 0 / 0.

| file | locatum | relatum | relation | context_persp. | relatum_facing |
|---|---|---|---|---|---|
| C relatum | 99.3 | 99.3 | 99.4 | **76.8** (six-field 94.5) | 92.7 (95.1) |
| C camera | 99.4 | 99.4 | 99.4 | **78.7** (six-field 58.2) | 93.3 (93.7) |
| A relatum | 92.9 | 92.9 | 100 | camera 3680 / 3680 | 98.2 |
| A camera | 93.9 | 93.9 | 100 | camera 3800 / 3800 | 98.5 |

| file | class | n | context-only | six-field | end-to-end | eq_err ctx-only (six-field) | D4 best ctx-only |
|---|---|---|---|---|---|---|---|
| relatum | external relative (moving) | 3680 | 96.4 | 95.9 | 25.4 | 5.8 (6.9) | gold reflection 4 / 4 (93.9-98.9) |
| relatum | internal relative (moving) | 512 | 66.6 | 81.8 | 25.0 | 45.0 (15.2) | gold at back / front / right, identity at left (50.8 vs 49.2) |
| relatum | external intrinsic | 3680 | 66.0 | 93.5 | 97.1 | 46.9 (12.2) | identity (51.6-84.3) |
| relatum | internal intrinsic | 512 | 64.6 | 84.6 | 100 | 47.6 (16.7) | identity 3 / 4 |
| relatum | all | 8384 | **79.3** | 93.3 | 61.4 | | |
| camera | external intrinsic (moving) | 3680 | **64.9** | 30.5 | 25.4 | 48.5 (95.4) | gold reflection 4 / 4 (51.0-81.1) |
| camera | internal intrinsic (moving) | 512 | **52.9** | 32.0 | 25.0 | 64.1 (90.8) | identity 4 / 4 (56.1-84.8) |
| camera | external relative | 4288 | 100 | 99.7 | 98.6 | 0.0 (0.2) | identity |
| camera | internal relative | 632 | 94.5 | 92.9 | 100 | 0.0 (0.0) | identity |
| camera | all | 9112 | **82.8** | 67.5 | 65.0 | | |

A-split: 100.0 on both files, camera frame chosen on 3680 / 3680 and
3800 / 3800 items, R% 98.4-100 on BOTH files (six-field: I% 65-71 on the
relatum file), eq_err either 0.0-1.6, orbits consistent 95-100%, gold
reflection at all 8 cells of the relatum file (96.9-100). Rotator notes:
camera file converted 2143 + 100 no-facing of the 4192 items that needed
it (six-field 370); relatum file converted 5624 (4192 needed).

Error attribution: relatum file 1733 errors = context_perspective 1409,
relatum_facing 269, relation-involved 51, locatum/relatum 4; camera file
1568 = context_perspective 1409 (+49 with facing), facing 53,
relation-involved 52. The SAME 1409 frame errors on both files: the
extraction is now question-independent, as designed.

**Scored predictions (plan above).**
1. Camera-file context_perspective >= 85: FAILS (78.7). Within 5 points
   of the relatum file: HOLDS (76.8). Relatum file within 3 points of
   94.5: FAILS (down 17.7). HALF.
2. Camera moving classes >= 70: FAILS (64.9 / 52.9), but up 34 / 21
   points; camera overall >= 85: FAILS (82.8). Relatum file within 3
   points of 93.3: FAILS (79.3, down 14: external intrinsic 93.5 ->
   66.0, internal intrinsic 84.6 -> 64.6, internal relative 81.8 ->
   66.6). Direction right, thresholds missed.
3. Camera-file gold reflection at 8 / 8 moving cells: 4 / 8 (external
   intrinsic yes at every orientation, by 2-12 points; internal
   intrinsic identity at all four). Moving eq_err <= 30: FAILS (48.5 /
   64.1, from 95 / 91). Invariant eq_err <= 15: HOLDS on the camera
   file (0.0 / 0.0) and on external relative of the relatum file (5.8);
   the intrinsic classes of the relatum file jump to 47. HALF.
4. A-split frame choice question-independent, camera >= 60% on both
   files, I% <= 40, accuracy >= 97: HOLDS in full (100% camera, I% 0.1-1.6,
   acc 100 / 100).
5. Unparsed stays ~100: FAILS (51 / 53; the "inside" answers halve when
   the question is absent). Locatum / relatum drop to 93-94 on the
   A-split (the question had named the locatum).

**What it shows.** The cross-file gap of the six-field run (94.5 vs
58.2 on the frame, 93.3 vs 67.5 overall) was entirely the question:
hide it and the two files read identically. But the leak was not
one-directional, as section 11 first said from the six-field numbers
alone. Against the question-free baseline, where the relatum frame is read
as relatum on 54% of the contexts (exact split by phrasing below), the relatum question pulled
the read UP to 92% and the camera question DOWN to 9%. The six-field
run on the relatum file was therefore partly right for the wrong reason
(the question's frame happened to be the context's frame on the
intrinsic classes), and the camera file was wrong for the same reason.
Summed over the two C-split files the two designs are within a point
(79.9 vs 81.1). What the decomposition does cleanly: on the A-split,
where no frame phrase exists, extract+rotate is exactly equivariant on
both files (100 / 100, eq_err <= 1.6, bias flip gone), and on the
relative-context classes (external relative on both files) it is at
96-100 with eq_err <= 6 whichever question is asked. The remaining
failure is a reading failure of one phrase type, the relatum-perspective
cue ("from the car's perspective", "relative to the car"), which OLMo
maps to the camera frame about 40% of the time without the question's
help. RQ2's answer is now two-part: the rotation is the model's main
failure (fixed by the rotator wherever the frame is read), and the
frame-reading is its second, smaller failure, which the question frame
masks or exposes depending on which file one looks at.

**Verified on the jsonl** (`a2_ctx_leak.py` on the two `olmo_extctx`
C files, 8384 shared contexts). The extraction is question-independent:
the joint table of the extracted frame is diagonal up to 8 items (4192
camera/camera, 2245 relatum/relatum, 1939 camera/camera on gold-relatum
contexts, 5 + 3 off-diagonal from batch padding); relation identical on
8384 / 8384, facing on 8376 / 8384; zero wrong direction words (six-
field: 58), all 51 / 53 unparsed are "inside" on internal items.
Gold-relatum contexts read as relatum on 53.7% / 53.6% (not the ~60%
guessed above), gold-camera contexts as camera on 100% / 100%.

**The phrase behind the 54%.** FoREST's C-split states the relatum
frame in exactly two ways, and OLMo reads them oppositely when no
question is present (gold-relatum contexts, % read as relatum):

| phrasing | n | context-only | six-field, relatum question | six-field, camera question |
|---|---|---|---|---|
| "... from X's perspective" | 2136 | 99.8 | 100.0 | 18.1 |
| "... relative to X" | 2056 | 5.7 | 83.6 | 0.0 |

So the question-free reading failure is one phrase: "relative to the
car" is read as the camera frame (plausibly because "relative" is the
word of the relative frame, and the camera-frame contexts say "relative
to the observer / camera / me": 692 / 2004 / 1496 of them). The relatum
question rescues that phrase (5.7 -> 83.6) and the camera question
destroys the other one (99.8 -> 18.1). The camera-frame phrasings
(observer / camera / me) are read correctly 100% of the time with or
without a question. Prediction for the Qwen context-only run (job
66365008 running, results unseen): the same split, "from X's
perspective" >= 95 and "relative to X" <= 30 read as relatum.

### A2 context-only results, Qwen2.5-7B-Instruct (2026-11-18, job 66365008, `results/a2_66365008_qwen_extctx.out`)

Smoke 29 / 32, mean 27.6 generated tokens, 0 unparsed on all four files
(six-field 73 / 0 / 38 / 0).

| file | locatum | relatum | relation | context_persp. | relatum_facing |
|---|---|---|---|---|---|
| C relatum | 100 | 100 | **99.8** (six-field 88.8) | **96.5** (90.9) | 99.2 (99.8) |
| C camera | 100 | 100 | 99.8 (95.4) | **95.9** (56.6) | 99.3 (96.8) |
| A relatum | 100 | 100 | 100 (91.8) | camera 3100 / relatum 580 | 100 |
| A camera | 100 | 100 | 100 | camera 3223 / relatum 577 | 100 (95.3) |

| file | class | n | context-only | six-field | end-to-end | eq_err ctx-only (six-field) | D4 best ctx-only |
|---|---|---|---|---|---|---|---|
| relatum | external relative (moving) | 3680 | **98.7** | 75.4 | 27.4 | 2.6 (35.9) | gold reflection 4 / 4 (94.8-100) |
| relatum | internal relative (moving) | 512 | **97.1** | 81.4 | 27.5 | 5.9 (25.5) | gold reflection 4 / 4 (92.2-100) |
| relatum | external intrinsic | 3680 | 93.4 | 88.5 | 94.1 | 10.1 (19.4) | identity (87.0-99.0) |
| relatum | internal intrinsic | 512 | 87.3 | 93.9 | 97.1 | 19.8 (10.9) | identity (75.0-100) |
| relatum | all | 8384 | **95.6** | 82.6 | 60.9 | | |
| camera | external intrinsic (moving) | 3680 | **93.3** | 24.5 | 29.6 | 10.3 (92.5) | gold reflection 4 / 4 (87.0-99.0) |
| camera | internal intrinsic (moving) | 512 | **87.5** | 27.0 | 30.7 | 19.7 (95.1) | gold reflection 4 / 4 (75.0-100) |
| camera | external relative | 4288 | 100 | 99.9 | 90.6 | 0.0 (0.3) | identity |
| camera | internal relative | 632 | 100 | 100 | 95.1 | 0.0 (0.0) | identity |
| camera | all | 9112 | **96.6** | 65.3 | 62.9 | | |

Orbit consistency of the moving classes: 94.8 / 88.3% (relatum file),
86.0 / 75.0% (camera file). Error attribution: relatum file 372 errors
= context_perspective 290, facing 63, relation 19; camera file 310 =
context_perspective 287, relation 19, facing 4. Same ~290 frame errors
on both files, i.e. question-independent extraction again. A-split:
100.0 / 100.0; Qwen picks the relatum frame on 577 / 580 of 3800 / 3680
items (15%), item by item rather than by orbit, so the either-rule
eq_err is 10.7 on Cow (16.0 at 90 degrees, 0.0 at 180) and 0.8 on Car;
R% 89-99 on BOTH files (six-field: 57-74 / 99-100).

**Scored predictions (plan above, items 1-6).**
1. Camera-file frame >= 85 and within 5 of the relatum file: HOLDS
   (95.9 vs 96.5). Relatum file within 3 of 90.9: FAILS upward (+5.6).
2. Camera moving >= 70 and overall >= 85: HOLDS (93.3 / 87.5; 96.6).
   Relatum file within 3 of 82.6: FAILS upward (+13.0).
3. Gold reflection at 8 / 8 camera-file moving cells: HOLDS. Moving
   eq_err <= 30: HOLDS (10.3 / 19.7). Invariant eq_err <= 15: HOLDS on
   the camera file (0.0 / 0.0) and on the relatum file's relative
   classes (2.6 / 5.9); its intrinsic classes 10.1 / 19.8 (one over).
4. A-split frame choice question-independent, camera >= 60% on both
   files, I% <= 40, acc >= 97: HOLDS (85% camera on both, I% 0.8-10.7,
   100 / 100).
5. Unparsed ~100: FAILS (0 and 0).
6. Relation field >= 95 on the relatum files, extract+rotate > 90 on
   the C relatum file: HOLDS (99.8 / 100; 95.6).
Phrase prediction ("relative to X" <= 30 read as relatum for Qwen):
FAILS, see below; Qwen does not share OLMo's phrase problem.

**Verified on the jsonl** (`a2_ctx_leak.py` and the phrase breakdown on
the two `qwen_extctx` C files). Extraction question-independent: joint
frame table diagonal up to 7 of 8384 (4192 camera/camera, 3898
relatum/relatum, 287 camera/camera on gold-relatum contexts); relation
identical on 8382 / 8384, facing on 8377 / 8384. Gold-relatum contexts
read as relatum 93.0% / 93.1%, gold-camera 100% / 100%. By phrasing
(gold-relatum contexts, % read as relatum):

| phrasing | n | context-only | six-field, relatum question | six-field, camera question |
|---|---|---|---|---|
| "... from X's perspective" | 2136 | 96.4 | 98.4 | 0.0 |
| "... relative to X" | 2056 | 89.5 | 78.8 | 11.7 |

Qwen reads both phrasings as the relatum frame without the question
(OLMo: 99.8 vs 5.7), so its 54-point six-field gap on the camera file
was pure question leak: the camera question drove even the unambiguous
"from X's perspective" phrase to 0.0% (OLMo: 18.1%). Its 292 residual
frame errors are 216 on "relative to X" (149 external, 67 internal
intrinsic) and 76 on "from X's perspective", all on intrinsic classes.

**What it shows.** For Qwen2.5-7B the whole gap between its one-word
answers (60.9 / 62.9) and near-perfect performance (95.6 / 96.6) is
accounted for by two things it does NOT have to do in the context-only
pipeline: rotate, and read the context while the question is in view.
Shown the context alone, it names the two objects, the stated relation,
the facing and the frame at 96-100, and its six-field pathologies (the
frame leak, 56.6 on the camera file, and the negated relation word,
88.8) both vanish. The rotator then makes it equivariant: gold
reflection at every moving cell of both files, moving eq_err 10-20
against 92-95 for its text. Against OLMo (79.3 / 82.8 context-only),
Qwen reads the "relative to X" frame phrase correctly where OLMo reads
it as the camera frame; the two models' residual frame errors (OLMo
~1940, Qwen ~290 per file) are the remaining reading failures.

### Prompting ladder, first two rungs (2026-11-18, jobs 66381682 `results/qa_66381682_qwen_cot.out` and 66381683 `results/qa_66381683_olmo_qa4.out`)

Both parsed cleanly (0 unparsed of 25,464 each). Qwen's explanations
run 48-55 tokens (OLMo CoT: 35-39), the one-word run 4.0.

**OLMo-2-7B, one-word, the paper's four examples (`QA_few_shot`).** The
examples include two conversions worked out ("left of the car from the
car's perspective, car facing right" -> back) and two identity cases.
Accuracy by class, zero-shot -> four-shot:

| file | moving classes | invariant classes | all |
|---|---|---|---|
| C relatum | ext rel 25.4 -> 26.9, int rel 25.4 -> 25.4 | ext intr 97.0 -> 98.0, int intr 100 -> 98.6 | 61.4 -> 62.4 |
| C camera | ext intr 25.4 -> 25.1, int intr 25.4 -> 25.0 | ext rel 97.0 -> 97.4, int rel 100 -> 99.4 | 65.0 -> 64.3 |
| A relatum | Car 98.2 -> 93.4, Cow 96.8 -> 89.1 (either reading); I% 99.7 / 98.8 -> 96.3 / 93.1 | | 97.0 -> 89.7 |
| A camera | Car 98.2 -> 99.2, Cow 98.6 -> 94.9 (either reading); R% 98.4 / 99.4 -> 100 / 99.4 | | 98.7 -> 96.1 |

Totals sit within 1.2 points of the copy baseline (62.5 / 65.5). The
D4 fit returns the identity at all 32 C-split cells (agreement 74-100;
the 74-81 cells are relatum ext rel, where "front" items at the "facing
away" orientation are answered "back" 113 / 230 times and left / right
items swap 55-88 / 230 at the side orientations). Moving-class eq_err
89.8 / 95.4 (relatum) and 98.9 / 99.9 (camera), invariant 1.6-5.7:
zero-shot values were 98 and 0-4. The A-split either-accuracy falls
7 points on the relatum file for the same reason: Cow "front" items at
"back" go to "back" 79 / 198 times and "left" items at "left" go to
"right" 68 / 198, answers that are neither the intrinsic nor the
relative reading. Probes on the four-shot features: answer 85.2 / 87.2
(zero-shot 80.2 / 84.5), moving classes 73.6 / 65.0 and 77.5 / 63.5
(zero-shot 65.4 / 55.0 and 72.4 / 64.6), probe eq_err over all test
pairs 25.3 / 23.8 against text 46.2 / 52.5 (zero-shot 31.5 / 27.4 vs
50.9 / 49.7); the probe's D4 fit is the gold reflection at back / left
/ right on both files (69-85) and the identity at front (82.0 / 75.0),
as before.

**Qwen2.5-7B, zero-shot CoT (`QA_prompt_COT`).** Accuracy by class,
one-word -> CoT:

| file | moving classes | invariant classes | all |
|---|---|---|---|
| C relatum | ext rel 27.4 -> 32.3, int rel 27.5 -> 33.6 | ext intr 94.1 -> 71.0, int intr 97.1 -> 75.0 | 60.9 -> 52.0 |
| C camera | ext intr 29.6 -> 38.6, int intr 30.7 -> 41.4 | ext rel 90.6 -> 77.7, int rel 95.1 -> 75.0 | 62.9 -> 59.7 |
| A relatum | Car 70.1, Cow 70.4 (either); I% 91.9 / 87.2 -> 65.8 / 73.4 | | 93.0 -> 70.3 |
| A camera | Car 76.4, Cow 81.3 (either); R% 97.3 / 95.9 -> 59.5 / 76.8 | | 94.6 -> 82.9 |

eq_err on the moving classes 73.4 / 75.5 (relatum) and 66.4 / 64.3
(camera), down from 82-94; on the invariant classes 46.6 / 41.7 and
39.9 / 43.9, up from 6-18. A-split "either" eq_err 29-34 with 12-25% of
orbits consistent under either reading (one-word: 93-97% consistent).
The A-split totals are within 0.7 of OLMo CoT (69.6 / 82.8). The D4 fit
is where Qwen differs from OLMo: the best element at 7 of the 16
C-split moving cells is **rot180**, the map that sends every relation
word to its opposite (relatum ext rel at all four orientations, 80.2 /
62.7 / 35.0 / 33.5; int rel at back and right; camera ext intr and int
intr at back, 71.2 / 60.2). At relatum ext rel / back the counts are
front -> back 187 / 230, back -> front 181, left -> right 180, right ->
left 190: the explanation negates the stated word whenever the relatum
"faces away", which is the gold conversion for front / back and the
wrong move for left / right (gold agreement 45.2, under the 50% copy
freebie). At "facing toward" (front) the same negation lands on the
left / right half instead (gold 48.2). The invariant cells keep the
identity (55.8-95.3). OLMo CoT's signature was swap L/R (the facing
word becomes the answer); Qwen CoT's is the opposite word, the same
negation its six-field extraction wrote into the relation field (A2,
job 66338207: 90% of its wrong relation words were the opposite word).

**Scored ladder predictions (end of the section-11 plan).**
- "4-shot one-word stays a copier (moving classes <= 35)": HOLDS,
  25.1-26.9 on all four moving classes; the worked conversions in the
  examples do not move the answer off the stated word at all.
- "Qwen CoT behaves like OLMo CoT (moving 27-35, invariant down
  10-25)": HOLDS on the relatum file (32.3 / 33.6; invariant down 23.1
  / 22.1) and on the camera file's invariant classes (down 12.9 /
  20.1); the camera file's moving classes, 38.6 / 41.4, exceed the 35
  ceiling. MOSTLY. The mechanism is not OLMo's (opposite word, not
  facing word).
- "4-shot CoT improves on 0-shot CoT by <= 10 points on the moving
  classes and still loses on the invariant ones": open, jobs 66387547
  (`run_qa.sh qwen qa 4`), 66387548 (`run_qa.sh olmo cot 4`) and then
  `run_qa.sh qwen cot 4`. Added prediction for Qwen four-shot one-word,
  written before reading 66387547: a copier like OLMo (moving classes
  <= 35, totals within 3 points of the copy baseline), with the
  "away -> back" asymmetry of its zero-shot run still visible as a
  swap F/B or rot180 best element at the back orientation of at most 2
  cells.

### Prompting ladder, rung 3: Qwen2.5-7B four-shot one-word (2026-11-18, job 66387547, `results/qa_66387547_qwen_qa4.out`)

**Prediction FAILED.** Written before the job: "a copier like OLMo
(moving classes <= 35, totals within 3 points of the copy baseline),
with the away -> back asymmetry visible as a swap F/B or rot180 best
element at the back orientation of at most 2 cells." The moving classes
do stay under 35 (30.7 / 21.1 relatum, 33.3 / 27.3 camera), but the
totals fall 15 and 5 points BELOW the copy baseline (47.3 vs 62.5, 60.1
vs 65.5) and rot180 is the best element at the "facing away" orientation
of 7 cells, not 2. The same four examples that left OLMo on the stated
word move Qwen off it, on the classes where moving is wrong.

Accuracy by class, zero-shot -> four-shot (1 unparsed):

| file | moving classes | invariant classes | all |
|---|---|---|---|
| C relatum | ext rel 27.4 -> 30.7, int rel 27.5 -> 21.1 | ext intr 94.1 -> 61.9, int intr 97.1 -> 88.9 | 60.9 -> 47.3 |
| C camera | ext intr 29.6 -> 33.3, int intr 30.7 -> 27.3 | ext rel 90.6 -> 81.9, int rel 95.1 -> 94.1 | 62.9 -> 60.1 |
| A relatum | Car 57.6, Cow 59.1 (either); I% 91.9 / 87.2 -> 58.0 / 63.1 | | 93.0 -> 58.9 |
| A camera | Car 63.5, Cow 67.4 (either); R% 97.3 / 95.9 -> 78.4 / 82.0 | | 94.6 -> 71.4 |

eq_err: moving classes 82.8 / 89.2 (relatum) and 72.0 / 73.0 (camera),
invariant 42.0 / 20.4 and 30.0 / 13.4 (zero-shot 6-18); A-split
"either" 29-34 with 14-22% of orbits consistent, the CoT numbers
(29-34, 12-25%). The D4 fit by orientation, over the 16 C-split and 16
A-split cells: at **back** ("facing away") rot180 is best at 7 cells
(ext intr camera 90.5, int intr camera 77.3, ext rel relatum 84.5, A
Car / Cow 68.8 / 72.5 camera and 86.7 / 85.0 relatum) and swap L/R at
3 more; at **left / right** swap L/R is best at 12 cells (48-82); at
**front** ("facing toward") the identity is best at every cell
(67.9-100). Counts at ext intr camera / back: front -> back 226 / 230,
back -> front 154, left -> right 224, right -> left 229: the opposite
word for every relation, which is the gold conversion for front / back
only (gold 41.3, under the 50% copy freebie). At ext rel relatum / left:
left -> right 217 / 230, right -> left 134, front -> right 132, back ->
right 117: the sides swap and front / back drift to the facing word.
So Qwen's one-word answer after four examples is a rule, "negate at
away, swap sides at left / right, copy at toward", applied to every
class whether the question asks for a conversion or not. The rule is
the same operation its zero-shot CoT performs (rot180 at 7 moving
cells, section above), now without an explanation and extended to the
invariant classes. The examples are the paper's: the two conversion
shots both involve a facing word ("facing toward the camera" -> copy;
"facing to the right", left -> back), so a model that generalises them
as "the facing word changes the answer" and ignores which frame the
question asks for produces exactly this.

Probes on the four-shot features are the zero-shot probes: answer 88.3
/ 94.4 (zero-shot 88.7 / 93.1), relation 99.7 / 100, orientation 99.9,
probe eq_err over all test pairs 21.2 / 11.3 (zero-shot 20.3 / 13.8)
against text 59.5 / 49.0 (zero-shot 46.0 / 53.0); the probe's D4 fit
is the gold reflection at every moving cell on the camera file (86-95)
and at back / left / right on the relatum file (84-88). The
representation did not move; the readout did, in the wrong direction.

**What rung 3 adds.** The two models answer the same four examples
differently: OLMo ignores them at the answer and copies; Qwen turns
them into an orientation-triggered word substitution that is not the
group action. Both outcomes leave the moving classes at 21-33. For the
report this is the few-shot row of the ladder: "few-shot does not teach
the rotation; it either does nothing (OLMo) or teaches a wrong rule
(Qwen)", with the D4 fit naming the wrong rule. Revised prediction for
the two remaining rungs, written before reading 66387548 / `qwen cot 4`:
OLMo four-shot CoT moving classes 30-40 (0-shot CoT 27.5-31.5) with the
invariant classes still below one-word; Qwen four-shot CoT within 10
points of its zero-shot CoT on every class (the worked CoT examples
state the rule "the car's left is the camera's back" explicitly, so the
rot180 / swap L/R substitution should persist rather than vanish), and
rot180 remains the best element at the back orientation of >= 4 moving
cells.

### Prompting ladder, rung 4: OLMo-2-7B four-shot CoT (2026-11-18, job 66387548, `results/qa_66387548_olmo_cot4.out`)

The paper's four worked explanations (`QA_COT_ex`) double the output
length (69-73 tokens against 35-39 zero-shot) and the job took 3 h 00,
one hour under the wall limit. Unparsed 88 / 67 / 57 / 49 (zero-shot
CoT 6 in total): the longer explanations more often end without an
"Answer:" line within 200 tokens. Accuracy by class, zero-shot CoT ->
four-shot CoT (one-word in brackets):

| file | moving classes | invariant classes | all |
|---|---|---|---|
| C relatum | ext rel 31.5 -> 33.8, int rel 29.7 -> 37.1 (25.4) | ext intr 73.5 -> 65.7, int intr 85.9 -> 60.4 (97 / 100) | 53.1 -> 49.6 (61.4) |
| C camera | ext intr 30.4 -> 30.5, int intr 27.5 -> 36.9 (25.4) | ext rel 81.2 -> 70.0, int rel 89.4 -> 64.2 (97 / 100) | 58.2 -> 51.8 (65.0) |
| A relatum | Car 78.7 -> 75.8, Cow 68.1 -> 66.0 (either); I% 67.0 / 59.7 | | 69.6 -> 67.4 (97.0) |
| A camera | Car 87.9 -> 78.7, Cow 80.2 -> 76.2 (either); R% 80.5 / 78.6 | | 82.8 -> 78.9 (98.7) |

eq_err on the moving classes 76.7 / 77.4 (relatum) and 82.7 / 74.1
(camera), against 77.3 / 82.6 and 86.9 / 94.0 zero-shot; on the
invariant classes 47.3 / 56.2 and 40.1 / 58.3, against 40.7 / 24.9 and
33.2 / 23.6: the worked examples make OLMo's answers LESS consistent
on the classes where consistency is the whole task. A-split "either"
eq_err 29-39 with 10-28% of orbits consistent. The D4 fit keeps the
identity at 23 of the 32 C-split cells (agreement 39-88, down from
37-96), swap L/R at 8 (relatum ext intr left 49.8, ext rel back / left
/ right 53.0 / 45.0 / 37.5, int intr left; camera int intr back / left,
int rel back) and rot180 at 1 (relatum int rel left, 38.3). Gold
agreement at the moving cells is 19-62, within the zero-shot CoT range
(35-56 at front / back, 10-22 at the sides) at front / back and
somewhat higher at the sides (19-29 vs 10-22), which is where the
0-9 point moving-class gains come from. The smoke outputs show what the
examples teach: on FRCLTEXT000000 the explanation now writes a
conversion sentence in the examples' form ("The right side of the car,
from the observer's perspective, is the left side of the car from the
car's perspective") and gets the facing-toward item right, then at
"facing away" writes "the right side ... is also the back side" and
answers back, and at "facing left" and "facing right" copies. The form
of the reasoning is learned; its content is not the group action.

**Scored predictions.** Section-11 ladder: "4-shot CoT improves on
0-shot CoT by <= 10 points on the moving classes and still loses on the
invariant ones": HOLDS, gains +2.3 / +7.4 (relatum) and +0.1 / +9.4
(camera), invariant classes 60-70 against 97-100 one-word and 74-89
zero-shot CoT. Revised prediction from rung 3 ("moving classes 30-40,
invariant still below one-word"): HOLDS, 30.5-37.1.

### Prompting ladder, rung 5: Qwen2.5-7B four-shot CoT (2026-11-18, job 66411230, `results/qa_66411230_qwen_cot4.out`)

0 unparsed, 59-62 generated tokens (zero-shot CoT 48-55). Accuracy by
class, zero-shot CoT -> four-shot CoT (one-word in brackets):

| file | moving classes | invariant classes | all |
|---|---|---|---|
| C relatum | ext rel 32.3 -> 36.7, int rel 33.6 -> 35.7 (27.4 / 27.5) | ext intr 71.0 -> 72.6, int intr 75.0 -> 72.7 (94.1 / 97.1) | 52.0 -> 54.6 (60.9) |
| C camera | ext intr 38.6 -> 41.7, int intr 41.4 -> 44.3 (29.6 / 30.7) | ext rel 77.7 -> 65.4, int rel 75.0 -> 58.5 (90.6 / 95.1) | 59.7 -> 54.2 (62.9) |
| A relatum | Car 70.1 -> 67.8, Cow 70.4 -> 59.9 (either); I% 65.8 / 73.4 -> 44.8 / 43.3 | | 70.3 -> 61.0 (93.0) |
| A camera | Car 76.4 -> 71.1, Cow 81.3 -> 71.1 (either); R% 59.5 / 76.8 -> 61.9 / 61.4 | | 82.9 -> 74.5 (94.6) |

The camera file's moving classes, 41.7 / 44.3, are the highest
end-to-end text numbers any configuration of the ladder reaches on a
class whose answer must move (chance 25; the rotator: 82-98). eq_err on
the moving classes 69.3 / 74.7 (relatum) and 62.3 / 60.5 (camera),
3-4 points under zero-shot CoT; on the invariant classes 45.6 / 47.3
and 56.5 / 60.0 (zero-shot CoT 40-47). A-split "either" eq_err 39-42
with 10-12% of orbits consistent, and the R% / I% split is now near
50 / 50 on both files (R% 61 camera, I% 44 relatum): the file-driven
bias flip that every one-word run shows is gone, but what replaces it is
not a consistent reading of either kind. The D4 fit: rot180 is the best
element at the back orientation of all four C-split moving cells (ext
rel 74.9, int rel 75.0 relatum; ext intr 81.7, int intr 85.9 camera) and
of all four A-split cells (65.7-75.8); at the side orientations of the
camera file's intrinsic classes the gold element itself is best for the
first time in the ladder (F<->R,B<->L at ext intr / int intr right,
30.0 / 35.9), but with agreement 30-36 against rot180's 31-37 at left,
so the model is scattered there rather than converting. The identity
holds the invariant cells (45-97) and the front orientation of the
moving ones. Smoke item FRCLTEXT000000 shows the explanation form the
examples teach: at "facing right" it writes "the right side of the car
would be in front of the car" and answers front, which is the correct
conversion; at "facing left" it writes "the right side becomes the left
side when you are inside the car" and answers left (gold back); at
"facing toward" it copies.

**Scored predictions.** Section-11 ladder ("4-shot CoT improves on
0-shot CoT by <= 10 on the moving classes and still loses on the
invariant ones"): HOLDS, +4.4 / +2.1 / +3.1 / +2.9; invariant classes
58-73 against 91-97 one-word. Rung-3 revision ("within 10 points of
zero-shot CoT on every class"): six of the eight C-split classes yes,
the camera file's invariant classes no (-12.3 / -16.5); A-split -9.3 /
-8.4 yes. MOSTLY. "rot180 remains the best element at the back
orientation of >= 4 moving cells": HOLDS, 4 of 4 on the C-split and 4
of 4 on the A-split.

### Prompting ladder: summary (2026-11-18; jobs 66284489, 66313163, 66313446, 66381682, 66381683, 66387547, 66387548, 66411230)

Eight end-to-end text configurations (2 models x {one-word, CoT} x {0,
4 shots}) plus the A2 context-only extract+rotate rows for comparison.
C-split accuracy by class: moving = the classes whose answer must move
along the orbit (relatum file: ext rel / int rel; camera file: ext intr
/ int intr), invariant = the other two; eq_err over the moving classes;
A-split under the either rule.

| model | prompt | shots | moving (rel: ext / int; cam: ext / int) | invariant (rel: ext / int; cam: ext / int) | all C (rel / cam) | moving eq_err (rel / cam, worst) | A (rel / cam) | job |
|---|---|---|---|---|---|---|---|---|
| OLMo-2-7B | one-word | 0 | 25.4 / 25.4; 25.4 / 25.4 | 97.0 / 100; 97.0 / 100 | 61.4 / 65.0 | 98 / 100 | 97.0 / 98.7 | 66284489 |
| OLMo-2-7B | one-word | 4 | 26.9 / 25.4; 25.1 / 25.0 | 98.0 / 98.6; 97.4 / 99.4 | 62.4 / 64.3 | 95 / 100 | 89.7 / 96.1 | 66381683 |
| OLMo-2-7B | CoT | 0 | 31.5 / 29.7; 30.4 / 27.5 | 73.5 / 85.9; 81.2 / 89.4 | 53.1 / 58.2 | 83 / 94 | 69.6 / 82.8 | 66313163 |
| OLMo-2-7B | CoT | 4 | 33.8 / 37.1; 30.5 / 36.9 | 65.7 / 60.4; 70.0 / 64.2 | 49.6 / 51.8 | 77 / 83 | 67.4 / 78.9 | 66387548 |
| Qwen2.5-7B | one-word | 0 | 27.4 / 27.5; 29.6 / 30.7 | 94.1 / 97.1; 90.6 / 95.1 | 60.9 / 62.9 | 94 / 92 | 93.0 / 94.6 | 66313446 |
| Qwen2.5-7B | one-word | 4 | 30.7 / 21.1; 33.3 / 27.3 | 61.9 / 88.9; 81.9 / 94.1 | 47.3 / 60.1 | 89 / 73 | 58.9 / 71.4 | 66387547 |
| Qwen2.5-7B | CoT | 0 | 32.3 / 33.6; 38.6 / 41.4 | 71.0 / 75.0; 77.7 / 75.0 | 52.0 / 59.7 | 76 / 66 | 70.3 / 82.9 | 66381682 |
| Qwen2.5-7B | CoT | 4 | 36.7 / 35.7; 41.7 / 44.3 | 72.6 / 72.7; 65.4 / 58.5 | 54.6 / 54.2 | 75 / 62 | 61.0 / 74.5 | 66411230 |
| copy baseline | | | 25 / 25; 25 / 25 | 100 / 100; 100 / 100 | 62.5 / 65.5 | 100 / 100 | 100 / 100 | |
| OLMo-2-7B | extract+rotate, context-only | 2 | 96.4 / 66.6; 64.9 / 52.9 | 66.0 / 64.6; 100 / 94.5 | 79.3 / 82.8 | 45 / 64 | 100 / 100 | 66365007 |
| Qwen2.5-7B | extract+rotate, context-only | 2 | 98.7 / 97.1; 93.3 / 87.5 | 93.4 / 87.3; 100 / 100 | 95.6 / 96.6 | 6 / 20 | 100 / 100 | 66365008 |

(The extract+rotate rows copy the per-class tables of the two
context-only sections above, from `results/a2_66365007_olmo_extctx.out`
and `results/a2_66365008_qwen_extctx.out`; the worst moving eq_err there
is OLMo int rel 45.0 / int intr 64.1 and Qwen int rel 5.9 / int intr 19.7.)

What the ladder says, for the report:
1. No prompt moves a 7B model off chance by much on the classes that
   need the rotation: the best of eight configurations is 44.3 (Qwen,
   four-shot CoT, camera int intr), the median moving-class number is
   31. The rotator gives 53-99 on the same classes with the same models
   (OLMo 52.9-96.4, Qwen 87.5-98.7).
2. Every configuration that moves the answer at all (CoT, or Qwen with
   examples) pays for it on the invariant classes, where the correct
   answer is the stated word: 58-89 against 97-100 for the copier. The
   total therefore FALLS with every rung after one-word zero-shot
   (OLMo 61.4 -> 62.4 -> 53.1 -> 49.6; Qwen 60.9 -> 47.3 -> 52.0 -> 54.6
   on the relatum file), while the orbit metric shows WHY: moving-class
   eq_err improves 100 -> 62-83 but invariant-class eq_err worsens
   0-18 -> 40-60. Accuracy alone would read as "prompting hurts"; the
   metric reads "prompting moves the answer, but not by the group
   action".
3. The D4 fit names the operation each configuration performs: copy
   (identity) for OLMo one-word at 0 and 4 shots; the facing word
   (swap L/R at the sides) for OLMo CoT; the opposite word (rot180 at
   "facing away") for every Qwen configuration except zero-shot
   one-word. None is the gold reflection at more than 2 of 16 moving
   cells.
4. The examples themselves are read: OLMo's answer probe rises 80 -> 85
   and Qwen's stays at 88-94 under four shots while the text answers
   do not improve, so the representation holds what the examples show
   and the readout does not use it.
Pre-registered ladder predictions: 3 of 3 original (four-shot copier
for OLMo; CoT <= +10 on moving and still losing on invariant, for both
models; Qwen CoT like OLMo CoT) hold or mostly hold; the one added
prediction that failed is Qwen four-shot one-word as a copier (rung 3).
**Verified on the jsonl (2026-11-19, `qa_departures.py`, output in
`results/qa_departures_ladder.txt`).** For every C-split item: did the
answer depart from the stated relation word, and if so is it the
opposite word, the facing word (obj2_dir), the gold answer, or
something else (the first two overlap at the front / back orientations,
where the facing word is itself front or back; "other" is exclusive).
Departure rate on the moving classes, relatum / camera file, and the
share of departures that are the opposite word:

| run | depart % (moving) | opposite % of departures | depart % (invariant) | opposite % |
|---|---|---|---|---|
| OLMo one-word 4-shot | 20.9 / 1.6 | 96.6 / 96.9 | 1.9 / 2.3 | 100 / 94.8 |
| OLMo CoT 0-shot | 52.2 / 20.3 | 58.5 / 48.9 | 25.0 / 17.7 | 50.4 / 46.3 |
| OLMo CoT 4-shot | 56.4 / 35.8 | 61.1 / 63.3 | 34.1 / 30.0 | 59.1 / 68.4 |
| Qwen one-word 4-shot | 61.8 / 58.0 | 85.3 / 71.5 | 34.8 / 16.5 | 90.2 / 71.9 |
| Qwen CoT 0-shot | 71.6 / 63.9 | 72.2 / 60.5 | 28.5 / 22.6 | 50.9 / 55.9 |
| Qwen CoT 4-shot | 82.2 / 72.1 | 62.0 / 59.2 | 27.4 / 35.5 | 49.5 / 53.4 |

By orientation the pattern is the same in every run: at "facing away"
(back) and "facing toward" (front) 78-100% of the departures are the
opposite word (Qwen one-word 4-shot: 80 / 90% of moving items depart
at back, 98% of them to the opposite word; Qwen CoT 0-shot 94-97%), and
at left / right the departures scatter (opposite 18-62%, facing 11-54%,
other 20-77%). The gold answer is 39-59% of the departures at front /
back, which is what negating every word earns there (it is the gold
conversion for half the relations), and 2-42% at the sides. So: (i)
OLMo's four one-word examples do move it on a fifth of the relatum
file's moving items, always to the opposite word, which is why its
accuracy did not change (56-59% of those land on gold at front / back,
1.6% at the sides) and the identity still fits best; (ii) the Qwen
four-shot rule is confirmed item by item (opposite word at 85-90% of
all departures, 98% at back); (iii) the worked CoT examples raise the
departure rate of both models (OLMo 52 -> 56 and 20 -> 36, Qwen 72 ->
82 and 64 -> 72) without changing what the departed answer is. The
earlier OLMo CoT figure "opposite side word 63-66% at the side
orientations" (A1 follow-up section) counted left / right relation
items only; over all four relations at the side orientations the
opposite word is 34-46% and the facing word 23-40%.

**What the two rungs add.** Four demonstrations of the conversion, two
of them explicit, leave the one-word answer exactly where zero-shot put
it: the stated word. The representation moves a little (probe 80 -> 85,
probe eq_err 31 -> 25) while the text does not, so the examples are
read but not used at the answer. Chain of thought on the second model
repeats the first model's pattern in accuracy (moving classes gain 5-11,
invariant lose 13-23, A-split falls to 70 / 83) but by a different
wrong operation, which the D4 fit separates (rot180 against swap L/R)
and accuracy alone would not. To be verified on the jsonl once
downloaded: Qwen CoT's departure rate from copying per orientation and
the share of departures that are the opposite word, against OLMo CoT's
63-66% opposite-side-word at the side orientations.

## 12. A3: equivariance-regularized LoRA on FoREST proper (taken on 2026-11-30)

### Design and pre-registered predictions (written 2026-11-30, before any job)

The proposal's A3 (Member 3's part, never delivered) is LoRA fine-tuning of a 7B model with the answer loss plus a
consistency term on orbit pairs, with held-out objects and templates. The recipe was already run on FoREST-C in wave 3
(`lora_consistency.py`, job 65647039: sup 79.6 / 0.290 -> sup+cons 92.2 / 0.126 on the out-of-range quarter). This
section moves it to FoREST itself, where the orbit is the C4 orbit of the two C-split QA files and the action is the
gold D4 element per orientation of section 10. Code: `lora_forest.py`, job `run_a3.sh <model> A|B|all`.

**Data and partitions** (one scene = 4 orientations x 2 perspectives; the two C-split files share every scene id and
context, so a scene is held out in both files at once; checked by the script). Partitions by scene, fixed before training:

| partition | rule | items relatum / camera | classes present |
|---|---|---|---|
| train | the rest | 3636 / 4117 | all four |
| indist | scene number % 5 == 0, seen objects and wording | 840 / 975 | all four |
| object | obj1 or obj2 in {sheep, chair, horse}, camera/observer wording | 2412 / 2524 | all four (internal: 24 + 24 scenes) |
| template | first-person wording ("from my perspective", "The X is facing toward me"), no held-out object | 1028 / 1028 | the two relative classes only (first-person wording occurs only in camera-relative contexts) |
| both | held-out object and first-person wording | 468 / 468 | relative classes only |

The A-split files are evaluated whole (accuracy, R% / I%); nothing is trained on them.

**Labels.** Modes `sup` and `sup+cons`: training items whose relatum faces RIGHT are never labelled (5935 of 7753
training items labelled; the camera-file singletons without an orientation sentence count as labelled). Modes `supall`
and `supall+cons`: all 7753 labelled. Consistency pairs: the 6 pairs of every training orbit per perspective, 10908
pairs (5454 moving, 5454 invariant), all orientations including right. Pair target: P(pred_b = w) = P(pred_a = T[d_b,
d_a] w) for a moving class, identity for an invariant one; the gather direction is asserted against the gold words on
every pair at start-up. The action of a pair is read from the item's frame class, i.e. from the frame phrase and the
question's perspective, never from the answer; this is the same information the A2 rotator needs and is stated as such.

**Model and training.** OLMo-2-7B-Instruct first (the A1 copier), Qwen2.5-7B-Instruct as replication if time allows.
Prompt = the paper's QA instruction + Context/Question (`forest_qa_llm.build_messages`, zero-shot) + the answer
format's own prefix "Answer:", so the next token is the word; restricted argmax over the four words. LoRA r 16 on
q/k/v/o, lr 1e-4, 600 steps of 8 labelled items + 8 pairs, consistency weight 1.0 FIXED a priori (the FoREST-C value;
no tuning, which answers reviewer item 16 by not selecting lambda at all), one seed. Six conditions: base, sup,
sup+cons, cons, supall, supall+cons; job A = the first three, job B = the last three; ~30 min per trained condition.

**Predictions (scored when the jobs return):**

- P1 (link to A1). `base` with the restricted argmax is within 3 points of A1's generated zero-shot accuracy on the
  C-split files (OLMo 61.4 / 65.0; Qwen 60.9 / 62.9), i.e. the copier shows as moving classes ~25, invariant ~97-100.
- P2 (labels alone do not reach the unlabelled orientation). `sup`, indist: moving classes >= 90 at the labelled
  orientations, <= 60 at right; equivariance error of the moving classes >= 30 because the right-facing item breaks
  every orbit it is in.
- P3 (the term extends the labels). `sup+cons`, indist: moving-class accuracy at right rises by >= 20 points over `sup`
  and lands within 10 of the labelled orientations; moving eq_err <= 15; invariant classes stay >= 95. Same pattern on
  the object and template partitions.
- P4 (trivial solution). `cons` alone changes nothing: every partition within 5 points of `base` (uniform answer
  distributions are perfectly consistent, as on FoREST-C).
- P5 (the reviewer's point). `supall` vs `supall+cons`: within 3 points on every partition and metric; the term only
  matters where labels are missing.
- P6 (generalization). For every trained condition, the object partition is within 5 points of indist on every class
  and the template partition within 10 (held-out wording of the frame phrase and orientation sentence).
- P7 (exploratory, no direction). The A-split R% / I% bias moves by more than 10 points from `base` in at least one
  file after `sup+cons`; recorded, not scored.
- Budget: each trained condition <= 35 min; job A <= 1 h 20, job B <= 1 h 45.

Failure of P3 would say the output-level term does not transfer from a continuous to a discrete orbit; failure of P2
would say the model generalizes to the unlabelled orientation from language alone, and the term is then measured
against a smaller gap.

## 13. Extra baselines: Qwen3-8B and Gemini on a stratified subset (planned 2026-11-30)

**Qwen3-8B** (ungated, ~16 GB; the only third open model reachable without an HF token on the cluster). `run_qa.sh` gained a
`qwen3` case and `forest_qa_llm.py` / `forest_extract_llm.py` now pass `enable_thinking=False` (as `forest_c_llm.py` and
`lora_consistency.py` already did; the kwarg is ignored by the OLMo and Qwen2.5 templates). Thinking ON is not run: the
proposal's "thinking on/off" reduces to off, as on FoREST-C. Jobs, once the weights have a home (HF_HOME on scratch, or
~16 GB freed): `run_qa.sh qwen3` (one-word zero-shot + probes) and `run_a2.sh qwen3 ctx` (context-only extraction).
**Outcome 2026-11-30:** the class scratch is full and home has 1.4 GiB free with both resident models still needed, so the
Qwen3 jobs (3348, 3349) were cancelled before running. Q1 and Q2 stay unscored unless storage appears.

**Gemini** (proposal: Flash / Pro, thinking on / off, free tier; key check 2026-11-30: the 2.5 names are retired for new accounts, Gemini 4 is outside the free tier (429), Gemini 3.6 Flash answers with thinking off and on, Gemma 4 through the same API rejects any thinking config; so the runs are 3.6 Flash thinking off / on, no Pro tier) on `results/gemini_subset.json`: 250 complete orbits,
1,000 items, 62 orbits per relatum file and 63 per camera file, allocated to classes in proportion (`gemini_subset.py`,
seed 0). Runner `gemini_qa.py` (key from the environment only; temperature 0; resumable across the daily quota; rows in
the `forest_qa_llm.py` format, scored with `forest_orbits.py --subset --preds`). Subset check against the full files:

| run | file | full | subset | moving full | moving subset |
|---|---|---|---|---|---|
| OLMo one-word 0-shot | C relatum | 61.4 | 60.9 | 25.3 | 25.0 |
| OLMo one-word 0-shot | C camera | 65.0 | 63.1 | 25.4 | 25.0 |
| Qwen2.5 CoT 4-shot | C relatum | 54.6 | 56.0 | 36.5 | 37.9 |
| Qwen2.5 CoT 4-shot | C camera | 54.2 | 42.9 | 42.0 | 31.5 |

The last row shows the sampling error of 63 orbits (items within an orbit are correlated, so the effective n is the
orbit count): about +-5 points per file, more for a configuration whose answers vary within an orbit. Rule for the
report: Gemini is compared with the open models ON THE SAME SUBSET (their rows re-scored with `--subset`), never with
full-file numbers.

**Predictions (before any run).**
- Q1. Qwen3-8B one-word zero-shot is a copier like Qwen2.5: moving classes 25-33 on both C files, invariant >= 88;
  identity the best D4 element at >= 12 of the 16 moving cells.
- Q2. Qwen3-8B context-only extract+rotate: moving classes >= 85 on both C files (Qwen2.5: 87.5-98.7).
- G1. Gemini 2.5 Flash, thinking off, one-word: moving classes 30-55 on the subset, invariant >= 85; the best D4
  element at the "facing away" orientation is rot180 (the opposite word) in at least 2 of the 4 moving cells.
- G2. Gemini 2.5 Flash, thinking on: moving classes rise by >= 15 points over thinking off on the relatum file, and the
  camera-file invariant classes drop by >= 5 (FoREST's own finding on reasoning modes).
- G3. No Gemini configuration reaches the Qwen2.5 extract+rotate pipeline on the moving classes (subset re-score).

### Job A, first two conditions (2026-11-30, job 2358 running; base and sup read from the live log)

**base** (restricted argmax after "Answer:", no training), indist partition, per class: relatum ext intr 97.3 / ext rel
25.4 / int intr 100 / int rel 25.0; camera 26.3 / 98.1 / 25.0 / 100. Identity the best D4 element at all 16 moving cells
(92-100). Object, template and both partitions the same picture (moving 24.8-25.9, invariant 96.7-100). A-split R% 1.1
(relatum) / 99.3 (camera), the A1 bias flip. **P1 HOLDS on the per-class reading** (A1 generated: moving 25.4 / 25.4,
invariant 97.0 / 100). The partition totals (71.8 / 58.4) are not comparable with the full-file totals (61.4 / 65.0)
because the indist partition has a different class mix (57% ext intr vs 44%); P1 is scored on classes.

**sup** (labels at front / left / back, 5935 items, 600 steps, loss 0.000 from step 250), indist:

| file | moving acc at labelled dirs | moving acc at RIGHT (never labelled) | moving eq_err | invariant acc | best element at right |
|---|---|---|---|---|---|
| relatum | 100.0 | 86.7 | 6.7 | 100 / 100 | gold (F<->R,B<->L) 89.1 ext rel, 72.7 int rel |
| camera | 100.0 | 95.6 | 2.2 | 100 / 100 | gold 95.8 ext intr, 93.8 int intr |

Object partition: right 90.1 / 91.9, eq_err 4.9 / 4.0, totals 99.0 / 98.9. Template (first-person wording): relatum
moving right 89.9, eq_err 5.1; camera invariant 92.4 ext rel with eq_err 13.1 (the model sometimes converts a
camera-relative answer it should copy when the wording is "from my perspective", the one partition where sup loses
more than 5). A-split bias: relatum R% 1.1 -> 38.0, camera R% 99.3 -> 8.4 (P7 recorded: both files move by > 10).

**P2 FAILS.** Predicted <= 60 at the unlabelled orientation and moving eq_err >= 30; observed 86.7 / 95.6 and 6.7 / 2.2,
with the gold reflection the best-fitting element at all four right-facing cells. Labels at three orientations teach
OLMo the fourth conversion by language alone ("facing right" by analogy with "facing left"); FoREST's orbit is not the
clamp that FoREST-C's out-of-range quarter was (52.8 there). As pre-registered for this failure: the consistency term is
measured against a gap of 13 (relatum) / 4 (camera) points, so P3's ">= 20" cannot hold as written; what sup+cons can
show is whether the residual goes to ~0 (eq_err 6.7 -> <= 2) and whether the first-person template loss (92.4) closes.
P6 so far HOLDS for sup (object within 1 of indist; template within 8).

### Follow-up, job C (pre-registered 2026-11-30 before submission): labels at ONE orientation

Since three labelled orientations already give the fourth, the label-poor case is the informative one: `run_a3.sh olmo C
front` = sup and sup+cons with `--label-dirs front` (2299 of 7753 training items labelled: the front-facing items and
the camera-file singletons). At front the conversion is swap L/R; the model must infer swap F/B (back) and the two
90-degree reflections (left, right) from pairs alone.
- P8. sup (front only), indist: moving accuracy at the three unlabelled orientations <= 70 (front itself ~100); moving
  eq_err >= 20; the best element at back / left / right is not the gold one in at least 3 of the 6 relatum+camera cells
  per orientation (the model over-applies swap L/R or copies).
- P9. sup+cons (front only), indist: moving accuracy at the unlabelled orientations >= sup + 15 and >= 90; moving eq_err
  <= 10; invariant classes >= 95; gold element best at all 16 moving cells.
- P10. Same ordering on the object and template partitions (within 5 and 10 of indist, as P6).

### Jobs A and B complete (2026-11-30, jobs 2358 `results/a3_2358_olmo_A.out` and 2359 `results/a3_2359_olmo_B.out`; both COMPLETED, 1:07 and 1:29)

Training loss reaches 0.000 by step 250-350 in every supervised condition; `cons` alone reaches 0.001 by step 50.
Per trained condition: sup 19 min, supall 20, cons 29, sup+cons 38, supall+cons 39 (train + 10 min eval), so the two
+cons conditions exceed the 35-min budget line by ~4 min; both jobs are inside their job budgets.

**Moving-class accuracy at the never-labelled RIGHT orientation and moving eq_err, by condition and partition** (relatum /
camera files; the template and both partitions have moving items only in the relatum file):

| condition | indist right | indist eq_err | object right | object eq_err | template right (rel) | both right (rel) |
|---|---|---|---|---|---|---|
| base | 1.3 / 3.7 | 98.9 / 98.4 | 2.9 / 1.7 | 97.8 / 98.5 | 0.0 | 0.0 |
| sup (F/L/B labels) | 86.7 / 95.6 | 6.7 / 2.2 | 90.1 / 91.9 | 4.9 / 4.0 | 89.9 | 90.6 |
| sup+cons | 100 / 100 | 0.0 / 0.0 | 100 / 100 | 0.0 / 0.0 | 100 | 100 |
| cons | 30.7 / 21.5 | 76.2 / 75.8 | 25.5 / 28.6 | 77.5 / 79.1 | 24.9 | 19.7 |
| supall | 100 / 100 | 0.0 / 0.4 | 100 / 100 | 0.4 / 0.1 | 100 | 100 |
| supall+cons | 100 / 100 | 0.0 / 0.0 | 100 / 100 | 0.0 / 0.0 | 100 | 100 |

**Invariant-class accuracy (camera-perspective question, relative context: the answer must be COPIED) on the two
first-person-wording partitions, camera file**, with the invariant eq_err:

| condition | indist invariant | template camera acc | template eq_err | both camera acc | both eq_err |
|---|---|---|---|---|---|
| base | 98.1 / 100 | 99.7 | 0.6 | 98.9 | 1.9 |
| sup | 100 / 100 | 93.3 | 11.7 | 93.6 | 11.3 |
| sup+cons | 100 / 100 | **39.5** | **87.1** | **36.1** | **89.9** |
| cons | 20.2 / 20.3 | 22.3 | 69.1 | 21.6 | 67.7 |
| supall | 100 / 100 | 100 | 0.0 | 100 | 0.0 |
| supall+cons | 100 / 100 | **73.5** | **44.0** | **75.4** | **40.7** |

A-split bias (R% relatum file / R% camera file): base 1.1 / 99.3; sup 38.0 / 8.4; sup+cons 69.1 / 0.3; cons 59.5 / 42.4
(chance-level answers); supall 32.4 / 0.0; supall+cons 83.4 / 0.0. A-split accuracy stays 95.5-100 for every supervised
condition (either reading is accepted there).

**Scoring.**

- **P3 PARTIAL.** As re-read after P2's failure: on indist and object the consistency term takes the residual to zero
  (right 86.7 / 95.6 -> 100 / 100, eq_err 6.7 / 2.2 -> 0.0 / 0.0, every one of the 16 moving cells gold-consistent at
  100), and on the relatum file of the template and both partitions as well (89.9 / 90.6 -> 100). The ">= 20 points"
  clause cannot hold because the gap was 13 / 4; the "within 10 of the labelled orientations" and "eq_err <= 15" clauses
  hold everywhere. The clause "invariant classes stay >= 95 ... same pattern on the template partition" FAILS: on the
  first-person-wording partitions the camera-perspective items, which must be copied, fall from 93.3 (sup) to 39.5 and
  from 93.6 to 36.1, with invariant eq_err 87-90 and 0.9% of orbits consistent. The term closes a 7-point residual at
  seen wording and opens a 54-point hole at unseen wording.
- **P4 FAILS as written, mechanism confirmed in a stronger form.** `cons` alone was predicted to change nothing
  (uniform distributions satisfy the loss). The loss does reach the trivial solution (0.001 at step 50), but the argmax
  of a near-uniform four-way distribution is noise: every class on every partition drops to 18-31 (chance 25), including
  the invariant classes the copier had at 97-100, and eq_err is 60-80. So the trivial solution is real and it destroys
  the base behaviour rather than leaving it; the "within 5 of base" clause fails on every partition.
- **P5 FAILS.** supall vs supall+cons: within 0.4 on indist, object, both-relatum and template-relatum, but template
  camera 100 -> 73.5, both camera 100 -> 75.4 (eq_err 0 -> 44 / 41), and the A-split relatum bias 32.4 -> 83.4. The term
  is not inert when every item is labelled: with labels at all four orientations it still changes what the model does
  on the held-out wording and on the ambiguous A-split, in the same direction as in sup+cons and about half as far.
- **P6 HOLDS for sup and supall, FAILS for sup+cons and supall+cons.** Object is within 5 of indist for every condition
  (the cons collapse included, trivially). Template is within 10 of indist for sup (92.4 vs 100 on ext rel) and supall
  (100), and fails for the two +cons conditions on the camera file (38.6 and 75.5 vs 100). The held-out OBJECTS cost
  nothing; the held-out WORDING of the frame phrase is where the term fails.
- **P7 recorded.** Both files move by more than 10 from base after sup+cons (relatum R% 1.1 -> 69.1, camera R% 99.3 ->
  0.3). Direction: the term pushes the ambiguous relatum-perspective question toward the relative reading (rotate) and the
  camera-perspective question entirely to the intrinsic reading (copy), i.e. toward the conversion each perspective
  received in training. supall+cons goes further on the relatum file (83.4) than sup+cons (69.1).

**Reading.** The consistency term does exactly what it was built to do on the orbit it was trained on, and generalizes
across objects, but it generalizes the WRONG rule across the frame wording. The training pairs say: relatum question +
relative context -> rotate, camera question + relative context -> copy, both with the "camera" / "observer" wording.
With "relative to me" / "facing toward me" (never seen in training, the template partition), the +cons models rotate the
camera-perspective items too, as if "me" were a third observer distinct from the camera, while sup alone keeps copying
them (93). A hypothesis to test on the downloaded predictions (D4 fit restricted to the template partition): if the
best element at each orientation is the gold reflection of the RELATUM question, the model has learned "unfamiliar frame
phrase -> apply the relatum conversion"; if it is rot180 or a swap, the pattern is something else. This is the
reviewer's "does the term buy anything that labels do not" question answered in two parts: at seen wording it buys the
last 7-13 points at the unlabelled orientation (sup+cons = supall there, with 24% fewer labels); at unseen wording it
costs 25-54 points on the invariant classes, and the fully-labelled supall without the term is the only condition at
100 on every partition. Job C (labels at one orientation) tests whether the gain side grows when the label gap is 3
orientations rather than 1.

### Job C complete: labels at ONE orientation (2026-11-30, job 4099 `results/a3_4099_olmo_C_labfront.out`, COMPLETED 0:59:13)

2299 of 7753 training items labelled (front-facing + camera singletons); sup loss 0.000 from step 100; sup+cons loss
fluctuates (cons 0.03-0.45 through step 450) and reaches 0.000 at step 550, i.e. the two terms compete for longer than
with three labelled orientations. sup 19 min, sup+cons 38 min.

| condition | indist: moving at front (labelled) | moving at left/back/right (never labelled) | moving eq_err | invariant | best element at the unlabelled cells |
|---|---|---|---|---|---|
| sup (front only) | 100 / 100 | **0.4 / 0.0** | 99.8 / 99.8 | 100 / 100 | swap L/R at all 12 (relatum ext rel 100, int rel 91-100; camera 93.8-100) |
| sup+cons (front only) | 100 / 100 | **100 / 100** | 0.0 / 0.0 | 100 / 100 | gold at all 16 moving cells, 100 agreement |

Other partitions: sup, object: unlabelled 0.3 / 0.3, template-relatum 0.0, both-relatum 0.0; template camera (invariant)
96.7, both camera 97.0 (eq_err 5). sup+cons, object: 100 / 100 everywhere; template-relatum and both-relatum moving
100; template camera **61.5** (eq_err 61.6, 19% of orbits consistent), both camera **59.6** (eq_err 64). A-split bias
R%: sup 8.3 / 83.2, sup+cons 53.1 / 0.0 (base 1.1 / 99.3); A-split accuracy sup 67.7 / 88.9, sup+cons 99.9 / 100.

**Scoring.**
- **P8 HOLDS**, beyond its wording. Labels at front alone give 0.4 / 0.0 at the three unlabelled orientations (predicted
  <= 70), eq_err 99.8 (>= 20), and the best element is NOT the gold one at 12 of 12 unlabelled cells (>= 3 of 6 per
  orientation): it is swap L/R everywhere. The model learned "relatum question + relative context -> swap left and
  right" as a rule about the FRAME PHRASE and ignores the orientation sentence entirely; with three orientations
  labelled (job A) it had to read the sentence and then extrapolated to the fourth.
- **P9 HOLDS.** sup+cons at the unlabelled orientations 100 / 100 (>= sup + 15 and >= 90), eq_err 0.0 (<= 10), invariant
  100 (>= 95), gold element best at all 16 moving cells. The pairs carry the three conversions the labels never showed
  (swap F/B at back, the two 90-degree reflections at left and right): a 100-point gain from the term at 30% of the labels.
- **P10 PARTIAL, same failure as P3/P6.** Object within 0 of indist for both conditions; template and both within 10
  on the relatum file (moving: 0 vs 0.4 for sup, 100 vs 100 for sup+cons). The camera file of the first-person
  partitions fails again for sup+cons (61.5 and 59.6 vs 100), while sup alone keeps them at 96.7 / 97.0. The hole is
  smaller than with three labelled orientations (39.5 / 36.1 in job A), not larger, so it is not a function of how
  much the term had to supply.

**Reading of A3 so far (OLMo-2-7B, one seed).** Job C is the clean version of the proposal's claim: when the labels
cover one orientation, a model trained on them answers the other three with the one conversion it saw (0 / 0), and the
same model with the orbit-consistency term answers all four with the gold conversion (100 / 100), on seen and on
held-out objects. Job A shows the ceiling of that claim: when labels cover three orientations, language alone already
gives 87-96 at the fourth and the term adds the last 4-13 points. Both jobs show the same cost: the term makes the
camera-perspective answer at an unseen frame wording ("relative to me") rotate when it should copy, 93-97 -> 36-62,
which labels alone never do. The reviewer's "what does the term buy over labels" has a quantitative answer in each
regime, and the limitations section has its first entry: the term generalizes the conversion over objects and
orientations, and over-generalizes it over frame wording. Qwen2.5 replication (`run_a3.sh qwen A|C front`) if the GPU
queue allows; otherwise the report states one model, one seed.

### Qwen2.5-7B-Instruct replication (pre-registered 2026-11-30 23:50, jobs 12536 `run_a3.sh qwen C front` and 12537 `run_a3.sh qwen A`, both pending)

Same code, same partitions, same hyper-parameters, one seed. Qwen2.5 is the A1 copier that CoT turned into a
rot180 "opposite word" model, and the A2 model whose context-only extraction reached 95.6 / 96.6.
- P11 (the positive result replicates). Job C, indist: sup (front only) at the three unlabelled orientations <= 10 and
  sup+cons >= 95, moving eq_err <= 5 for sup+cons; gold element best at all 16 moving cells. Job A: sup at right
  >= 80 (Qwen also extrapolates from three orientations), sup+cons >= 98.
- P12 (the cost replicates with the same sign). On the template and both partitions, camera file, sup+cons is at least
  15 points below sup in both jobs (OLMo: 93.3 -> 39.5 and 96.7 -> 61.5).
- Budget: job C <= 1 h 05, job A <= 1 h 20 (Qwen2.5-7B is the same size as OLMo-2-7B).

**Gemini status 2026-11-30 23:40.** The 3.5 Flash Lite no-thinking run reached 492 rows (one recorded API error after the
retries) before the per-day per-model free-tier quota (`GenerateRequestsPerDayPerProjectPerModel-FreeTier`) stopped it,
so the daily allowance of this model is about 500 requests (today's ~20 smoke requests included). The running
accuracy printed by the runner (78 at 100 items, 52-58 after 350) is a class-mix artefact, because the subset lists each
file's ids in class order; it means nothing until a file is complete. Of the 484 rows inspected, 73 are reasoning preambles cut by the 16-token limit (pred
None) and 55 echo the context (scored by the paper's first-word fallback, 19 of 55 right by accident): 26% non-answers.
Plan: Dec 1 finish rows 493-1000 (same command, resumable); Dec 2 the rescue pass (`--redo-nonanswer --max-tokens 128`,
~130 requests) and the first ~370 items of the thinking-on run (`--thinking low --max-tokens 1024`, output
`results/gemini35lite_think`); Dec 3-4 the rest. Both the strict-protocol and the rescued numbers go in the report.

### Qwen2.5-7B replication results (2026-12-01, jobs 12536 `results/a3_12536_qwen_C_labfront.out` and 12537 `results/a3_12537_qwen_A.out`; COMPLETED 0:50 and 0:59, inside budget)

Answer-token mass 1.000 (OLMo 0.993); LoRA 10.1M params (Qwen's q/k/v/o are narrower). Training loss 0.000 by step
100-200 in every supervised condition.

**Qwen base** (restricted argmax, no training), indist: moving classes 27.3-27.7 / 31.2-31.3, invariant 95.0-98.4 /
93.0-95.3; identity the best element at 15 of 16 moving cells (one cell swap F/B at 59.4 vs identity 56.2), with lower
agreement than OLMo (65-100): the A1 copier with more noise. A-split R% 11.5 / 96.2 (OLMo 1.1 / 99.3).

| job, condition | indist: moving at the unlabelled orientation(s) | moving eq_err | best element there | template camera (invariant) | both camera |
|---|---|---|---|---|---|
| C sup (front only) | 1.3 / 2.7 | 98.2 / 97.9 | swap L/R at 12 of 12 (92-100) | 87.7 | 89.1 |
| C sup+cons (front only) | 100 / 100 | 0.0 / 0.0 | gold at 16 of 16 (100) | **52.7** | **54.7** |
| A sup (F/L/B) | 100 / 100 | 0.0 / 0.0 | gold at 16 of 16 (100) | **28.6** (eq_err 96.4) | **29.9** (96.0) |
| A sup+cons (F/L/B) | 100 / 100 | 0.0 / 0.0 | gold at 16 of 16 (100) | 47.9 (73.3) | 49.6 (70.8) |

Object partition: 100 everywhere for the three conditions that reach 100 on indist; C sup 1.0 / 2.8 at the unlabelled
orientations. Template-relatum and both-relatum (moving): C sup 1.7 / 1.4, all others 99.4-100. A-split bias R%: C sup
17.2 / 81.1, C sup+cons 88.3 / 4.8, A sup 89.7 / 11.9, A sup+cons 96.7 / 19.7 (base 11.5 / 96.2).

**Scoring.**
- **P11 HOLDS.** Job C: sup 1.3 / 2.7 at the three unlabelled orientations (<= 10), sup+cons 100 / 100 (>= 95), eq_err
  0.0, gold best at all 16 cells; the swap-L/R-everywhere rule of OLMo's sup replicates at 12 of 12 cells. Job A: sup at
  right 100 / 100 (>= 80; OLMo 86.7 / 95.6), sup+cons 100. With three labelled orientations Qwen already reaches the
  fourth perfectly from language alone, so on Qwen the term has nothing left to add in the three-orientation regime,
  and the one-orientation regime (0 -> 100) is the only one where it is measurable.
- **P12 HOLDS in job C, FAILS in job A with the opposite sign.** Job C: sup+cons 35 points below sup on both
  first-person camera partitions (87.7 -> 52.7, 89.1 -> 54.7). Job A: Qwen's sup ALONE collapses them to 28.6 / 29.9
  with invariant eq_err 96 and 0 orbits consistent, i.e. the fully-supervised model rotates every camera-perspective
  first-person item, and sup+cons is 19-20 points HIGHER (47.9 / 49.6), not lower. The pre-registered mechanism
  ("the term over-generalizes the conversion over frame wording") is therefore wrong as stated: the over-generalization
  comes from learning the conversion thoroughly, whichever signal teaches it. On OLMo the labels at three orientations
  do not teach it thoroughly (86.7 / 95.6 at right) and the term does, so the hole appears with the term; on Qwen the
  labels alone teach it (100 at right) and the hole appears without the term. Across the four (model, labels) cells the
  first-person camera accuracy is lowest wherever the unlabelled-orientation accuracy is highest without the term.
- Both +cons conditions on Qwen land at 48-55 on the first-person camera items, OLMo's at 40-62; no condition of either
  model recovers the base copier's 90-100 there except OLMo supall (100) and the three sup conditions that do not
  fully learn the conversion (OLMo sup 93 and sup-front 97, Qwen sup-front 88).

**Revised reading of A3 (two models, one seed each).** (1) Labels at one orientation teach one lexical rule (swap
L/R for every relative question) and the orbit-consistency term turns it into the full gold action at all four
orientations, on seen and held-out objects, on both models (0 -> 100). (2) Labels at three orientations already give
the fourth on both models (87-100), so the term's gain there is 0-13 points. (3) Every model that fully learns the
conversion, by labels or by the term, applies it to the camera-perspective question when the frame phrase is the
unseen first-person wording, where the gold answer is a copy; accuracy there falls from 88-100 to 29-62, on both
models. The report states (3) as the main limitation and as a property of fine-tuning on this data, not of the term;
the D4 fit on the downloaded predictions (template partition only) will say which element the models apply there.
The reviewer's "one model, one seed" point is answered for the model axis; the seed axis stays at one.

### Which conversion the collapsed models apply at the first-person wording (2026-12-01, downloaded `results/a3_*_preds.jsonl`, `forest_orbits.py --partition template,both`)

D4 fit on the camera file of the template + both partitions (1,296 ext rel + 200 int rel items; gold = identity, the
answer is copied), best element per orientation and its agreement:

| condition | first-person camera acc | back | front | left | right |
|---|---|---|---|---|---|
| OLMo sup | 92.7 | identity 89.8 | identity 91.4 | identity 92.0 | identity 97.8 |
| OLMo sup+cons | 37.6 | swap F/B 98.5 | swap L/R 99.4 | F<->L,B<->R 85.2 | F<->R,B<->L 63.9 |
| OLMo supall+cons | 75.6 | identity 79.0 | swap L/R 77.5 | identity 77.5 | identity 73.5 |
| OLMo labfront sup+cons | 61.3 | swap F/B 79.6 | swap L/R 100 | identity 60.2 | identity 64.5 |
| Qwen sup | 29.6 | swap F/B 100 | swap L/R 100 | F<->L,B<->R 89.5 | F<->R,B<->L 89.5 |
| Qwen sup+cons | 48.1 | identity 76.2 | swap L/R 95.7 | F<->L,B<->R 66.0 | F<->R,B<->L 71.6 |
| Qwen labfront sup+cons | 53.0 | swap F/B 76.2 | swap L/R 100 | identity 51.2 | F<->R,B<->L 59.0 |

The two fully collapsed models (OLMo sup+cons, Qwen sup) apply, at each orientation, exactly the gold reflection of the
RELATUM-perspective question (swap F/B when the relatum faces back, swap L/R at front, the two 90-degree reflections at
left and right), at 85-100 agreement. They have not learned "rotate when the perspective changes"; they have learned
"frame phrase is camera/observer -> copy, anything else -> apply the relatum's conversion", and "relative to me" / "from
my perspective" falls into the else branch. The partially collapsed models are mixtures of that rule and identity, with
the front cell (swap L/R, the conversion seen in every condition's labels) always the most converted. The hypothesis
written before the download (relatum conversion vs rot180/swap) is settled in favour of the relatum conversion for all
seven conditions. For the report: the models learn a lexical gate on the frame phrase, not the perspective relation,
and the orbit term makes the gate sharper where labels alone left it soft.

**A3 result files** (all in `results/`): condensed logs `a3_2358_olmo_A.out`, `a3_2359_olmo_B.out`,
`a3_4099_olmo_C_labfront.out`, `a3_12536_qwen_C_labfront.out`, `a3_12537_qwen_A.out`;
summaries `a3_{olmo,qwen}_<mode>.json`; predictions `a3_{olmo,qwen}_<mode>_preds.jsonl` (id, data, pred, partition),
re-scorable with `python -I forest_orbits.py --data ../FoREST/Dataset --no-selfcheck --subset [--partition ...] --preds`.

**Gemini 3.5 Flash Lite, no thinking, strict paper protocol** (`results/gemini35lite_nothink_strict.jsonl`, score in
`results/gemini35lite_nothink_strict_score.txt`; 1,000 items, 16-token limit, 197 non-answers of which 110 unparsed):
C relatum ext intr 78.7 / ext rel 33.3 / int intr 93.8 / int rel 31.2 (35 unparsed); C camera 29.6 / 90.2 / 18.8 /
75.0 (38 unparsed); A-split relatum 77.4 (41 unparsed), camera 97.6. The copier pattern of the open models, with the
invariant classes pulled down by the non-answers. G1 is scored on the rescued file (`--redo-nonanswer --max-tokens
128`, running 2026-12-01), which replaces the 197 non-answer rows; the strict file stays as the protocol number.


**Gemini status 2026-12-01 12:50.** The rescue pass (`--redo-nonanswer --max-tokens 128`, started about 12:00) kept 803
rows and re-queried the rest, then met the daily window at once: the per-day quota behaves as a rolling 24-hour window,
so until yesterday's ~490 requests (21:30-23:40) age out only a few slots an hour open, and each took 1-7 polls of 65 s
(3 items hit the 9-attempt limit and were written as ERROR rows, which a resume re-queries). Of the 15 rows that came
back at 128 tokens: 4 context echoes now end in `Answer: X` and parse correctly; 11 are reasoning chains, 7 reaching
`Answer: X` and 4 still cut, where the paper's fallback takes the first direction word of the chain (the context's
word, not an answer). Two fixes in `gemini_qa.py`, picked up by the next run: the redo criterion is now "no `answer:`
anywhere in the reply" (the old "does not start with Answer" would have re-queried every valid echo-plus-answer row on
a resume), and a malformed last line (Ctrl+C mid-write) is dropped instead of crashing the resume. The rescue is
re-run as `--max-tokens 512 --retries 500` (poll until a slot opens rather than write ERROR rows); the thinking run
follows with the same `--retries 500`. Expected: rescue complete tonight when yesterday's slots free (from ~21:30),
thinking run ~300 items tonight, the rest Dec 2-3. The strict rows carry `thinking: auto` with `thought_tokens` None on
all 1,017 rows, so "auto" on 3.5 Flash Lite is no thinking, which is why the no-thinking run used it.

**Correction, 2026-12-01 17:45.** The full 429 body (seen when the first rescue run was interrupted at 12:50) reads
`generate_content_free_tier_requests, limit: 500, model: gemini-3.5-flash-lite ... Please retry in 12h9m32s`
(`retryDelay 43772s`), so the per-day quota resets at a fixed time, about 01:00 local on Dec 2, and is not a rolling
window; the few requests that got through during the day (one per 10-40 polls) are a small refill, not aged-out slots.
Revised schedule: the rescue (184 rows) and the first ~310 items of the thinking run on Dec 2 after 01:00; the thinking
run stalls again until Dec 3 01:00 and finishes that morning. The chained command keeps polling every 65 s (500 polls
= 9 h, so at most one or two items hit the limit before the reset and are written as ERROR rows; a plain resume of the
rescue command after the thinking run picks them up).

### A3 follow-up: consistency-weight sweep (pre-registered 2026-12-01, before submission; reviewer item 16)

The term's weight was fixed at 1.0 in every A3 condition. Reviewer item 16 asks how it was chosen; the honest answer
is "not at all", so one job sweeps it in the setting where the term does the most work: OLMo-2-7B, labels at the front
orientation only (job 4099 is the weight-1.0 point: moving classes at the three unlabelled orientations 100 / 100,
template camera 61.5, both camera 59.6). `run_a3.sh olmo W front 0.1,0.3,3,10` runs sup+cons at the four weights
(~40 min each, 2.7 h of the 4 h budget); outputs `a3_olmo_labfront_w<weight>_sup+cons.json` and `_preds.jsonl`.

Predictions. P13 (threshold, not proportional): every weight >= 0.3 gives >= 95 on the moving classes at the three
unlabelled orientations; the training loss of the weight-1 runs reached ~0 by step 100-200, so the term's gradient is
not the bottleneck. At 0.1 the direction is certain (far above sup's 0.4 / 0.0, i.e. >= 50) but the magnitude is not;
below 95 would mean the weight does matter in the low range. P14 (the collapse tracks the conversion, not the weight):
template-camera accuracy is <= 70 at every weight whose unlabelled moving accuracy is >= 95, and it is higher (>= 75)
at any weight that leaves the unlabelled accuracy below 70. If instead a weight gives >= 95 at the unlabelled
orientations AND >= 80 on template camera, the lexical-gate reading of section 12 is wrong and the collapse is a
side-effect of over-weighting the term. P15 (no cost at the high end): at weight 10 the labelled-orientation moving
accuracy and the invariant classes stay >= 98 and the A-split relatum R% stays >= 60, as at weight 1 (the gold answers
are consistent, so the term never fights the labels). Report use: one sentence in the A3 method ("any weight from 0.3
to 10 gives the same picture" or whatever the sweep says) and one row per weight in the appendix.

**Storage, 2026-12-01 late.** With A3 complete on both models the Qwen2.5-7B weights were removed from the HF cache
(17 GB of blobs behind `models--Qwen--Qwen2.5-7B-Instruct`; OLMo's 17 GB stay for the weight sweep), and the user
removed an unrelated project's 6.8 GB data folder. Home 88 -> 48 GB, so Qwen3-8B (16 GB) fits and the two cancelled
section-13 jobs (`run_qa.sh qwen3`, `run_a2.sh qwen3 ctx`) are resubmitted behind job 65410. Not deleted: the venv
(8.9 GB), the A4 feature arrays (4.5 GB, reproducible but they save GPU hours), dumps (81 MB), `forest_qa/`.

**Weight sweep results (job 65410, scored 2026-12-02).** COMPLETED in 2:37:15 (29 min training + 10 min evaluation
per weight). Condensed log `results/a3_65410_olmo_W_labfront.out`; summaries and predictions
`results/a3_olmo_labfront_w<w>_sup+cons.json` / `_preds.jsonl` (to be copied from the cluster). One run per weight,
all with seed 0, the seed of job 4099 (weight 1), so every difference below is between single runs. The seed drives
the LoRA initialisation and the batch order only; the scene partition is fixed.

| weight | unlabelled-orientation moving acc: indist rel / cam | object rel / cam | template rel | both rel | invariant classes (C-split, every partition) | template camera | both camera | A-split relatum acc / R% | A-split camera acc | sup / cons loss at step 599 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.1 | 100 / 100 | 100 / 100 | 100 | 100 | 100 | 76.1 | 76.1 | 100.0 / 75.0 | 91.7 (Car 88.7, Cow 90.7) | 0.000 / 0.004 |
| 0.3 | 100 / 100 | 100 / 100 | 100 | 100 | 100 | 80.0 | 84.2 | 99.1 / 60.7 | 98.9 | 0.000 / 0.000 |
| 1 (job 4099) | 100 / 100 | 100 / 100 | 100 | 100 | 100 | 61.5 | 59.6 | 99.9 / 53.1 | 100.0 | - |
| 3 | 96.9 / 93.3 | 93.1 / 93.3 | 93.1 | 92.0 | 100 | 49.0 | 42.9 | 97.6 / 89.7 | 99.9 | 0.022 / 0.074 |
| 10 | 98.7 / 97.0 | 99.6 / 96.4 | 100 | 99.7 | 100 | 89.2 | 92.9 | 98.9 / 90.3 | 98.1 | 0.163 / 0.007 |

(labelled-orientation moving accuracy is 100 at every weight and every partition; sup alone at this label set, job
4099: 0.0-0.4 at the unlabelled orientations, template camera 96.7, both camera 97.0.)

P13 FAILED. Weights 0.3 and 10 meet the >= 95 threshold (100 and 96.4-100), weight 3 does not: 92.0-96.9 across the
six moving-class readings, five of them below 95. Weight 0.1 gives 100 (direction predicted, magnitude at the ceiling).
The curve is not "threshold then flat": it dips at 3 and recovers at 10. The large weights slow the supervised fit
within the 600-step budget (single-batch sup loss 0.022 at weight 3 and 0.163 at weight 10 at the last step, against
0.000 at <= 1) without costing labelled accuracy. Whether the 3-8 point dip at weight 3 is a weight effect or a seed
effect cannot be told from one run.

P14 FAILED, and the refutation clause fires. Template camera is 76.1 / 80.0 / 61.5 / 49.0 / 89.2 at weights 0.1 /
0.3 / 1 / 3 / 10, with the conversion learned (unlabelled moving >= 92) at every weight. The first clause (<= 70
wherever unlabelled moving >= 95) fails at 0.1, 0.3 and 10; the refutation clause (>= 95 unlabelled AND >= 80 template
camera) is met at 0.3 (100 and 80.0) and clearly at 10 (96.4-100 and 89.2; both camera 92.9). The pre-registration
offered two readings and the data fit neither: the collapse is not forced by learning the conversion (weight 10
learns it and keeps 89 on the first-person wording), and it is not a side-effect of over-weighting the term either
(the largest weight is the best, the mid weights the worst). What survives of section 12: every run that learns the
conversion loses something on the first-person camera wording relative to sup alone (96.7), and the D4 fit still shows
the relatum conversion on part of those items (eq_err 20.2 at weight 10 against 5.0 for sup). What does not survive:
the size of the loss. It ranges from 7 to 48 points across five single runs with no monotone relation to the weight,
so the 61.5 of section 12 and the README is one draw from a wide run-to-run distribution, and the weight-10 run
differs in kind as well as degree: its loss is confined to the unlabelled orientations (labelled 99.6, unlabelled
85.7), whereas at weight 1 the labelled orientation collapsed too (52.1 / 64.6). The qualified claim for the report:
"learning the conversion from one labelled orientation leaves the first-person-wording items between 49 and 89 across
five runs (sup alone: 96.7); the loss is real in every run but its size is not controlled by the weight".

P15 holds. At weight 10 the labelled-orientation moving accuracy and the invariant classes are 100 on every C-split
partition, the A-split is 98.9 / 98.1, and the relatum R% is 90.3. The pre-registration's premise was wrong on one
point: it said R% >= 60 "as at weight 1", but the weight-1 value was 53.1; R% is 75.0 / 60.7 / 53.1 / 89.7 / 90.3
across the weights, so the high weights push the ambiguous A-split relatum items towards the relative reading more
firmly, and the criterion holds by a wide margin for reasons the pre-registration did not anticipate. Side effect at
the low end: weight 0.1 leaks some relatum conversion into the A-split camera items (Car 88.7, Cow 90.7, R% 12-18),
which no other weight does.

Report use: the sentence planned in the pre-registration ("any weight from 0.3 to 10 gives the same picture") is
replaced by: the unlabelled-orientation result (0 -> >= 92) holds at every weight from 0.1 to 10; the
first-person-wording cost is present at every weight but its size (49-89) is not a monotone function of the weight.
The appendix table is the one above. Section 12's "lexical gate" paragraph and the README's A3 paragraph are qualified
accordingly (README updated with this entry; the report text is not yet written).

Proposed seed check (NOT submitted; the user decides). The sweep's main finding (template camera 49-89 across single
runs) is uninterpretable without the run-to-run spread. `run_a3.sh` now takes an optional 5th argument with seeds, so
`sbatch run_a3.sh olmo W front 1,10 1,2` runs weights 1 and 10 at seeds 1 and 2 (four runs, 2.7 h; outputs
`a3_olmo_labfront_w<w>_s<seed>_sup+cons.json` / `_preds.jsonl`), giving three seeds per weight with the seed-0 runs.
Predictions, pre-registered now: S1: unlabelled moving >= 92 in all four runs (the conversion result is robust to the
seed). S2 (the P14 spread is seed noise): the three template-camera values at weight 1 span >= 15 points, and the
weight-1 and weight-10 ranges overlap. The alternative, all three seeds at weight 1 within 10 points of 61.5 and all
three at weight 10 within 10 points of 89.2 with no overlap, would mean a large weight really does protect the
first-person wording, and the report would say so. S3: A-split relatum R% >= 80 in both weight-10 seeds (the high
weight's preference for the relative reading on the ambiguous items is systematic, not a seed-0 accident).

### Section 13 scoring: Gemini 3.5 Flash Lite, thinking off, rescued file (G1; 2026-12-02)

The rescue pass finished on the morning of Dec 2 after the 01:00 quota reset (184 rows re-queried at 512 tokens,
accuracy on those 184: 61.4). `results/gemini35lite_nothink.jsonl` now holds 1,000 rows, one per subset item, no ERROR
rows, no duplicates; 6 rows (0.6%) are reasoning chains still cut at 512 tokens and keep the paper's fallback (first
direction word). Scored with `python -I forest_orbits.py --data ../FoREST/Dataset --no-selfcheck --subset --preds
results/gemini35lite_nothink.jsonl`, saved as `results/gemini35lite_nothink_score.txt`. The thinking run started right
after and reached 325 of 1,000 items (all of C relatum and 77 of C camera; running accuracy 72.3) before the day's quota
closed again; it resumes after 01:00 on Dec 3 and, at 500 per day, finishes on the morning of Dec 4, one day later than
the Dec 1 schedule said.

| file (subset) | class | strict 16-token | rescued 512-token |
|---|---|---|---|
| C relatum | external intrinsic (invariant) | 78.7 | 85.2 |
| C relatum | external relative (moving) | 33.3 | 46.3 |
| C relatum | internal intrinsic (invariant) | 93.8 | 93.8 |
| C relatum | internal relative (moving) | 31.2 | 43.8 |
| C relatum | all | 56.9 | 66.1 |
| C camera | external intrinsic (moving) | 29.6 | 44.4 |
| C camera | external relative (invariant) | 90.2 | 93.8 |
| C camera | internal intrinsic (moving) | 18.8 | 37.5 |
| C camera | internal relative (invariant) | 75.0 | 75.0 |
| C camera | all | 58.7 | 67.9 |
| A relatum | all (R% / I%) | 79.4 (14 / 86) | 89.5 (23-27 / 73-77) |
| A camera | all (R% / I%) | 97.6 (96 / 4) | 98.0 (96 / 4) |

G1 (written for "Gemini 2.5 Flash"; scored on the model actually run, 3.5 Flash Lite, as the section's model note
says) PARTLY holds. Clause 1 holds: the four moving-class cells are 37.5-46.3, inside the predicted 30-55. Clause 2
holds in 3 of 4 cells: invariant classes 85.2 / 93.8 / 93.8, but C-camera internal relative is 75.0 (16 items, 4
orbits: one orbit is the difference). Clause 3 FAILS: rot180 (the opposite word) is the best D4 element at the
"facing away" (back) orientation in 1 of the 4 moving cells (C camera external intrinsic, 59.3), not >= 2. The
dominant departure is different and more interesting: on the relatum-perspective relative items the best element is
swap L/R at back (63.0 external, 75.0 internal) as well as at front (81.5 / 100, where it is the gold), i.e. the model
mirrors left and right whenever the question is asked from the relatum's perspective and ignores the facing direction.
That is the same rule the one-orientation LoRA learned from labels alone in job 4099 ("swap left and right everywhere").
At left and right the fits are weak (44-52 for rot90 / identity), so there the answers are closer to noise than to any
single rule. On the camera-perspective moving items the model mostly copies (identity best at front and right, 85.2 /
55.6) with rot180 at back.

What the rescue changes in the Gemini story: the strict 16-token protocol under-reported the model by 11-19 points on
the moving classes and 6.5 on one invariant class, because a fifth of its replies were reasoning chains rather than
refusals; with room to finish, those chains are right about 45% of the time on the moving classes. The qualitative
picture is unchanged: Gemini 3.5 Flash Lite without thinking is a partial copier (moving classes 37-46 against 75-94
invariant) and well below Qwen2.5's context-only extract+rotate pipeline on the same subset (G3 is scored when the
thinking run is in; the subset re-score of the open models is still to be run). G2 waits for the thinking file.

### Section 13 scoring: Qwen3-8B (jobs 66158 and 66159, 2026-12-02)

Both jobs COMPLETED on the first try after the storage clean-up (22 min including the 16 GB download, 51 min). Condensed
logs `results/qa_66158_qwen3.out`, `results/a2_66159_qwen3_extctx.out`; prediction files `qwen3_qa_*.jsonl` and
`qwen3_extctx_*.jsonl` still to be copied from the cluster. Both runners pass `enable_thinking=False` through the chat
template, so this is Qwen3-8B in its no-thinking mode, the only mode run (as planned on 2026-11-30).

**Q1 FAILED** (one clause of three holds). Qwen3-8B one-word zero-shot on the full C-split files:

| file | ext intr | ext rel | int intr | int rel | all | copy baseline |
|---|---|---|---|---|---|---|
| C relatum (moving = relative classes) | 59.9 | 25.9 | 82.8 | 27.0 | 44.3 | 62.5 |
| C camera (moving = intrinsic classes) | 26.4 | 50.8 | 30.9 | 66.0 | 40.9 | 65.5 |

The moving classes are 25.9-30.9, inside the predicted 25-33, but the invariant classes are 50.8-82.8 instead of
>= 88, and identity is the best D4 element at 6 of the 16 moving cells, not >= 12: rot180 (the opposite word) is best
at 7 (all four "facing away" cells plus two "facing left" cells and the relatum external-relative "front" and "right"
cells), swap L/R at 3. The agreement of the best element is 40-65 almost everywhere, so no single rule fits well.
Qwen3-8B without thinking is therefore not a copier like OLMo-2 and Qwen2.5 zero-shot (identity at 15-16 of 16 cells,
invariant eq_err 0-18); it answers below the copy baseline on both files and its invariant classes are not invariant
(eq_err 42 / 24 on the relatum file, 57 / 48 on the camera file). The pattern is the one the prompting ladder found for
Qwen2.5 with four examples (job 66387547: 47.3 / 60.1, rot180 at the facing-away orientation of 7 cells, invariant
classes falling to 62-82): a model that stops copying does not start rotating; it moves to an orientation-insensitive
mirror and loses the invariant classes on the way. A-split: 43.3 / 60.1 with no clean reading bias (R% 37-68 relatum,
65-73 camera), against 93-95 for the copiers.

Probes (5 seeds, test scenes, zero variance across seeds): relation 100, orientation 99.9, answer 85.3 (relatum) /
87.5 (camera); Qwen2.5 zero-shot had 88.7 / 93.1, OLMo 55-72 on the moving classes. On the relatum file the answer
probe's D4 fit recovers the gold conversion at three of the four orientations of the external-relative class (swap F/B
79.2 at back, F<->L,B<->R 79.2 at left, F<->R,B<->L 72.5 at right; identity 79.2 at front where the gold is swap L/R
60.7), and probe eq_err is 24.6 / 22.4 against 59.5 / 69.4 for the text. The A1 reading holds for a third model: the
orientation and the relation are linearly decodable and partly combined in the residual stream, and the one-word
output does not use them.

**Q2 HOLDS**, above the predicted range. Context-only extract+rotate: 100.0 on every class of all four files (Qwen2.5:
87.5-98.7 on the moving classes, OLMo 79-83), extraction 100 per field (context_perspective 98.7-100; the 1.3% of
"observer"-style misreads on the camera file are corrected by the rotator's same-frame rule), 0 end-to-end errors,
mean 27 generated tokens. On the A-split the extractor reads the context perspective as camera for 92-93% of the
items and the rotator's output is accepted under either reading (100.0, R% 98-100). For the report (RQ2): the third
model gives the cleanest version of the A2 result. Reading the scene is solved (five fields at 100); producing the
rotated answer end to end is not (26-31 on the moving classes); the gap is the rotation, and for this model the
one-word protocol also destroys the invariant classes the extractor keeps at 100.

Remaining section-13 items: G2 and G3 when the Gemini thinking file completes (Dec 4 morning); the subset re-score of
the open models for G3 can be run now from the jsonl files in `results/` (`forest_orbits.py --subset --preds`).

### Stage 2c (pre-registered 2026-12-02, before submission): learned equivariant readouts on top of the exact composition

Why. Every Stage 2 head already composes exactly (R^T d after Gram-Schmidt); frame and the VN heads differ only in how
the three arrows are read from the features. Stage 2b located the VN heads' loss to frame on noisy features in one
place, the locatum readout (d_err 17.2-17.7 deg against frame's 15.3, K = 8 lifts with trust pooling against a single
lift), while liefu3's relatum readout is better than frame's on the up arrow (u_err 7.46 vs 8.38, every seed) and equal
on the front arrow (9.58 vs 9.58). So the "future work" item of Stage 2b is a concrete head: `hyb3` = liefu3's relatum
side (K lifts, VN mixing, cross-bank bracket, trust pooling) with frame's single-lift locatum readout. `vnd3` = vn3's
relatum side with the same locatum readout, to isolate the bracket's share. Both are in `train_head3.py` (the older
heads' construction is unchanged, so their seeds still reproduce); `run_c3_hyb.sh olmo` trains frame, vn3, liefu3,
hyb3, vnd3 on the same node (5 seeds, 2000 steps, readout + span1, last token then number tokens, ~2 h on 8 CPUs) and
runs `paired_compare.py` against frame, liefu3 and vnd3. This is the user's "can VN layers win anywhere" question in
the only form the FoREST-C setting allows: not against the exact composition, which is the correct function, but as
learned equivariant denoisers of the readouts that feed it.

Predictions. H1 (the result the rule is written for): on last-token features hyb3 beats frame by +0.5 to +1.5 points,
p < 0.05, item-bootstrap win >= 0.95 on at least 3 of 5 seeds, with d_err within 0.5 deg of frame's 15.3 and u_err at
liefu3's level (<= 7.8). If instead hyb3 <= frame, the relatum-side improvement does not reach the six-way answer and
the Stage 2 headline ("decomposition is the result, the neuron type does not matter") stands with one more ablation
behind it. H2: vnd3 lands between vn3 and hyb3, closer to hyb3 (most of the gain is the locatum readout, the bracket
adds the up-arrow part, <= 0.5 points). H3: number tokens stay at the ceiling, everything 99.4-99.8, no difference
measurable (p > 0.05 for every pair). H4 (equivariance): hyb3's eq_dev is within 0.5 deg of frame's 14.7, i.e. the
VN heads' extra 2.3-3.0 deg of eq_dev in Stage 2 was also a locatum-readout effect. Report use: one paragraph in the
Stage 2 ablations either way; if H1 holds, the A4 story gains the sentence "VN layers help as readout denoisers in
front of an exact composition, by about a point on noisy features".

A3 seed check (same day, pre-registered S1-S3 above under "Proposed seed check"): `sbatch run_a3.sh olmo W front 1,10 1,2`,
now approved by the user; both jobs are submitted together (the CPU job and the GPU job are on different partitions).

### Stage 2d (pre-registered 2026-12-02, before submission): the "corners" rendering, where the frame must be composed, not read

The user's question "where would VN or Lie layers win?" answered in the only form FoREST-C allows. Every synthetic
item has a computable gold, so an exact head always exists; what can change is whether the *input* states the frame
directly. Rendering `corners` (`forest_c3_generator.py --render corners`): the relatum's yaw and pitch are never
stated. The text gives, from the relatum's centre, the camera-frame bearing and elevation of three of its corners,
named in its own frame (front-left-top, front-right-bottom, back-left-bottom), plus the locatum's bearing and
elevation as before (eight numbers in all). The hidden theta / psi define every label and every orbit rotation, so
`c3_data.py`, `train_head3.py`, the xscenes / extrapolation split and the equivariance metrics are reused unchanged.
In body coordinates the corners are (1,1,1), (1,-1,-1), (-1,1,-1) up to scale, so the frame is a fixed LINEAR
combination of the three stated arrows: f ~ c1 + c2, l ~ c1 + c3, u ~ -(c2 + c3). Generator selftest: the frame is
recovered from the rounded stated corners to < 1.5 deg on 300 random poses (whole-degree rounding of six numbers);
the 40-scene local smoke gives 289 items, balanced bins, naive_wrong 0.28, contexts of ~150 words, frame recovered to 0.7 deg at worst. This is the setting
Vector Neurons were designed for (equivariant linear combination of a set of arrows): a VN head reads K arrows and
VNLinear expresses the combination exactly, while frame's single lift has to learn it inside a free MLP from the
LLM's last-token state. Jobs: `run_c3c_feats.sh olmo` (GPU, ~15 min: generate base 2000 + orbits 500x8 / 500x7 /
500x8 / 300x8 with seeds 10-14, zero-shot six-way on the base set, last-token features of the four orbits; no
number-token features, by design) then `run_c3c_heads.sh olmo` (CPU, ~1.5 h: merge, mlp / frame / vn3 / liefu3 /
hyb3 / vnd3, 5 seeds, readout + span1, paired vs frame, mlp, vnd3).

Predictions. Z1: OLMo-2 zero-shot six-way on the corners base set is at chance (<= 20; 16.7 for six bins), as with
the angle rendering (16.8), most likely the same "Below" column. C1: every head is lower than on the angle
rendering's last-token features (frame 78 there): frame lands between 50 and 72; if frame is >= 75 the extra
indirection cost nothing and the rendering did not do its job. C2 (the claim this stage exists for): a VN head (hyb3
or vn3) beats frame by >= 2 points on last-token accuracy, p < 0.05, item-bootstrap win >= 0.95 on at least 3 of 5
seeds, with f_err and u_err at least 2 deg lower than frame's and d_err tied (hyb3 within 0.5 deg of frame). My
honest probability is about one half. If instead frame ties or wins, the finding is that a free lift on LLM features
learns the linear combination as well as the equivariant layers do even when the frame is only implicit, which
settles the VN question for this project with a second controlled negative result. C3: mlp is >= 8 points below the
best structured head (structure matters here too). C4: the VN heads' eq_dev is at or below frame's (the reverse of
Stage 2, where frame was 2.3-3.0 deg better), because the equivariant combination is exact for them and learned for
frame. Report use: one paragraph plus one table row set in the A4 Stage 2 section, under the heading of where
equivariant layers do and do not pay; the generator option ships either way.

Upload: `forest_c3_generator.py`, `run_c3c_feats.sh`, `run_c3c_heads.sh` (`train_head3.py` is already there from
Stage 2c). The feats job queues behind the A3 seed check on the single GPU slot; the heads job is chained with
`--dependency=afterok`.

### Stage 2c results: the hybrid ties frame; the whole vn3 gap was the locatum readout (2026-12-02 afternoon, job 100876, `results/c3hyb_100876_olmo.out`)

Job: 1 h 34 min on 8 CPUs; selftest passed for every head including hyb3 and vnd3 (invariance from the lifts < 1e-6).
frame / vn3 / liefu3 reproduce job 66259349's means within the node-level tolerance noted in Stage 2b (frame 77.86,
vn3 75.47, liefu3 77.16 vs 78.09 / 75.18 / 76.50). All comparisons below are within this job.

Last token (noisy), xscenes test, 5 seeds:

| head | acc | acc_out | f_err | u_err | d_err | eq_dev | eq_err90 | d acc vs frame (p) | bootstrap >= 0.95 |
|---|---|---|---|---|---|---|---|---|---|
| frame | 77.86 +- 0.72 | 73.47 | 9.5 | 8.2 | 15.2 | 14.70 | 0.181 | | |
| vn3 | 75.47 +- 0.92 | 69.12 | 10.0 | 8.2 | 17.9 | 17.24 | 0.229 | -2.39 (0.012) | 0/5 |
| liefu3 | 77.16 +- 1.37 | 71.95 | 9.3 | 7.4 | 17.0 | 15.78 | 0.209 | -0.70 (0.39) | 0/5 |
| vnd3 (vn3 relatum + single-lift locatum) | 77.23 +- 1.19 | 72.76 | 10.1 | 8.5 | 15.4 | 15.16 | 0.199 | -0.63 (0.46) | 1/5 |
| hyb3 (liefu3 relatum + single-lift locatum) | 78.00 +- 0.72 | 74.29 | 9.6 | 7.5 | 15.5 | 14.24 | 0.186 | +0.14 (0.82) | 1/5 |

Number tokens (clean): frame 99.71, vn3 99.53, liefu3 99.59, hyb3 99.48, vnd3 99.64; eq_dev 2.46-2.60 for all; the
only pair at p < 0.05 is liefu3 vs frame, -0.11 with item-bootstrap win rates 0.10-0.38, i.e. a ceiling effect, not a
difference anyone can use.

H1 FAILED. hyb3 ties frame: +0.14 +- 1.22, p 0.82, one bootstrap win in five; acc_out +0.81, p 0.35. The two readout
predictions attached to H1 both held: d_err 15.5 vs frame's 15.2 (within 0.5) and u_err 7.5 (<= 7.8, against frame's
8.2, lower on every seed). So the mechanism was read correctly and the accuracy conclusion was wrong: a 0.8-deg better
up arrow is worth nothing at the six-way answer once the locatum readout is matched. H2 holds: vnd3 (77.23) sits
between vn3 (75.47) and hyb3 (78.00) and closer to hyb3; the bracket's share, hyb3 - vnd3, is +0.77 (p 0.20), a little
above the predicted <= 0.5 and not significant. H3 holds in substance (everything 99.5-99.7 on clean features), with
the one p < 0.05 pair noted above. H4 holds: hyb3's eq_dev is 14.24 against frame's 14.70 (-0.46, p 0.22), so the
2.5 deg of extra eq_dev that vn3 carried in Stage 2 was the locatum readout too.

What the stage settles. The entire vn3-frame gap on noisy features (-2.39 points, +2.5 deg eq_dev, +0.048 flip rate)
is the K-lift trust-pooled locatum readout; replace it with frame's single lift and the VN relatum side is exactly as
good as frame's (vnd3 -0.63 p 0.46; hyb3 +0.14 p 0.82). The equivariant machinery on the relatum side neither helps
nor hurts the answer. The one measurable effect of the Lie bracket survives and sharpens: at equal accuracy, hyb3 is
more equivariant than the same head without the bracket (eq_dev -0.92 +- 0.37, p 0.005; eq_err90 -0.013 +- 0.008,
p 0.026; seed-level tests, 5 seeds) and than liefu3 (eq_dev -1.54, p 0.004). This is the Stage 2 analogue of the
Stage 1 vnhyb-vs-decomp result (same accuracy, lower eq_dev and flip rate), with the bracket in the role of the trust
gate: the structured layer buys consistency across the orbit, not accuracy. It is a weaker claim than Stage 1's (5
seeds, seed-level p values, no item bootstrap for the equivariance columns) and is reported as such.

Why the locatum bank lost. The trust-pooled K-lift readout has to learn which of eight lifted arrows to believe from a
Gram matrix, with no equivariant mixing to help it (the locatum bank is unmixed in vn3 by design, because the pair
action turns it by H, not g); a single lift trained with the cosine readout loss is the simpler estimator and wins by
2.5 deg. The relatum banks do get mixing and the bracket, and there the K-lift readout matches or beats a single lift
(u_err 7.5 vs 8.2). So the lesson is narrower than "VN hurts": K-lift pooling without mixing hurts, mixing with the
bracket gives a better arrow, and neither changes the six-way answer on this task.

Report use. Stage 2 headline unchanged ("decomposition is the result; the neuron type does not change the answer"),
now with the gap fully attributed. One added sentence: the cross-bank Lie bracket makes the head measurably more
equivariant at equal accuracy (eq_dev -0.9 deg, flip rate -0.013), mirroring the Stage 1 VN result. Stage 2d (the
corners rendering, jobs 101750 / 101751) is the remaining test of whether the VN relatum side can pull ahead when the
frame is only implicit in the text.

### Seed check results: the first-person cost is a property of the run, not of the weight (2026-12-02 afternoon, job 100875, `results/a3_100875_olmo_W_seeds.out`)

COMPLETED in 2:36 (29 min training + 10 min evaluation per run). Weights 1 and 10 at seeds 1 and 2, with the seed-0
runs (jobs 4099 and 65410) giving three seeds per weight. The seed drives the LoRA initialisation and the batch order;
the scene partition is the same in every run. Prediction files `a3_olmo_labfront_w{1,10}_s{1,2}_sup+cons.json` /
`_preds.jsonl` are on the cluster, to be copied with the other sweep files.

| weight | seed | unlabelled-orientation moving acc (6 readings) | invariant classes (C-split) | template camera (labelled / unlabelled) | both camera | A-split relatum acc / R% | sup / cons loss at step 599 |
|---|---|---|---|---|---|---|---|
| 1 | 0 (job 4099) | 100 x 6 | 100 | 61.5 (52.1 / 64.6) | 59.6 | 99.9 / 53.1 | - |
| 1 | 1 | 100 x 6 | 100 | 86.1 (98.1 / 82.1) | 83.3 | 93.9 / 56.2 | 0.000 / 0.000 |
| 1 | 2 | 100 x 6 | 100 | 92.5 (99.2 / 90.3) | 92.3 | 98.3 / 86.8 | 0.002 / 0.001 |
| 10 | 0 (job 65410) | 96.4-100 | 100 | 89.2 (99.6 / 85.7) | 92.9 | 98.9 / 90.3 | 0.163 / 0.007 |
| 10 | 1 | 100 x 6 | 100 | 68.5 (67.3 / 68.9) | 66.2 | 99.6 / 95.1 | 0.017 / 0.002 |
| 10 | 2 | 100 x 6 | 100 | 73.2 (81.7 / 70.3) | 72.4 | 97.0 / 88.6 | 0.002 / 0.001 |

S1 holds: the moving classes are 100 at the three unlabelled orientations in all four new runs, on every partition
(the only sub-100 readings in the whole sweep remain weight 3 and weight 10 at seed 0, which now look like the fat
lower tail of one run rather than a weight effect). S2 holds, and decisively: the three weight-1 values of template
camera span 31 points (61.5-92.5) and the three weight-10 values span 21 points (68.5-89.2); the ranges overlap almost
entirely; means 80.0 +- 16 (weight 1) and 77.0 +- 11 (weight 10). The alternative (all three seeds within 10 points of
61.5 and 89.2 respectively) is refuted on both sides. S3 holds: weight-10 relatum R% is 95.1 and 88.6 (>= 80), so the
high weight's preference for the relative reading on the ambiguous A-split items is systematic; at weight 1 the same
quantity is 53.1 / 56.2 / 86.8, i.e. seed-dependent.

What this changes in the A3 story. (1) The 61.5 that section 12 and the README reported for the weight-1,
one-orientation condition was the worst of three draws; the central value is about 80, and the honest statement is
"learning the conversion from one labelled orientation costs 7-38 points on the held-out first-person wording
(sup alone: 96.7), the size depending on the training run and not on the weight". Over the nine single-orientation
sup+cons runs now available (weights 0.1, 0.3, 1 x3, 3, 10 x3) template camera is 76.1, 80.0, 61.5, 86.1, 92.5, 49.0,
89.2, 68.5, 73.2: mean 75.1, SD 13.5, no trend with the weight. (2) The "difference in kind" I noted for the weight-10
seed-0 run (loss confined to the unlabelled orientations, labelled orientation intact) is also a run property: weight-1
seeds 1 and 2 show the same pattern (98-99 labelled, 82-90 unlabelled), while weight-10 seed 1 collapses both
(67 / 69) the way weight-1 seed 0 did (52 / 65). (3) The unlabelled-orientation result (0 -> 100) is the robust part:
nine of nine runs at >= 96, seven of nine at exactly 100. (4) The Qwen2.5 replication's single weight-1 run (job
12536, template camera collapse to the 40s-60s) should be read with the same spread in mind; it was not re-seeded.

Report use. The A3 limitation paragraph now reads: every run that learns the conversion from one labelled orientation
loses part of the first-person-wording camera items (range 49-93 over nine runs, mean 75, against 96.7 for labels
alone), the loss is always a relatum-conversion applied where it should not be (D4 fit), and its size is not
controlled by the consistency weight; three seeds at each of two weights put the run-to-run SD at about 13 points.
A3 is now CLOSED for good; the remaining open items are Stage 2d (jobs 101750 / 101751) and the Gemini thinking file.

### Stage 2d results, part 1: generation and zero-shot on the corners rendering (2026-12-02, job 101750, `results/c3cfeats_101750_olmo.out`)

17 min on one GPU. Generator selftests passed on the cluster (frame recovered from the three rounded corner directions
to < 1.5 deg). Files: base 2000 scenes, orbits rel 3643 / pitch 3238 / loc 3374 / scene 2261 items (357 / 262 / 626 /
139 near-boundary copies dropped), bins balanced within 10% in every file, naive_wrong 0.35-0.40, every invariant
checked (locatum fixed in the relatum and pitch orbits, relatum fixed in the locatum orbit, answer invariant in the
scene orbit). Contexts carry eight numbers and about 150 words. Last-token features (n, 4096) written for the four
orbits and the base set.

Z1 holds. OLMo-2-7B-Instruct zero-shot six-way on the corners base set: 12.7 (chance 16.7), and 10.8-13.5 on the four
orbit files. The confusion matrix is again a single column: every parsed answer is "Below" (1381 of 2000), and the
remaining 31% are explanations cut by the 8-token budget ("none"), up from 2.5% unparsed on the angle rendering: with
the frame only implicit, the model more often starts to reason instead of answering. So the implied-frame task is
unreadable to the model in text, exactly as the stated-frame task was, and the heads (job 101751, running) are again
measured against a floor of a constant answer.

### Stage 2d results, part 2: the heads on the corners rendering (2026-12-02, job 101751, `results/c3cheads_101751_olmo.out`)

41 min on 8 CPUs; selftests passed; merged file 12,516 items, 1800 scenes; xscenes split 7494 train / 2496 test
(624 out of the theta range, 903 naive_wrong, 1681 same-scene pairs). Last-token features only, 5 seeds, readout +
span1 for the structured heads, out + span1 for the mlp.

| head | acc | acc_out | f_err | u_err | d_err | eq_dev | eq_err90 | d acc vs frame (p) | bootstrap >= 0.95 |
|---|---|---|---|---|---|---|---|---|---|
| mlp | 60.32 +- 2.84 | 56.92 | - | - | - | 30.84 | 0.406 | -17.38 (<0.001) | 0/5 |
| frame | 77.70 +- 0.90 | 77.76 | 14.7 | 17.6 | 13.5 | 21.30 | 0.274 | | |
| vn3 | 74.30 +- 0.47 | 68.43 | 16.9 | 18.1 | 15.4 | 24.26 | 0.348 | -3.40 (<0.001) | 0/5 |
| liefu3 | 77.00 +- 1.33 | 73.81 | 16.5 | 11.9 | 14.7 | 21.76 | 0.314 | -0.70 (0.19) | 0/5 |
| vnd3 | 76.39 +- 0.50 | 70.64 | 16.6 | 18.1 | 13.5 | 23.46 | 0.321 | -1.31 (0.036) | 0/5 |
| hyb3 | 78.63 +- 0.77 | 74.42 | 16.2 | 12.0 | 13.4 | 20.70 | 0.286 | +0.93 (0.14) | 2/5 |

For comparison, the angle rendering (job 100876, same heads, same seeds): frame 77.86 (f 9.5, u 8.2, d 15.2), hyb3
78.00, vnd3 77.23, vn3 75.47, mlp 70.35 (job 66250765).

C1 FAILED. frame is 77.70 on the corners rendering against 77.86 on the angle rendering: making the frame implicit
cost the exact head nothing at the answer. It did change what the head reads: the frame arrows are harder (f_err
9.5 -> 14.7, u_err 8.2 -> 17.6) and the locatum is easier (d_err 15.2 -> 13.5; the locatum numbers now sit at the end
of a longer context), and the two effects cancel in the six-way bin. By the pre-registered criterion the rendering
"did not do its job" for the exact head: a free lift on the last-token state learns the linear combination of three
stated arrows as well as it reads a stated angle.

C2 FAILED. hyb3 is the best head, +0.93 over frame, p 0.14, bootstrap win >= 0.95 on 2 of 5 seeds (higher than frame
on 3 seeds, lower on 2), and it is worse out of the training range (74.4 vs 77.8, p 0.016): every VN head extrapolates
worse than frame here (vn3 -9.3, vnd3 -7.1, liefu3 -3.9 on acc_out). The readout clause split: hyb3's up arrow is 5.6
deg better than frame's (12.0 vs 17.6), its front arrow 1.5 deg worse (16.2 vs 14.7), its locatum tied (13.4 vs 13.5).
So the equivariant layers read the implicit frame better on one arrow and the answer does not move enough.

C3 holds, strongly. The unstructured MLP is 17.4 points below frame and 18.3 below hyb3 (p < 0.001, bootstrap 1.000
on every seed), against 7.5 on the angle rendering; its eq_dev is 30.8 against 21.3. When the frame is implicit, the
cost of having no geometric structure more than doubles. This is the clean positive result of the stage: the
decomposition (read arrows, compose exactly) is worth 17 points over a free head on this input, whichever way the
arrows are read.

C4 holds for hyb3 only. hyb3's eq_dev is 20.70 against frame's 21.30 (-0.60, p 0.09, lower on 5 of 5 seeds but not
significant at the seed level); vn3, vnd3 and liefu3 are all less equivariant than frame (+3.0 / +2.2 / +0.5, all
p <= 0.008). The predicted reversal did not happen for the VN heads in general, only for the one with both the single
lift locatum and the bracket.

The bracket, now at the answer level. hyb3 vs vnd3, the same head with and without the cross-bank bracket: +2.24 +-
0.46 points (p < 0.001, item-bootstrap win >= 0.95 on 4 of 5 seeds, 0.948 on the fifth), acc_out +3.78 (p 0.008),
eq_dev -2.76 deg (p < 0.001), and the mechanism is where Stage 2b said it would be: u_err 12.0 vs 18.1 on every seed.
On the angle rendering the same comparison was +0.77 (p 0.20): the up arrow was already readable (8.2 deg) and the
bracket had little to add. On the corners rendering the up arrow has to be assembled from two stated corners
(u ~ -(c2 + c3)), and the bracket, which computes F x U and feeds it back, is the layer that does the assembling.
This is the first place in the project where the Lie bracket changes the six-way answer, and it is a within-family
result (bracket vs no bracket), not a win over the exact head.

What Stage 2d settles for the user's question ("where would VN or Lie layers win?"). (1) Against the exact
composition: nowhere on FoREST-C, not even when the frame must be inferred from parts; the free lift absorbs the
inference (C1) and the best VN head is a non-significant +0.9 that loses out of range (C2). (2) Against no structure:
the structured heads' margin grows from 7.5 to 17.4 points when the frame is implicit (C3), so the equivariant
decomposition is what matters, and it matters more the less the input hands over. (3) Within the equivariant family:
the Lie bracket is worth +2.2 points and 2.8 deg of eq_dev exactly when the frame arrows must be composed from stated
non-axis directions, and nothing when they are stated directly. Report use: Stage 2d is one paragraph and the table
above in the A4 Stage 2 section, under "where equivariant layers pay and where they do not"; the generator option
`--render corners` ships with the code. All pre-registered predictions of the stage are scored: Z1 holds, C1 fails,
C2 fails, C3 holds, C4 holds for hyb3 only.

This closes the last cluster experiment of the project (2026-12-02, 14:45). Open: the Gemini thinking file (laptop,
resumes after the 01:00 quota reset, G2 / G3), the scp of the A3 sweep and Qwen3 prediction files, then report,
slides, repository.

### Section 13: open models re-scored on the 1,000-item Gemini subset (2026-12-02, local, `results/subset_rescore_*.txt`)

The six open-model prediction sets in `results/` (one-word zero-shot and context-only extract+rotate for OLMo-2-7B,
Qwen2.5-7B, Qwen3-8B) were filtered to the subset ids of `results/gemini_subset.json` and scored with
`forest_orbits.py --subset` (1,000 items each, 0-1 unparsed). These are the rows Gemini is compared against; the
full-file numbers are not used in that comparison (sampling error of 62-63 orbits per file, about +-5 points).

| run | C relatum: moving (ext rel / int rel) | invariant (ext intr / int intr) | all | C camera: moving (ext intr / int intr) | invariant (ext rel / int rel) | all | A rel / A cam |
|---|---|---|---|---|---|---|---|
| OLMo one-word 0-shot | 25.0 / 25.0 | 96.3 / 100 | 60.9 | 25.0 / 25.0 | 100 / 100 | 63.1 | 96.8 / 99.2 |
| Qwen2.5 one-word 0-shot | 33.3 / 31.2 | 95.4 / 100 | 64.5 | 31.5 / 25.0 | 92.0 / 93.8 | 61.9 | 96.4 / 94.0 |
| Qwen3 one-word 0-shot (no thinking) | 27.8 / 37.5 | 57.4 / 75.0 | 44.4 | 25.9 / 6.2 | 43.8 / 50.0 | 34.1 | 42.3 / 58.3 |
| Gemini 3.5 Flash Lite 0-shot, no thinking (rescued) | 46.3 / 43.8 | 85.2 / 93.8 | 66.1 | 44.4 / 37.5 | 93.8 / 75.0 | 67.9 | 89.5 / 98.0 |
| OLMo context-only extract+rotate | 95.4 / 93.8 | 66.7 / 68.8 | 81.0 | 56.5 / 31.2 | 100 / 100 | 77.0 | 100 / 100 |
| Qwen2.5 context-only extract+rotate | 99.1 / 100 | 99.1 / 81.2 | 98.0 | 100 / 93.8 | 100 / 100 | 99.6 | 100 / 100 |
| Qwen3 context-only extract+rotate | 100 / 100 | 100 / 100 | 100 | 100 / 100 | 100 / 100 | 100 | 100 / 100 |

Reading. On the same 1,000 items Gemini without thinking is the best one-word answerer on the moving classes (37-46
against 25-33 for the open copiers and 6-38 for Qwen3), and the worst-but-one on the invariant classes (75-94 against
92-100 for the copiers), i.e. it is a partial copier that gives up some of the copy accuracy for some rotation. It is
30-55 points below the extract+rotate pipelines on the moving classes. G3 ("no Gemini configuration reaches the
Qwen2.5 extract+rotate pipeline on the moving classes") already holds for the no-thinking configuration (46 vs 99-100);
the thinking configuration is scored when its file completes. The one-word Qwen3 row is the Q1 result restricted to the
subset: 44.4 / 34.1 against 44.3 / 40.9 on the full files, so the subset is representative for it too.

### Stage 1 table fill: the wave-1 VN head on the cells it was never run on (planned 2026-12-03, `run_vnfill.sh`)

The Stage 1 five-seed tables (2026-11-07) have no VN entry for the extrap + spanning-pairs split and for the number-token
features, because the plain VN head had already come out worst of the three heads on last-token features when those
runs were added, and the number-token VN-style head that did run (vnprod) is a different architecture on the rich
features. The report table shows those cells blank; the team wants them filled rather than explained. `run_vnfill.sh`
runs `vn:none` / `vn:out` with exactly the data, features, splits, seeds (0-4) and step count (5000) of `run_final.sh`,
one CPU job per model (qwen, qwen3, olmo), plus a check block that re-runs the last-token random cell with the current
trimmed `train_head.py`.

Predictions, written before the jobs run:

- V1 (check): the current `train_head.py` reproduces the logged last-token random VN cell within one seed-SD
  (88.9 +- 0.9 Qwen2.5, 78.4 +- 3.0 Qwen3, 84.0 +- 1.9 OLMo). If it does not, the trimming at c64f70f changed the
  head and every new cell is reported with that caveat.
- V2: last-token `vn:out` + spanning pairs restores bin accuracy to within 3 points of `mlp:out` + pairs
  (91.6 / 83.7 / 85.0), i.e. the spanning-pair lever works for the VN head as it does for every other head.
- V3: on number-token features the VN head in range (random, objects) lands at or below the mlp (93-97), not above
  `decomp` (98-99): a plain projection of the concatenated [theta | beta] tokens has no readout structure to exploit the
  separability that makes decomp win there.
- V4: number-token strict extrap fails for the VN head as for every head (below 60); with spanning pairs it recovers to
  94 or more.

Scoring rule: a prediction holds if the five-seed mean is inside the stated range; partly if within one pooled seed-SD
of the boundary; fails otherwise. Results and the filled table rows go below this entry when the three jobs are done.

### Filling every blank table cell before the Dec 6 presentation (planned 2026-12-03)

The team wants no empty cell in the report tables. Inventory and remedy, with predictions written before any job runs:

1. Stage 1 VN cells: `run_vnfill.sh` (jobs 159841-159843, V1-V4 above).
2. A1 table (report Table 1): the Qwen2.5 and Qwen3 rows were summaries with blank eq_err / orbit / D4 cells. Filled
   2026-12-03 from the existing prediction files (`results/qwen_qa_C-split_*.jsonl`, job 66313446;
   `results/qwen3_qa_C-split_*.jsonl`, job 66158) with `forest_orbits.py`; no new data. Per-class numbers: Qwen2.5
   relatum ext-intr 94.1 / 10.8 / 81.0, ext-rel 27.4 / 82.1 / 3.4, int-intr 97.1 / 5.6 / 89.8, int-rel 27.5 / 93.6 / 0.0;
   camera ext-intr 29.6 / 86.9 / 0.9, ext-rel 90.6 / 18.1 / 66.7, int-intr 30.7 / 92.2 / 1.6, int-rel 95.1 / 6.0 / 88.3;
   D4 best = identity at every orientation except ext-rel back (swap F/B 56.0). Qwen3 relatum ext-intr 59.9 / 42.1 /
   29.6, ext-rel 25.9 / 83.1 / 0.7 (rot180 at all four orientations), int-intr 82.8 / 23.8 / 59.4, int-rel 27.0 / 82.6 /
   1.6; camera ext-intr 26.4 / 81.8 / 0.4 (identity 2, rot180 2), ext-rel 50.8 / 57.1 / 14.9, int-intr 30.9 / 81.2 / 0.0,
   int-rel 66.0 / 47.8 / 23.4 (acc / eq_err all pairs / orbits consistent).
3. Stage 2 table: naive and lie3 were never run on the corners rendering, and the Stage 2b/2c logs did not record
   acc_out for liefu3 / vnd3 / hyb3 on digit tokens. `run_c3_full.sh olmo` runs all eight heads on all three feature
   sets with the same five seeds in one job, and the report table is then taken from that job alone. Predictions:
   F1: every cell that was logged before is reproduced within one seed-SD (same code path, deterministic per seed).
   F2: naive on the corners rendering is below the mlp (60.3): the coordinate-wise rule has nothing to read when the
   frame is not stated; predicted 40-58. F3: lie3 on corners sits inside the VN family band, at or above vn3 and within
   2 points of liefu3 (77.0): the bracket effect (+2.2) is a family property, not specific to the cross-bank variant.
4. A3 table: the Qwen2.5 column has no supall / supall+cons / cons rows (job B ran on OLMo only). `run_a3.sh qwen B`.
   Predictions: QB1: supall reaches 100 / 100 on the moving classes at every orientation and the template-camera cell
   stays at or above 90 (OLMo: 100). QB2: supall+cons lowers the template-camera cell by 15 or more points against
   supall (OLMo 100 -> 73.5), with the moving classes unchanged. QB3: cons alone is at chance on the moving classes
   (20-40) and does not lift the template-camera cell above 40 (OLMo 22.3).
5. A3 seed spread on Qwen2.5 (the OLMo seed check carried the claim alone): `run_a3.sh qwen W front 1,10 1,2`, four
   runs, weight 10 has no seed 0. Predictions mirror S1-S3: QS1: unlabelled moving >= 92 in all four runs. QS2: the
   three weight-1 template-camera values (52.7 at seed 0 plus two) span >= 15 points and overlap the weight-10 pair.
   QS3: A-split relatum R% >= 80 in both weight-10 seeds.
6. Gemini thinking row: filled when the file completes (Dec 4, G2).
7. The "all" accuracy of the A1 table moved into the group headers; the copy-baseline row of the ladder table names
   the rule instead of leaving the model and shot cells empty.

### Llama-3.1-8B-Instruct and Gemma-3-12B-it, one-word zero-shot (planned 2026-12-03, `run_qa.sh llama|gemma`)

Both were in the proposal and dropped for want of a Hugging Face token on the cluster. `run_qa.sh` now takes `llama`
and `gemma`, and exports the token written by `huggingface-cli login` (file `~/hf/token`, never echoed). Constraints:
both models are gated (licence acceptance on huggingface.co by the account holder); home is at 73 / 80 GiB with the two
Qwen models (31 GB) in `~/hf`, so the weights (16 GB Llama, 24 GB Gemma) go to a different `HF_HOME` chosen at
submission (`HF_HOME=<path> sbatch run_qa.sh llama`); Gemma 3 loads through `AutoModelForCausalLM` only on a recent
transformers, which the 32-item smoke test at the start of the job settles in two minutes. Scope: the one-word zero-shot
rung only (row 1 of the ladder) plus the orbit metrics and the probes the script already runs; no CoT, no few-shot,
no extract+rotate for these two.

Predictions: L1: Llama-3.1-8B is a copier like OLMo and Qwen2.5: moving classes <= 35 and invariant classes >= 85 on
both C files, D4 best element = identity at 6 or more of the 8 orientations. GM1: Gemma-3-12B is at best a partial
copier like Gemini 3.5 Flash Lite: moving classes < 50 on both files; the invariant classes >= 70. GM2: neither model
comes within 20 points of the Qwen2.5 extract+rotate pipeline on the moving classes (93-99).

### Stage 1 fill results, part 1: Qwen2.5 and Qwen3 (2026-12-03, jobs 159841 / 159842, `results/vnfill_159841_qwen.out`, `results/vnfill_159842_qwen3.out`)

Mean +- population SD over seeds 0-4, bin accuracy (MAE deg in brackets).

| features / split | Qwen2.5 vn | mlp / decomp (logged) | Qwen3 vn | mlp / decomp (logged) |
|---|---|---|---|---|
| last token, random (check) | 88.9 +- 0.9 (10.9) | 90.9 / 92.7 | 78.4 +- 3.0 (20.4) | 85.1 / 86.7 |
| last token, extrap + span | 90.7 +- 0.7 (10.4) | 91.6 / 91.2 | 77.5 +- 2.1 (20.0) | 83.7 / 84.2 |
| number token, random | 91.8 +- 1.3 (9.6) | 96.1 / 98.3 | 92.7 +- 4.1 (8.6; seed 0 at 84.5, the other four 93.9-95.2) | 96.1 / 98.5 |
| number token, extrap strict | 58.7 +- 3.3 (42.3) | 46.9 / 33.4 | 55.7 +- 4.7 (46.2) | 55.4 / 48.5 |
| number token, objects | 88.1 +- 3.4 (12.3; seed 4 at 81.3) | 93.5 / 98.0 | 94.3 +- 0.7 (7.3) | 96.4 / 97.7 |
| number token, extrap + span | 93.7 +- 1.7 (7.8) | 96.0 / 97.8 | 96.3 +- 1.1 (5.7) | 96.8 / 97.7 |

Scoring. V1 HOLDS on both: the check cells reproduce the 2026-11-07 values to the decimal (88.9 +- 0.9, 78.4 +- 3.0),
so the trimmed `train_head.py` is the same code path and every new cell is comparable with the logged tables.
V2 HOLDS for Qwen2.5 (90.7 vs 91.6 for the mlp, 0.9 under) and FAILS for Qwen3 (77.5 vs 83.7, 6.2 under, more than one
SD outside the 3-point band): the spanning pairs lift the VN head to where its in-range accuracy is (77.5 ~ 78.4), not
to where the mlp is; the lever restores each head's own ceiling. V3 PARTLY on both: the direction holds everywhere
(VN below the mlp and well below decomp in range), the stated band 93-97 is missed on Qwen2.5 random (91.8, within one
SD of 93) and objects (88.1, five points under, one bad seed) and on Qwen3 random (92.7, one bad seed). V4 HOLDS on
Qwen3 (55.7 strict; 96.3 with pairs) and PARTLY on Qwen2.5 (58.7 strict holds; 93.7 with pairs is 0.3 under 94, within
one SD). Unforeseen: on number tokens the VN head is the best head on strict extrapolation for both models (58.7 and
55.7 against 46.9 / 55.4 mlp and 33.4 / 48.5 decomp), i.e. the equivariant trunk degrades more gracefully out of range
even though it is worse in range; all three are still far below the 92-98 the spanning pairs give, so the Stage 1
conclusion (no head extrapolates without pairs) is unchanged. OLMo (job 159843) pending.

### Disk on the cluster (2026-12-03 evening): home at 79.06 / 80 GiB, model weights gone

`du` of home: `hf` 35 GB, `venvs` 24 GB (other courses), `cse595` 16 GB (venv 8.9 GB, feature arrays ~6 GB), `.conda`
5.8 GB. Inside `hf/hub` the model folders hold only configs and tokenizers (the Qwen3 safetensors links are dangling)
and Qwen2.5 is not cached (`HF_HUB_OFFLINE=1` lookup fails); the 35 GB sit in a `hf/hub/blobs/<2 hex>/` tree that no
snapshot references (contents to be inspected before anything is deleted). Consequence: the queued A3 Qwen jobs would
have downloaded 15 GB into a full home. Jobs 159949 / 159950 cancelled and resubmitted as 160509 / 160510 with
`HF_HOME=/tmp/arattan_hf` (node-local disk, 3.5 TB free; weights re-downloaded per job, a few minutes). The Gemma and
Llama runs use the same setting; the token stays in `~/hf/token` / `~/.huggingface/token` and is read by `run_qa.sh`.
Both licences granted 2026-12-03 (Gemma at once, Meta within the hour). transformers in the venv is 5.22.1, so Gemma 3
loads through `AutoModelForCausalLM`.
The `.refs` files of the blob store name only the three known models (OLMo 3 blobs, Qwen2.5 4, Qwen3 6), so the store
and the two broken model folders are deleted (2026-12-03 evening); nothing in the queue reads from `~/hf` any more.
Rule from now on: every GPU job is submitted with `HF_HOME=/tmp/arattan_hf` (weights on node-local disk).

### Results of the 2026-12-03 GPU jobs: A3 Qwen job B (160509), Qwen seed check (160510), Gemma-3-12B (161264), Llama-3.1-8B (161266)

Files: `results/a3_160509_qwen_B.out`, `results/a3_160510_qwen_W_seeds.out`, `results/qa_161264_gemma.out`,
`results/qa_161266_llama.out`. All four ended with their DONE line; the token line printed "present" (never the token);
Gemma loaded through `AutoModelForCausalLM` on transformers 5.22.1. Unparsed one-word answers: Gemma 2 (relatum) / 14
(camera), Llama 15 / 0, scored as wrong.

**A3 Qwen2.5 job B** (cons / supall / supall+cons; train 888 / 460 / 1360 s, eval ~545 s each). Same layout as the OLMo
tables of 2026-11-30; moving-class accuracy at the never-labelled RIGHT orientation (relatum / camera file), then the
first-person-wording partitions of the camera file (gold = copy), then the A-split relative-reading share.

| condition | indist right | indist moving eq_err | object right | template right (rel) | both right (rel) | template camera acc | template inv. eq_err | both camera acc | A-split R% (rel / cam) |
|---|---|---|---|---|---|---|---|---|---|
| cons | 29.3 / 24.4 | 84.9 / 89.1 | 29.2 / 26.7 | 29.2 | 22.2 | 24.0 | 34.0 | 24.1 | 51.6 / 47.4 |
| supall | 100 / 100 | 0.0 / 0.0 | 100 / 100 | 100 | 100 | **25.8** | 99.4 | **26.3** | 4.1 / 16.8 |
| supall+cons | 100 / 100 | 0.0 / 0.0 | 100 / 100 | 100 | 100 | **34.5** | 90.6 | **36.1** | 72.5 / 0.1 |

OLMo, same cells (2026-11-30): template camera 22.3 / 100 / 73.5; A-split relatum R% 59.5 / 32.4 / 83.4.

Scoring.

- **QB1 FAILS.** supall is 100 / 100 at every orientation on the moving classes (clause holds), but the template-camera
  cell is 25.8, not >= 90: Qwen with every orientation labelled collapses the first-person camera items (invariant eq_err
  99.4, both partition 26.3), exactly as its `sup` alone did at three labels (28.6, P12 of 2026-12-01). On OLMo the same
  condition kept 100.
- **QB2 FAILS, with the opposite sign.** supall+cons RAISES the cell, 25.8 -> 34.5 (both: 26.3 -> 36.1), moving classes
  unchanged at 100. The term lowers the cell on OLMo (100 -> 73.5) and raises it on Qwen, as at three labels (28.6 ->
  47.9). The A-split relatum R% goes 4.1 -> 72.5: the term pushes the ambiguous relatum question toward the relative
  reading on both models (OLMo 32.4 -> 83.4), the one effect of the term that has the same sign everywhere.
- **QB3 HOLDS.** cons alone: 11-34 on every class and partition (chance 25), template camera 24.0, A-split R% 51.6 / 47.4
  (a coin flip). The trivial solution of the consistency loss, found in 50 steps on a second model.

Reading. On Qwen the lexical gate ("camera / observer wording -> copy, anything else -> convert") is installed by the
labels alone whenever they cover the conversion completely (three or four orientations: 28.6, 25.8), and the term, which
on OLMo is what installs it, on Qwen partially undoes it (47.9, 34.5). Across the eight (model, labels, term) cells the
first-person accuracy is lowest where the conversion is learned most thoroughly WITHOUT the term; the term's own
direction depends on the model. The report sentence "every model that fully learns the conversion also applies it to the
first-person items" holds for all six fully-learned Qwen conditions (25.8-60.6) and for five of six on OLMo (supall at
100 is the exception). The mechanism statement for the report is therefore: whatever teaches the conversion most
completely also teaches the gate; the term is one such teacher on OLMo and a weak corrective on Qwen.

**Qwen2.5 seed check** (labels at front only, sup+cons, weights 1 and 10 x seeds 1 and 2; four runs of 1360 s train +
543 s eval). "unlabelled moving" is the lowest of the six readings at left / back / right over the indist, object,
template and both partitions.

| weight | seed | unlabelled moving | moving eq_err | template camera acc | both camera acc | A-split rel. R% / cam. R% |
|---|---|---|---|---|---|---|
| 1 | 0 (job 12536, 2026-12-01) | 100 | 0.0 | 52.7 | 54.7 | 88.3 / 4.8 |
| 1 | 1 | 100 | 0.0 | 26.5 | 26.3 | 94.1 / 0.0 |
| 10 | 1 | 100 | 0.0 | 39.7 | 42.1 | 88.9 / 18.7 |
| 1 | 2 | 100 | 0.0 | 42.9 | 43.8 | 98.1 / 0.6 |
| 10 | 2 | 100 | 0.0 | 60.6 | 60.7 | 99.8 / 0.0 |

Template camera over the five Qwen runs: mean 44.5, population SD 11.6 (OLMo: 75.1, 13.5 over nine). A-split accuracy
98.1-100 in every run.

- **QS1 HOLDS.** 100 at the three unlabelled orientations in all four runs, moving eq_err 0.0 on every partition; with the
  nine OLMo runs that is 13 of 13 for the 0 -> 100 result.
- **QS2 HOLDS.** Weight-1 values 52.7 / 26.5 / 42.9 span 26.2 points (>= 15) and the range [26.5, 52.7] overlaps the
  weight-10 pair [39.7, 60.6]; the spread is seed noise, as on OLMo.
- **QS3 HOLDS.** Weight-10 relatum R% 88.9 and 99.8 (>= 80); every Qwen run is 88-100 here (OLMo 53-95).

Reading. Qwen's first-person cost is 27-61 points from labels alone (87.7) and present in all five runs; the 52.7 of
2026-12-01 sat near the middle of its distribution. The limitations sentence "Qwen's single run should be read with the
same spread in mind" is replaced in the report by the measured spread (appendix table added).

**Gemma-3-12B-it and Llama-3.1-8B-Instruct, one-word zero-shot** (A1 protocol: four QA files, orbit metrics, last-token
probes on the two C files; `HF_HOME=/tmp/arattan_hf`, weights on node-local disk).

Per class, acc / eq_err (all pairs) / orbits consistent % / D4 best element over the four orientations:

| file | class | Gemma-3-12B | Llama-3.1-8B |
|---|---|---|---|
| relatum | ext. intrinsic (inv.) | 81.3 / 27.4 / 53.9 / identity 4 | 73.9 / 22.5 / 61.6 / identity 4 |
| relatum | ext. relative (mov.) | 25.7 / 84.2 / 0.2 / rot180 4 (agree 53-69) | 30.8 / 81.7 / 2.3 / rot180 4 (58-79) |
| relatum | int. intrinsic (inv.) | 89.5 / 18.9 / 65.6 / identity 4 | 83.0 / 20.8 / 62.5 / identity 4 |
| relatum | int. relative (mov.) | 22.3 / 83.5 / 0.0 / identity 2, rot180 1, swap L/R 1 | 27.7 / 83.8 / 0.0 / swap L/R 4 |
| camera | ext. intrinsic (mov.) | 26.4 / 89.9 / 0.0 / identity 3, rot180 1 (back) | 26.4 / 81.9 / 2.0 / swap L/R 3, identity 1 (front) |
| camera | ext. relative (inv.) | 86.6 / 21.3 / 61.6 / identity 4 | 67.6 / 37.2 / 37.8 / identity 4 |
| camera | int. intrinsic (mov.) | 24.2 / 95.7 / 0.0 / identity 4 | 26.2 / 81.4 / 0.0 / identity 2, rot180 1, swap L/R 1 |
| camera | int. relative (inv.) | 91.6 / 12.6 / 77.7 / identity 4 | 72.5 / 34.4 / 39.8 / identity 4 |
| all C (rel / cam) | | 53.8 / 59.1 | 52.7 / 48.9 |
| A-split acc (rel / cam) | | 64.2 / 95.2 | 55.0 / 80.1 |

Copy baseline 62.5 / 65.5: Gemma is 9 / 6 points below it, Llama 10 / 17. Gold-reflection agreement at the side
orientations on the moving classes: Gemma 1.4-5.1, Llama 4.7-12.0; neither rotates anywhere. Where Gemma departs from
copying it is the opposite word on the relatum file's relative classes (rot180 at 4 of 4 external cells, agreement
53-69, i.e. Qwen3's pattern) while the camera file is a clean copy (identity at 11 of 12 cells, invariant eq_err 13-21);
Llama does the same on the relatum file (rot180 ext, swap L/R int) and swaps left and right on the camera file's
external intrinsic items (3 of 4 cells), and its invariant classes are 68-83.

Probes (5 seeds, SD 0.0 everywhere): relation 100 / 100 (Gemma rel / cam), 99.9 / 99.8 (Llama); orientation 99.9 / 100,
99.6 / 99.8; answer probe, all classes, 88.7 / 91.5 (Gemma), 84.4 / 89.9 (Llama); answer probe on the moving classes
Gemma 80.8, 72.0 (rel ext / int), 84.7, 75.0 (cam), Llama 74.0, 61.0, 81.7, 69.8. Probe eq_err on the moving classes:
Gemma 32.6 / 45.3 (rel), 27.9 / 43.8 (cam); Llama 43.1 / 56.7, 31.8 / 47.9; over all test pairs, probe vs text: Gemma
19.4 vs 53.8 (rel), 16.9 vs 57.8 (cam); Llama 25.7 vs 50.2, 19.2 vs 59.8. The probes' D4 fit picks the gold reflection at
the side orientations (Gemma 76-79, Llama lower) where the text picks identity or rot180.

Scoring.

- **L1 FAILS (one clause of three holds).** Moving classes 26.2-30.8 (<= 35: holds). Invariant classes 67.6-83.0, not
  >= 85; identity is the best element at 1 of the 8 external moving cells (camera ext. intrinsic, front), not >= 6.
  Llama is not a copier like OLMo and Qwen2.5; it is a partial copier of the Qwen3 kind, answering the opposite or the
  mirrored word on a sixth to a third of the invariant items and the rotated word nowhere.
- **GM1 HOLDS.** Moving 22.3-26.4 (< 50), invariant 81.3-91.6 (>= 70). The "like Gemini Flash Lite" comparison in the
  prediction was loose: Gemini's moving classes were 37-46 on the subset, Gemma's are at chance; Gemma is closer to a
  copier with a rot180 habit on the relatum file than to Gemini's partial rotation.
- **GM2 HOLDS.** Best moving-class accuracy 30.8 (Llama, relatum ext. relative) against 93.3-98.7 for the Qwen2.5
  extract+rotate pipeline.

Reading. Fifth and sixth models, same conclusion: both lose accuracy relative to the copy baseline without gaining
anything on the moving classes, the "stop copying" step shows up as the opposite word on the relatum file as for Qwen3
and as a left/right swap on Llama's camera file, and both carry the relation and the orientation linearly at 99.6-100
and the composed answer at 61-85 on the moving classes. The A1 probe conclusion (ingredients present, composition partly
present, the one-word output uses neither) holds on five of five models. Report: Table 1 gains both groups, the ladder
table both rows, the probe paragraph one sentence, the limitations drop the "no token" clause.

**The two CPU fill jobs timed out (same day).** 159843 (`run_vnfill.sh olmo`) hit its 3 h limit after two seeds of block
0; 159948 (`run_c3_full.sh olmo`) hit its 4 h limit at vnd3 seed 3 of the first set. The seeds that finished reproduce
the logged values to the decimal (82.2 / 87.6 = seeds 0 and 1 of the 2026-11-07 OLMo check cell), so the code is
unchanged and only the speed was: the identical earlier jobs did 45 head runs (`final`, 2026-11-07) and 60 head runs
(`c3heads`, 2026-11-16) inside 4 h on the same partition. Cause, confirmed on the login node: torch 2.14.1 defaults to 36
threads (the node's physical cores; `nproc` 72) regardless of the 8-core cgroup, so eight threads' worth of work was
spread over 36 contending threads. Both scripts now export `OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK` (and MKL) and print
`nproc` and `torch.get_num_threads()` in their header; a 10 h request was refused (AssocMaxWallDurationPerJobLimit: the
account caps a job at 4 h), so the limits stay at 4 h and the work is split: `run_vnfill.sh olmo "1 2 3"` (block 0
skipped, its answer known) and `run_c3_full.sh olmo num|lt|corners`, one set per job. Resubmitted as 175552-175555; the
first two started at ~11:00 with `threads 8` in the header. GPU for these heads was considered and rejected: neither
trainer has device handling, and GPU arithmetic would break the to-the-decimal reproduction that makes the new cells
comparable with the logged ones.

**Pre-registration count after this entry.** 91 + 16 = 107. Of the 16 new predictions: QB3, QS1, QS2, QS3, GM1, GM2 held
(6); QB1, QB2, L1 failed (3); V1-V4 and F1-F3 pending the OLMo jobs (7; V1-V4 are scored for Qwen2.5 and Qwen3 above and
await OLMo for their overall verdict). Running totals: 48 held, 26 held in part, 25 failed, 8 pending (the 7 plus G2).
[Updated 2026-12-03 evening, after the OLMo fill and the partial corners set: V1 held, V2-V4 and F2 held in part, so 49 held,
30 held in part, 25 failed, 3 pending (F1, F3, G2). Updated 2026-12-04 00:10 after the complete corners set (job 210960):
F1 and F3 held, so 51 held, 30 held in part, 25 failed, 1 pending (G2). Updated 2026-12-04 04:20 after the Gemini thinking file: G2 held in part, so 51 held, 31 held in part, 25 failed, none pending.]

### Stage 2 full table, part 1: digit tokens (2026-12-03, job 175553, `results/c3full_175553_olmo_num.out`, 78 min with the threads pinned)

Eight heads, xscenes, five seeds, 2000 steps, readout + span1, digit-token features (12472 x 16384). Mean acc / acc_out /
eq_dev (deg) / eq_err90: mlp 96.0 / 95.3 / 6.2 / 0.054; naive 74.0 / 73.9 / 29.2 / 0.088; frame 99.7 / 99.7 / 2.5 / 0.005;
vn3 99.5 / 99.5 / 2.6 / 0.006; lie3 99.4 / 99.6 / 2.8 / 0.008; liefu3 99.6 / 99.5 / 2.6 / 0.006; vnd3 99.6 / 99.5 / 2.5 /
0.004; hyb3 99.5 / 99.5 / 2.5 / 0.009. Paired vs frame: every VN-family head within 0.3 points (vn3 -0.18 p 0.20, lie3
-0.29 p 0.006, liefu3 -0.11 p 0.025, vnd3 -0.06 p 0.14, hyb3 -0.22 p 0.07), none different on acc_out (p 0.08-0.53) or
eq_dev (p 0.23-0.87) except lie3's +0.34 deg (p 0.005); mlp -3.71 (p < 0.001, lost on 5/5 seeds), naive -25.67. Vs mlp:
every structured head +3.4 to +3.7 (p < 0.001, bootstrap win 1.000 on every seed), naive -21.95.

F1 on this set HOLDS exactly: mlp, naive, frame, vn3, lie3 (Stage 2, 2026-11-16) and liefu3's accuracy (Stage 2b) and
vnd3 / hyb3's accuracy (Stage 2c) all reproduce to the decimal, i.e. the training is deterministic per seed across nodes
on the digit tokens. The three cells the earlier jobs never recorded are now filled: acc_out 99.5 for liefu3, vnd3 and
hyb3, eq_dev 2.5 for vnd3 and hyb3. Reading unchanged: on clean features every structured head is at the 99.5-99.7
ceiling and the bracket buys nothing (lie3 is the one head measurably below frame, by 0.3 points and 0.3 deg).

Timing note for the fill jobs: with the threads pinned the OLMo VN head still takes ~30 min per 5000-step run (job
175552: 3 runs in 92 min; Qwen's 25 runs took < 3 h on 2026-12-03 morning before the pin, i.e. ~7 min each). The OLMo
last-token features are 4096-d against Qwen's 3584-d, which does not explain a 4x gap; whatever the cause, 25 runs do not
fit a 4 h job, so `run_vnfill.sh` now accepts 2a / 2b / 2c for the three splits of block 2 and the remaining OLMo work
runs as four one-block jobs ("2a", "2b", "2c", "3", ~2.5 h each) behind 175552, which is left to complete block 1.

Later the same afternoon: 175552 had four of its five block-1 seeds after 3 h 18 min (~50 min per seed on gl3133, slower
than the 30 min of its first three), so the fifth seed may not finish before the 4 h kill. To make a missing seed cost
one short job rather than a 4 h rerun, `train_head.py` gained `--seed-start` (default 0; the loop runs seed_start ..
seed_start + seeds - 1, so nothing changes for existing command lines) and `run_vnfill.sh` takes two optional trailing
arguments, first seed and number of seeds: `sbatch run_vnfill.sh olmo 1 4 1` runs seed 4 of block 1 alone. Training is
deterministic per seed, so a seed run alone is identical to the same seed inside a five-seed run (the 175553 / 175554
reruns show this across nodes). The pending jobs 182140-182143 run the script copy sbatch took at submission and the
old command line, which gives seed 0 to 4 as before.

### Stage 2 full table, part 2: last token (2026-12-03, job 175554, `results/c3full_175554_olmo_lt.out`, ~95 min with the threads pinned)

Same eight heads, xscenes, five seeds, 2000 steps, readout + span1, on the noisy last-token features (12472 x 4096). Mean
acc / acc_out / eq_dev (deg) / eq_err90: mlp 70.4 / 64.3 / 21.3 / 0.231; naive 60.7 / 57.1 / 32.5 / 0.242; frame 77.9 /
73.5 / 14.7 / 0.181; vn3 75.5 / 69.1 / 17.2 / 0.229; lie3 75.8 / 69.9 / 17.0 / 0.229; liefu3 77.2 / 72.0 / 15.8 / 0.209;
vnd3 77.2 / 72.8 / 15.2 / 0.199; hyb3 78.0 / 74.3 / 14.2 / 0.186. Paired vs frame (acc, p): mlp -7.51 (< 0.001, lost on
5/5 seeds), naive -17.16 (< 0.001), vn3 -2.39 (0.012), lie3 -2.10 (0.103), liefu3 -0.70 (0.391), vnd3 -0.63 (0.459), hyb3
+0.14 (0.816); acc_out: vn3 -4.35 (0.015), lie3 -3.60 (0.033), liefu3 -1.53 (0.218), vnd3 -0.71 (0.512), hyb3 +0.81
(0.345); eq_dev: vn3 +2.54 deg (0.005), lie3 +2.26 (0.004), liefu3 +1.08 (0.103), vnd3 +0.46 (0.311), hyb3 -0.46 (0.217).
Vs mlp: every structured head +5.1 to +7.6 (p < 0.001, bootstrap win 1.000 on every seed, all heads), naive -9.65.

F1 HOLDS on this set too: all 24 logged cells (Stage 2 for mlp, naive, frame, vn3, lie3; Stage 2b for liefu3; Stage 2c for
vnd3, hyb3) reproduce to the decimal, as do the paired numbers quoted in the report (vn3 -2.4, p 0.012; hyb3 vs frame p
0.82; hyb3 eq_dev 0.9 deg below vnd3). The last-token column of the Stage 2 table had no blank cells, so nothing is
filled; its provenance is now one job (175554) instead of three. Reading unchanged: on noisy features the single-lift
locatum (vnd3, hyb3) closes the vn3 gap to frame, the cross-bank bracket adds equivariance at equal accuracy, and the
in-mixer bracket (lie3) does not help. F1 is scored in full once 175555 (corners) is in.

### Stage 1 fill results, part 2: OLMo-2 (2026-12-03, jobs 175552 and 182140-182143, `results/vnfill_175552_olmo_block1.out`, `results/vnfill_18214{0,1,2,3}_olmo_{2a,2b,2c,3}.out`)

Mean +- population SD over seeds 0-4, bin accuracy (MAE deg in brackets). The check block (block 0) is from job 159843
(`results/vnfill_159843_olmo_timeout.out`), which ran seeds 0 and 1 before its time limit.

| features / split | OLMo-2 vn | mlp / decomp (logged) |
|---|---|---|
| last token, random (check, seeds 0-1 only) | 82.2, 87.6 = the wave-1 rows 0-1 of `final_65619640_olmo.out` to the decimal | 88.2 / 89.0 |
| last token, extrap + span | 81.9 +- 5.0 (15.6; seed 1 at 72.2, the other four 82.4-85.7) | 85.0 / 85.7 |
| number token, random | 92.5 +- 3.5 (8.7; seed 2 at 86.3) | 97.0 / 99.2 |
| number token, extrap strict | 46.5 +- 3.9 (52.7) | 38.4 / 27.3 |
| number token, objects | 91.9 +- 1.7 (9.3) | 96.2 / 98.8 |
| number token, extrap + span | 96.0 +- 0.6 (5.7) | 96.6 / 99.2 |

Reproduction across nodes: job 175552 (gl3133) got through block 1, all of block 2 and seeds 0-3 of block 3 before its
4 h limit, and every one of those 24 rows equals the same seed in jobs 182140-182143 (gl3391 / gl3423 / gl3374) to the
decimal (MAE and accuracy). Training is deterministic per seed across nodes for this head as well.

Scoring for OLMo. V1 HOLDS (the two check seeds reproduce exactly; the 24 cross-node rows say the same). V2 PARTLY:
81.9 against 85.0 for mlp:out + pairs is 3.1 under, 0.1 outside the 3-point band and well inside one SD (5.0); the gap
is one seed (72.2) and the other four average 84.4. V3 PARTLY: random 92.5 and objects 91.9 are below the mlp and far
below decomp (direction holds), but under the stated 93-97 band (92.5 within one SD of 93; 91.9 within one SD). V4
HOLDS: strict 46.5 (below 60), with pairs 96.0 (94 or more).

Overall verdicts across the three models (a prediction stated for all models is "held" only if it holds on every
model, "held in part" if the verdicts are mixed or partly everywhere, "failed" if it fails on every model): V1 HELD
(exact on all three); V2 HELD IN PART (Qwen2.5 holds, Qwen3 fails by 6 points, OLMo partly); V3 HELD IN PART (partly
on all three, same direction everywhere); V4 HELD IN PART (holds on Qwen3 and OLMo, Qwen2.5's pairs cell 0.3 under
94). The unforeseen result of part 1 is now three for three: on number tokens the VN head is the best head on strict
extrapolation (58.7 / 55.7 / 46.5 against 46.9 / 55.4 / 38.4 for the mlp and 33.4 / 48.5 / 27.3 for decomp), and all
of them are still far below the 92-98 the spanning pairs give. The Stage 1 table has no blank cell left.

Timing: the four single-block jobs took 2.5 to 7 min for five 5000-step runs each (~30 s a run) while the same runs took
~10 min each on gl3133 (175552) and 30-50 min each earlier in the day on the same node, all with `threads 8`. The
corners job 175555 on gl3048 was slow in the same way (~18 min per head-seed against ~2 min for the digit-token and
last-token sets on gl3026 and the 175553 node). So the thread pin was necessary but the remaining 20x spread is
node-specific (contention on a shared node, or a different CPU); the fix for the resubmitted corners job is
`--exclude=gl3133,gl3048` on the sbatch line and a check of the per-row rate in the first 15 minutes.

### Stage 2 full table, part 3: corners rendering, partial (2026-12-03, job 175555, `results/c3full_175555_olmo_corners.out`, TIMEOUT after mlp, naive, frame and vn3 seeds 0-2)

Corners rendering, last-token features (12516 x 4096), xscenes, readout + span1, 2000 steps. Means over the five seeds
that finished: mlp 60.3 / 56.9 / 30.8 / 0.406 (acc / acc_out / eq_dev deg / eq_err90), naive 58.8 / 53.6 / 36.3 /
0.268, frame 77.7 / 77.7 / 21.3 / 0.274; vn3 over seeds 0-2: 74.3 / 68.5 / 24.1. mlp and frame equal the Stage 2d cells
(60.3 / 56.9 / 30.8; 77.7 / 77.8 / 21.3) to the decimal and the three vn3 seeds sit on the logged 74.3 / 68.4 / 24.3, so
F1 holds on every head the job reached (F1 stays pending until the full set is in). naive on the corners rendering:
acc 58.8 +- 1.3 against the mlp's 60.3 +- 2.6 (per-seed differences -1.6, +0.2, -3.9, -1.9, -0.6, mean -1.6, seed-level
t = -2.3, p ~ 0.09), acc_out 53.6 vs 56.9, eq_dev 36.3 vs 30.8 deg (worse than the mlp by 5.5 deg, as on the angle
rendering). On the items where the planar rule is right it reaches 75.6 and on the items where it is wrong 29.1 (mlp
62.3 / 56.8): the head still applies the coordinate-wise rule even though the frame it needs is never stated, and does
about as well as on the angle rendering's naive-wrong items (34). F2 HELD IN PART: naive is below the mlp (the stated
direction) but by 1.6 points, not the 2-20 of the predicted 40-58 band; 58.8 is within one SD of 58. The job's own
paired test (item-level bootstrap) was not reached; the resubmitted job supplies it. F3 (lie3) pending.

### Stage 2 full table, part 4: corners rendering complete (2026-12-04 00:10, job 210960 `sbatch --exclude=gl3133,gl3048 run_c3_full.sh olmo corners`, `results/c3full_210960_olmo_corners.out`, ~60 min on gl3409)

Corners rendering, last-token features (12516 x 4096), xscenes, readout + span1, 2000 steps, five seeds, eight heads.
Mean acc / acc_out / eq_dev (deg) / eq_err90: mlp 60.3 / 56.9 / 30.8 / 0.406; naive 58.8 / 53.6 / 36.3 / 0.268; frame
77.7 / 77.8 / 21.3 / 0.274; vn3 74.3 / 68.4 / 24.3 / 0.348; lie3 75.4 / 69.3 / 24.2 / 0.339; liefu3 77.0 / 73.8 / 21.8 /
0.314; vnd3 76.4 / 70.6 / 23.5 / 0.321; hyb3 78.6 / 74.4 / 20.7 / 0.286. Paired vs frame (acc, p): mlp -17.38 (< 0.001),
naive -18.94 (< 0.001), vn3 -3.40 (< 0.001), lie3 -2.27 (0.023), liefu3 -0.70 (0.189), vnd3 -1.31 (0.036), hyb3 +0.93
(0.141, bootstrap win > 0.9 on 2 of 5 seeds); acc_out: every VN-family head below frame (hyb3 -3.33, p 0.016; liefu3
-3.94, p 0.003; vnd3 -7.12; lie3 -8.49; vn3 -9.33, all < 0.001); eq_dev: hyb3 -0.60 deg (0.092), liefu3 +0.46 (0.008),
vnd3 +2.16, lie3 +2.92, vn3 +2.96 (< 0.001). Vs mlp: every structured head +14.0 to +18.3 (p < 0.001, bootstrap win 1.000
on every seed); naive -1.56 (p 0.089; acc_out -3.27, p 0.002; bootstrap win rate 0.001-0.555 per seed).

F1 HELD in full: with this set every cell the Stage 2, 2b, 2c and 2d jobs logged (digit tokens, last token, corners:
mlp, frame, vn3, liefu3, vnd3, hyb3 on corners here, 60.3 / 56.9 / 30.8, 77.7 / 77.8 / 21.3, 74.3 / 68.4 / 24.3, 77.0 /
73.8 / 21.8, 76.4 / 70.6 / 23.5, 78.6 / 74.4 / 20.7) is reproduced to the decimal by one job per set, and so are the
paired numbers the report quotes (hyb3 vs frame +0.9, p 0.14, win on 2 of 5 seeds; hyb3 vs vnd3 +2.24; mlp -17.4). The
three mlp / naive / frame rows and the three vn3 seeds of the timed-out 175555 (gl3048) are also identical to this job's
(gl3409). The report's Stage 2 table is now taken from jobs 175553 / 175554 / 210960 alone.

F3 HELD: lie3 on corners is 75.4, above vn3 (74.3, +1.1) and within 2 points of liefu3 (77.0, -1.6). The in-mixer bracket
pays on this rendering too, but less than the cross-bank one, and the mechanism differs: lie3's up-arrow error is vn3's
(17.5 vs 18.1 deg) where liefu3 and hyb3 read it at 11.9 / 12.0 deg; its gain over vn3 is spread over f_err / d_err
(17.3 / 15.0 vs 17.1 / 15.4) rather than coming from the up arrow. So the +2.2 of Stage 2d is a family property in
direction (F3 as stated) but its size and its source are specific to the bracket that couples the two banks. F2's paired
test is now the job's own: naive -1.56 vs mlp, p 0.089 (item-level), which confirms the seed-level estimate in part 3.

Pre-registration totals after this set: 107 predictions, 51 held, 30 held in part, 25 failed, 1 pending (G2, the Gemini
thinking run, at 820 / 1000 items on the laptop at 2026-12-03 20:43, daily quota).

### Section 13 scoring: Gemini 3.5 Flash Lite, thinking low (G2, G3; 2026-12-04 04:20, `results/gemini35lite_think.jsonl`, score in `results/gemini35lite_think_score.txt`)

Run on the laptop Dec 2-4 across three daily quotas (`--thinking low --max-tokens 1024 --retries 500`; the runner sleeps
65 s per 429 and 20 s per 503 and resumes by itself). The last session (Dec 3 evening to Dec 4 03:45) did the final 664
items at a running accuracy of 88.3 and left 15 ERROR rows from 503 bursts (all on the two camera files); one more pass of
the same command re-queried them (15 / 15, 66.7). The runner rewrites the file only under `--redo-nonanswer`, so the 15
superseded ERROR rows stayed in the file behind the new rows (the scorer keys on (data, id) and takes the last row, so the
score was already right); they were removed by hand, 1,000 rows, 1,000 distinct (data, id) pairs, 0 unparsed, score
identical before and after. Every reply contains "Answer: X" at 1,024 tokens (157 echo the context first). Thought-token
counts are reported by the API for about a third of the rows (median 262 when present).

| file | class | no thinking (rescued, G1 file) | thinking low |
|---|---|---|---|
| C relatum | moving (ext rel / int rel) | 46.3 / 43.8 | **57.4 / 62.5** (+11.1 / +18.7) |
| C relatum | invariant (ext int / int int) | 85.2 / 93.8 | 93.5 / 100 |
| C relatum | all | 66.1 | 76.2 |
| C camera | moving (ext int / int int) | 44.4 / 37.5 | **59.3 / 31.2** (+14.9 / -6.3) |
| C camera | invariant (ext rel / int rel) | 93.8 / 75.0 | 91.1 / 87.5 (-2.7 / +12.5) |
| C camera | all | 67.9 | 73.4 |
| A relatum / A camera | all | 89.5 / 98.0 | 87.1 / 98.4 |

Moving-class eq_err (all pairs): relatum ext rel 61.1 (no thinking 71.6), int rel 45.8 (79.2); camera ext int 56.8 (61.1),
int int 70.8 (83.3). Invariant eq_err: relatum ext int 13.0 (29.0), int int 0.0 (12.5); camera ext rel 17.3 (11.3), int rel
25.0 (41.7). Orbits fully consistent on the relatum ext rel class: 11.1% (3.7% without thinking).

**G2 HELD IN PART.** Clause 1 ("moving classes rise by >= 15 points over thinking off on the relatum file"): +18.7 on
internal relative (16 items) meets it, +11.1 on external relative (108 items) does not; both rise. Clause 2 ("camera-file
invariant classes drop by >= 5", FoREST's reasoning-mode trade-off): FAILS, external relative -2.7 and internal relative
+12.5. So thinking buys 11-19 points on the relatum moving classes and 15 on the camera external-intrinsic class without a
cost on the invariant classes; the across-mode trade-off the paper reports for its reasoning modes does not appear for
this model on this subset. (Internal intrinsic on the camera file falls 37.5 -> 31.2, one orbit of four.)

**G3 HELD** for both configurations: thinking's best moving cell is 62.5 (relatum internal relative) against 99.1-100 for
the Qwen2.5 context-only extract+rotate pipeline on the same items, 37-63 points below cell by cell (relatum 41.7 / 37.5,
camera 40.7 / 62.6).

D4 reading, relatum external relative (the class the no-thinking model mirrored everywhere): front swap L/R 92.6 (gold,
81.5 without thinking); back identity 66.7 (without thinking swap L/R 63.0), i.e. with thinking the model copies at
"facing away" instead of mirroring; left rot90 51.9 and right rot270 44.4 where the gold elements are the reflections
F<->L,B<->R / F<->R,B<->L (37.0 / 40.7), i.e. at the side orientations it turns the frame but with the wrong handedness
(a mirror image of the right answer on about half the items). Camera external intrinsic: swap L/R at front 74.1 (gold),
F<->R,B<->L at right 51.9 (gold), rot270 at left 70.4 (gold reflection 63.0), identity at back 66.7 (gold swap F/B 48.1):
the gold or its neighbour at three of four orientations, a copier at the fourth. A-split bias: relatum R% 25-43 (no
thinking 23-27), camera R% 81-94 (96).

Pre-registration totals, final: 107 predictions, 51 held, 31 held in part, 25 failed, none pending. Section 13: Q1
failed, Q2 held, G1 in part, G2 in part, G3 held. Every table cell in the report and the README is filled.

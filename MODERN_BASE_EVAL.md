# Modern-base evaluation on Gate C — scope

Status: **scope only; inference only; nothing run.** Thresholds are fixed here first.

**Question.** Does instance-level mis-targeting survive in a 2026 open editor, and
does such a base avoid the anatomy artifacts seen with SD3-UltraEdit? The answer
decides whether RegionFlow needs a method at all, or is a benchmark paper.

## Candidates for a 24 GB RTX 3090 Ti

Verified from the Hugging Face repos (file sizes, configs, cards) on 2026-11-13
unless marked otherwise.

| | repo | denoiser | text encoder | licence | mask input | 24 GB |
|---|---|---|---|---|---|---|
| **first** | `black-forest-labs/FLUX.2-klein-4B` | 4B, 7.8 GB; 5 double + 20 single-stream blocks; 32-channel VAE | Qwen3 LLM, ~8 GB | Apache 2.0, ungated | none documented (image + text) | yes: card states ~13 GB and names the RTX 3090; 4 steps |
| **second** | `Qwen/Qwen-Image-2.1` | 7B single-stream, 14.2 GB | ~17.5 GB | Qwen Research License (non-commercial), ungated | card: local edits "via circles, painted annotations, or separate masks" | by size only: encode text, free the encoder, then denoise. Not confirmed. |
| does not fit | `black-forest-labs/flux-3-image-klein` | 5.6B | Qwen3-VL-4B-Instruct, plus a required 9B prompt upsampler | FLUX Kommunity (non-commercial; commercial outputs under US$5M revenue), gated | bounding boxes written in the prompt; card: "not a hard mask" | **no** as documented: card gives peak 31 / 26 / 25 GB (BF16 / FP8 / NVFP4) at 1024² with the upsampler off, and the upsampler adds ~28 GB. Lower resolution untested. |
| too large | `Qwen/Qwen-Image-Edit-2511` | ~40 GB | ~16.6 GB | Apache 2.0 | none official | only with heavy quantisation |

Ranking evidence is weak: third-party leaderboard snapshots (not opened directly)
put Qwen-Image-2.1 top among open models in Sept 2026 and FLUX.2 klein 9B ≈
Qwen-Image-Edit-2511 in March 2026. klein 4B has no leaderboard number found. No
controlled hands/faces comparison was found for any of them.

## Prerequisites

- A **separate Python environment** with current `diffusers` (the klein card says
  install from git; configs are `0.37.0.dev0`). The project image pins the UltraEdit
  fork at `0.30.0.dev0`; do not upgrade that one.
- ~16 GB download for klein 4B into `HF_HOME`.
- `SILICONFLOW_API_KEY` for the judge.

## To build

1. ~~A `run_gate_c.py` model wrapper `flux2-klein-4b`~~ **written**: `bench/flux2_klein_model.py`,
   registered as `--model flux2-klein-4b` (`--klein-steps 4`, `--klein-guidance 1.0`,
   `--klein-offload`). Checked against a stub pipeline only; the real pipeline call is
   untested until the 4-case smoke run.
2. Optional second arm: a `qwen-image-2.1` wrapper with `--mask-mode none` and
   `oracle` (its card documents mask input; the exact argument must be read from
   its pipeline first).
3. `scripts/clear_edit.py` equivalent for these pipelines (red→blue circle).

## Run (once the wrapper exists)

```bash
python bench/run_gate_c.py --model flux2-klein-4b --mask-mode none --limit 4 \
  --out runs/gate_c/klein4b_smoke.jsonl --save-images runs/gate_c/img_klein4b_smoke
# look at the four images, then:
python bench/run_gate_c.py --model flux2-klein-4b --mask-mode none \
  --out runs/gate_c/klein4b_none.jsonl --save-images runs/gate_c/img_klein4b_none
SILICONFLOW_API_KEY=... python bench/edit_quality_vlm.py --build \
  --judge-module edit_quality_vlm:siliconflow_judge \
  --results runs/gate_c/klein4b_none.jsonl --edits runs/gate_c/img_klein4b_none \
  --prompt-kinds full --out runs/gate_c/vlm_quality_klein4b_none.jsonl
python bench/edit_quality_vlm.py --score runs/gate_c/vlm_quality_klein4b_none.jsonl
```

Then a 40-case blind audit on the same ids as the existing audit
(`bench/blind_audit.py`), with one added tally: outputs showing anatomy or
"AI-look" artifacts.

## How the result will be read (fixed in advance)

Reference points, same 151 cases, no mask: UltraEdit-freeform 40% mis-targeted,
RefEdit-SD3 28%. With oracle mask: 0% mis-targeted, 22% clean (9/40).

| mis-targeted, no mask | clean rate (blind audit, 40) | reading |
|---|---|---|
| ≤ 10% | ≥ 50% | Modern bases largely solve it without a mask. No method needed; the project is the benchmark plus this measurement. |
| ≤ 10% | < 50% | Targeting is solved by the base, edit quality is not. Any method work is about quality, not instances. |
| > 10% | any | Instance mis-targeting survives in a 2026 base. A mask/region mechanism on this base is a live method question (Qwen-Image-2.1's mask arm first, then a LoRA on klein 4B). |

Artifact tally: report as a count out of 40 next to UltraEdit-oracle's
`destroyed` (3/40) and `degraded` (12/40). No threshold; it is the first
measurement of this for the benchmark.

## Limits

One seed; the judge was calibrated on RefEdit-SD3 outputs only (ρ = 0.717) and may
score a different model family differently, so the blind audit carries the quality
claim; klein 4B is the smallest of its family, so a poor result does not speak for
larger models.

---

## Result — FLUX.2 klein 4B, no mask (2026-11-14, user's GPU run)

151 cases, full prompt, 4 steps, guidance 1.0, seed base 0. Judge: GLM via
SiliconFlow, 140 of 151 scored (11 empty API replies, to be retried).

| | klein 4B, no mask | RefEdit-SD3, no mask | UltraEdit freeform | UltraEdit oracle mask |
|---|---|---|---|---|
| mis-targeted | **34 (23%)** | 43 (28%) | 60 (40%) | 0 (0%) |
| no tracked change | **0** | 10 (7%) | 12 (8%) | 1 |
| off-instance edit | 9 (6%) | 0 | 0 | 1 |
| measurable | 108 (72%) | 98 (65%) | 79 (52%) | 149 (99%) |
| valid (K=10) | 21 (14%) | 38 (25%) | 1 | 16 (11%) |
| leakage ratio median (K=10) | 0.155 | 0.082 | 1.121 | 0.154 |
| sibling excess median (K=10) | +0.0166 | +0.0083 | +0.1634 | +0.0097 |
| judged `overall` median, all judged | 9.00 (n=140) | — | — | — |
| judged `overall` median, valid+measurable | 9.22 (n=18; 3 below 5) | — | — | 4.87 (n=16; 8 below 5) |

Reference floors: ground truth 0.011 / −0.005; category-level 1.001 / +0.157.

**Reading, by the rule fixed above: mis-targeted > 10%, so instance mis-targeting
survives in a 2026 base.** It is slightly below RefEdit-SD3's rate and well below
UltraEdit-freeform's, but nowhere near the 0% a mask gives.

Also in the numbers:
- The model always acts: zero no-change cases, against 7–8% for the old models.
- Judged quality is far higher than UltraEdit-oracle on the comparable subset
  (9.22 vs 4.87). The judge was calibrated on RefEdit-SD3 outputs only, so the
  blind audit must confirm this.
- Mis-targeted cases still score a judged median of 7.09 on the target region
  (it was 0.00 for RefEdit-SD3). Unverified inference: klein often edits the
  target *and* a sibling, i.e. category-level leakage, rather than only the wrong
  instance. Needs a look at the images.
- Sibling excess (+0.0166) is about twice RefEdit-SD3's and UltraEdit-oracle's.
- Only 14% of cases are valid at K=10, and 49 of 151 have an off-instance hot spot
  louder than the target: klein changes the rest of the frame more than a
  mask-conditioned editor does. Background preservation is a second open issue.

**Judge, complete (151/151, `runs/gate_c/vlm_quality_klein4b_none.jsonl`):** `overall`
median 9.00, mean 7.00; semantic-consistency score ≥ 8 in 121 of 151; `overall` < 5 in
36. By outcome: measurable 9.22 (n=108), mis-targeted 6.20 (n=34), off-instance 3.00
(n=9). Valid+measurable: 9.22 (n=20, 3 below 5).

**Blind audit (40 klein cases, single arm, ids NOT the earlier audit's 40):**

| arm | clean | degraded | destroyed | wrong_edit | no_edit | clean % |
|---|---|---|---|---|---|---|
| klein 4B, no mask | 9 | 1 | 0 | **28** | 2 | 22% |
| UltraEdit oracle (earlier audit, other ids) | 9 | 12 | 3 | 6 | 10 | 22% |

- Artifacts ("AI-look"): degraded + destroyed = **1 of 40**, against 15 of 40 for
  UltraEdit-oracle. Different ids, so indicative, not paired.
- Clean rate is 22%, the same as UltraEdit-oracle's and under the 50% line.
- The failure mode moved: 28 of 40 are `wrong_edit`.
- **The judge and the human disagree sharply.** The judge gives a high semantic
  score to 80% of cases; the audit calls 22% clean. Until the two are cross-tabulated
  per case, the judged 9.0 must not be quoted as klein's quality. Open: what the 28
  `wrong_edit` cases are (leakage onto siblings, which the target-crop judge cannot
  see, or a genuinely different edit), and whether the audit sample over-represents
  mis-targeted cases (it is stratified by outcome).


### Cross-tabulation of the audit (ledger + key pushed by the user, 2026-11-14)

The audit sample is stratified, not random: 16 measurable / 15 mis-targeted / 9
off-instance, against 108 / 34 / 9 in the full run.

| human verdict | measurable | mis-targeted | off-instance | judge `overall` median | judge sc ≥ 8 |
|---|---|---|---|---|---|
| clean (9) | 6 | 2 | 1 | 8.05 | 7 of 9 |
| degraded (1) | 1 | 0 | 0 | 5.48 | 1 of 1 |
| wrong_edit (28) | 9 | 13 | 6 | 8.29 | 18 of 28 |
| no_edit (2) | 0 | 0 | 2 | 4.87 | 1 of 2 |

- **The judge does not separate clean from wrong_edit** (8.05 vs 8.29). It scores the
  target crop only, so it cannot see an edit that also landed on siblings. For klein it
  measures "was the target edited well", not "was only the target edited".
- **Rater's description of the 28 wrong edits:** almost all also edited untargeted
  siblings; 4 were a different edit on the target itself (whole cake removed instead of
  half; a cat added beside the dog instead of replacing it; two parrots instead of one).
  This split is the rater's summary, not a per-case label.
- **The metric's `mis_targeted` undercounts leakage.** It fires only when a sibling
  changed MORE than the target. In the `measurable` stratum, where the target changed
  most, 9 of 16 were still judged wrong_edit.
- **Weighted to the full 151:** clean ≈ 30% (6/16, 2/15, 1/9 by stratum); wrong_edit
  ≈ 64%. If about 24 of 28 wrong edits are sibling leakage, roughly half of all klein
  edits on this benchmark leak onto a sibling. One rater, small strata: an estimate,
  not a measurement.

Next, before any method work: (1) tag each wrong_edit in the ledger's `notes` as `leak`
or `true` so the split is countable; (2) score the trivial baseline, klein's output
composited into the source through the oracle mask, which removes sibling leakage by
construction and shows what a mask alone buys on this base.

## Composite baseline — scope (written before any run)

`--klein-composite` edits with no mask, exactly as the plain arm (same call, same
seed), then pastes the result into the source through the oracle mask
(`--mask-dilate 8`, `--klein-feather 4`, both frozen here). Outside the mask the
output is the source, so sibling leakage is zero by construction.

```bash
python bench/run_gate_c.py --model flux2-klein-4b --klein-composite \
  --mask-mode oracle --out runs/gate_c/klein4b_comp_oracle.jsonl \
  --save-images runs/gate_c/img_klein4b_comp_oracle
```

Audit the composite arm on the **same 40 ids** as the klein audit. `--carry-over`
reads any JSON list of records with an `id`, so the klein key file serves directly:

```bash
python bench/blind_audit.py --build \
  --arm comp:runs/gate_c/klein4b_comp_oracle.jsonl:runs/gate_c/img_klein4b_comp_oracle \
  --reference comp --carry-over runs/gate_c/blind_klein_key.json --extra 0 \
  --out-dir runs/gate_c/blind_comp \
  --ledger runs/gate_c/blind_comp_ledger.json --key runs/gate_c/blind_comp_key.json
python bench/blind_audit.py --score runs/gate_c/blind_comp_ledger.json \
  --key runs/gate_c/blind_comp_key.json
```

One arm, 40 panels. It is not blind to the arm (the rater knows these are paste-backs),
but it is paired with the klein verdicts case by case. Not run here: `--extra 0` with
a carry-over is untested.

How the composite arm's clean rate (of 40) will be read:

| composite clean | reading |
|---|---|
| ≥ 70% | A mask plus paste-back is enough on this base. No learned region mechanism is needed; what remains is obtaining the mask (referring segmentation) and the cases below. |
| 40–70% | The mask removes leakage but something else fails often. Classify the failures before choosing a method. |
| < 40% | Paste-back is not enough; conditioning the model on the region is a live method question. |

Record separately, as they are what paste-back cannot fix: visible seams or lighting
mismatch at the mask edge; edits that need to extend past the mask (added objects,
shadows, pose changes); removals, where the pasted region still shows the model's
whole-image re-render; and the 4 true wrong edits, which a mask does not address.

### Composite baseline — result (2026-11-15, user's run and audit, same 40 ids)

| arm | clean | degraded | destroyed | wrong_edit | no_edit | clean % |
|---|---|---|---|---|---|---|
| klein 4B, no mask | 9 | 1 | 0 | 28 | 2 | 22% |
| klein 4B + paste-back through the oracle mask | **19** | 4 | 0 | 4 | **13** | **48%** |

Metric side: 39 of 40 audited cases are now valid+measurable (was 5), as expected when
everything outside the mask is the source.

**Reading, by the rule fixed above: 48% is in the 40–70% band.** The mask removes
leakage (wrong_edit 28 → 4) and more than doubles the clean rate, but paste-back
alone is not enough.

What is left, 21 of 40 (totals only; per-case pairing needs the comp ledger and key):
- 13 `no_edit`. Expected mechanism, not yet checked per case: where klein edited
  only a sibling, the target region it pastes back is unchanged. A mask applied
  AFTER generation cannot redirect the edit; the model has to be told where.
- 4 `wrong_edit`, the same count as the rater's "true wrong edits" in the plain arm.
- 4 `degraded`, the paste-back's own cost (seams or mismatch at the edge), up from 1.

The sample is stratified (16 measurable / 15 mis-targeted / 9 off-instance), so 48% is
not a population rate; the weighted figure needs the per-case files.

### Composite baseline — paired with the plain arm (ledgers pushed 2026-11-15)

Plain klein verdict (rows) → paste-back verdict (columns), same 40 ids:

| plain \ paste-back | clean | degraded | wrong_edit | no_edit |
|---|---|---|---|---|
| clean (9) | 6 | 1 | 1 | 1 |
| degraded (1) | 1 | 0 | 0 | 0 |
| wrong_edit (28) | 12 | 3 | 3 | 10 |
| no_edit (2) | 0 | 0 | 0 | 2 |

13 cases became clean, 3 stopped being clean (exact two-sided sign test p = 0.021).

Paste-back clean rate by the plain run's metric class:

| plain run's class | share of all 151 | paste-back clean | plain clean |
|---|---|---|---|
| measurable (target changed most) | 108 (72%) | 13 / 16 | 6 / 16 |
| mis-targeted | 34 (23%) | 6 / 15 | 2 / 15 |
| off-instance | 9 (6%) | 0 / 9 | 1 / 9 |

Weighted to all 151: paste-back ≈ **67%** clean, plain ≈ 30%. Still inside the
40–70% band, just under its upper edge; small strata, one rater.

- **Where the model already edits the target, a mask plus paste-back is nearly
  enough** (13 of 16).
- **All 13 `no_edit` cases come from the two classes where the plain edit landed
  elsewhere** (6 mis-targeted, 7 off-instance). Confirmed: a mask applied after
  generation cannot move the edit.
- **Some of those are a mask-coverage limit, not a model failure.** Several are
  additions whose correct location is beside the referenced instance ("add a wine
  glass in front of the woman", "add a child standing beside the rear of a car",
  "add a bird to the bench next to..."). The oracle mask is the referenced instance,
  so paste-back deletes a correctly placed addition. By instruction text about 3–4 of
  the 13; not verified against the images.
- The 4 `wrong_edit` cases are 3 carried over (cake, dog→cat, laptop wallpaper) plus
  one that was clean in the plain arm (bird → birdhouse, noted "leak and false").

**What a method now has to beat:** ≈ 67% clean overall, 81% where the base already
targets correctly. The residual is the ≈ 28% of cases where the base edits the wrong
place, plus additions that belong outside the instance mask.

**Next baseline before any training — crop, edit, paste.** Crop to the target's
box with a margin so siblings are out of view, edit the crop with the benchmark's
single-instance instruction (`edit_instruction_single`), paste back. It tells the
model where without changing the model. If it clears the residual, the result is a
pipeline (referring segmentation → crop → edit → paste), not a learned mechanism.

## Crop-edit-paste baseline — scope (written before any run)

`--klein-crop`: crop the source to the oracle mask's box plus a 25% margin (min 16 px),
upsample the crop to about 512² for the model, edit it, paste it back through the mask
(`--klein-crop-paste mask`, feather 4). Margin, feather and dilation are frozen here.
Run with `--ablation` so both the full referring instruction and the benchmark's
single-instance instruction are produced; **the single instruction is the primary
arm**, because the full one refers to context the crop no longer shows.

```bash
python bench/run_gate_c.py --model flux2-klein-4b --klein-crop --ablation \
  --mask-mode oracle --out runs/gate_c/klein4b_crop_oracle.jsonl \
  --save-images runs/gate_c/img_klein4b_crop_oracle

python bench/blind_audit.py --build \
  --arm crop:runs/gate_c/klein4b_crop_oracle.jsonl:runs/gate_c/img_klein4b_crop_oracle \
  --reference crop --prompt-kind single \
  --carry-over runs/gate_c/blind_klein_key.json --extra 0 \
  --out-dir runs/gate_c/blind_crop \
  --ledger runs/gate_c/blind_crop_ledger.json --key runs/gate_c/blind_crop_key.json
```

Same 40 ids as the two earlier audits. Not checked here: that `--save-images` keeps
the `single` and `full` outputs apart, and that the audit finds the `single` images.
Look at the first few panels against the instruction before judging all 40.

Reading of the crop arm's clean count (of 40; paste-back alone was 19):

| crop clean | reading |
|---|---|
| ≥ 30 | Cropping tells the model where well enough. The practical answer is a pipeline (find the object → crop → edit → paste). A learned region mechanism would need a different justification (speed, edits needing scene context, additions outside the box). |
| 24–29 | A real gain over paste-back, with a residual. Classify it before deciding. |
| ≤ 23 | No meaningful gain over paste-back. Telling the model where needs to happen inside the model: the case for a region-conditioned adapter. |

Record separately: cases that fail *because* context was cropped away (lighting or
scale mismatch after paste, instructions that need the scene), and additions that
belong outside the mask (re-check those with `--klein-crop-paste box`).

### Crop baseline — automated result (2026-11-16, user's run, before the dilation fix)

`flux2-klein-4b+crop-mask`, oracle mask, 151 cases × {full, single} prompt:

| | full | single |
|---|---|---|
| mis-targeted | 1 (refedit-27) | 1 (refedit-27) |
| measurable | 150 | 150 |
| valid (K=10) | 146 (97%) | 147 (97%) |
| leakage ratio median | 0.002 | 0.002 |
| sibling excess median | −0.0009 | −0.0008 |

These are at the ground-truth floor (0.011 / −0.005) **by construction**: everything
outside the mask is the source. As with UltraEdit's oracle arm, the where-metrics are
saturated and say nothing about whether the edit is right. Full vs single prompt shows
no difference on them (sign test p = 0.74). Only the blind audit can score this arm.

**Audit panels built (2026-11-16).** `runs/gate_c/blind_crop/` has 40
panels on the same 40 ids; the key's metrics match the `single` records in 40 of 40 and
the `single` and `full` images differ in 38 of 40 (the other two, refedit-14 and -156,
have identical prompts). `blind_audit.py` now filters each arm to `--prompt-kind`;
before, a two-prompt file was keyed by id and the last line won, which happened to be
`single`. The `READING` footer that `--score` prints is about RefEdit-SD3 and does not
apply; read the count against the table above.

### Crop baseline — audit result (2026-11-16, user's audit, same 40 ids, single prompt)

> **Read the correction further down first.** In 12 of these 40 cases the crop box was
> enlarged by a dilation bug, in 4 of them to the whole image. The counts below are as
> observed; the reading is on hold until the rerun.

| arm | clean | degraded | destroyed | wrong_edit | no_edit | clean % |
|---|---|---|---|---|---|---|
| klein 4B, no mask | 9 | 1 | 0 | 28 | 2 | 22% |
| + paste-back through the oracle mask | 19 | 4 | 0 | 4 | 13 | 48% |
| + crop, edit, paste | **24** | 3 | **4** | 3 | 6 | **60%** |

**Reading, by the rule fixed above: 24 is in the 24–29 band, on its lower edge.** One
verdict fewer would be the "no meaningful gain" band. The band stands as the reading: a
gain over paste-back, with a residual to classify. Context for how large the gain is:

- Paired with paste-back on the same ids: 7 became clean, 2 stopped being clean
  (exact two-sided sign test p = 0.18). Against the plain arm: 17 and 2 (p = 0.001).
- Weighted to all 151 by the plain run's class, crop ≈ **65%** clean and paste-back
  ≈ 67%. This near-tie turns on two cases (refedit-154 and -84, the whole difference
  in the `measurable` row below, each worth about 4.5 points); it does not override
  the count.
- The two arms win on different cases:

| plain run's class | share of all 151 | plain clean | paste-back clean | crop clean |
|---|---|---|---|---|
| measurable (target changed most) | 108 (72%) | 6 / 16 | 13 / 16 | 11 / 16 |
| mis-targeted | 34 (23%) | 2 / 15 | 6 / 15 | 9 / 15 |
| off-instance | 9 (6%) | 1 / 9 | 0 / 9 | 4 / 9 |

Where the base edits the wrong place, cropping helps (13 of 24 against 6 of 24). Where
the base already aims correctly, the two are not distinguishable (11 against 13 of 16,
two cases). Crop has 4 `destroyed` verdicts where the two earlier arms had none.

**The 13 cases paste-back left unedited** (the ones a mask after generation cannot
fix): crop made 4 clean (refedit-190, -14, -130, -176), 6 are still `no_edit`, and 3
became wrong_edit / destroyed / degraded. Telling the model where by cropping fixes
under a third of them.

**Residual, 16 of 40.** Failure type from the rater's notes where given (quoted), and
otherwise from the panels, opened after judging was finished (seven panels: the four
unnoted destroyed/degraded and three `no_edit`). Type only; no verdict was changed.

- **The instance mask clips the edit, 6 cases.** Three `no_edit` additions whose place
  is beside the instance (refedit-153 child beside the car, -39 wine glass in front of
  the woman, -172 bird on the bench; by instruction text, the same three flagged under
  paste-back). Three seen in the panels: refedit-29, the added parrot sits on the
  shoulder outside the chef's mask and only a sliver survives the paste; -154, the
  bear is re-dressed inside the mask while the veil outside it stays and the cape is
  cut at the edge; -57, the jug is removed but the blender's base, outside the mask,
  remains. All six are candidates for the `--klein-crop-paste box` re-check.
- **Old and new object mixed, 2.** refedit-183 (half backpack, half basketball) and
  -72 ("this is a cat-dog").
- **Scale or placement, 2.** refedit-113 ("this cat is big as a cow") and -151
  ("floating birdhouse"). These are the only two that look like lost scene context.
- **Edit not made, 3 `no_edit`.** refedit-184 (hair bow; small target, no visible
  change), -156 (remove the apple; the object fills the crop and is still there),
  -199 (goatee). On -199 the goatee looks absent in the edited half of `panel_0015`
  at panel resolution; worth a second look by the rater.
- **A different edit, 3 `wrong_edit`.** refedit-117; -84 (suit recoloured along with
  the shirt); -150 (half the cake, wrong in all three arms).

Clean in at least one of the two mask baselines: 26 of 40. Clean in neither: 14.

**What this means for the method question (WITHDRAWN 2026-11-16, see the correction
below; kept for the record).** A fixed pipeline (mask, then paste-back
or crop) reaches roughly two thirds clean on this benchmark either way. The largest
single residual is not the model but the paste: an instance mask is the wrong shape
for additions and for edits that change the object's outline. Lost scene context
accounts for two cases, not most of them.

Limits: one rater; 40 stratified cases with strata as small as 9, so per-class rows are
estimates. This audit was not blind to the arm and was the rater's third pass over the
same 40 ids; `destroyed` appears four times here after none in the two earlier
sittings, so a shift in how the rubric was applied cannot be excluded.

### Correction (2026-11-16): the crop was not a crop in 54 of 151 cases

Found while checking the box-paste run against its images. `run_gate_c.dilate` grew the
mask with `np.roll`, which wraps round the image. A target within 8 px of a border
reappeared as a strip on the opposite border; the crop takes the mask's bounding box,
so the box stretched across the image.

Evidence, all from files on disk:
- Predicting each case's crop box with the wrap explains every changed pixel of the
  box-paste images in 151 of 151 cases; predicting it without the wrap leaves changes
  outside the box in 52.
- In the 22 cases where the wrapped box is the whole image, the crop arm's `full`
  output is pixel-identical to the paste-back arm's: same input, prompt and seed.

| | of 151 | of the 40 audited |
|---|---|---|
| mask reaches a border (a strip of up to 8 px on the opposite side, every dilated arm) | 67 | 16 |
| crop box enlarged | 54 | 12 |
| crop box = the whole image (intended in 3) | 22 | 4 |

In the enlarged cases the box covered a median 81% of the image where 38% was
intended. Ids and box sizes: `runs/gate_c/crop_wrap_affected.json`.

**What this does to the results above.**
- **Crop audit, 24 of 40.** The count stands as observed, but in 12 of the 40 the arm
  as run was not the arm as specified, so its reading against the 24–29 band is **on
  hold** until the rerun. Not known: which way the count moves.
- **Residual classification.** Five of the 16 non-clean cases are among the 12
  (refedit-184, -153, -39 `no_edit`; -183 `destroyed`; -113 `degraded`). For -184 and
  -39 the model was given the whole image. Their failure types are unexplained until
  rerun.
- **Withdrawn:** "the largest single residual is not the model but the paste" and
  "lost scene context accounts for two cases". Both leaned on affected cases.
- **Crop automated table.** Where-metrics under mask paste are saturated by
  construction, so those numbers barely depend on the box; they will be re-recorded
  with the rerun.
- **Paste-back and UltraEdit-oracle arms.** Same dilation, so in the 67 border cases
  their masks carried the strip of up to 8 px on the opposite border. Small next to
  what those arms measure; not re-run. The frozen metric's own `off_instance._dilate`
  wraps the same way and has been left untouched: it removes that strip from the
  off-instance area. Changing it is a separate decision.
- **Not affected:** the plain arm (no mask), and the grounding probe, its join with
  the audits and the feature check, which use the undilated masks.

**Fix.** `dilate` now pads before rolling. Its self-test checks that an interior mask
is bit-identical to the old function and that refedit-184's box no longer reaches the
far borders (bounding box rows 332–511, columns 0–118; before, the whole image).
`python bench/run_gate_c.py --self-test` passes on CPU. Not run: any model.

### Crop with box paste — automated result (2026-11-16, user's run, BEFORE the fix)

`flux2-klein-4b+crop-box`, 151 cases, single prompt, split by whether the wrap enlarged
the crop box:

| | box enlarged (54) | box as intended (97) |
|---|---|---|
| mis-targeted | 11 | 2 |
| valid (K=10) | 12 | 62 |
| sibling excess > 0.02 (cut-off picked here) | 19 | 25 |

Most of the run's 13 mis-targeted cases come from the enlarged boxes, where siblings
were inside the crop. In the 97 cases run as intended, box paste still shows sibling
change in about a quarter; that mixes real edits with the crop's resample round trip,
and the split between the two is not known.

Seen in the images, for the record and not as verdicts: with box paste a whole parrot
appears on the chef's shoulder in refedit-29 (mask paste left a sliver), the cape in
-154 is no longer cut, and in -57 the neighbouring glass loses its straw. -29, -154
and -57 had the intended box. The additions in -153 and -39 and the hair bow in -184
(which landed on the wrong man) came from enlarged or whole-image boxes and say
nothing about cropping.

**Untested baseline worth one line:** a text rule (instructions that add an object get
box paste, the rest mask paste) is still a fixed pipeline. 27 of the 151 instructions
start with add / put / place / insert, 10 of them among the audited 40.

### Rerun after the fix (commands; nothing below has run)

```bash
python bench/run_gate_c.py --self-test
python bench/run_gate_c.py --model flux2-klein-4b --klein-crop --ablation \
  --mask-mode oracle --out runs/gate_c/klein4b_crop2_oracle.jsonl \
  --save-images runs/gate_c/img_klein4b_crop2_oracle
python bench/run_gate_c.py --model flux2-klein-4b --klein-crop --klein-crop-paste box \
  --ablation --mask-mode oracle --out runs/gate_c/klein4b_cropbox2_oracle.jsonl \
  --save-images runs/gate_c/img_klein4b_cropbox2_oracle
```

New file names, so the first runs stay on disk for comparison. Before trusting the
rerun: the 97 cases whose box did not change should reproduce their old images within
a small tolerance (same input, prompt and seed). If they do, only the 12 enlarged ids
among the 40 need new verdicts for the crop arm. That mixes two sittings, so whether
to re-judge 12 or all 40 is the rater's call. The band (≥ 30, 24–29, ≤ 23) is
unchanged.

### Rerun after the fix — result (2026-11-16, user's runs, checked from the saved images)

- **The fix took effect.** Box-paste changes lie inside the intended crop box in 151 of
  151 cases.
- **Unaffected cases reproduce.** The 84 cases whose mask never reached a border are
  pixel-identical to the first run in both arms; the 13 that only carried a strip
  differ in at most 0.3% of pixels; all 54 enlarged cases changed.

| single prompt, 151 cases | mask paste, first run | mask paste, rerun | box paste, first run | box paste, rerun |
|---|---|---|---|---|
| mis-targeted | 1 | 1 | 13 | 4 |
| valid (K=10) | 147 | 148 | 74 | 91 |
| leakage ratio median | 0.002 | 0.001 | 0.060 | 0.024 |
| sibling excess > 0.02 (cut-off picked here) | 4 | 5 | 44 | 33 |
| hot spot louder than the target | 0 | 0 | 34 | 27 |

Mask paste stays saturated, as it must. Box paste with the correct box: mis-targeting
falls from 13 to 4, and about a fifth of cases (33) still show sibling change, which
mixes real edits with the crop's resample round trip.

**Audit still owed.** Of the 40 audited ids, 12 have a new crop output; the other 28
are unchanged (24 pixel-identical, 4 within the strip). `runs/gate_c/crop2_rejudge_ids.json`
lists those 12 plus 8 of the 24 identical ones (seed 1116) as hidden repeats, so the
same sitting also measures how consistently the rubric is applied:

```bash
python bench/blind_audit.py --build \
  --arm crop:runs/gate_c/klein4b_crop2_oracle.jsonl:runs/gate_c/img_klein4b_crop2_oracle \
  --reference crop --prompt-kind single \
  --carry-over runs/gate_c/crop2_rejudge_ids.json --extra 0 \
  --out-dir runs/gate_c/blind_crop2 \
  --ledger runs/gate_c/blind_crop2_ledger.json --key runs/gate_c/blind_crop2_key.json
```

Fixed before judging: the corrected crop count is the 17 clean among the 28 unchanged
ids plus the clean verdicts among the 12, read against the same band (≥ 30, 24–29,
≤ 23). On the 8 repeats, the first-pass verdicts were 5 clean, 1 degraded, 1 wrong_edit,
1 no_edit; fewer than 6 of 8 matching means the rubric has drifted enough that the
three arms' counts should not be compared to within a few cases.

### Crop baseline — corrected audit result (2026-11-17, user's re-judge of 20 panels)

**Rubric consistency.** On the 8 hidden repeats (panels pixel-identical to the first
crop audit) 7 verdicts match; the one change is degraded → destroyed (refedit-154),
and clean / not-clean agrees in 8 of 8. That clears the 6-of-8 bar fixed above. The
rater may have recognised some panels, so this is an upper bound on consistency.

**The 12 re-run cases** (first verdict → verdict with the correct crop box): 6 unchanged
clean (refedit-14, -19, -74, -69, -15 and, new, -184 no_edit → clean); 2 lost clean
(-139 and -126 → degraded); -39 no_edit → degraded; -183 destroyed → no_edit;
-113 degraded → wrong_edit ("cat big as a cow", so that scale error is real with the
intended box too); -153 still no_edit.

| arm, same 40 ids | clean | degraded | destroyed | wrong_edit | no_edit |
|---|---|---|---|---|---|
| klein 4B, no mask | 9 | 1 | 0 | 28 | 2 |
| + paste-back through the oracle mask | 19 | 4 | 0 | 4 | 13 |
| + crop, edit, paste — first run (box wrong in 12) | 24 | 3 | 4 | 3 | 6 |
| + crop, edit, paste — **corrected** | **23** | 5 | 3 | 4 | 5 |

**Reading, by the rule fixed before the first run: 23 is in the "≤ 23" band — no
meaningful gain over paste-back.** It sits on the band's edge exactly as 24 sat on the
other side, but this time the other evidence agrees with the band:

- Paired with paste-back: 6 became clean, 2 stopped being clean (sign test p = 0.29).
  Against the plain arm: 17 and 3 (p = 0.003).
- Weighted to all 151 by the plain run's class: crop ≈ 66%, paste-back ≈ 67%.

| plain run's class | share of all 151 | plain clean | paste-back clean | crop clean (corrected) |
|---|---|---|---|---|
| measurable (target changed most) | 108 (72%) | 6 / 16 | 13 / 16 | 11 / 16 |
| mis-targeted | 34 (23%) | 2 / 15 | 6 / 15 | 10 / 15 |
| off-instance | 9 (6%) | 1 / 9 | 0 / 9 | 2 / 9 |

The pattern from the first run survives the fix: where the base edits the wrong place,
cropping helps (12 of 24 against 6 of 24); where it already aims correctly, the two
are within two cases of each other. Of the 13 cases paste-back left unedited, crop
makes 5 clean and leaves 5 unedited. Clean in at least one of the two baselines: 25
of 40.

**What stands.** With the benchmark's own mask, both fixed pipelines reach about two
thirds clean and neither dominates. The rule's stated consequence for "≤ 23" was that
telling the model where has to happen inside the model; read that as "cropping does
not close the gap paste-back leaves", not as evidence that a learned mechanism would.
Failure types for the six re-run cases that are not clean have not been re-classified,
so the withdrawn sentences about the paste shape stay withdrawn. One rater, 40
stratified cases, two sittings mixed for this arm.

## Predicted-mask pipeline — scope (written before any run, 2026-11-17)

Every mask result above uses the benchmark's own mask. A mask-free method competes
with a pipeline that has to FIND the instance first: referring segmentation, then
paste-back. This measures that pipeline's first step on the same 151 cases.

**Model.** One backend, a sentence-level referring-segmentation model (Sa2VA family;
the exact checkpoint is recorded in every output row). The benchmark has only the full
editing instruction, not the referring phrase, so the model must take a sentence. Two
caveats fixed here: Sa2VA is trained on RefCOCO-family data and RefEdit-Bench's images
come from RefCOCO (the instructions were written by hand), so its score here may be
inflated; and it runs the model repository's own code.

**Prompt, frozen (no variants after a run):**
`Please segment the existing object in the image that this editing instruction refers to: {instruction}`
For "add X beside Y" the benchmark's target is Y, which is what this asks for. The
4-case smoke run is for mechanics only, not for tuning this sentence.

**Primary statistic: which instance the predicted mask lands on,** not IoU with the
whole instance. Many instructions name a part (shirt, screen, goatee) while the ground
truth is the whole person or laptop; a correct part mask would fail an IoU test. With
`in_T` = share of predicted pixels inside the target and `in_S` = the largest share
inside any one sibling (target pixels removed):

| class | rule (frozen) |
|---|---|
| `target` | `in_T` ≥ 0.5 and `in_S` < 0.2 |
| `sibling` | `in_S` ≥ 0.5 and `in_T` < 0.2 |
| `both` | `in_T` ≥ 0.2 and `in_S` ≥ 0.2 (paste-back would leak through this mask) |
| `empty` | fewer than 0.05% of the image's pixels |
| `other` | anything else |

Reported with it: a sensitivity table over the two thresholds (0.5 / 0.7 / 0.9 ×
0.1 / 0.2 / 0.3), IoU with the target as a secondary number, and the model's raw text
answer per case.

**Controls, run through the same save, load and score path:** the ground-truth target
mask must score 151 of 151 `target`; the largest sibling's mask must score 0. Then the
single-instance instruction, on the 141 cases whose two prompts differ: it names only
the category, so its `target` rate shows how much comes from something other than the
referring expression. It is not a clean null (its edit words carry some referent
information, as the attention probe found).

**Reading (amends the rule proposed in chat, because of the contamination):**

| `target` class, full instruction | reading |
|---|---|
| ≤ 113 of 151 (75%) | Strong evidence: same-kind referents are hard for a pipeline too, even with a model that may have seen these images. The mask-free method direction is alive, and the benchmark claim extends beyond editors. |
| ≥ 136 of 151 (90%) | Finding the instance is solved ON THIS BENCHMARK, possibly inflated. A method cannot claim aiming as its contribution here without a set the segmenter has not seen. Not, by itself, a decision about the paper. |
| 114–135 | Mixed. Report by class and move to the end-to-end arm. |

Reported separately, because it is where a pipeline would have to beat the editor: the
43 cases where plain klein edited off target, against the 108 where it did not; and
for comparison klein's own rates (edit on target 108 of 151; attention points at the
target 118 of 151).

**Then, end to end:** paste-back with the predicted masks
(`--klein-composite --mask-mode predicted --pred-masks DIR`), compared with oracle
paste-back case by case. A predicted mask goes through the same 8 px dilation; an
empty mask yields the source unchanged. Whether to audit it is decided after the
automatic numbers.

**Built (2026-11-17), not yet run on a model.** `bench/predict_masks.py` and
`--mask-mode predicted` in `bench/run_gate_c.py`; both self-tests pass on CPU.
Checkpoint: `ByteDance/Sa2VA-Qwen2_5-VL-7B` (Apache-2.0, about 34 GB on disk, greedy
decoding per its own code; revision recorded per row). Its card's example omits a
`processor` argument that this checkpoint's code requires; the backend follows the
official demo script instead. It needs a recent `transformers` and `qwen_vl_utils`:
**run it in a separate environment, and do not upgrade the one klein runs in**, or
klein's outputs may stop being pixel-comparable with the earlier arms.

Run in this order; each step gates the next.

```bash
# 1. controls: no model. Must print target 151 of 151, then 0 of 151.
python bench/predict_masks.py --backend oracle
python bench/predict_masks.py --backend sibling

# 2. runner path: paste-back through the ORACLE masks read from disk.
python bench/run_gate_c.py --model flux2-klein-4b --klein-composite \
  --mask-mode predicted --pred-masks runs/gate_c/pred_masks_oracle_full \
  --out runs/gate_c/klein4b_comp_predoracle.jsonl \
  --save-images runs/gate_c/img_klein4b_comp_predoracle

# 3. smoke: 4 cases, mechanics only. Look at the overlays and raw answers.
python bench/predict_masks.py --backend sa2va --limit 4 \
  --out runs/gate_c/pred_masks_smoke.jsonl --out-dir runs/gate_c/pred_masks_smoke \
  --save-overlays runs/gate_c/pred_overlays_smoke

# 4. full runs, then the report
python bench/predict_masks.py --backend sa2va --prompt-kind full \
  --save-overlays runs/gate_c/pred_overlays_sa2va_full
python bench/predict_masks.py --backend sa2va --prompt-kind single
python bench/predict_masks.py --report runs/gate_c/pred_masks_sa2va_full.jsonl \
  --report-single runs/gate_c/pred_masks_sa2va_single.jsonl \
  --outcomes runs/gate_c/klein4b_none.jsonl

# 5. end to end: paste-back through the predicted masks (full instruction only)
python bench/run_gate_c.py --model flux2-klein-4b --klein-composite \
  --mask-mode predicted --pred-masks runs/gate_c/pred_masks_sa2va_full \
  --out runs/gate_c/klein4b_comp_pred.jsonl \
  --save-images runs/gate_c/img_klein4b_comp_pred
```

Checks fixed here. Step 1: anything other than 151 and 0 stops the line; list the ids
(a sibling lying wholly inside the target would score as `target`, a benchmark fact
rather than a bug). Step 2: on the 84 cases whose mask never reached a border, the
images must be pixel-identical to the existing paste-back arm; that validates the
predicted-mask path of the runner, which has never executed, and gives a post-fix
oracle baseline for step 5. Step 5 uses the full instruction only: the masks come from
it, so a single-prompt edit through them would mix two conditions. After step 4, count
masks the scorer calls `empty` (under 0.05% of the image) that are not all-zero, since
the runner only skips all-zero masks.

**Steps 1 and 2 — passed (2026-11-17, user's runs, checked from the saved files).**
- Controls: the ground-truth mask scores `target` in 151 of 151; the largest sibling
  scores `sibling` in 151 of 151, `target` in 0.
- Runner path: paste-back through the oracle masks read from disk is pixel-identical
  to the existing paste-back arm in all 84 cases whose mask never reached a border,
  with identical target-change values. The other 67 differ in at most 3.8% of pixels,
  which is the wrapped strip the dilation fix removed. `klein4b_comp_predoracle.jsonl`
  is therefore the post-fix oracle paste-back baseline for step 5.

Environment note: `qwen_vl_utils` was installed into the container that runs klein.
Installed there: torch 2.6.0+cu124, diffusers 0.44.0.dev0, transformers 5.23.0. Whether
that install changed anything klein uses is not known from the package list; an 8-case
plain rerun compared against `img_klein4b_none` settles it. The checkpoint's config
names transformers 4.56.1, so its code may not load under 5.x. Sa2VA therefore runs in a
separate venv under WSL (transformers 4.56.1, torch 2.6.0+cu124), not in the klein
container; the model loads straight to the GPU (`device_map`) because loading through
CPU RAM ran WSL out of memory.

**Klein environment check — passed (2026-11-18).** The container was recreated through
`docker/compose.yml` (the one with `qwen_vl_utils` is gone). An 8-case plain rerun
(`envcheck_none.jsonl`) is pixel-identical to `img_klein4b_none` in 8 of 8, with the same
seeds and target/sibling change values, so step 5 runs on the same klein as every
earlier arm.

**Step 3 — smoke run passed (2026-11-18, 4 cases, overlays viewed).** Every raw answer
is `Sure, [SEG].`; decoding greedy; revision `4cd6709067cf257235e922c201a6f265292f5fc8`.
Classes match the overlays: refedit-2 (lower quilt), -5 (woman with pizza), -8 (pink
case) are on the target with nothing on siblings. refedit-7 is a real miss: "Let the man
with longer curly hair, wearing a loose tie be a woman" gets a mask on the woman at the
left edge, not the man. The instruction names the edit's result ("a woman"), and the
segmenter took it as the referent. Four cases say nothing about the rate; they show the
pipeline runs and that the scorer reads the masks correctly.

**Step 4 — result (2026-11-18, user's runs; misses checked against overlays and masks).**
One mask per case; raw answers are `Sure, [SEG].` (109) or `Sure, it is [SEG].` (42);
one revision throughout.

| prompt | target | sibling | both | other | empty | median IoU |
|---|---|---|---|---|---|---|
| full instruction | **137** | 8 | 0 | 5 | 1 | 0.80 |
| single-instance instruction | 92 | 38 | 2 | 14 | 5 | 0.27 |

- **Reading: 137 of 151 is in the "≥ 136" band — finding the instance is solved on this
  benchmark, possibly inflated by contamination.** It clears the band by one case, and
  the sensitivity table puts it at 136 (t_in 0.7) and 121 (t_in 0.9). Even the strictest
  cell is above the "≤ 113" band, so the line does not support "same-kind referents are
  hard for a pipeline too".
- The referring expression is what does it: on the 141 cases whose prompts differ, the
  full instruction alone finds the target in 47, the single prompt alone in 2
  (p < 1e-4).
- Against the editor's own aiming (plain klein edit on target, 108 of 151): the
  segmenter finds the target in 38 cases where klein missed, and misses in 9 where klein
  hit (p = 2.5e-5). On the 43 cases klein edited off target it finds the target in 38.
  Its misses do not concentrate where klein's do (Fisher p = 0.54).
- Misses (14), from the overlays I viewed: the instruction names the edit's result and
  the segmenter goes there (refedit-7 "be a woman" → the woman; refedit-100 "to a young
  girl" → a girl), or it lands on a non-instance object (refedit-88 "the man in black
  wear a scarf" → his chair). Not every miss was viewed; no count by type.
- Post-step-4 check: one mask the scorer calls `empty` is not all-zero (refedit-71, 63
  pixels, 81% inside the target, "Add a necklace to the woman…"). The runner will paste
  through it, so step 5 edits a tiny region there rather than returning the source.

What this means for the plan, per the reading fixed above: a method cannot claim
**aiming** as its contribution on this benchmark, because an off-the-shelf segmenter
plus the instruction already aims at 91% here. The open question moves to step 5:
whether paste-back through these masks keeps the oracle paste-back's quality (about two
thirds clean on the audit sample), i.e. whether the pipeline is a full answer or only
an answer to the aiming half.

**Step 5 — automatic result (2026-11-18, `klein4b_comp_pred.jsonl`, full instruction).**
Measurable 140, mis-targeted 8, off-instance 3, against the post-fix oracle paste-back's
150 measurable. The outcome follows the mask almost one to one: all 136 cases with a
`target` mask whose oracle run was measurable stay measurable; 6 of 8 `sibling` masks
become mis-targeted; the 3 off-instance cases are `other` masks. Nothing was skipped as
empty; refedit-71's 63-pixel mask gives target change 0.0007 against 0.027, effectively
no edit. **Under paste-back this metric mostly measures where the mask is, not whether
the edit is any good,** so these numbers are not the comparison.

What the metric misses, seen in the images: on some cases Sa2VA's mask lies inside the
right person but covers only a small or scattered part of it, and paste-back through it
cuts off the edit. refedit-29 ("add a parrot on the shoulder of the chef"): the mask is a
few patches on his hair; oracle paste-back shows the parrot, predicted shows none.
refedit-27 ("hold a burger instead of a glass"): the mask is scattered patches on her
jacket, not the glass or hand; oracle shows a burger, predicted keeps a glass with a red
fragment pasted onto it. Among the 137 `target` masks, 11 give a target change under half
the oracle's (all with IoU ≤ 0.16). Two overlays viewed; the other nine are not
classified (part mask versus fragment). Either way, "lands on the right object" is not
"covers the pixels the edit needs".

**Decision: a targeted two-arm blind audit, not a 40-panel rerun.** On the 40 audit ids,
the predicted-mask image differs from the post-fix oracle paste-back image in more than
1% of pixels in 17; the other 23 are near-identical and keep their verdicts. Of the 19
oracle-clean ids, only refedit-160 (sibling mask) and -71 (63-pixel mask) differ
materially, so a full 40-panel audit would land near 17 by construction and could not
reach a low band. Instead, the 17 differing ids (`runs/gate_c/pred_audit_ids.json`) go
into one shuffled build with both arms, predicted and post-fix oracle (34 panels, same
sitting, arm hidden). Bands set 2026-11-18, after viewing refedit-29 and -27 and the
image-difference counts above, before any panel is judged. Statistic: net loss = ids
clean under oracle only minus ids clean under predicted only, among the 17.

| net loss | reading |
|---|---|
| ≤ 2 | Predicted masks cost no more than the known misses: this frozen pipeline matches oracle paste-back on the audit sample. |
| 3–4 | Mixed: report the cases. |
| ≥ 5 | This frozen pipeline (this prompt, pasting through the raw mask) loses edits that oracle paste-back keeps, beyond its aiming misses. It does not show a mask-free method is needed: obvious variants (paste through the mask's box, more dilation, ask for the whole object) are untested, and the pipeline's ceiling is oracle paste-back either way. |

Build in the klein container (it reads `/data`):

```bash
python bench/blind_audit.py --build \
  --arm pred:runs/gate_c/klein4b_comp_pred.jsonl:runs/gate_c/img_klein4b_comp_pred \
  --arm oracle:runs/gate_c/klein4b_comp_predoracle.jsonl:runs/gate_c/img_klein4b_comp_predoracle \
  --reference oracle --carry-over runs/gate_c/pred_audit_ids.json --extra 0 \
  --out-dir runs/gate_c/blind_pred \
  --ledger runs/gate_c/blind_pred_ledger.json --key runs/gate_c/blind_pred_key.json
```

**Predicted-mask audit — result (2026-11-18, user's judging of 34 panels).** All 34
judged. Among the 17 ids, oracle paste-back clean 8, predicted clean 5: **net loss 3, the
"3–4, mixed" band.** No id is clean under predicted only. The three losses:
- refedit-160, clean → wrong_edit ("leaked to sibling"): the mask is on the sibling
  microwave. A known aiming miss.
- refedit-71, clean → no_edit: the 63-pixel necklace mask. A known mask failure.
- refedit-181, clean → degraded ("change the white cat on the right to an orange cat"):
  the mask covers the cat but misses its tail, so the pasted cat is orange with the old
  black tail. The one loss from mask shape alone.

Also: refedit-29 degraded → no_edit (the parrot cut off; not a clean loss). The oracle
arm, re-judged blind in this sitting, matches its earlier verdicts in 16 of 17
(refedit-139 degraded → clean).

On the 40 audit ids (the other 23 near-identical, verdicts carried): oracle paste-back
about 19–20 clean, predicted about 16–17. Reading: on this sample the frozen pipeline
loses about 3 of 40 against oracle paste-back, two from the 9% of masks that miss and one
from an incomplete mask. It sits close to its ceiling, and its ceiling is oracle
paste-back (19–20 of 40 on this stratified sample, about two thirds weighted to 151). The finding to carry forward: **with a
segmenter that aims at 91%, the remaining gap is edit quality (no_edit, degraded,
wrong_edit under a correct mask), not aiming.**

Noted while reading the diffusers source (0.43.0): the library ships a
`Flux2KleinInpaintPipeline` that takes `mask_image`. That is a third mask-given
baseline (masking inside the sampler rather than after it) and should be scored
alongside paste-back and crop before a learned mechanism is claimed to beat "a mask".

## Fresh-case aiming test — scope (written before any case, 2026-11-18)

**Question.** Sa2VA finds the target in 137 of 151 RefEdit-Bench cases, but it was trained
on RefCOCO-family data and every RefEdit-Bench image is a RefCOCO photograph. Is 91% a
property of the pipeline, or of this benchmark? This decides whether aiming is still
open (learned-grounding line) or closed (evaluation finding + edit quality).

**Two arms, written by the user, nothing run until both are frozen.**
- **Arm A (the band):** at least 60 cases (domains below) on images that are not COCO and not from any
  referring-segmentation set (RefCOCO/+/g, gRefCOCO, ReasonSeg, GranD/SA-1B, MeViS,
  Ref-YouTube-VOS). Own photos are best; PIE-Bench++ or ImgEdit images are allowed if
  their source is checked and recorded. MagicBrush is COCO, so arm B only.
- **Arm B (interpretation only):** 20 cases on RefEdit-Bench / COCO images with freshly
  written instructions, preferably aimed at an instance the benchmark did not target.
  It separates "the images are familiar" from "the user's expressions are harder than
  RefEdit's".

**Case rules (enforced by `bench/fresh_cases.py --check`).**
- Each image has at least two instances of the target's category; every same-category
  instance gets a box (target first). Ground truth is boxes, not masks.
- At most 2 cases per image (different targets). Arm A: ≥ 10 cases of each expression
  type: `attribute` ("the woman in red"), `spatial` ("the left cup"), `relation` ("the
  dog next to the bench").
- One editing sentence in RefEdit style, with only the referring words needed to
  disambiguate; mix edit kinds (replace, change colour/attribute, add, remove).
- Choose the image and target before writing the sentence. Write all cases, run
  `--check`, record `sha256sum runs/fresh/cases.json` here, then run. No case is edited
  or dropped after a run.

**Pipeline, unchanged:** same Sa2VA checkpoint, same frozen prompt, images resized to
512×512, same `target / sibling / both / other / empty` scorer with t_in 0.5 and
t_leak 0.2, against boxes (sibling boxes minus the target box). Every overlay is viewed;
a class the viewer disagrees with (boxes are crude where instances overlap) goes into
`overrides.json` with a reason, and the report prints the band with and without them.

**Domains (decided 2026-11-18, user: an ideal model should work on photos, paintings
and illustrations).** Arm A is at least 60 cases: ≥ 25 photos, ≥ 15 illustrations,
≥ 15 paintings, each case tagged `domain`. The band below is read on all of arm A;
separately, any domain at ≤ 70% is reported as "aiming open for that domain" whatever
the total says. At 15 cases a domain's rate is ±25 points, so a domain reading is a
flag, not a measurement.

**Bands on arm A target rate (agreed 2026-11-18):**

| arm A target | reading |
|---|---|
| ≥ 85% (≥ 51 of 60) | Aiming is solved in general for this pipeline. The paper is the evaluation finding plus the edit-quality residual. |
| 71–84% | Mixed: report per expression type; no line reopened or closed. |
| ≤ 70% (≤ 42 of 60) | Aiming is open off RefCOCO; the learned-grounding line returns, and an uncontaminated split becomes part of the contribution. |

Arm B read with arm A when A ≤ 84%: B ≥ 17 of 20 → the drop comes from the images
(familiarity/contamination); B ≤ 14 of 20 → the fresh expressions are harder than
RefEdit's, which reopens aiming for a different reason. 60 cases give about ±9 points
at 95%, so the bands are coarse on purpose.

Commands (arm A and B in one `cases.json`; GUI annotator needs a matplotlib window, e.g.
WSLg; any tool giving pixel boxes `[x0, y0, x1, y1]` works instead):

```bash
python bench/fresh_cases.py --annotate /path/to/images --cases runs/fresh/cases.json
python bench/fresh_cases.py --check --cases runs/fresh/cases.json
sha256sum runs/fresh/cases.json          # record above before running
# in the Sa2VA venv:
python bench/fresh_cases.py --run --cases runs/fresh/cases.json \
  --out runs/fresh/sa2va.jsonl --out-dir runs/fresh/masks --save-overlays runs/fresh/overlays
# view every overlay, write runs/fresh/overrides.json if needed, then:
python bench/fresh_cases.py --report runs/fresh/sa2va.jsonl --cases runs/fresh/cases.json \
  --overrides runs/fresh/overrides.json
```

### Fresh-case smoke run (2026-11-18, user's runs; images viewed; arm S, never counted)

Sa2VA puts the mask on the intended instance in all three cases (`in_T` 1.00,
`in_S` 0.00): the back-right girl in dark blue, not the front-right girl in light blue,
and the left Special Week in both spellings. Three cases say nothing about the rate.

- **Teio (both spellings).** klein changes 0.3% of pixels; the user confirms it does not
  know Tokai Teio. This is missing character knowledge, not instance selectivity, so it
  is out of scope. Named-identity edits stay out of arm A.
- **Ice axe** ("make the girl in the back row in blue hold an ice axe in her hand").
  All three arms fail, each differently:
  - *plain:* a stray blade behind the middle girl's head, attached to no one, plus a
    third arm from the target reaching down past the front-right girl to hold the shaft.
    Her two raised gloves are still there.
  - *paste-back:* keeps the third arm (inside her mask) and cuts the axe off at the mask
    edge. The mask removes the off-target object and leaves the anatomy error.
  - *crop-box:* a plausible axe in front of her, but its shaft is gripped by the red
    glove next to her, while her own navy gloves stay raised. The object lands in the
    region and is attached to the wrong hand.

Reading: a correct mask is not enough for an edit that must attach an object to the
referent's body. Choosing a better region (crop-box) fixes the object being cut off,
but the remaining failures are a limb that should not exist and an attachment to the
wrong hand. The 40-panel audit already contains the same kind: refedit-27 (burger in
hand) and -29 (parrot on shoulder).

Count from `bench/cases_refedit_final.json`, by reading the instructions: about 10 of
151 cases add an object attached to the referent's body (refedit-27, -29, -36, -71,
-73, -85, -88, -141, -162, -184). Most "holding/wearing" matches are in the referring
words, not the edit. So this kind is rare on this benchmark; how badly it fails here
is not yet counted.

## Attachment-edit count — scope (written before any case, 2026-11-18)

**Question.** With aiming correct, how often does the pipeline fail when the edit must
attach an object to the referred person's body (hold, wear, sit on), and is that worse
than an edit inside the same person's outline? The smoke ice-axe case failed three ways
(third arm, axe cut off, axe in the neighbour's hand); one case is not a rate.

**Sets (judged together in one shuffled blind sitting; set and arm hidden).**
- **Fresh (arm T in `fresh_cases.py`), the one the reading uses.** Multi-person scenes,
  the referent among at least one same-category sibling.
  - ≥ 30 `attach` cases: ≥ 10 `hold` ("make the woman on the left hold an umbrella"),
    ≥ 8 `wear` (hat, scarf, glasses, necklace), ≥ 5 `onbody` (a cat on her lap, a
    parrot on his shoulder); ≥ 8 per domain (photo, illustration, painting).
  - ≥ 15 `inbody` controls: a change inside the clothes the person already wears
    (recolour, swap jacket for a rain jacket), each on the same image and the same
    target box as one attach case. This separates "attachment is hard" from "anything
    in these scenes is hard".
  - No named characters (that is knowledge, not attachment). Arm T images are never
    used in arm A. Max 2 cases per image (an attach case and its control). Write all,
    `--check`, record the sha256, then run.
- **RefEdit-Bench (supporting only).** The 10 attachment cases in
  `bench/attach_ids_refedit.json`, from images already on disk: plain, oracle
  paste-back (post-fix), crop-box. Note the paste arm here uses the benchmark's mask,
  the fresh paste arm uses Sa2VA's.

**Arms (fresh):** `fresh_cases.py --edit` writes plain, paste-back through the Sa2VA
mask, and crop-box (crop around the mask, edit, paste the whole box). **Primary arm:
crop-box**, fixed now because it is the arm that does not cut objects off; no best-of
across arms.

**Rubric (`bench/attach_audit.py`), the first that applies:** `no_object` (absent or
cut off past recognition) > `wrong_owner` (held/worn by someone else or by no one) >
`anatomy` (a body part added, missing or malformed, anyone's) > `identity` (the
referent's face or body changed beyond the edit, or merged with someone) >
`off_target` (the edit is right, something else changed) > `degraded` > `clean`.

**Statistics, on fresh cases Sa2VA aimed correctly (class `target`; mis-aimed cases are
reported separately), crop-box arm.** "Edit right" = verdict `clean`, `off_target` or
`degraded`: the edit on the referent is right, whatever else happened (amended
2026-11-18 after the second smoke run, before any arm-T case was written: crop-box
pastes its whole box and recolours siblings inside it by construction, which must not
count as an attachment failure; `off_target` is reported beside it).
A = edit-right rate on all aimed attach cases;
F = share of attach failures that are `wrong_owner` or `anatomy`; Z = share that are
`no_object`; gap = edit-right rate of in-body controls minus that of their attach
partners, **on pairs only** (same image, same person, both aimed), with the discordant
counts (attach-only failures, control-only failures). For the `no_object` failures, the
plain arm's verdict on the same case says whether klein drew the object at all.

| result (rows read top to bottom, first match) | reading |
|---|---|
| A ≥ 70% edit-right | Attachment is not a major residual for this pipeline; no method target here. |
| A ≤ 50% and Z ≥ 50% | The object does not appear. If plain drew it in ≥ half of those cases, the region choice is the problem (cheap to fix); if not, klein does not do these edits. Neither is attachment. |
| A ≤ 50%, F ≥ 50% and paired gap ≥ 25 points | Attachment is a specific residual (worse than in-body edits on the same people, failing by owner or anatomy): candidate method target. |
| A ≤ 50% and paired gap < 25 points | A general quality problem in these scenes, not specific to attachment. |
| anything else | Mixed: report the cases. |

At 30 cases a rate is about ±17 points; these bands only separate large effects.

`refedit_items` (the RefEdit panels) is tested only with fake bench rows, COCO records
and image dirs; the first real `--build` is its smoke test, so look at a few RefEdit
panels (target outlined green, instruction caption) before judging any.

Commands:

```bash
python bench/fresh_cases.py --check --cases runs/fresh/attach.json
sha256sum runs/fresh/attach.json        # record here before running
# Sa2VA venv
python bench/fresh_cases.py --run --cases runs/fresh/attach.json \
  --out runs/fresh/attach_sa2va.jsonl --out-dir runs/fresh/attach_masks \
  --save-overlays runs/fresh/attach_overlays
# klein container (reads /data for the RefEdit panels)
python bench/fresh_cases.py --edit --cases runs/fresh/attach.json \
  --out-dir runs/fresh/attach_masks --edit-dir runs/fresh/attach_edits
python bench/attach_audit.py --build \
  --fresh-cases runs/fresh/attach.json --fresh-edits runs/fresh/attach_edits \
  --refedit-arm plain:runs/gate_c/img_klein4b_none \
  --refedit-arm paste:runs/gate_c/img_klein4b_comp_predoracle \
  --refedit-arm cropbox:runs/gate_c/img_klein4b_cropbox2_oracle \
  --out-dir runs/fresh/attach_blind
# judge every panel in runs/fresh/attach_blind/ledger.json (do not open key.json), then
python bench/attach_audit.py --score runs/fresh/attach_blind --aiming runs/fresh/attach_sa2va.jsonl
```

### Second smoke run (2026-11-18, user's runs; every grid and overlay viewed)

**Box bug, mine:** the classroom file is 2364×1330 and its boxes were drawn on a
2000×1125 copy, so the run scored the two desk cases `both` / `other`. Rescored from the
saved masks with the boxes rescaled, both are `target` (teacher's desk `in_T` 1.00;
left desk 0.82, its mask also covers the chair beside it). Boxes fixed in
`bench/smoke_cases_example.json`; cases now record `image_wh`, and `--run` / `--edit`
refuse a file whose size differs.

| case | Sa2VA | plain klein | paste-back | crop-box |
|---|---|---|---|---|
| rain jacket (back-right girl) | target | target **and middle girl** yellow | only the target yellow | target yellow; middle girl's jacket and the front girl's hood partly yellow (inside the box) |
| jacket to red (same girl) | **empty mask** ("Sure, it is [SEG].") | every girl red or orange, front-right girl's whole outfit red | source unchanged | not run (empty mask) |
| teacher's desk white | target | every desk and chair white | only the teacher's desk white | teacher's desk and the student desks next to it white |
| near-left desk red | target (+ chair) | most desks and chairs on the left red | target desk and the chair beside it red | target desk, the desk behind it and chairs red |

Readings:
- **Plain klein leaks on every familiar edit here.** Each colour or garment change
  spread to same-category instances, in photos and in the illustration. The leakage
  that started this project is strong in these scenes, not only in RefEdit-Bench.
- **Paste-back is right on all three cases with a mask**; its errors are the mask's
  (the chair under the left-desk mask). On these edits the pipeline is close to done.
- **Crop-box leaks inside its box by construction.** It is still the arm that keeps an
  added object whole (the ice axe), so it stays primary for arm T with the "edit right"
  statistic above; it is not a preservation baseline.
- **One segmenter miss:** "Change the jacket of the girl in the back row in blue to red"
  gives an empty mask, while the rain-jacket sentence on the same girl gives a correct
  one. Same instruction-shape as the earlier misses (the sentence names a colour the edit
  should produce). One case, not counted.

## Attribution arm — design and smoke criteria (written before any GPU run, 2026-11-18)

**Idea (referent-counterfactual change attribution).** Neither fixed region works: the
referent's mask cuts off what extends past it (axe, parrot), and the crop box recolours
neighbours inside it. Instead, let the editor's own outputs decide. Run klein again,
same seed, with the same edit aimed at a sibling (`counter_instructions`, written per
case: "make the girl in the back row in pink hold an ice axe…"). Outside the referent's
(dilated) Sa2VA mask, keep a pixel only if it changed vs the source, differs from every
counterfactual output, and connects to the mask through such pixels. Inside the mask
everything is kept, so a leak that also hits the target cannot erase the target's edit.
Paste the edit through that region, feathered as paste-back.

Fixed now: 1/4-resolution grid, 3×3 box blur, both thresholds 30/255, 4-connectivity.
One extra klein run per counterfactual sentence. Code: `attribution_mask` in
`bench/fresh_cases.py`; `--edit` writes `<id>_attrib.png`, `<id>_attrib_mask.png` and
`<id>_counter<k>.png` for cases with `counter_instructions`, and prints
`changed_outside / spillover_dropped / attributed_kept` (grid cells). Tested on synthetic
images and end to end with a fake pipe; not run on a GPU.

**Known limits, stated before the run.** A leak that happens only for the real referent
is kept. If two prompts with the same seed diverge everywhere (klein regenerates the
whole image), every change looks referent-specific and the arm degenerates toward
"plain, connected to the mask"; `spillover_dropped` near zero on a case with a visible
leak is that failure.

**Smoke reading, on the four smoke cases with a mask and counterfactuals** (axe, rain
jacket, teacher's desk, near-left desk; red jacket has no mask):
- *Works:* on at least 2 of the 3 in-body cases the attrib image has no sibling change
  that paste-back does not also have, **and** on the axe it keeps visibly more of the
  object than paste-back. Then it becomes a fourth arm in arm T, scored on edit-right
  and `off_target` against paste-back and crop-box, written into the arm-T scope before
  any arm-T case exists.
- *Fails:* it keeps sibling changes paste-back removes on 2 or more in-body cases, or
  `spillover_dropped` is near zero where the plain edit visibly leaked. Then the
  counterfactual does not isolate spillover with this editor; one diagnosis only
  (view `<id>_counter0.png` against `<id>_plain.png`), no threshold tuning on these
  cases.
- Anything else: report the four cases, decide with the user.

### Attribution arm — smoke result (2026-11-19, user's run in `runs/fresh/smoke_edits_attrib`; all grids viewed)

Changed-pixel fractions (vs source, >30/255) and what the images show:

| case | paste | crop-box | connected (no counter) | **attrib** | plain vs counter0 differ | seen |
|---|---|---|---|---|---|---|
| rain jacket | 0.051 | 0.109 | 0.063 | **0.052** | 0.077 | attrib ≈ paste: target yellow, middle girl not; `connected` keeps part of the middle girl's yellow, the counterfactual removes it |
| teacher's desk | 0.042 | 0.100 | 0.435 | **0.043** | 0.010 | attrib ≈ paste; `connected` keeps every white desk, the counterfactual removes all of it |
| near-left desk | 0.067 | 0.110 | 0.167 | **0.140** | 0.337 | **fails**: keeps red chairs and desks around the target. The counter run ("…on the right") spread red to a *different* set of desks, so the left-side leak looked referent-specific |
| ice axe | 0.007 | 0.017 | 0.012 | **0.012** | 0.041 | keeps the shaft and pick that paste cut, i.e. it rescues **the third arm** holding them; the stray blade behind the middle girl (also in the counterfactual) is dropped |

**Reading against the criteria fixed before the run.** In-body cases: 2 of 3 with no
sibling change beyond paste-back (rain, teacher's desk); 1 fails (near-left desk). Axe:
keeps visibly more of the object than paste-back. By the letter that is the "works" row,
but the substance does not support adopting it as the method:
- On in-body edits it only matches paste-back, which was already right; there is
  nothing for it to win there.
- Its premise, that spillover does not depend on who is referred to, fails when the leak
  spreads *from* the referent: klein recolours the referent's neighbourhood, so moving
  the referent moves the leak (near-left desk, 34% of pixels differ between the two runs).
- On the one attachment case it faithfully keeps what the generator drew outside the
  mask, and what the generator drew is a third arm.

**Decision (with the user, 2026-11-19): attribution is not the method.** It stays an
optional arm-T column, not a contribution. The smoke runs together say region choice is
exhausted: paste-back already handles in-body edits, and for additions every region
rule (mask, box, attribution) can only keep or cut what the generator produced. The
remaining failure is in generation itself: limbs that should not exist and objects bound
to the wrong hand.

## Seed sweep — is the right answer in klein's output at all? (rule written before any run, 2026-11-19)

**Question.** Every region rule can only keep or cut what klein draws. If klein sometimes
draws the axe in the target's own hand with two arms, a training-free "generate several,
check the skeleton, keep a valid one" method is possible. If it never does, rejection
cannot help and the line moves to skeleton conditioning or training.

**Run.** `smoke-axe` only, plain klein (nothing pasted), seeds k = 0…7 with
`case_seed("smoke-axe", k)`; seed 0 reproduces the earlier plain image (third arm, stray
blade). Output: `<id>_seed<k>.png` and `<id>_seeds_sheet.png`.

**Label each seed by eye, first that applies:**
`no_object` (no axe, or unrecognisable) > `wrong_owner` (held by another girl, or by no
one: floating, lying, stuck behind someone) > `anatomy` (anyone has an extra, missing or
malformed limb or hand) > `off_target` (axe correct, but another girl's body or clothes
changed) > `correct` (the back-right girl holds the axe in one of her own two hands, no
body part added or lost anywhere).

**Rule:**

| correct of 8 | reading |
|---|---|
| ≥ 2 | The right answer is within klein's distribution. A skeleton check that picks it is worth building: next, the same sweep on 3–5 photo attachment cases with an automatic pose check. |
| 1 | Marginal: 8 more seeds (k = 8…15); ≥ 3 of 16 reads as "within reach", fewer as "out of reach". |
| 0 | Out of reach for rejection on this case: the line moves to giving klein the skeleton (a pose reference image, then training), not to more sampling. |

One illustrated case decides only whether the idea survives the smoke, not the method.
Seeds are not re-labelled after the sheet is seen, and no seeds are added beyond the
table's own rule. Rejection stays in or out on the photo cases' own result.

```bash
python bench/fresh_cases.py --edit --seeds 8 --only smoke-axe \
  --cases bench/smoke_cases_example.json --edit-dir runs/fresh/smoke_seeds
```

### Seed sweep — result, seeds 0–7 (2026-11-19, user's run in `runs/fresh/smoke_seeds`)

Labels are **mine**, from the sheet and full-resolution crops of the back row; the user
had not sent labels. They stand unless the user disagrees on a specific seed.

| seed | what is drawn | label |
|---|---|---|
| 0 | blade behind the middle girl held by no one; a third arm from the target holds a shaft | wrong_owner (also anatomy) |
| 1 | no axe | no_object |
| 2 | large blade held up between the back-left and middle girls, not by the target | wrong_owner |
| 3 | no axe | no_object |
| 4 | axe raised behind the middle girl's head, in a hand that is not the target's | wrong_owner |
| 5 | axe held between the back-left and middle girls | wrong_owner |
| 6 | **the target holds an ice-axe pick in her own left hand**; her right red mitten stays raised, two hands. Her left glove turned from navy to brown. **The back-left girl's open raised mitten became a fist** | off_target |
| 7 | a large axe held in front of the target's face by the **red mitten**; her navy glove stays raised | **anatomy** (user's label, adopted: the red mitten is the pink girl's, not the target's, whose gloves are navy; the hand is drawn as if it belonged to both, i.e. a hand shared between two bodies). My first label, `correct`, was wrong |

**Reading by the rule, with the user's label for seed 7: 0 of 8 correct, the "out of
reach" row.** No further seeds (the 8–15 run was only allowed under the marginal row).
Rejection sampling does not survive the smoke on this case; the line moves to giving
klein the skeleton. Caveat kept on record, not used to change the reading: seed 6 has the
attachment right (her own hand, with its glove recoloured navy → brown) and its one fault
is another girl's hand outside the target's mask, which paste-back would remove.

What the 8 seeds show: the axe appears in 6 of 8, and **none** is held by a hand that is
unambiguously the target's own and unchanged. The failure is ownership: whose hand, and
hands that belong to two bodies at once (seed 7) or to no body (seed 0).

## Skeleton reference — does klein follow a stick figure? (rule written before any run, 2026-11-19)

**Why.** The seed sweep put the axe case in the "out of reach" row: klein does not
produce a correct owner/anatomy often enough to select. Next step by that rule: give
klein the skeleton. Cheapest form, no training: FLUX.2 klein takes several reference
images (each gets its own position offset in `Flux2KleinPipeline`), so the second
reference is a stick-figure drawing of everyone's pose, with a red mark where the object
is held. The prompt gets a fixed suffix (`POSE_SUFFIX` in `fresh_cases.py`) asking it to
keep each body as drawn and not to draw the lines.

**Case.** `smoke-axe-raised`, on the user's own drawing (same 452×640 canvas as the
poster): "make the girl in the back row with her arm raised hold an ice axe in her raised
hand"; the red mark sits on the back-left girl's raised arm. This target is the back-left
girl, not the earlier back-right one; a raised hand in open sky is probably an easier
attachment, which is why the same seeds also run **without** the drawing as the control.

**Run.** Seeds k = 0…7, each seed twice: plain (`<id>_seed<k>.png`) and with the drawing
(`<id>_pose_seed<k>.png`), same seed, same instruction (the pose run adds only the suffix).

**Labels, first that applies:** `sketch_leak` (blue or red lines of the drawing visible)
> `no_object` > `wrong_owner` > `anatomy` (any extra, missing, shared or malformed limb or
hand, anyone's) > `off_target` (axe right, another girl changed) > `correct`. Labelled by
the user; plain and pose sheets judged in the same sitting.

| result | reading |
|---|---|
| pose correct ≥ 3 of 8 **and** ≥ plain correct + 2 | klein uses a stick figure zero-shot. Next: the photo attachment cases with detected skeletons. |
| pose and plain within 1 | klein ignores the drawing; the reference-image route is closed, the line moves to a trained pose adapter. |
| sketch_leak in ≥ 4 of 8, or pose correct ≤ plain correct − 2 | the drawing hurts; same consequence as "ignores". |
| anything else | report, decide with the user. |

```bash
# save the drawing as runs/fresh/smoke_images/yamanosusume_pose.png (452x640)
python bench/fresh_cases.py --edit --seeds 8 --only smoke-axe-raised \
  --cases bench/smoke_cases_example.json --edit-dir runs/fresh/smoke_pose
```

### Skeleton reference — first run void (2026-11-19, `runs/fresh/smoke_pose`; all 16 viewed)

**Mis-specified, my error; not read against the rule.** The user redrew the stick figure
with the **back-right** girl's arm raised and every joint marked red. The case still said
"the girl in the back row **with her arm raised**" (the back-left girl, who raises her
arm in the source), and the prompt suffix said "held where the red mark is", which now
pointed at every joint. Instruction and drawing named different girls.

What the images show anyway:
- **Plain (no drawing):** the back-left girl holds an axe in her raised hand in nearly
  every seed. Raised hand in open sky is an easy attachment; it needs no help.
- **With the drawing:** in pose seeds 1 and 2 the **back-right** girl raises her right
  arm and holds the axe, with her other glove still at her chest: the drawing's pose, which
  no plain seed shows. Seeds 0, 4, 5 follow the instruction (back-left girl); seeds 3, 6
  put the axe behind someone with no clear owner; seed 7 gives it to the middle girl and
  shifts the whole image's style. No drawn lines leak into any image.

So klein does take something from a stick figure, and it fights the instruction when they
disagree. That is a reason to run the test properly, not a result.

**Re-run, specified consistently (rule unchanged from the section above).** Case
`smoke-axe-pose`: the original hard target (back-right girl in blue), instruction "make
the girl in the back row in blue raise her right hand and hold an ice axe in it", the
user's second drawing as `yamanosusume_pose2.png`. Both arms (plain and with drawing) get
the same instruction, so the drawing is the only difference. The suffix no longer
mentions the red mark (`POSE_SUFFIX`); the grip is stated in the instruction only.

```bash
# save the second drawing (452x640) as runs/fresh/smoke_images/yamanosusume_pose2.png
python bench/fresh_cases.py --edit --seeds 8 --only smoke-axe-pose \
  --cases bench/smoke_cases_example.json --edit-dir runs/fresh/smoke_pose2
```

### Skeleton reference — consistent re-run result (2026-11-19, `runs/fresh/smoke_pose2`)

User's label: **fail on every seed, both sheets.** I viewed all 16 back-row crops and
agree; 0 correct of 8 with the drawing and 0 of 8 without. By the rule (within 1): **klein
does not use the stick figure for this edit; the reference-image route is closed.** No
lines leak. (The drawing file `yamanosusume_pose2.png` was not in the push; the run's
inputs therefore cannot be re-checked from the repo.)

What the failures have in common, plain and with drawing alike: the girl in blue keeps
**both** of her original gloves at her chest, and the raised arm holding the axe is a
**new** limb, grown from her shoulder, from behind her, or from the girl in pink's sleeve
(pink arm in plain seed 5, pose seeds 0–2). In 16 tries klein never moves an existing
arm: it adds one, or gives the job to a neighbour. The edit is drawn as pixels added on
top of an image it otherwise preserves, not as a body part changing position. For a
raised hand that already exists (the back-left girl, void run), the same instruction is
easy.

Consequence: the failure is not missing pose information (the drawing supplied it and
changed nothing) but that this editor cannot *re-pose* a part; it can only add. That is
the user's skeleton point in its sharpest form: a creator moves the arm, the editor
grows a new one.

**Pose seed 6, user's note (2026-11-19).** The user judged it the closest: the girl in
blue raises a navy-sleeved arm holding the axe and keeps her navy glove at her chest. In
the source only one of her hands is visible (the red mitten in front of her belongs to
the girl in pink), so a raised right arm need not be an added limb. But the raised arm
starts too far toward the pink girl, the upper arm is too long, the drawing style
differs, and it covers where the pink girl's red mitten was. Proportion and covering the
original arm, not ownership, are what fail here. Still `fail` by the user's label.

## Erase then redraw — the painter's order (rule written before any run, 2026-11-19)

**Idea.** Klein adds a limb rather than moving one. A painter would first erase what is in
the way, then draw the new pose. Two plain klein steps, same seed: step 1
`pre_instruction` removes the hand in front of the target's chest; step 2 runs the case's
instruction on step 1's output. Optional `pre_mask` (user-drawn, white = may change,
452×640) pastes step 1 into the source only there. The plain control (instruction on the
source, no step 1) runs on the same seeds in the same call.

**Case.** `smoke-axe-erase`: target the girl in blue; step 1 "Remove the gloved hand held
up in front of the chest of the girl in the back row in blue, so both of her arms hang
down at her sides out of view"; step 2 "make the girl in the back row in blue raise her
right hand and hold an ice axe in it" (the pose2 instruction).

**Labels.** Final images: as in the seed sweep (`no_object` > `wrong_owner` > `anatomy` >
`off_target` > `correct`), plus the limb label (`unchanged / moved / added / shared /
removed / other`). Step-1 images: `cleared` (her hand gone, nothing else broken) or
`not cleared`.

| result | reading |
|---|---|
| step 1 `not cleared` in ≥ 6 of 8 | Step 2 was not tested. One re-run with a user-drawn `pre_mask`; no other change. |
| erase correct ≥ 2 of 8 **and** ≥ plain correct + 2 | Erase-then-redraw gets round add-only on this case: it becomes a column in arm T (needs a step-1 sentence per attach case). |
| erase within 1 of plain | Clearing the way does not make klein draw a correct arm; the line goes to B (a trained re-posing adapter), justified by arm T. |
| anything else | report, decide with the user. |

```bash
python bench/fresh_cases.py --edit --seeds 8 --only smoke-axe-erase \
  --cases bench/smoke_cases_example.json --edit-dir runs/fresh/smoke_erase
```
Sheets: `smoke-axe-erase_seeds_sheet.png` (plain control), `_step1_seeds_sheet.png`,
`_erase_seeds_sheet.png`.

## Arm T rubric addition (2026-11-19, before any arm-T case)

Every arm-T panel also gets a **limb** label, independent of the verdict: `unchanged`,
`moved` (an existing limb changed position, nothing added), `added` (a new limb while the
original stays), `shared` (one limb drawn on two bodies), `removed`, `other`.
`attach_audit.py --score` refuses unknown labels, warns on missing ones, and prints a
limb table per set, edit kind and arm. The claim it is for: editors **add** instead of
**move** when an edit needs a pose change.

### Erase then redraw — result (2026-11-19, `runs/fresh/smoke_erase`; every image viewed)

**Step 1 failed: `not cleared` in 7 of 8 (my labels).** Asked to remove the hand in front
of her chest, klein removed far more:
- seeds 0, 1: the girl in blue is deleted entirely, replaced by mountains;
- seeds 2, 3, 4, 7: her body below the head dissolves into fog or cloud;
- seed 5: she is intact and her hands are still at her chest (nothing removed);
- seed 6: her hands are gone and her body is intact, though darker: the only `cleared`.

**Reading by the rule: step 2 was not tested.** With the target missing or dissolved,
step 2 mostly gave the axe to the girl in pink (final seeds 0, 1, 2, 4, 5), which says
nothing about redrawing. One re-run is allowed: same sentences, a user-drawn `pre_mask`.

Observation, not a reading: "remove" works on **whole instances**, not parts. Told to take
away a hand, the editor takes away the person, or her body. It is the same pattern as
add-instead-of-move: the editor's unit is the object, not the limb.

Risk of the re-run, stated now: the mask only limits *where* step 1 is pasted. If klein
still deletes the whole girl, the paste puts mountain or fog on her chest inside the
mask. If that happens in ≥ 6 of 8, the next step 1 is the inpainting pipeline
(`Flux2KleinInpaintPipeline`, the region filled with "her dark navy jacket"), not more
prompt wording.

```bash
# draw the mask on the 452x640 poster canvas: white over her navy glove and the area in
# front of her chest where the hand is, black elsewhere; save as
# runs/fresh/smoke_images/yamanosusume_erase_mask.png, then add to the case
#   "pre_mask": "runs/fresh/smoke_images/yamanosusume_erase_mask.png"
python bench/fresh_cases.py --edit --seeds 8 --only smoke-axe-erase \
  --cases bench/smoke_cases_example.json --edit-dir runs/fresh/smoke_erase_mask
```

### Erase then redraw, masked re-run — result (2026-11-19, `runs/fresh/smoke_erase_mask`)

The user's mask (white over the target's navy glove, in front of her chest) was used:
outside it, step 1 changed 0.0000 of pixels in every seed. Inside it, step 1 replaced the
hand with a patch of fog or haze in 6 of 8 seeds (0, 2, 3, 4, 6, 7), a sky-coloured patch
in seed 1, and left the hand in seed 5. User's verdict: not working; I agree.

**The decisive check: step 2 does not depend on step 1.** Same seeds, final image vs the
plain control (the instruction applied directly to the untouched source):

| seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| pixels differing **outside** the mask | 1.1% | 0.2% | 1.1% | 1.2% | 4.2% | 0.3% | 0.5% | 3.7% |

Apart from the masked patch itself, klein draws the same raised arm and axe, from the same
place, whether or not her hand is still there. Removing the obstacle does not change what
it draws, so a cleaner step 1 (the inpainting pipeline) would not change step 2 either.
**Option A (erase then redraw) is closed** without the inpainting follow-up: its premise,
that the added limb is caused by the old one being in the way, is contradicted.

Summary of the axe line, all on one illustrated case: region rules (paste, crop-box,
attribution) can only keep or cut what klein draws; more seeds give 0 of 8; a stick-figure
reference changes nothing (0 of 8 vs 0 of 8); clearing the old hand changes nothing. What
klein draws for "raise her hand and hold X" is a new arm whose origin does not depend on
the body that is there. Whether that holds beyond one poster is what arm T measures.

## Move then attach — smallest test of sketch-then-detail (rule written before any run, 2026-11-19)

**Why.** Every route that asks klein to change a pose has failed on the axe case, but when
a raised hand already exists the same attachment is easy (void pose run: the back-left
girl). The user's idea separates structure from appearance: a sketch decides the new
pose, a detail model renders it. Its smallest training-free form: **move** the existing arm
with a tool built to move parts (drag editing), then let klein **attach** the axe to the
now-raised hand.

**Step 1 — move (DragDiffusion, separate environment).** Released code, README states
~14 GB, SD-based, LoRA per image (github.com/Yujun-Shi/DragDiffusion). Run it in its own
venv, not in the klein container, and not at the same time as klein. In its Gradio UI, on
`yamanosusume.jpg`:
- editable mask: the girl in blue's left arm, glove and the space above her right
  shoulder (her own side only; not the pink girl);
- handle point: her navy glove at her chest, about (361, 217) in 452×640 pixels;
- target point: beside and above her head, about (395, 110);
- an anime SD1.5 checkpoint may suit the poster better than base SD1.5; record which.
Save the result as `runs/fresh/smoke_move/moved.png`.

Label step 1 once: **moved** (the glove is gone from her chest, one arm is raised from her
own shoulder, no extra limb, nobody else changed), **not moved** (little or no motion), or
**broken** (smeared arm, extra limb, face or neighbour damaged). Up to 3 attempts with
different point placements or checkpoints are allowed; report all of them, use the best.

**Step 2 — attach (klein, seeds 0–7).** Case `smoke-axe-moved`: "make the girl in the back
row in blue hold an ice axe in her raised hand" on `moved.png`. Labels as in the seed
sweep plus the limb label. Control: the same girl, no move step: 0 of 8 in the seed
sweep, the pose runs and the erase runs.

| result | reading |
|---|---|
| no attempt reaches `moved` | Drag tools cannot make this articulated move here; move-then-attach is closed at step 1, and sketch-then-detail needs a trained renderer that obeys a skeleton. |
| `moved`, and step 2 correct ≥ 3 of 8 | Moving first is enough: the smallest form of sketch-then-detail works. Next: automate it on photos (pose detector → planned keypoint → drag → attach) as an arm-T column. |
| `moved`, step 2 correct ≤ 1 of 8 | Even with the pose already right, klein fails to attach: the problem is not only re-posing. |
| anything else | report, decide with the user. |

```bash
# after step 1 (check moved.png's size; set image_wh in the case, rescale boxes if not 452x640)
python bench/fresh_cases.py --edit --seeds 8 --only smoke-axe-moved \
  --cases bench/smoke_cases_example.json --edit-dir runs/fresh/smoke_move
```

### Move then attach — skipped (2026-11-19, user's decision)

DragDiffusion could not be made to run in the user's environment (a dependency chain
pinned to 2023 packages, then UI errors). The test is dropped, not failed.

**What it was for:** to separate "klein cannot re-pose an arm" from "klein cannot attach
an object to the right hand". Existing runs already bear on that, without a drag tool:
- **free hand, no crowding** (back-left girl, raised hand in open sky, void pose run):
  klein attaches the axe correctly in nearly every seed;
- **hand in a crowd, no move strictly needed** (seed sweep: "hold an ice axe in her
  hand", the target's hand at her chest between her body and the pink girl's mitten):
  0 of 8, mostly another girl's or nobody's hand.
So the variable that looks decisive is whether the hand sits in open space or among other
people's hands and bodies, not only whether the arm must move. One poster, so this is a
hypothesis for arm T, not a result.

**Arm T addition (before any arm-T case is run):** attach cases carry an optional
`hand` tag, `free` (the hand that should hold it is in open space), `crowded`
(overlapping or touching someone else) or `hidden` (not visible in the source).
`attach_audit.py --score` prints edit-right by tag beside the reading; it is descriptive
and does not change the pre-registered bands. The hiking-photo umbrella case is tagged
`crowded` (his hand on the pole sits beside the olive-jacket man).

## Arm T — cases written (2026-11-20, `bench/attach_cases.json`)

From the user's images in `runs/fresh/arm-t/` (28 used; `apls1.webp` and `grad1.png` are
duplicates of the `.jpg` files). Instructions and boxes written by me from gridded
previews; every box checked on an overlay before committing.

- **53 cases: 38 attach + 15 in-body controls**, each control on the same image and target
  as one attach case. Attach kinds: hold 24, wear 8, on-body 6. Hand tags on hold cases:
  free 13, crowded 11.
- Domains of attach cases: photo 27, illustration 11, **painting 0**: the one rule still
  failing. `--check` / `--run` refuse until at least 8 painting attach cases exist (the
  domain rule was set for "photos, paintings and illustrations").
- `apec.jpg` is **not used**: making identifiable heads of state hold or wear things is
  political-manipulation territory and could not be shown in a paper. Other images of real
  people (athletes, actors, the Nasdaq photo) are used for internal testing; check
  publication rights before any edited image appears in a paper.
- Max 2 counted cases per image; no arm-T image may be used in arm A.
- Not yet frozen: the sha256 is recorded once the painting cases are added and `--check`
  passes.

**Paintings added (2026-11-20).** 9 paintings, 17 cases (13 attach, 4 in-body controls):
Botticelli, Leonardo's Adoration, van Gogh's Prisoners' Round, two Monets, Werner's
Proclamation, Warhol's Marilyns, The Night Watch, The Anatomy Lesson. Targets avoid the
nude Venus and the cadaver. The Warhol grid is nine copies of one face: a pure sibling
test with no hands (wear and in-body only).

**Arm T total: 70 cases, 51 attach + 19 controls**; attach domains photo 27 / painting 13
/ illustration 11; kinds hold 32 / wear 13 / on-body 6. `--check` passes. Not frozen yet:
the user reviews the instructions, then the sha256 is recorded here before any run.

**Frozen (2026-11-20).** `sha256 bench/attach_cases.json = 2bfd2810cfb553aa3c9dabb97dcf4226b5e5ae5b8b624d0fcdab9289263036fa`
(the user's hash, matched here). Two images the cases use, `nasdaq.jpg` and `tsurugi_group.jpg`,
had been deleted from `runs/fresh/arm-t/` in commit 8254d1c along with the intended removals;
restored from its parent, sizes match `image_wh`.

### Arm T step 1 — Sa2VA aiming (2026-11-20, user's run; all 70 overlays viewed)

One mask per case, raw answers `Sure, [SEG].` / `Sure, it is [SEG].`, revision
`4cd6709…` as before. **Aimed (`target`): 64 of 70, attach 46 of 51, controls 18 of 19.**
By domain, attach: photo 25 of 27, illustration 11 of 11, painting 10 of 13.

The six not aimed, each checked on the overlay:
- T-goph1-scarf, T-goph1-broom (van Gogh): the mask is on the prisoner beside the target.
- T-rambrandt2-cap ("the man on the far left"): the target is cut by the frame edge; the
  mask takes the leftmost whole figure instead.
- T-alps2-cap: scattered patches, mostly on the girl to the left of the target.
- T-hsm2-hat: a few dots on the target's head (0.02% of the image), class `empty`.
- **T-kon1-blazer is a scorer artifact:** the mask is on the right girl, but her box
  overlaps a sibling's, so `in_S` = 0.21 and the class is `both`. Excluded anyway, per
  the frozen rule (statistics use class `target`).

Paired gap therefore uses 17 of 19 pairs (alps2 and kon1 drop out). Several aimed
masks cover only a garment or a small part (controls naturally; among attach cases,
T-grad3-lei, -yama2-cat, -yama3-sunhat, -nemzeti-helmet, -spb1-bird cover under 60% of
the target box). Crop-box crops around the mask, so for these its box is small; that is
part of what the arm measures, not a reason to change anything now.

### Arm T judging — reduced to the primary arm (2026-11-20, decided after 30 panels, before scoring)

The full sitting is 240 panels. The reading uses only the fresh crop-box arm (plus the
plain arm's verdict on crop-box `no_object` cases), so after the user judged panels
0000–0029 (8 of them crop-box) the rest of the sitting is cut to the 62 remaining
fresh crop-box panels (`runs/fresh/attach_blind/todo_round2.txt`), then the plain panels
of the cases crop-box judges `no_object`. Paste-back and the RefEdit panels stay
unjudged beyond the first 30 and are not reported. Cost to blinding: the user now knows
the listed panels share one arm, though not which. The verdicts already given stand;
`limb` was missing on 29 of the 30 and is filled in afterwards.

### Arm T — result (2026-11-20, `attach_audit.py --score runs/fresh/attach_blind --aiming runs/fresh/attach_sa2va.jsonl`)

All 70 fresh crop-box panels judged. **Pre-registered reading: mixed: report the cases.**

| statistic (crop-box, Sa2VA-aimed) | value | band line |
|---|---|---|
| A, attach edit-right (clean+off_target+degraded) | 29/46 = 63% (clean 23, off_target 2, degraded 4) | ≥70% not a residual; ≤50% residual |
| F, owner+anatomy share of the 17 failures | 12/17 = 71% (wrong_owner 8, anatomy 4) | ≥50% |
| Z, no_object share of failures | 2/17 = 12% | ≥50% |
| paired gap, in-body control minus attach (17 pairs) | +47% | ≥25 |

A sits between the two lines, so neither "not a residual" nor "attachment-specific"
applies; F and the gap clear their bars but the rule does not let them override A.
Remaining failures: identity 3.

- **Robustness of the band:** 4 failures re-judged as passes would reach 70%; 6 passes
  re-judged as failures would reach 50%. The 95% Wilson interval on 29/46 is 49–75%, so
  it covers both lines; the band is the pre-registered answer, not a tight estimate.
- **Paired result (descriptive, not pre-registered):** over 17 pairs, 8 attach-only
  failures and 0 control-only failures (exact two-sided sign test p = 0.008). All 18
  aimed in-body controls are edit-right. On the same person in the same image, klein's
  crop-box edit changes clothing reliably and fails to attach an object about half the
  time. This is the strongest thing in the data; it sits beside the band, not over it.
- **Hand split (planned, descriptive):** crowded 7/14, free 11/17, untagged 11/15.
- **Post hoc, not planned:** hold 18/31, wear 6/9, on-body 5/6; photo 17/25,
  illustration 6/11, painting 6/10. Flags fail in 5 of 6 cases (four `wrong_owner`, one
  `anatomy`). These are observations for discussion, not findings.
- **Plain arm on the `no_object` cases:** panels 0101 and 0128 were not judged. The
  scorer's "plain drew the object in 0/2" is its default for missing verdicts, not a
  result. It cannot change the reading: plain_drew matters only when Z ≥ 50%.
- **`limb` was not collected.** Only panel 0028 has a label (`added`; the user wrote
  "3 arms" in the limb field, moved to `notes` by me with the user's sense kept; backup
  at `runs/fresh/attach_blind/ledger.before_0028fix.json`). I had proposed counting
  blanks as `unchanged` and writing that rule down before scoring; I scored first, and
  the rule is dropped: three `anatomy` panels (0068, 0216, 0229) would have been
  recorded as unchanged limbs. No outcome depends on limb.
- Not reported, per the reduced plan: the paste, plain and RefEdit rows the scorer
  prints (a partial, non-random sample from the first 30 panels).

**The 17 failures, viewed (descriptions only; verdicts are the user's):**

| panel | case | verdict | what the panel shows |
|---|---|---|---|
| 0042 | airforce-flag | wrong_owner | Flag hangs low between the target and the cadet to her right; unclear whose hand holds it. Not folded. |
| 0051 | army-flag | wrong_owner | Small flag raised beside the target's shoulder; holding hand ambiguous. Visible paste seam on the road below the box. |
| 0161 | alps4-flag | wrong_owner | A **new person** appears right of the target holding a large red flag; the target holds nothing. |
| 0073 | nemzeti-flag | wrong_owner | Red flag held by a white figure at the frame edge, left of the box; the boxed officer is unchanged. |
| 0129 | optimus-cape | wrong_owner | A **new caped robot** is drawn above the target; the yellow robot has no cape. |
| 0030 | kon1-tea | wrong_owner | The row is redrawn: a long-black-haired girl appears in position 1 holding the tea; the target's own pose changes. |
| 0066 | hsm1-balloon | wrong_owner | Balloon string held by a hand between the target and the blonde girl to her right; not in the target's raised hands. |
| 0053 | tsurugidake-puppy | wrong_owner | Dog sits on the rocks beside the woman's knee, not on it. |
| 0028 | alps6-guitar | anatomy | Target plays the guitar while still hugging both friends: three arms. |
| 0068 | yama4-flag | anatomy | Flag in a raised right hand; the original V-sign arm is gone. |
| 0216 | alps5-mug | anatomy | Steaming mug held; the target's arms are redrawn. |
| 0229 | yama1-umbrella | anatomy | Umbrella held; the hair changes from grey to a silver bob (user notes identity too). |
| 0016 | nba-headband | identity | Headband present; the black Bucks #34 becomes a white #34 jersey (the instruction's "white" is ambiguous). |
| 0149 | davinci1-hat | identity | Red hat on the man; his face and beard are redrawn in a different style. |
| 0183 | yama3-icecream | identity | Cone held; the camera is gone and the face changes (user: "mild, but noticeable"). |
| 0059 | rambrandt1-lantern | no_object | **A lit lantern is visible**, raised in a black-sleeved arm just left of the captain's head. |
| 0124 | davinci1-candle | no_object | **A lit candle is visible**, held by a re-drawn kneeling old man who replaces the original figure. |

Two observations from viewing, not re-judgments:
1. The two `no_object` panels both show the object. I've asked the user to recheck them.
   Neither recheck can move the band: even if both became passes, A = 31/46 = 67%,
   still mixed. Any failing verdict leaves A at 63%. Z would fall from 12% toward 0.
2. Three of the eight `wrong_owner` cases put the object on a **newly drawn figure**:
   0161, 0129 and probably 0073. In 0030 the group is redrawn. The new holder appears
   inside the crop-box's padded crop, not on a sibling who was already there. So part of
   `wrong_owner` here is klein inventing a holder, which is partly a crop-box mechanism.
   Five wrong_owner cases are unpaired (0030, 0051, 0053, 0073, 0129), so the paired
   design does not control for this in them.

What attachment means for the method is a TRAINING_DESIGN question for the user. No
follow-up run is proposed here.

**Judge's impressions (the user, given after scoring; qualitative, not counted):**
1. Quality: no big problems, but sometimes the light and style of the edit don't blend
   with the original. Seen in viewing: a paste seam on the road in 0051; faces and
   figures redrawn in a different style in the paintings (0124, 0149).
2. Spatial: sometimes left and right are confused. The rubric doesn't score which hand
   holds the object. 7 attach instructions name a hand (0009, 0042, 0051, 0059, 0135,
   0178, 0183). Of the 4 I viewed, 3 put the object in the other hand, from the
   person's point of view: 0051, 0059 and 0183. 0042 is correct. The other 3 weren't
   checked for side.
3. Boundary: the crop box recolours siblings inside it (by construction; this is why
   off_target counts as edit-right). Separately, when part of an arm is covered by
   something, the model seems to ignore the hidden rest and modify only the visible
   stem.
4. Invention: the edit creates figures or people from nowhere (0161, 0129, probably 0073
   above), and changes colours without being told to. Panel 0006, plain arm, umbrella
   instruction: another person was recoloured.

None of these change the reading. Items 2 and 4 are failure modes the 7-label rubric
folds into `wrong_owner`/`identity`/`clean`. Any future rubric should score hand side
and invented figures separately.

### Arm T — limb labels (2026-11-20, proposed by Claude, **pending the user's recheck**)

At the user's request I labelled `limb` on the 51 fresh crop-box attach panels; 0028
(`added`) is the user's. Method: zoomed source/edit crops around the target box, not
blind to verdicts (I had seen the 17 failures). In `ledger.json` each of mine carries
`"limb_by": "claude"` and a `limb_note`. Four are marked uncertain in the note: 0024,
0059, 0142, 0216. Backup before writing: `ledger.before_limb.json`. Limb is descriptive and
outside the pre-registered reading, which is unchanged.

All 51: unchanged 24, moved 17, other 7, added 2, removed 1. Against the user's
verdicts, aimed cases only (46):

| limb | edit-right | failures |
|---|---|---|
| unchanged | 16/20 | identity 2, wrong_owner 2 |
| moved | 12/17 | anatomy 2, wrong_owner 1, no_object 1, identity 1 |
| other (new or redrawn figure) | 0/6 | wrong_owner 5, no_object 1 |
| added | 1/2 | anatomy 1 (0028); 0083 judged clean |
| removed | 0/1 | anatomy 1 (0068) |

If the recheck holds, the expected "adds a limb instead of moving one" pattern is rare
here: 2 of 51 panels. When an arm has to change, klein mostly moves it (17), and usually
gets that right (12/17). The failure that shows up is different: klein **draws a new
or redrawn figure to hold the object** (`other`, 6 aimed, all failures, 5 of them
`wrong_owner`). This is post hoc and rests on one labeller's reading.

### Arm T — reconciliation with the parallel write-up (commit e0f200f)

Another session scored the same ledger without `runs/fresh/attach_sa2va.jsonl`, so it
counted all 51 attach cases as aimed: **A 31/51 = 61%, F 70%, Z 10%, gap +53 over 19
pairs, discordant 10 vs 0 (p ≈ 0.002); reading mixed.** The frozen rule counts only
Sa2VA class `target`, so the aimed figures above (A 29/46 = 63%) are the
pre-registered ones. Both readings agree.

That session also recorded an instruction error, from the user: in the airforce
image "the instruction itself is wrong; the female cadet is front right". The pair is
excluded with that reason and not re-run. Aimed, without the airforce pair: **A 29/45 =
64%, F 69%, gap +44 over 16 pairs, discordant 7 vs 0.** Same reading. Its two "owed"
items are now covered: the aiming file is used above, and limb labels are proposed
(pending the user's recheck). Its copy of the user's qualitative notes duplicates the
judge's impressions above and is not repeated.

**Limb labels confirmed by the user (2026-11-20):** the 51 crop-box attach labels in
`ledger.json` are now the user's (rechecked), not proposals.

### Arm T — the judge's account after rechecking (2026-11-20; qualitative, post hoc)

The user's ranking, from easiest to hardest edit:
1. **Colour changes:** best. Letters on the object (printed text on a shirt) often change too.
2. **Garment-style changes** (pants → shorts, hoodie → jacket): occasional mistakes.
3. **Attachment, by how much the object must interact with the body:**
   - placed objects with no interaction (dog on lap, bird on head, glasses, hats): best;
   - single-hand objects (flag, balloon, helmet, wine glass): worse (exception: the K-On
     cherry-blossom branch);
   - two-hand held objects (camera, mug): worse (exception: the trophy, but the original
     hands were behind the body);
   - objects that engage hands *and* body (umbrella: hand and shoulder; guitar: both hands,
     maybe lap): worst.

The crop-box verdicts grouped this way (my grouping by object word; post hoc, small n):
placed 11/15, single-hand 10/18, two-hand 6/9, umbrella/guitar 2/4. Placed objects are
clearly easiest. Single-hand vs two-hand does not order as ranked here: flags drive the
single-hand failures (1 of 6 flags edit-right). The trend "more interaction, more failure"
is a hypothesis for the next case set, not a result.

Three mechanisms the user proposes:
1. **Left/right hand confusion:** occurs, not often.
2. **Occluded limbs are ignored.** When part of an arm is hidden behind another person
   (alps6: arms over the friends' shoulders; upper arm visible, hand visible again behind
   the neighbour's neck), klein does not connect the visible pieces into one arm. It
   treats the hand as absent and draws new hands: the three-arm guitar panel.
3. **Low contrast between a hand and what is behind it.** Echoing the attention probe (more
   attention to bright regions): in K-On tea, white hands in front of dark coats, and the
   left two girls' arms are not told apart; in the poster smoke run, the navy glove sits on
   a navy jacket. The hand "blends into" the clothes for the model (user's reading).

All three say the same thing at different levels: the editor has no **amodal, part-level
model of each person**, i.e. which arm, hidden or not, ends in which hand, and which hand
belongs to whom. That is the user's stick-figure point, now with arm-T evidence: the
failures are not mostly extra limbs (2/51) but objects bound to the wrong body or to a
newly drawn one, and hands lost behind occluders or into same-coloured clothes.

## Hand-visibility test (reading rule written before any tag, 2026-11-20)

**Question.** Do crop-box attach failures concentrate where the hand that must hold the
object is hidden or hard to tell apart in the source? If yes, part-level, amodal body
structure (which hand, hidden or not, belongs to whom) is the method target. If no, the
user's occlusion and contrast observations are anecdotes and the target must be found
elsewhere.

**Cases.** The 30 hold cases Sa2VA aimed (31 minus airforce, excluded for its instruction
error). Wear and on-body cases have no holding hand and are not tagged.

**Tags** (user, from `runs/fresh/hand_tags/sheet_*.png`: source crop with the target box,
no edits, no verdicts), two booleans per case in `runs/fresh/hand_tags/hand_tags.json`:
- `occluded`: the hand or forearm the edit needs is partly or wholly hidden (behind a
  person or object, or cut by the frame edge);
- `low_contrast`: that hand or forearm is hard to separate from what is behind or beside
  it (same colour as the clothes, or touching another person's hand or arm).

**Statistic.** "Hard" = occluded OR low_contrast. Crop-box edit-right rate (clean +
off_target + degraded, the user's verdicts) in easy vs hard cases; one-sided Fisher exact
test that failures are more frequent in hard cases.

| result | reading |
|---|---|
| easy − hard ≥ 30 points **and** p ≤ 0.05 | Supported: part-level amodal body structure is the method target. |
| easy − hard ≤ 10 points (or hard better) | Not supported: hand visibility does not explain the failures. |
| either group under 5 cases, or anything else | Inconclusive: report the cases. |

Each flag alone is reported, descriptive only. **Known bias, stated now:** the tagger has
already judged these panels and knows which failed. Tags are from the source only, but
memory of the outcome can leak in. A second tagger who has not seen the edits would
remove this; if one is available, their tags are scored as well and reported beside.

```bash
python bench/hand_tags.py --score runs/fresh/hand_tags/hand_tags.json
```

### Hand-visibility test — result (2026-11-20, user's tags, `hand_tags.py --score`)

| group | edit-right (crop-box) |
|---|---|
| hard (occluded or low-contrast) | 9/15 |
| easy | 9/15 |

One-sided Fisher p = 0.65. **Reading by the rule: NOT SUPPORTED.** Whether the holding
hand is hidden or hard to separate in the source does not explain which attachments fail.
Descriptive: occluded 7/12 vs not 11/18; low-contrast 3/6 vs not 15/24.

Post hoc, from the per-case table (not a finding; for the next question only):
- The clearest pattern is the limb label: all 5 `other` cases (a new or redrawn figure
  holds the object: alps4-flag, hsm1-balloon, kon1-tea, davinci1-candle, nemzeti-flag)
  fail, and they are spread across easy and hard tags (3 easy, 2 hard).
- User's note on alps6-guitar: the hand is visible in the full image but not inside the
  crop-box crop. The crop can *create* occlusion, so tags on the full source may not
  describe what the editor saw. This test cannot separate that, since only crop-box was
  judged in full.
- Several notes say "both hands visible, arms unclear" (rambrandt2-book) or describe a
  neighbour's arm crossing the target's (hsm1, yama5): arm-to-hand continuity, not
  hand visibility, which these two tags do not measure.

## Invented-holder check (rule written before judging, 2026-11-20)

**Question.** The 5 crop-box cases where a new or redrawn figure holds the object (alps4
flag, hsm1 balloon, kon1 tea, davinci1 candle, nemzeti flag): does klein invent the holder
when it sees the whole image (plain), or only inside the crop-box crop?

**Panels.** Their plain and paste-back panels from the existing sitting (10), copied to
`runs/fresh/holder_check/h00–h09.png` in a new shuffled order; arm hidden, key in
`key.json`. Paste-back is the plain output pasted through the target mask, so it shows
the same holder or cuts it; **plain decides**, paste is reported beside.

**One label per panel, `holder`:** `target` (the referred person holds it), `existing`
(another person already in the source holds it), `new` (a person or figure who is not in
the source holds it, or the group is redrawn), `no_one` (object floats or lies), `none`
(no object).

| plain panels, of 5 | reading |
|---|---|
| `new` in ≥ 3 | klein invents holders from the full image too: an editor behaviour, not a crop artefact |
| `target` in ≥ 4 | inventing is caused by the crop: crop-box removes the context klein needs |
| otherwise | mixed: report the cases |

### Invented-holder check — result (2026-11-20, user's labels; two missing quotes in the
ledger's `holder` values fixed, h02 and h05, nothing else changed)

| case | crop-box (earlier) | plain | paste-back |
|---|---|---|---|
| alps4 flag | new figure | no_one (flag comes out from behind his back) | none |
| hsm1 balloon | new figure | **target** (neighbour loses the arm that crossed the target's) | target (same) |
| kon1 tea | redrawn group | new (target's left hand lost; neighbour holds the cup, her hair changed) | none |
| davinci1 candle | redrawn figure | **target** (wrong hand, face changed, an unrequested edit) | none |
| nemzeti flag | new figure | **target** (face changed) | none (another man's clothes turned red) |

**Plain: target 3, new 1, no_one 1. Reading by the rule: mixed** (needed `new` ≥ 3 for
"editor behaviour" or `target` ≥ 4 for "crop artefact").

What it shows anyway: with the whole image, klein gives the object to the right person
in 3 of the 5 cases where crop-box invented a holder in all 5. The crop is part of the
cause, not all of it: kon1 invents a holder even with the full image. Getting the owner
right in plain still costs something on the body: a neighbour's crossing arm is deleted
(hsm1), the wrong hand is used (davinci1), faces are redrawn (davinci1, nemzeti). Paste-back
shows no object in 4 of 5: the object lies outside the target's mask and is cut (its
known failure).

## Arm T on a second editor: Qwen-Image-Edit (rule written before any run, 2026-11-20)

**Question.** Is the arm-T pattern klein's, or editors' in general? Same 70 frozen cases
(sha256 `2bfd2810…036fa`), same Sa2VA masks (`runs/fresh/attach_masks`), same arms, same
seeds, same rubric; only the editor changes.

**Editor.** `Qwen/Qwen-Image-Edit-2511` through `QwenImageEditPlusPipeline`, model-card
settings (true_cfg_scale 4.0, negative prompt " ", 40 steps, guidance 1.0), wrapped in
`bench/qwen_edit_model.py` behind klein's call contract. On 24 GB: `--qwen-mode nf4`
(transformer and text encoder in 4-bit, model CPU offload); the 4-bit quantisation is
part of the reported setup. The crop-box arm runs the crop at ~0.26 MP as for klein
(identical geometry; below Qwen's native 1 MP, noted). Tested here with a fake pipe only.

**Judging.** Crop-box panels only (70: 51 attach, 19 controls), the arm the klein
reading used; verdict and limb label per panel, same rubric.

**Reading** (crop-box, Sa2VA-aimed cases, airforce excluded as for klein):
- The arm-T table, applied unchanged to Qwen.
- **"The pattern holds on a second editor"** if the paired control-minus-attach gap is
  ≥ 25 points with attach-only failures ≥ 3× control-only, **and** owner + anatomy
  ≥ 50% of attach failures. If the gap is < 10 points, the pattern is klein-specific.
  Otherwise mixed.
- Descriptive: invented holders (limb `other`), by-hand split, and the per-domain rates,
  each beside klein's.

```bash
# Qwen venv: recent diffusers (QwenImageEditPlusPipeline), transformers, bitsandbytes, accelerate
python bench/fresh_cases.py --edit --editor qwen --qwen-mode nf4 \
  --qwen-repo /mnt/f/regionflow-data/hf/hub/models--Qwen--Qwen-Image-Edit-2511/snapshots/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9 \
  --cases bench/attach_cases.json --out-dir runs/fresh/attach_masks \
  --edit-dir runs/fresh/attach_edits_qwen
python bench/attach_audit.py --build --arms cropbox \
  --fresh-cases bench/attach_cases.json --fresh-edits runs/fresh/attach_edits_qwen \
  --out-dir runs/fresh/attach_blind_qwen
python bench/attach_audit.py --score runs/fresh/attach_blind_qwen \
  --aiming runs/fresh/attach_sa2va.jsonl
```

### Qwen run — setup as actually run, and what was seen before judging (2026-11-22/23)

**Setup changes from the rule above** (made for memory and image quality, before any judging):
- Download: `Qwen-Image-Edit-2511` snapshot `6f3ccc0b…`, 54 GB, in `F:\regionflow-data\hf`.
- Loading both models in 4-bit in one process took the WSL VM down twice (host RAM;
  `.wslconfig` was `memory=60GB` on a 61.6 GB machine, now `memory=44GB`, `swap=32GB`).
  Each model is now quantised once in its own process and saved
  (`qwen_edit_model.py --quantize`), and runs load the saved weights (`--qwen-nf4-dir`).
- The first full-NF4 transformer gave grainy, mosaic-like noise over the whole image (known
  Qwen-Image NF4 issue). Those outputs are set aside in `runs/fresh/attach_edits_qwen_nf4_grainy`
  and are not used. Re-quantised with `--skip block0`: 7 Linear layers kept in bf16
  (`time_text_embed` ×2, `img_in`, `txt_in`, `transformer_blocks.0.img_mod.1`,
  `norm_out.linear`, `proj_out`; 0.097B params), 839 in NF4; saved transformer 10.84 GB,
  peak 10.95 GB while quantising. Grain gone on the smoke case. Peak GPU during a run ≈17.7 GB.
- So the editor judged is **Qwen-Image-Edit-2511, transformer NF4 (block0 layers bf16) +
  text encoder NF4**, not the bf16 release.

**Seen before judging (the user's look at the outputs, unblinded; and my look at one case):**
- Qwen redraws the whole frame slightly zoomed and shifted relative to the source.
  Paste-back and crop-box both paste into source geometry, so both show seams and
  misalignment that come from the drift, not from the attachment. The crop also runs at
  ~0.26 MP, below Qwen's native ~1 MP.
- User: plain targets the right instance more often than klein did, and hand–object
  contact looks better; but plain sometimes changes identities and postures. Crop-box and
  paste look worse than plain because of the drift.
- Umbrella smoke case: plain correct target, natural grip; crop-box correct target but
  the man redrawn larger, backpack gone, the green-jacket neighbour inside the box mostly
  erased, visible box seam.

These are impressions, not counts. They bear on which arm is a fair test of Qwen; see the
decision recorded below once made.

### Qwen — arms judged and the plain-arm reading (decided 2026-11-23, before any Qwen panel is built or judged)

**Decision (user).** Judge **crop-box and plain** (140 panels: 70 + 70, shuffled together
blind, `--arms plain,cropbox`).

- **Crop-box** stays the registered reading above, scored exactly as written, primary arm
  `cropbox`. It is not dropped or replaced.
- **Plain** gets a second reading, added **after the user had seen unblinded Qwen
  outputs** and judged plain to look better. It is therefore weaker evidence than the
  crop-box reading and must be reported as added post hoc, with this reason: Qwen redraws
  the frame zoomed/shifted, so the two arms that paste back into source geometry
  (crop-box, paste) measure partly that drift, and the crop runs below Qwen's native
  resolution.

**Plain reading** (primary arm `plain`; Sa2VA-aimed cases, airforce excluded; same rubric,
same thresholds):
- The arm-T bands applied to plain: A ≥ 70% not a residual; A ≤ 50% with Z ≥ 50% object
  absent (the "plain drew it" branch does not apply: plain is the arm); A ≤ 50%, F ≥ 50%,
  gap ≥ 25 attachment-specific; otherwise mixed.
- **Pattern holds on Qwen (plain)** with the same test as for crop-box: paired gap ≥ 25
  points, attach-only failures ≥ 3× control-only, owner + anatomy ≥ 50% of attach
  failures. Gap < 10 points: not seen in Qwen plain. Otherwise mixed.
- **Judging rule for drift, fixed now:** a uniform zoom or shift of the whole frame is not
  a failure in itself. A change to the referent's face, body or posture beyond the edit is
  `identity` (fails). A change to another person (pose, identity, removal) is `off_target`
  (counts as edit-right, reported separately). The user has already seen identity and
  posture changes in plain, so the `identity` count is reported beside A, not hidden in it.
- **Comparison to klein:** klein's registered result is crop-box (A 29/46 = 63%). klein's
  plain arm was not judged in full, so there is no klein-plain number to compare with;
  a Qwen-plain vs klein-crop-box comparison mixes editor and arm and is reported as such.

**Not blind in one respect:** the judge can often tell crop-box from plain by the box
seam. Arms are still shuffled and unlabelled.

### Qwen — crop-box dropped from judging, plain only (decided 2026-11-23, before any Qwen panel is judged)

**Change to the decision above.** Before judging started, the user looked through the
outputs and found that most crop-box (and paste) results show the same artefact. Qwen
returns the frame zoomed and shifted, so the pasted region no longer lines up with the
source, and limbs or bodies appear twice along the box edge. One example is a ghost arm and
doubled legs on #52 in the football case. The rubric would call that `anatomy`, but it is a
paste-alignment failure in our pipeline, not an attachment failure. A crop-box reading
on Qwen would mostly measure how far Qwen drifts.

- **Crop-box on Qwen: no attachment reading.** The registered crop-box test cannot be
  run on this editor. If crop-box is reported at all, it is only as a count of misaligned
  composites, not with attach verdicts. Fixing it would mean registering Qwen's crop
  output to the source inside `crop()` and running the 70 cases again; that is not done.
- **Paste** was never judged and stays unjudged. (It could be rebuilt on CPU from
  `plain.png` after a similarity registration to the source; not done.)
- **Plain is the only Qwen reading**, scored as written in the section above (primary arm
  `plain`, same bands, same "pattern holds" test, same drift rule, identity count beside
  A, airforce excluded). It is **post hoc**: added after unblinded viewing, and now the
  only reading. Report it as an observation, not a registered test.
- New blind set, plain only (70 panels): `runs/fresh/attach_blind_qwen_plain`. The
  140-panel set `runs/fresh/attach_blind_qwen` is left unjudged.
- **Comparison to klein** stays limited as noted above. The fair comparison would be klein's
  existing plain outputs for the same 70 cases, judged blind; that has not been done.

### Qwen plain — verdicts by Claude, pending the user's check (2026-11-24)

At the user's request I judged all 70 panels of `runs/fresh/attach_blind_qwen_plain` (verdict,
limb, note per panel; each ledger entry carries `judged_by: claude (pending user check)`).
`key.json` was not opened before every verdict was written; the scorer read it afterwards.
Drift rule as fixed above: uniform zoom is not a failure; referent's face/body/posture changed
→ `identity`; another person changed → `off_target`.

`attach_audit.py --score … --primary-arm plain` (Sa2VA-aimed; airforce excluded, its control
and attach panels 0015 / 0067):

| | Qwen plain (post hoc reading) | klein crop-box (registered) |
|---|---|---|
| attach edit-right A | 25/45 = 56% | 29/45 = 64% |
| of which `identity` failures | 13/45 | 3/46 |
| owner + anatomy share of failures F | 35% | 69% |
| paired gap / discordant pairs | +38 / 6 vs 0 (16 pairs) | +44 / 7 vs 0 (16 pairs) |
| invented holder (limb `other`) | 3 (broom, helmet, airforce) | 5 |

**Reading: mixed** (A between 50 and 70). **"Pattern holds on Qwen" test: not met** — gap ≥ 25
and 6 vs 0 hold, but owner + anatomy is 35% < 50% of failures. Qwen's attachment failures are
mostly `identity` (the right person gets the object but is redrawn: new face, new posture,
replaced player, lost backpack), not wrong owner. Same direction as klein (attachment fails
where clothing on the same person does not, 6 vs 0), different failure mode.

Seen while judging (not counted): Qwen picks the right person more often than klein crop-box;
wrong-owner cases are K-On second-from-left (teacup and blazer both went to the center girl:
the referring expression, not the attachment, failed), the lei, the dog, the Rembrandt hat, the
NBA headband copied onto a second player; the guitar case is three arms again; text on objects
gets garbled (podium, poster titles).

**User's check (2026-11-24): 5 of my `clean` verdicts changed, all toward failure.**
0006 puppy → identity (face changed a little); 0008 balloon → anatomy (the pink-T-shirt
neighbour lost her hand); 0011 cap → identity (face; that case is mis-aimed, so it does not
enter A); 0013 camera → identity (the orange- and green-jacket girls change position);
0014 green-top control → identity (her necklace is gone). The other 65 verdicts stand as
checked. I missed small face and accessory changes; the user's eye is stricter on identity.

Rescored, airforce excluded: **A = 22/45 = 49%**, identity 15/45, owner + anatomy 35% of
failures, paired gap +38 with **6 vs 0**. Reading by the arm-T table: still mixed (A ≤ 50 and
gap ≥ 25, but F < 50, so neither "attachment-specific" nor "general quality"). The
"pattern holds on Qwen" test is still not met for the same reason (F < 50).

**Who judged what (confirmed by the user, 2026-11-24).** klein crop-box: the user's own blind
verdicts. Qwen plain: Claude's blind verdicts, checked by the user (5 changed, all clean → fail).
So the klein vs Qwen comparison differs in judging procedure as well as in arm (crop-box vs
plain) and precision (Qwen in 4-bit).

**Why the two editors are compared on different arms (user, 2026-11-24).** Each editor is
judged on its best pipeline. klein plain makes many mistakes (leakage, wrong owner) and its
crop-box and paste-back arms are much better. Qwen zooms and shifts the whole frame, so any
arm that pastes back into source geometry fails on alignment (example: the yellow-hoodie
girl in the mug control, pasted at a different scale and offset, doubled body along the box
edge). So the comparison is "each editor at its best": klein crop-box vs Qwen plain. A
klein-plain sitting is not needed for that framing.

## E1 — region + zero-shot inpaint (rule written before any E1 image, 2026-12-01)

Plan: `NEXT_STAGE.md` §5 (E1, E1-abl.) and §3.4 (region recipe). Question: if the region is
right, does a zero-shot inpainter draw the right structure inside it? And is a part-level
region better than a box- or instance-level one (what MLLM-mask-then-inpaint work uses)?

**Cases.** The 30 arm-T **hold** cases Sa2VA aimed (`attach_kind == "hold"`, cls `target`,
airforce excluded) — the same 30 as the hand-visibility test: 17 photo, 6 illustration,
7 painting. Wear / on-body cases are left out: they need no hand, so the part graph has
nothing to add over a box. Before any region is drawn, the user tags each case:
- `no_repose`: the named hand can hold the object where it is (R = hand + object);
- `repose`: the arm must move (e.g. tsurugi umbrella: "needs an arm raised").
The two groups are reported separately; the split locates the §3.4 cliff.

**Baseline on these 30, already judged (user, klein crop-box, arm T):** edit-right 18/30
(clean 15, degraded 3); failures wrong_owner 5, anatomy 4, no_object 2, identity 1.
**Within-R failures** (what E1 can still get wrong: `anatomy`, `no_object`, or limb label
`added`) = **7/30**: alps5-mug, alps6-guitar, grad3-diploma, yama1-umbrella, yama4-flag,
davinci1-candle, rambrandt1-lantern.

**What the user draws per case** (one white-on-black PNG per layer, source size,
`runs/e1/layers/<id>_<layer>.png`):
- `obj`: where the new object goes (its whole footprint, generously);
- `new`: the named hand (+ forearm / sleeve if it moves) in its final position;
- `old`: hand / arm pixels that must disappear (`repose` only; empty otherwise);
- `extra`: discs at every joint that moves (shoulder, elbow, wrist) and any cast shadow
  that appears or leaves (`repose` only).

**Drawing decisions (2026-12-01, from the case-1 pilot, before any image):**
- Which arm moves is the user's call, recorded in `tags.json` `note`; the prompt follows it.
- A re-posed hand's held object (§2 `holds` rule): its old pixels go in `old`, and the note
  says what becomes of it (case 1: the trekking pole is removed; nobody holds it). The prompt
  names what fills the space (his trouser leg, boots and stones behind) and says the object is
  absent ("no trekking pole").
- When the only route for the new arm passes another person, R may cover that person's edge
  (case 1: the green-jacket man's hood). This is judged like this: a redrawn edge that keeps
  that person the same (same garment, colour, outline) is **not** a failure; a changed face,
  garment, hand or pose of that person is `identity`. The script reports the fraction of R
  inside other people's boxes (`siblings`) per case and arm.
- No cast-shadow discs under overcast light.

**Regions, all computed by program from those layers** (one per arm, same everything else):

| arm | R |
|---|---|
| `recipe` | dilate(old ∪ new ∪ obj ∪ extra, d), d = 1.5% of the image diagonal |
| `inst` | dilate(Sa2VA instance mask ∪ obj, d) (`runs/fresh/attach_masks/<id>.png`) |
| `bbox` | target box ∪ bbox(obj), dilated by d |
| `vlm` | BrushEdit's add path: Qwen2.5-VL-7B-Instruct, greedy, BrushEdit's own prompt verbatim (`app/qwen2/instructions.py`, `create_add_object_messages_qwen2`) and its preprocessing as read in its code (`app/src/brushedit_app.py`, `vlm_pipeline.py`): image resized keeping aspect so the short side is 640, its real height/width put in the prompt, box `[x, y, w, h]` parsed with BrushEdit's regex (1–3-digit numbers), scaled back to the source, dilated by d. Unparseable answer → that case is a fail for this arm (BrushEdit asks the user to draw; we cannot) |

Note: `inst` and `bbox` contain the whole person; `recipe` and `vlm` do not. The `obj`
footprint is in `recipe`, `inst`, `bbox`; `vlm` predicts its own.

**Prompts.** Written by Claude (the LLM step) from the instruction and the source, frozen
in `runs/e1/prompts.json` before any image is generated. Each case has:
- a **core** prompt for the hand and the object, the same in every arm, including the arm
  pose for `repose` cases ("his right arm raised, the hand gripping the handle of an open red
  umbrella above his head, blue jacket sleeve"); it names no other person;
- a **person** suffix describing the rest of the target (hair, face, clothes, pose), appended
  for `inst` and `bbox` only, because those regions regenerate the whole person and a
  hand-only prompt would lose them for a reason unrelated to region shape.
`recipe` and `vlm` use the core prompt (for `vlm`, not BrushEdit's own caption step: the
arm tests BrushEdit's *region*, with the inpainter and prompt held fixed).

**Generation.** `Flux2KleinInpaintPipeline` (diffusers 0.43.0; read in the source: the
source image enters both as reference tokens and by latent blending outside the mask), seed 0,
one sample per case and arm, **strength 1.0**, no `image_reference`, `padding_mask_crop=None`.
**One crop window per case, shared by all four arms**: the bbox of the union of the four Rs,
plus 10% margin, cropped from the source by the script, sized by `model_size`, inpainted, and
pasted back. So every arm generates the hand at the same resolution; only R's shape differs
(per-arm zoom would let `recipe` win on resolution alone, which is what made crop-box better
in arm T).

**Settings smoke, before any E1 case.** Checkpoint, steps and guidance are fixed on two
images **outside the 30** (the yamanosusume ice-axe poster, one hold edit; one arm-T
in-body control), viewed by the user: first `black-forest-labs/FLUX.2-klein-4B` (the arm-T
checkpoint), 4 steps, guidance 1.0, `pipe.config.is_distilled` printed and recorded; if R
shows seams, mush or the old content copied from the reference tokens, fallback
`FLUX.2-klein-base-4B`, 28 steps, guidance 4.0. Whatever passes the smoke is frozen here
(dated line) before the 30 are run; settings are not changed after. Composite: alpha = Gaussian(R, 4 px) × R, so the blend stays
inside R and **every pixel outside R equals the source** (checked by program: max abs diff
outside R must be 0; any non-zero → the run is void and fixed first). 30 × 4 = 120 images.

**Judging.** The user, blind: one output per panel next to its source and instruction, arms
and cases shuffled, R not shown. Verdicts: the arm-T rubric with one new label, `residue`
(ghost of the old arm / hand, seam or gap at a joint, leftover at the old footprint), placed
after `anatomy`: no_object > wrong_owner > anatomy > residue > identity > off_target >
degraded > clean. Limb labels as in arm T. Edit-right = clean + off_target + degraded.
**Within-R failure** = no_object, anatomy, residue, or limb label added / shared.
(wrong_owner should be impossible; it is recorded if it happens.)

**Reading (recipe arm vs the klein crop-box baseline on the same 30):**

| result | reading |
|---|---|
| edit-right ≥ **24/30** and within-R failures ≤ **7/30** | **PASS (non-inferiority with an oracle region)**: a right region is enough for a zero-shot inpainter; the image side needs no training for hold edits. Note: crop-box's 12 failures include 6 (wrong_owner 5, identity 1) that a hand-drawn R removes by construction, so 24/30 is reached with **no** improvement inside R; this result is never reported as "beats crop-box". Go to E1-abl. reading, then E3 |
| within-R failures ≥ **15/30** | **structure wrong inside R in most cases → E1b** (map guidance; build E0) |
| anything else | inconclusive; report `no_repose` and `repose` separately. If `no_repose` has ≤ 1 within-R failure and `repose` most of them, the cliff is re-posing: E1b for re-pose only |

Also reported, not used in the reading: per-domain counts; within-R failures against the
disoccluded fraction |old \ (new ∪ obj)| / |R|; paired discordant pairs vs crop-box.

**E1-abl. reading (recipe vs each of `inst`, `bbox`, `vlm`, paired on within-R failure):**
b = cases where recipe is right and the other arm fails, c = the reverse.
- **recipe better**: b − c ≥ 4 and one-sided sign test on b vs c, p ≤ 0.05;
- **no difference**: |b − c| ≤ 2 → for that baseline, the part-level region adds nothing on
  these cases; if this holds against `vlm`, the method is BrushEdit-style editing with a
  better inpainter, and `NEXT_STAGE.md` §7 says so;
- otherwise inconclusive.
(The `inst` / `bbox` arms keep the whole person regenerable, so they may also lose identity;
identity is reported per arm but does not enter this reading.)

**Not tested here:** the LLM's graph editing (R comes from the user's layers; E4 tests the
LLM), map guidance (E1b), real-image parsing.

Commands are written with the E1 script (`bench/e1_inpaint.py`, not yet written).

**Who draws R (changed 2026-12-01, before any E1 image).** At the user's request, Claude
paints the obj / new / old / extra layers instead of the user. The `repose` tags in
`runs/e1/tags.json` stay the user's. The user checks every overlay (source beside the
painted layers) and corrects or rejects them before anything is generated. Only that check
lets R count as an oracle region. A within-R failure can now come from a badly drawn R as
well as from the inpainter, so any case where the user changed R, and any doubt about a
region, is noted per case. Where a neighbour's hand or body falls inside the 1.5%-diagonal
dilation, that is noted too.

**E1 frozen inputs (2026-12-01, before any E1 case is generated).**
- Tags (user): 26 `repose`, 4 `no_repose` (army-flag, hsm1-balloon, nasdaq-mic, spb1-helmet).
  With n = 4, the `no_repose` group reads only descriptively (the "≤ 1 within-R failure" clause
  of the inconclusive branch is too weak to rest on; it is reported, not used to route).
- Settings smoke (yamanosusume ice axe, alps2 shirt; both outside the 30), user ran, Claude
  viewed: distilled `FLUX.2-klein-4B` (`is_distilled = True`), 4 steps, guidance 1.0 — axe
  drawn and held inside R, shirt recoloured with straps / hands / print kept, no seam or copied
  old content. (The axe glove came out green because Claude's smoke prompt said "green
  mitten"; a prompt error, not a settings one.) Frozen: `runs/e1/settings.json`.
- Prompts written by Claude from the instructions and region previews (no outputs exist):
  `runs/e1/prompts.json`, sha256 prefix `f026da07e1dff75b`. Core describes the hand, the object and the
  arm pose in the source's medium; the person suffix (inst / bbox only) describes the rest of
  the target.

## E1 — result (2026-12-02, user-judged blind, 120 panels; scored by `e1_inpaint.py --score`)

| arm | edit-right | within-R fail | verdicts |
|---|---|---|---|
| **recipe** | **11/30** | **13/30** | no_object 10, wrong_owner 6, anatomy 2, residue 1, degraded 3, clean 8 |
| inst | 5/30 | — | identity 9, wrong_owner 6, anatomy 4, no_object 3, residue 3, degraded 3, off_target 1, clean 1 |
| bbox | 2/30 | — | identity 15, wrong_owner 5, anatomy 4, no_object 2, residue 2, degraded 1, off_target 1 |
| vlm | 5/30 | — | wrong_owner 9, identity 5, anatomy 4, no_object 3, residue 3, degraded 2, off_target 1, clean 2, no_region 1 |
| klein crop-box (arm T, same 30) | 18/30 | 7/30 | — |

Split (recipe): no_repose n=4: edit-right 2, within-R fail 2; repose n=26: edit-right 9, within-R
fail 11. Domain: photo 5/17, illustration 2/6, painting 4/7.

**Reading by the rule fixed before the run: inconclusive.** Not PASS (11 < 24); not the E1b
branch (13 < 15). The no_repose clause does not apply (2 within-R failures of 4; and n = 4 was
declared descriptive only).

**E1-abl. (pre-registered, paired on within-R failure):** recipe vs inst b=5, c=8, inconclusive;
vs bbox b=3, c=8, inconclusive; **vs vlm b=9, c=11: no difference** — on the pre-registered
metric the part-level region adds nothing over BrushEdit's VLM box.

**Seen, not pre-registered (descriptive only):**
- The recipe arm has **no `identity` failures** (inst 9, bbox 15, vlm 5); on edit-right it is
  11 vs 5 / 2 / 5. The part-level region keeps the person; it does not make the object appear.
- The recipe arm's main failure is **`no_object` (10/30)**: the inpainter fills R without
  drawing the object. Anatomy (2) and residue (1) are rare: the feared third arm is not the
  problem; a missing object is.
- **`wrong_owner` 6/30 on recipe**, which was expected to be impossible. Under the arm-T rubric
  `wrong_owner` also covers "held by no one (floating, lying)". If these six are floating
  objects, they are failures inside R, and within-R would be 19/30, past the E1b line. This is
  NOT how the rule was written (wrong_owner was outside within-R), so the reading above stands;
  the six panels are to be checked and reported.

## E1g — grey reference (rule written before any E1g image, 2026-12-02)

**Implementation finding (read in the diffusers 0.43.0 source, not run).**
`Flux2KleinInpaintPipeline` encodes the `image` it is given, **unmasked**, as reference
tokens (`ref_images = [image_latents_encoded]`, concatenated to the latents at every step);
only the latent blend uses the mask. So inside R the model is shown the source content — the
old arm, the empty hand, no object — and at 4 distilled steps it may repaint it. The two smokes
would not catch this (a recolour gains from copying; the axe went where nothing was to copy).
This could explain `no_object` dominating E1's recipe arm. It is a hypothesis, not a result.

**Run condition (checked by Claude on the outputs, before any E1g image).** The 16 recipe
failures are sorted against their sources into: (a) R repainted with source content (old arm
or hand back, no object); (b) object drawn but floating / not in the named hand; (c) object
cut at R's edge; (d) other. **E1g runs only if (a) ≥ 8 of 16.** Otherwise E1 goes to E1b (or
stops) as planned, with no further settings tried.

**E1g = E1's recipe arm, everything frozen, except R is filled mid-grey (128) in the image
passed to the pipeline** (`--grey-ref`). Outside R is unchanged (blend source identical there;
composite pastes the true source). Judged blind by the user in one sitting with the 30 E1
recipe outputs re-judged (60 panels, shuffled), same rubric.
Owner is fixed by R, so for E1g a **within-R failure** = no_object, wrong_owner (incl. floating),
anatomy, residue, or limb added / shared.

| result (grey-ref arm) | reading |
|---|---|
| edit-right ≥ 24/30 and within-R ≤ 7/30 | PASS: with the reference greyed, a right region is enough (non-inferiority, oracle R) |
| within-R ≥ 15/30 | copying from the reference was not the cause (or not the only one) → E1b |
| otherwise | inconclusive → E1b |
Also: paired vs the re-judged E1 recipe on within-R (b = grey right & ref wrong, c = reverse);
"greying helped" if b − c ≥ 4 and one-sided sign test p ≤ 0.05. E1 itself stays **inconclusive**
whatever E1g shows; E1g is a new test of an implementation fix.

## E1 — failure sort, E1g decision, and a VLM-arm defect (2026-12-02, Claude, from the outputs and the user's notes)

**Sort of the 19 recipe failures** (the E1g rule said "16"; the count is 19 = 30 − 11):
- (a) R repainted with source content, no object — **5**: alps3-wine, army-flag, kon1-tea,
  nemzeti-flag, spb3-football (viewed: output ≈ source inside R).
- (b) object drawn, not in the named hand — **6**: tsurugi (umbrella floats), yama3 (cone
  floats), kon2 (sprig in her hair), grad1 and grad3 (held by a hand from the row behind),
  rambrandt1 (held by the lieutenant's sleeve). Three of these are neighbours' hands inside R.
- (c)/(d) object partial or malformed, or anatomy — **8**: hsm1 (string, no balloon), monet2
  (stick, no balloon), alps5 (steam and a blob), byern-trophy (twisted torso), yama4 (hand
  removed, no flag), alps4 and alps6 (added hand), byern1 (partial ball).

**E1g does not run**: (a) = 5 < 8, by the rule written before any E1g image. Copying from the
unmasked reference is not the main failure. Routing: E1 is inconclusive, and the plan sends an
inconclusive E1 to **E1b**.

**Defect in the `vlm` arm (found while checking windows).** Qwen2.5-VL-7B answered every
parseable case in its own grounding format, `[x1, y1, x2, y2]`, not the `[x, y, w, h]` the
BrushEdit prompt asks for (29/29 answers have x2 > x1 and y2 > y1; 25/29 overflow the image if
read as x, y, w, h). BrushEdit's parser, used verbatim, read them as width / height, so the
`vlm` regions are far too large (often most of the image). Consequences:
- **The E1-abl. result "recipe vs vlm: no difference" is void.** It compared the recipe with an
  oversized box, not with BrushEdit's region. §7's sentence based on it is withdrawn.
- The shared crop window included the oversized box, so all arms were generated at a wider
  window (median 43% of the image) than intended. Descriptively, this did not separate
  successes from failures on the recipe arm: R / window median 0.063 (edit-right, n = 11) vs
  0.060 (failures, n = 19).
- The recipe, inst and bbox verdicts stand; the recipe reading (inconclusive) stands.
- Lesson (habit 1): the VLM answers were not looked at before generation.

## E1b-zero — layout map as a reference image, no training (rule written before any map image, 2026-12-02)

**Question.** The E1 recipe failures are mostly "the object is not drawn in the named hand"
(missing 5, elsewhere 6, partial / malformed 8). If the inpainter is also *shown* where the arm,
hand and object go, does it draw them there? This is the cheapest form of E1b (NEXT_STAGE §3.2
option 2): no training, the map passed through `Flux2KleinInpaintPipeline`'s `image_reference`.

**Everything as E1's recipe arm** (settings frozen 2026-12-01, same R, same crop window as E1 —
kept identical for comparability, although it was widened by the defective `vlm` box — same
seed), **plus**:
- **map** (`layout_map`, written per case to `runs/e1/out_map/<n>_<id>_map.png`): the source
  outside R; inside R mid-grey, the `obj` layer red (220, 30, 30), the `new` layer (arm and
  hand) blue (40, 80, 230) drawn on top. Cropped to the window and resized like `image`.
- **prompt** = the frozen core prompt + one fixed sentence: "The second image is a layout map:
  the blue shape is where the person's arm and hand go, the red shape is where the object goes,
  held in that hand. Follow the layout, but draw everything in the style of the first image; do
  not copy the flat colours of the map."

**Early stop.** The user looks at the first three map outputs (cases 01–03) before the rest
run. If all three show the map's flat red / blue pasted into the picture, the run stops and is
read as "map taken as appearance, not layout" → the `map not used` row below.

**Judging.** One blind sitting: the 30 E1 recipe outputs (re-judged) and the 30 map outputs,
shuffled (`--panels --followup map`, 60 panels), same rubric and limb labels. A panel where the
map's flat colours show in the picture gets the words "map colour" in its notes (and the
verdict it would otherwise get, usually `degraded`).
Within-R failure here = no_object, wrong_owner (incl. floating / held by someone else), anatomy,
residue, or limb added / shared — owner is fixed by R, so a wrongly held object is a failure
inside R.

| result (map arm; b / c paired with the re-judged E1 recipe on within-R failure) | reading |
|---|---|
| edit-right ≥ 24/30 and within-R ≤ 7/30 | **PASS**: a zero-shot layout map is enough (oracle R and map) → E3 |
| else b − c ≥ 4 and one-sided sign test p ≤ 0.05 | **map helps but not enough** → E0 renders + map-conditioned LoRA (E1b trained) |
| else b − c ≤ 2 | **map not used zero-shot** (or hurts) → E0 + LoRA once; if a *trained* map also does not help, the image-side route is closed (the LLM / graph side stands) |
| otherwise | inconclusive → E0 + LoRA |

"map colour" in ≥ 10/30 map panels is reported with the reading (the map was read as
appearance). Not tested here: where the map comes from (hand-drawn layers, i.e. an oracle
graph; E4 tests the LLM).

## E1b-zero — result (2026-12-02, user-judged blind, 60 panels; `--score --followup map`)

| arm (same sitting) | edit-right | within-R fail | verdicts |
|---|---|---|---|
| E1 recipe, re-judged | 11/30 | 19/30 | no_object 10, wrong_owner 6, anatomy 2, residue 1, degraded 5, clean 6 |
| **recipe + layout map** | **18/30** | **12/30** | clean 10, degraded 8, anatomy 5, residue 4, no_object 2, wrong_owner 1 |

Paired on within-R failure: map right & E1 wrong b = 10, reverse c = 3, one-sided sign test
p = 0.046. Map colours copied into the picture in 11/30 map panels.

**Reading by the rule fixed before the run: map helps but is not enough → E0 renders +
map-conditioned LoRA (E1b trained).** (p = 0.046 is just inside the 0.05 line.)

Seen (descriptive): the map removes the failures it targets — missing object 10 → 2, object
not in the named hand 6 → 1 — and the failures left are hand structure and finish: anatomy 5,
residue 4, and colour copying (most of the 8 `degraded`). Edit-right 18/30 equals klein
crop-box's 18/30 on the same cases (arm T), with the owner given by R and no identity loss;
it is not reported as "beats crop-box". The re-judged E1 recipe verdicts moved slightly from the
first sitting (clean 8 → 6, degraded 3 → 5; edit-right 11 both times).

**After viewing the outputs (Claude, with the user's notes; correction of the line above).**
Most of what is left is the map being copied, not hands drawn badly. Of the 12 within-R
failures, 7 are map copying:
- the blue arm / hand drawn as a flat blue blob instead of a hand: nasdaq (mic on a blue disc),
  davinci1 (candle on a blue blob), yama3 (cone on a blue blob), alps3 (cartoon hand on a
  blue blob); these are 4 of the 5 `anatomy`;
- the map's grey or red pasted as a flat cut-out: grad1 (clip-art diploma in a grey halo,
  floating), apls1 (flat red umbrella in a grey halo), grad3 (flat blue blob left where the old
  arm was).
The other 5 are real drawing failures: army (mis-shaped flag), alps6 (incomplete guitar), kon2
(branch not gripped), nemzeti (no flag), alps4 (added hand). Where the map was read as layout
it worked well (byern trophy in both hands, kon1 teacup, spb3 football, hsm1 balloon: viewed).
In one case the map made it worse (davinci1: E1 drew a good candle in a hand; with the map the
hand became a blue blob).

What E0 + LoRA must fix: **read the map as a layout, not as paint** (7 of 12 failures; 11/30
panels show map colours). Hand drawing itself is a smaller problem (about 5/30).

## E0 — render smoke result (2026-12-02)

User ran `bench/e0_render.py` on Blender 5.2.2 LTS + MPFB2 (960×720, 64 samples; `runs/e0`,
commit f2fd10d); Claude re-ran `bench/e0_check.py` on those files: all 12 checks pass (exact
part IDs, visible ⊆ amodal for every part, 2 upper arms / forearms / hands per person, 41–42
visible joints all on their own person, graph edges, handle touches only char_2's left hand,
pair changes inside R). The user's render matches Claude's (same scene, same checks).

**Viewing found what the checks missed:** in the "after" close-up the pole ran *beside* the
fist (fingers closed on air; the pole behind the wrist). `hold` passed because it only asks
that the handle mask comes within 3 px of the hand mask. Fixed in the script: the hand is
rolled so its knuckle line points up, and the pole is placed along the knuckle line through
the fist centre; new check `grip` (pole axis within 1.5 cm of the fist centre, from the rig —
it checks the placement code, not the pixels). The pair check now separates geometry (part
label changes: 100% inside R) from shading (RGB-only changes outside R = cast shadows, incl. the
flag's shadow on char_1's shoulder: ~900 px), which go to `pair_shadow.png`.

**Reading: E0 passes** (all checks + viewed) once re-rendered with the grip fix; open items do
not block the generator: no depth image (visibility by ray casts), synthetic clothes (MPFB
clothes, eyes and hair need the makehuman_system_assets pack), cosmetic jagged shirt neckline.
Lesson: a contact check ("touches") is not a grip check; look at the hands.

**E0 re-render with the grip fix (user, commit 2f4de1c; checked by Claude 2026-12-02): all 13
checks pass** (incl. `grip`: pole axis through the fist centre; 42/42 visible joints on their
person; part-label changes 100% inside R; ~960 px of cast-shadow changes outside R, saved to
`pair_shadow.png`). Viewed: the pole runs through the closed fist of the raised left hand.
**E0 passes.** (The user also made the output path absolute in `e0_render.py`,
`Path(a.out).resolve()`, so Blender writes where asked.)

## E1b trained — map-conditioned LoRA on rendered pairs (rule written before any training data, 2026-12-02)

**Question.** E1b-zero showed the layout map helps (18/30 vs 11/30) but is often pasted as
paint (7 of its 12 within-R failures). Does a LoRA trained on rendered (source, map → target)
pairs, where the map's colours never appear in the target, make the inpainter read the map as
layout — enough to pass, or at least to beat the zero-shot map?

**Data** (`bench/e1b_gen.py`, seed 20261202; generator tested by Claude with the `bpy` 5.2.2
wheel: 7/8 test samples pass all checks, the failure a target hand hidden from the camera).
- 2,000 training pairs with `ok = true` (all checks: exact IDs, part-label changes ⊆ R ≥ 99%,
  target hand ≥ 40 px and object ≥ 150 px visible, grip, map colours absent from the target),
  rendered at 768 px long side, 64 samples; plus 50 held-out validation pairs from a disjoint
  index range (`--start 100000`).
- 2–4 MPFB people per scene, random body macros, synthetic skinned shirt (long / short sleeve)
  and trousers, 9 procedural objects (flag, umbrella, candle, microphone, bottle, balloon:
  pole grip; ball, book, mug: palm grip), 5 target arm poses, 30% no-repose pairs, random
  camera aimed at the target person, sun and plain world colour. R = the §3.4 recipe from the
  renderer (target arm parts and object in both states, part-label changes, cast shadows,
  dilated 1.5% of the diagonal). The map is the E1b-zero format (`layout_map`).
- **Asset version is fixed before generation and recorded in the manifest**: v1 = as above;
  v2 = v1 + MPFB `makehuman_system_assets` (clothes, hair, eyes, skins) + Poly Haven HDRI
  backgrounds. Whichever is generated first is the E1b dataset; switching after training starts
  is a new test.
- Gate before training: `--summary` pass rate ≥ 80%, and the user views 16 random samples
  (source | map | target). Below that, fix the generator; no training on it.

**Training (fixed):** `FLUX.2-klein-base-4B` (undistilled) + LoRA rank 16 on the transformer's
attention and MLP linear layers; reference tokens = [source image, map] (the same two
conditions the inpaint pipeline gets at test time), noisy latent = target; flow-matching loss,
weighted ×3 inside R; crops = bbox(R) + 25% margin, resized to ~768² pixels; 3,000 steps,
effective batch 4, AdamW lr 1e-4, bf16, prompt = the generator's template. **Final checkpoint
only** (no picking by any test case). Sanity check on 8 validation pairs, viewed: if the map's
colours show in ≥ 4/8 or R is left unchanged in ≥ 4/8, training failed (a bug to fix, not an
E1b result). 24 GB for this is unverified; fallback fixed now: rank 8, ~512² crops, gradient
checkpointing.

**Test (frozen):** the same 30 hold cases, E1's recipe R and crop windows, the E1b-zero maps
(`runs/e1/out_map/<n>_<id>_map.png`), the frozen core prompt + the E1b-zero map sentence,
`Flux2KleinInpaintPipeline`, strength 1.0, seed 0. Three arms, one blind sitting (90 panels,
shuffled), same rubric and limb labels, "map colour" noted:
- **A** E1b-zero outputs (distilled klein-4B, 4 steps; re-judged),
- **B** klein-base-4B, no LoRA, 28 steps, guidance 4.0 (controls for the change of base model),
- **C** klein-base-4B + the LoRA, 28 steps, guidance 4.0.
Within-R failure = no_object, wrong_owner, anatomy, residue, or limb added / shared.

| result (arm C; b / c paired on within-R failure) | reading |
|---|---|
| edit-right ≥ 24/30 and within-R ≤ 7/30 | **PASS** → the image side of the demo is done; E3 |
| else C beats A (b − c ≥ 4, one-sided sign p ≤ 0.05) and beats B the same way | **LoRA helps, not enough** → one scaled iteration (more data / steps), pre-registered before it runs |
| C beats A but not B | the gain is the base model, not the LoRA: no LoRA claim; the demo uses B |
| C does not beat A | **KILL: the image-side route is closed**; the demo is the zero-shot pipeline (E1b-zero) with the graph / LLM side |

Also reported: map-colour copying per arm; per-domain counts (renders → photo / illustration /
painting is the sim-to-real question — if validation renders look right and the real cases do
not improve, the renders premise fails for this use, NEXT_STAGE §6 risk 2).

**E1b trained — amendments to the data spec, before any training data (2026-12-02).** The user
downloaded the MPFB `makehuman_system_assets` pack and 13 Poly Haven 2K HDRIs
(`/data/scene`, CC0). Generator changes, each found on Claude's test renders (bpy 5.2.2 wheel;
the HDRI path tested with a synthetic EXR, **the pack path not testable here** — the asset site
is blocked from this container):
- `--assets pack` (skins, eyes / brows / lashes, hair 85%, clothes: a full outfit 25% or a top
  + a bottom chosen by label keywords; hard error if none match) and `--hdri-dir` (random HDRI,
  yaw, strength; floor = shadow catcher). The asset version (`v1`, `v1+hdri`, `v2`) is written
  per sample and in `asset_version.txt`; a dataset folder refuses a second version.
- **Dataset version for E1b: v2** (`--assets pack --hdri-dir /data/scene`), fixed now.
- umbrella / flag / balloon only in raised poses (held low, they hid the hand: 3/4 failed);
  the target arm is the camera-side arm 80% of the time.
- `hand_visible` was "≥ 40 visible px"; it rejected natural grips where the held object covers
  the hand, and depended on resolution. Now: hand amodal mask ≥ 1.5e-4 of the image and ≥ 10 px
  visible; object visible ≥ 4e-4 of the image.
- Cast-shadow detection on blurred luminance (Gaussian r = 3, > 18), blobs < 0.02% dropped:
  raw RGB differences put render-noise speckles into R.
Test: v1+hdri, 768 px, 8 render samples: **16/20 pass** (failures: 3 hands hidden, 1 object
touching both hands) — meets the ≥ 80% gate on this test; the gate is re-checked on the real
v2 run (first 50 samples) before generating the rest.

**E1b v2 — clothes amendment, before any v2 sample (2026-12-03).** The `makehuman_system_assets`
pack on the user's PC ships only full-body clothes (10 suits: casual / elegant / sport / work),
6 shoes and 2 fedoras — no separate tops or bottoms, so the first `--assets pack` run stopped on
the "no top / bottom" error. Change (`choose_clothes` in `bench/e1b_gen.py`): a full outfit 25%
when a top + bottom pair exists, **always** when none exists (so v2 people wear a suit); shoes
always added when any exist; hats never. The manifest's `pack_assets.<char>.clothes` is now
`{slot: file}`. Asset version stays `v2` (no v2 sample existed before this change).

**E1b v2 gate — first 50 samples (user, Blender 5.2.2 + MPFB system assets + 13 HDRIs,
2026-12-03; pushed to `tmp/e1b_v2`).** Summary as generated: 42/50 pass. Claude viewed 6
samples + the sheet: real outfits, hair, skins and HDRI backgrounds; R and maps in place.
Found and fixed (user's local generator edit pushed first, commit dc3fa27: the pack has no
top + bottom pair under the keywords, so every person gets a full outfit + shoes):
- `grip` (palm-held objects) counted the outfit's cuff over the hand (`char_3.outfit.hand_R`)
  as a second hand: 4 good samples failed. Now only body hand parts count.
- one pack skin is a toon skin (`toon01.mhmat`, a white mask-like face in sample 40): toon
  skins are excluded for new samples; new check `realistic_skins` drops existing ones.
`--recheck` (from the stored `touches` / `pack_assets`, no re-render): **41/50 pass** (grip
+4; 5 dropped for a toon skin anywhere in the scene; remaining: 3 hands hidden, 1 object
touching another person's hand). Gate ≥ 80%: **passed** (82%; new samples cannot draw toon
skins, so ~46/50 is expected). Pending for the gate: the user views 16 samples.

**E1b v2 gate — user's view found a floating object (sample 31, 2026-12-03).** A book hung
beside the hand, not in it, yet passed every check: palm-held objects were placed 5 cm out from
the fist centre with a fixed 40° curl, and `grip` only asked that the 2D masks come within 3 px
(the E0 lesson again: contact is not grip). Fixed (generator version `2026-12-03b`):
- the object is placed against the palm (palm centre, out along the palm normal by its half
  size; a book's flat side and a mug's axis turned to the hand); the palm normal is now
  orthogonal to both the knuckle line and the hand axis (the old one pointed mostly along the
  hand, which put objects behind the knuckles);
- each finger is curled until its tip reaches the object's surface;
- `grip` (palm-held) additionally needs ≥ 3 of 4 fingertips within 2 cm of the object's surface
  (3D, `fingertip_contacts`).
Test (bpy wheel, 768 px): book / ball / mug 7/9 pass (2 rejected: object also touching the
person's other hand), viewed — objects now in the hand; umbrella (pole grip) 3/3 unchanged.
**The 50 gate samples used the old palm placement: they are void.** The dataset folder now
records the generator version and refuses a second one, so the run restarts in a new folder;
the ≥ 80% gate and the 16-sample view are re-done on its first 50.

**User's view of the `2026-12-03b` test sheet: fingers cut into the books.** Causes and fixes
(generator `2026-12-03c`):
- the curl loop watched only the fingertip: middle joints passed through the book first. Now
  each finger stops one step before any of its points (segment heads, mid-points, tip) is
  inside the object;
- the object's surface started inside the open hand (book, bottle): after placement it is
  pushed out along the palm normal in 3 mm steps until no hand point is inside;
- `closest_point_on_mesh` works in the object's local space; with a non-uniform object scale
  (the book cube) distances and normals were wrong ("4 cm deep" in a 3 cm book): scales are now
  baked into the meshes;
- pole grips (flag, umbrella, candle, microphone, bottle, balloon string) also close to
  contact instead of a fixed 70° curl;
- one grip check for all objects: touches only the target's own hand (2D), ≥ 3 of 4
  fingertips within 2 cm of the surface (3.5 cm for the 3 mm balloon string), no finger point
  > 5 mm inside (3D).
Test (bpy wheel, 768 px, 3 scenes per object): 19/27 pass; failures = the other hand also
touching (scene 0 of several objects), 2-finger contact on a mug, balloon out of frame.
Viewed close-ups of all 9 objects: no fingers inside objects; grips wrap the object.
The gate is re-run on the first 50 samples of a new folder.

**E1b v2c gate (user, 50 samples, 2026-12-03): 39/50 = 78% — below the 80% gate.** Grip
failed 11: 7 with only two fingertips on the object (candles, mugs), 2 with another person's
hand also touching, 1 balloon string not reaching the hand mask, 1 other. Viewed: most rejects
are bad grips the check should reject (a candle held in a V-sign hand with two fingers
straight; a hand on top of a mug), so the check is kept. Cause of the straight fingers: a bug —
the push-out stopped at ≤ 2 mm penetration but the curl stopped any finger with a point inside
at zero tolerance, so a finger starting 1 mm inside never bent. Fixed with one shared 2 mm
tolerance (generator `2026-12-03d`). Test (bpy wheel, 5 scenes each): candle 4/5 (all with 4
fingertips; the reject is the other hand touching), book 4/5, microphone 4/5, mug 2/5 (two
fingertips on a 9 cm mug — four fingers along a 10 cm mug do not all reach the far side; the
threshold is not lowered for one object, mugs are simply rarer in the data). Gate re-run on a
new folder.

**E1b v2d gate (user, 50 samples, generator `2026-12-03d`, 2026-12-03): 42/50 = 84% — GATE
PASSED.** Failures: 5 mugs with two fingertips on the object, 2 objects also touched by another
person's hand, 1 balloon out of view. Viewed by Claude: the contact sheet (8 triples: maps on the
right arm and object, real outfits and HDRI backgrounds) and 12 random passing hands up close
(flag, umbrella, candle, microphone, balloon string held in a closed fist, no fingers inside).
Noted, not blocking: balls are mostly clutched from above (a claw grip; the ball hangs below the
palm in raised poses); mugs pass 2/7, so they will be ~4% of the data (others ~11%). The user's
edit to the generator (use Blender's own Pillow over a broken extension copy) does not change
the data. Next: generate the rest into the same folder (2,000 `ok` training pairs) and 60
validation scenes into a separate folder (`--start 100000`).

**E1b trained — trainer written (2026-12-03, before any training).** `bench/e1b_train.py`
(`--cache`, `--train`, `--sample`) and the test arms in `bench/e1_inpaint.py`
(`--followup map_base` = B, `map_lora --lora DIR` = C, `--panels / --score --followup e1b` = the
90-panel sitting and the pre-registered reading). Built from diffusers 0.43.0's own code: the
test-time `Flux2KleinInpaintPipeline` helpers for token layout (noisy target at time-coordinate
0, references [source, map] at 10 and 20), VAE encoding and prompt embedding (identical to the
klein pipeline's, checked); loss, noising and timestep handling from the official
`train_dreambooth_lora_flux2_klein_img2img.py` (x_t = (1 − σ)·x0 + σ·ε, target ε − x0, t / 1000,
uniform over the scheduler grid), with the pre-registered ×3 weight inside R.
**Wording correction to the training spec:** "LoRA on the attention and MLP linear layers" is
made concrete as the reference script's default target modules — to_q / to_k / to_v / to_out.0
in the double-stream blocks; to_qkv_mlp_proj (fused attention + MLP input) and attn.to_out in
the single-stream blocks. Everything else as pre-registered (rank 16, 3,000 steps, effective
batch 4, lr 1e-4, final checkpoint only; fallback rank 8, ~512² crops).
CPU check (torch 2.15 + diffusers 0.43 + peft 0.22, a tiny random Flux2 transformer): one full
training step through the real classes; LoRA tensors created, base weights unchanged, saved
file reloads through `Flux2KleinInpaintPipeline.load_lora_into_transformer` and changes the
output. Not run on the real model or a GPU here.

**E1b trained — amendments before any caching or training (2026-12-03, after an advisor review).**
1. *Training crops vs test crops.* Measured: bbox(R) + 25% puts R at a median 20% of the crop
   (v2d gate, 42 samples; 10–90%: 12–26%), while the 30 test windows have R at 6% (3–14%) —
   training would show the map at ~3× the scale of the test. Now each sample's crop is chosen so
   R covers a share drawn log-uniformly in [3%, 25%] (seeded per sample, window jittered so R is
   not always centred), at the test's model area (1024², was ~768²). Achieved on the gate
   samples: median 11% (10–90%: 5–21%) — overlapping the test range but not matching it, because
   a crop cannot extend past the rendered image (R is large relative to the 768 px renders).
   Recorded as a limit. `--sample` (the validation sanity check) now uses the test's median
   share (6%), not the training crop. 24 GB fallbacks: 768², then rank 8 + 512².
2. *Prompts.* Training prompts = the generator template + the E1b-zero map sentence
   (`MAP_SUFFIX`), so the test prompt's structure (frozen core + map sentence) is not new.
3. *Untested paths.* `--cache --limit N`, `--sample --n N`; the trainer stops if the prompt
   embedding width differs from the transformer's `joint_attention_dim`, and prints image tokens
   and peak GPU memory at step 0. A smoke run (5 cached samples, 5 steps, 2 validation pairs)
   comes before the full cache and training.
4. *Arms B / C settings.* "klein-base-4B, 28 steps, guidance 4.0" were the E1 fallback, never
   run. Before generating B or C: the same two-image settings smoke as E1 (yamanosusume ice axe,
   alps2 shirt) with base-4B and no LoRA, viewed by the user, then frozen. If they are poor, the
   settings are changed before any B / C image, not after.

**E1b training set generated (user, 2026-12-04, generator `2026-12-03d`, v2 assets): 2,042 /
2,400 scenes pass all checks** (≥ 2,000 as pre-registered). Objects: flag 271, bottle 254,
candle 250, umbrella 243, microphone 242, book 234, ball 220, balloon 220, mug 108 (≈ 5%; mug
grips fail the 3-fingertip check more often). Poses: raise 666, high 615, chest 269, forward 260,
side_low 232 (overhead objects only take raised poses, by design). Repose 1,424 / no-repose 618.
Validation set: pending. Base-4B for arms B / C and training not yet in the offline cache.

**E1b arms B / C — settings smoke (user ran, Claude viewed, 2026-12-04): PASS, frozen.**
`FLUX.2-klein-base-4B`, 28 steps, guidance 4.0, strength 1.0, no LoRA, on the two E1 smoke
images (outside the 30): ice axe drawn and gripped in a dark navy glove matching her other glove
(the prompt now says navy), no seam; alps2 shirt recoloured green with straps, both hands,
watch and print kept (slightly more saturated than the distilled model). These are the frozen
settings for arms B and C (`E1B_STEPS`, `E1B_GUIDANCE` in `bench/e1_inpaint.py`).
User's view of the same smoke (2026-12-04): both models work, but — distilled: the glove colour
is wrong (Claude's prompt said "green mitten" in the E1 smoke); base: the gripping hand is
twisted; both: the hands are too big for the girl (possibly drawn to fill the generous R Claude
drew around hand + axe). The UCLA recolour is fine. Settings stay frozen (both work); hand
anatomy and scale are what the blind sitting scores (`anatomy`) in arms B / C.

**E1b trainer smoke (user, real model, 2026-12-04): runs end to end.** 5 cached samples →
5 optimiser steps → LoRA saved → loaded into `Flux2KleinInpaintPipeline` for 2 validation
pairs. Step 0: 12,402 image tokens (target + source + map at ~1024²), **peak GPU 12.7 GB** —
the pre-registered 1024² fits in 24 GB, no fallback. ~30 s per optimiser step (4 samples) →
3,000 steps ≈ 25 h. Inference ~3.9 s / step (≈ 2 min per image at 28 steps). Sheet (viewed):
balloon drawn in a raised hand, bottle not drawn — as expected after 5 steps; only the path
was being tested. Next: full cache, 3,000 steps, the 8-pair sanity check.

**E1b trainer: intermediate checkpoints (added 2026-12-04, during the first run, for later runs
only).** `--save-every N` writes `ckpt_<step>/` (LoRA + optimiser + RNG state) and `--resume`
continues from the last one (CPU check: an interrupted-and-resumed tiny run reproduces the
uninterrupted run exactly). Rule, fixed now: intermediate checkpoints are **diagnostic and for
resuming only** — they may be viewed (`--sample --lora .../ckpt_N`), and a run may be stopped
early only for a bug (NaN, the map's colours pasted in ≥ 4/8 validation pairs, R left unchanged
in ≥ 4/8); the test always uses the final checkpoint, never one picked by its validation sheet.
The current run (started before this change) saves only at the end and is left to finish.

**E1b trained — training done and sanity check (2026-12-05).** 3,000 steps in 25.3 h (91,155 s),
final checkpoint only. Loss (per-step, noisy): median ~0.14 over the first 900 steps → ~0.10
over the last 900; no NaN, no sustained climb. **Validation sanity check (8 held-out rendered
pairs, test-scale crops, base-4B + LoRA, 28 steps, guidance 4.0), viewed by Claude: PASS by the
rule fixed before training** — map colours pasted in **0/8** (fail at ≥ 4/8), R left unchanged
**0/8** (fail at ≥ 4/8). In all 8 the arm takes the map's pose and the object appears in the hand,
in the prompted colour (a green bottle, not the map's red): bottle raised overhead, mug at the
chest, two candles held upright, a small bottle and a bottle held low, a book raised, a
microphone held out. Outputs are close to the rendered targets. These are in-distribution
renders; the E1b result is the 90-panel sitting on the 30 real cases (arms A / B / C).

**E1b trained — result (2026-12-05): KILL by the rule fixed before training.** 90-panel blind
sitting (arms shuffled, key opened only after judging): Claude tagged all 90, the user checked
and changed 8 (all from `clean` to worse: 3 third arms Claude missed — panels 0, 63, 74 — plus
a mis-shaped umbrella ×2, extra fingers, a smeared and an incomplete guitar). Scored with
`python bench/e1_inpaint.py --score --followup e1b`:

| arm | edit-right | within-R fail | map colour | verdicts |
|---|---|---|---|---|
| A E1b-zero (klein-4B, 4 steps) | 18/30 | 12/30 | 9/30 | clean 13, degraded 5, anatomy 5, residue 4, no_object 3 |
| B base-4B, no LoRA | 6/30 | 24/30 | 20/30 | clean 4, degraded 2, anatomy 10, residue 6, no_object 8 |
| C base-4B + LoRA | 22/30 | 8/30 | 3/30 | clean 4, degraded 18, anatomy 4, no_object 4 |

Paired on within-R failure: **C vs A b = 7, c = 3, one-sided sign p = 0.172**; C vs B b = 17,
c = 1, p < 0.001. C does not pass (needs ≥ 24/30 and ≤ 7/30) and does not beat A (b − c ≥ 4
holds, p ≤ 0.05 does not) → **reading: the image-side route is closed; the demo is the
zero-shot pipeline (E1b-zero) with the graph / LLM side.** No scaled iteration (that branch
needed C to beat A). Arm A re-judged blind gives the same 18/30 and 12/30 as its first sitting; per case, edit-right
and within-R agree on 28/30 each (verdict on 21/30; the two within-R flips: army flag
residue → clean, Rembrandt lantern clean → anatomy), so rater noise is about ±2 cases.
The user's corrections moved two A panels into within-R failure (0, 83) and one C panel within
`degraded`; with Claude's first pass alone C vs A would have been weaker, so the KILL does not
hinge on them.

Per domain (edit-right / within-R fail): photo A 10/7, B 3/14, C 13/4 (of 17); painting A 4/3,
B 1/6, C 5/2 (of 7); illustration A 4/2, B 2/4, C 4/2 (of 6).

Descriptive (not a test): the LoRA did what it was trained for — the map is read as layout
(map colour 3/30 vs 9/30 for A and 20/30 for the same base model without it) and the arm and
grip are usually right — but the **objects come out in the render look**: 18 of C's 22
edit-right panels are `degraded` (flags as flat salmon cards on white tubes, umbrella canopies
as plain plates, a toy guitar, an egg-shaped ball, a block for a camera). `clean` only: A 13,
C 4; paired, A clean where C is not in 10 cases, the reverse in 1. This touches NEXT_STAGE §6 risk 2:
validation renders looked right (sanity check 0/8 map colours, 0/8 R unchanged); the real
cases moved the right way (within-R 8 vs 12, map colour 3 vs 9) but not significantly, and the
remaining error moved from map-pasting to render-look objects (procedural props, synthetic look). B's collapse (24/30 failures, map
colour 20/30) shows the undistilled base reads the map even worse zero-shot than the distilled
model; most of C's gain over B is the LoRA undoing that, not a gain over A.

Rater note: Claude's first pass was lenient on extra limbs (missed 3 third arms) and on object
shape; for later sittings, check every edited person for a kept old arm before calling `clean`.

**E1b trained — post-hoc check of map left in the outputs (2026-12-06, after the user saw the
base model leave the map in place; not a pre-registered test).** Pixel count on the 90 panels:
for each map layer (grey R, red object, blue arm), the share of that layer's pixels where the
output is still within 40 (max channel) of the flat map colour, skipping pixels where the
source already had that colour and 2 px at layer edges. Checked first on known answers: the map
itself scores 1.00 on every layer in all 30 cases, the source 0.00. Panels where some layer
is ≥ 10% left: **A 15, B 22, C 6**; ≥ 50% left (most of a layer): **A 8, B 14, C 2**.
Of B's 22, 18 were already noted "map colour" by eye; the other 4 are a red object drawn in
the prompted red (army flag, balloon, yama4 flag — viewed: real US flag, real balloon) or the
grey sky of the Monet (same hit in all three arms). So the base model does leave the map in
place, wholly or partly, in most of its outputs (it is B's main failure), but the sitting
already scored it: B is 24/30 within-R failures, and only one B panel counted edit-right
carries map paint (byern1-ball, `degraded`). Where the scoring was lenient: four map-painted
panels counted as `degraded` (edit-right) — A 47 and 76, B 65, C 07. Counting map paint as a
within-R failure (post hoc): A 14, B 25, C 9; edit-right A 16, B 5, C 21; C vs A b = 8, c = 3,
p = 0.113 — **the reading is unchanged (KILL)**. For any later sitting, fixed now: a panel
with the map's flat colours visible inside R is `residue`, never `degraded`.

**Arm-fit tagging, arm A (rule written before tagging, 2026-12-07).** Question: how often does
the arm / hand the current pipeline (E1b-zero) draws look wrong *on that person* (scale, style,
pose, join), which the E1b rubric does not record? Sheet: `runs/e1/fit_a/` (30 panels, source
with R outlined | output; labels ok / size / style / pose / join / na; README there). Judge:
the user. Decision: **fit problems (any of size / style / pose / join) on ≥ 6 of the judgeable
panels (not `na`) → pre-register "generate wide, keep narrow"** (inpaint the whole person with
the map, paste back only the arm-chain region; NEXT_STAGE discussion 2026-12-07) against the
existing A outputs; **< 6 → drop the whole-instance idea**; the next work goes to the map
encoding (map paint is A's main failure, 8 of 12).

**Arm-fit tagging, arm A — result (2026-12-07).** Claude tagged all 30; the user checked and
changed 7 (fit_03 → size, fit_07 style → ok, fit_09 → pose, fit_12 → na, fit_14 → pose + size,
fit_22 → join, fit_24 pose → pose + size). Final: ok 16, na 6, **fit problems 8 of 24
judgeable** (labels: join 4, size 4, pose 3; style 0) — fit_02, 03, 09, 14, 21, 22, 24, 27.
Three of them are an old arm kept beside a new one (02, 21, 27). **≥ 6 → by the rule above,
"generate wide, keep narrow" is pre-registered next** (section below). Rater note: Claude's
first pass was again lenient on hand size and pose (5 of the user's 7 changes).

## E1w — generate wide, keep narrow (rule written before any E1w image, 2026-12-07)

**Question.** Does inpainting the whole target person (with the same layout map), then keeping
only the recipe region R, give arms that fit the person more often than inpainting R alone
(arm A = E1b-zero), without more failures inside R?

**Arm W (the only new arm).** Everything as E1b-zero (arm A): the 30 hold cases, distilled
klein-4B with its frozen `settings.json` (steps, guidance, seed 0), the same prompt + map
sentence, the same map image (`runs/e1/out_map/<n>_<id>_map.png`), the same crop window.
Only two things change:
- **generate mask** = E1's `inst` region ∪ recipe R (`runs/e1/regions/<n>_<id>_inst.png` |
  `_recipe.png`): the whole target person plus the edit;
- **keep mask** = recipe R: the output is the source outside R, exactly (`composite_exact`
  with R), so identity outside R is kept by construction as in A.
No setting is tried more than once; no other arm.

**Sitting.** 60 panels (A re-judged + W, shuffled, seed SHUFFLE_SEED + 4), same panel format;
each panel gets the E1b rubric (verdict, limb, "map colour") **and** the fit labels
(ok / size / style / pose / join / na). A visible seam at R's border is `residue` ("seam" in
notes); map paint inside R is `residue` (rule of 2026-12-06). Judging: Claude first, the user
checks; key opened after the user's check.

**Readings** (paired per case; "arm fits" = fit label exactly `ok`; `na` counts as not fitting):

| result | reading |
|---|---|
| W fits where A does not in b cases, the reverse in c: b − c ≥ 4 and one-sided sign p ≤ 0.05, **and** W's within-R failures ≤ A's + 2 | **generating wide helps**: the demo uses W |
| fit gain as above but within-R failures > A's + 2 | trade-off, no win: keep A; report |
| otherwise | **drop the whole-instance idea**; the next work goes to the map encoding (map paint is A's main failure) |

Reported, not tested: the fit labels per arm, seams, and the three kept-old-arm cases.

**E1w — result (2026-12-08): drop the whole-instance idea (rule fixed before any E1w image).**
60-panel sitting (A re-judged + W, shuffled; key opened after the user's check). Claude tagged
all 60; the user changed 5 (panel 0 clean → residue, 4 clean → degraded "flag pole blends with
arm", 10 clean → degraded "6 fingers", 43 fit ok → size; a note on 8). Scored with
`python bench/e1_inpaint.py --score --followup wide`:

| arm | arm fits | edit-right | within-R fail | fit labels |
|---|---|---|---|---|
| A E1b-zero (generate R) | 16/30 | 15/30 | 15/30 | ok 16, na 6, join 4, size 4, pose 3 |
| W generate person ∪ R, keep R | 15/30 | 15/30 | 15/30 | ok 15, na 7, join 5, size 3, pose 1, style 1; 1 seam |

Paired on arm fit: W fits where A does not b = 1, the reverse c = 2, p = 0.875; within-R
failures 15 vs 15. **Reading: drop the whole-instance idea; the next work goes to the map
encoding.** In 21 of 30 cases the two outputs were near-identical (same object, arm, map paint,
and the same three kept-old-arm cases); W differed in 9, both ways (better: hsm2 bouquet arm,
guitar edge, kon1 tea hand, tsurugidake flag; worse: spb3 football no ball and a stump, byern1
cartoon arm, yama4 seam / hand size, hsm1 hand hidden). Generating the whole person does not
change what the model draws inside R: the map and the reference image decide it. Rater
consistency: arm A's fit labels in this blind sitting match the separate fit tagging on 30/30.

Note: A's within-R count here (15) is higher than in the E1b sitting (12): the rule of
2026-12-06 (map paint = `residue`, not `degraded`) now applies, and the user's checks this time
added panel 0 (yama4 hair smear) as residue.

## E1m — map encoding (rule written before any E1m image, 2026-12-08)

**Question.** E1b-zero's remaining failures inside R are mostly the map pasted as paint and old
arms kept beside new ones (E1w: generating wider does not change them). Does changing only how
the layout is given fix either, without training?

**Arms** (everything else frozen to E1b-zero = arm A: distilled klein-4B with `settings.json`,
recipe R, crop window, recipe prompt, seed 0; code `--followup outline / greymap / e1m` in
`bench/e1_inpaint.py`, CPU-checked with a stub pipeline, not run on the model):
- **O outline map:** reference = the source with 3-px outlines (no fills) of the new arm / hand
  (blue) and the object (red) inside R; no grey; prompt suffix `OUTLINE_SUFFIX` (outlines are
  guides, do not draw them). Targets map paint.
- **G grey reference + map:** the E1b-zero filled map unchanged, MAP_SUFFIX, and R greyed in the
  image passed as `image` (E1g's change). Targets kept old arms (the old arm is no longer in
  the reference).

**Sitting.** 90 panels (A re-judged, O, G; shuffled, seed SHUFFLE_SEED + 5), verdict + limb +
fit labels; map paint and seams = `residue`; Claude tags first, the user checks, key opened
after.

**Readings** (per arm, paired with A on within-R failure):

| result | reading |
|---|---|
| b − c ≥ 4, one-sided sign p ≤ 0.05, and edit-right ≥ A's − 2 | the arm beats E1b-zero: adopt it |
| otherwise | the arm does not beat E1b-zero |
| neither adopts | **map-encoding route closed**: the demo keeps E1b-zero as is |
| both adopt | adopt the one with fewer within-R failures (tie: G, no model change) |

Reported, not tested: map colour per arm, fits, kept-old-arm count (limb `added`) per arm.

## E4 — coarse editor, text side (rule written before any E4 answer, 2026-12-08)

**Question.** Can an LLM, given a part graph and the instruction, write the graph operations
for the edit (NEXT_STAGE §3.1)? This is the first test of the LLM half of the plan; E1–E1w
only tested the image half with hand-drawn regions.

**Harness** `bench/e4_editor.py` (CPU self-test: parser, rule checker, thresholds, graph
building on all 70 cases; no model run here).
- Cases: the 70 arm-T cases (32 hold, 13 wear, 6 on-body, 19 recolour). Graph per case, built
  by program: every person (target + siblings) with parts head, torso, upper_arm / forearm /
  hand L / R, `holds` (always empty: the data has no holding information), person bboxes;
  person ids shuffled deterministically. Text only.
- **Target given** (decided 2026-12-08): aiming is solved upstream (Sa2VA 64/70 on arm T),
  and a text graph has no appearance to resolve "the man in the blue jacket", so the prompt
  names the target id. `--pick-target` exists but is not part of this test.
- Ops (fixed): add, attach, place, release, pose (raise / lower / forward / across / bend),
  recolor. One fenced JSON block required; anything else is a parse failure. A deterministic
  rule checker flags impossible sequences.
- Model: `Qwen/Qwen2.5-7B-Instruct`, greedy, max 400 new tokens (`--run`). One run, no prompt
  tuning on these cases.

**Judging** (`--sheet` → `runs/e4/sheet.json`): Claude first, the user checks. `ops_ok` = the
ops would produce the instructed edit: the right object added, attached / placed on the
target, on the hand or part the instruction names (either hand if it names none), an arm pose
consistent with the instruction ("raised", "above his head", "over his head" → raise; held at
the chest / lap → forward or bend; no pose op needed when the hand need not move), a recolour on
the named garment with the named colour, and nothing else changed. `release` cannot be scored
(no holds in the graph). A case counts only if parsed with no rule violations and `ops_ok`.

| ops_ok (of 70) | reading |
|---|---|
| ≥ 56 | **coarse editor passes** → E3 (real images, the full two-stage pipeline) |
| 42–55 | partial: one revision of the prompt / op set, pre-registered before it runs |
| < 42 | **the LLM side fails as specified** |

Reported, not tested: the hold subset (32) separately, parse failures, rule violations.

**Placement subset** (`--placement`, `--ref-sheet`, `--score-placement`): the first 20 E1 hold
cases; `Qwen/Qwen2.5-VL-7B-Instruct` with the image gives the target's holding wrist after the
edit as {"wrist": [x, y]} in the stated (resized) image size, parsed strictly (format errors =
failures; raw answers logged). Reference: the user clicks the wrist in original pixels
(`runs/e4/wrist_ref.json`), **before** seeing any VLM answer. Pass: error ≤ 0.15 × target box
height in ≥ 15/20; otherwise joint placement needs another source (e.g. the layout from E1's
hand-drawn `new` layer stays manual for the demo).

**E4 — amendment before any answer (2026-12-08, the user): three answerers.** A 7B model may be
too weak to judge the idea, so E4 is run with three models at different levels, same prompts
(target given), same op set, same judging, one run each, no prompt tuning:
- `qwen25_7b`: Qwen2.5-7B-Instruct, transformers, greedy, 400 new tokens;
- `qwen_27b`: the user's unsloth Qwen 27B GGUF via llama-server (OpenAI-style API, temperature
  0, 8192 new tokens so a thinking model can finish; `<think>` blocks are stripped before parsing);
- `sonnet`: Claude Sonnet run as a subagent at medium effort, answering the 70 dumped prompts
  (`--dump-prompts`) one by one with only the prompt text in view (no image, no repository
  files, no other answers), imported with `--import-answers`.
Each answer set gets its own sheet and its own reading by the table above. **The coarse editor
passes if at least one answerer passes**; the demo uses the best-scoring passing model, API
models included (the user, 2026-12-08: high-level LLMs / VLMs are easy to reach through APIs,
so depending on one is acceptable). Reported: the three ops_ok counts side by side, and the
hold subset per model. (This sentence was revised while the Sonnet answers were being written
and before any answer was read or scored; the procedure and thresholds did not change.)

**E4 — amendment before any Qwen answer (2026-12-08):** the user's cache has
`Qwen2.5-VL-7B-Instruct`, not `Qwen2.5-7B-Instruct`; the `qwen25_7b` answerer is
Qwen2.5-VL-7B-Instruct used **text-only** (same prompt, no image), greedy, 400 new tokens.
Everything else unchanged.

**E4 — qwen_27b settings as run (2026-12-08, before any answer):** unsloth
`Qwen3.8-27B-UD-Q4_K_M.gguf` on llama-server (`--jinja --reasoning off`, ctx 32768, KV cache
q8_0), alias `qwen38-27b-official`; temperature 0. Reasoning is off, so the 8192-token budget
is not needed; the answer is parsed as for the other models.

**E4 — a fourth answerer, added after the first three were judged (2026-12-08, the user):**
DeepSeek through its API (`--tag deepseek`), same prompts and settings. Added post hoc, so it
is **descriptive only**: it does not change the E4 reading (already set by the pre-registered
three) and is judged the same way, blind to model.

**E4 — result (2026-12-08): the coarse editor passes** (pre-registered rule; text side, target
given). Claude judged all answers first (the three pre-registered sets blind to model); the user
checked the first 35 cases on a visual review page (`runs/e4/review.html`, images with labelled
people, ops in plain words) and changed 25 verdicts (`runs/e4/review_corrections_user_part1.json`);
Claude applied the user's rules to the other 35 (3 changes). User rules, now part of the rubric:
- `torso` = body + shoulders: a recolour of the torso is right for a shirt / T-shirt / jersey /
  top / suit / uniform / clothes; a **vest** has no right answer in this op set (jacket and torso
  both wrong: the sleeves are a different colour);
- two-handed objects (**trophy, guitar**) need both hands; one hand is wrong;
- an empty `release` and colouring the new object after placing it are harmless in substance
  (they still count as rule violations, so they are not counted by the pre-registered score).

| answerer | ops_ok (counted: parsed, no violation) | substance only | hold / wear / on-body / recolour (counted) | reading |
|---|---|---|---|---|
| Sonnet | **67/70** | 67 | 30/32 · 13/13 · 6/6 · 18/19 | passes |
| Qwen3.8-27B (Q4, local) | **56/70** | 62 | 25/32 · 7/13 · 6/6 · 18/19 | passes (exactly at the line) |
| Qwen2.5-VL-7B (text only) | **31/70** | 37 | 12/32 · 1/13 · 1/6 · 17/19 | fails |
| DeepSeek-chat (post hoc, descriptive) | 63/70 | 64 | 28/32 · 12/13 · 6/6 · 17/19 | (would pass) |

Reading: **the coarse editor passes** — an LLM can write the graph ops for these edits when
the target is given; a local 27B model is just enough, a 7B model is not. Main errors left:
two-handed holds written as one hand, restating the person's description as a recolour,
colouring a new object outside the op set (`add` has no colour), and a vest. Not tested here:
finding the target from the image (Sa2VA, solved upstream), joint placement (the placement
subset, still to run), holds already in the scene (the graph had none).
Note: Claude's first pass was lenient on two-handed objects and strict on `torso`.

**E1m — result (2026-12-08): map-encoding route closed** (pre-registered rule). 90-panel blind
sitting; Claude tagged all 90 (the user had already judged the outputs "a total failure" by eye;
their panel-level check can still change single verdicts, not the reading: both margins are
10 cases).

| arm | edit-right | within-R fail | map colour | fits |
|---|---|---|---|---|
| A E1b-zero (re-judged) | 17/30 | 13/30 | 9 | 17/30 |
| O outline map | 7/30 | 23/30 | 17 | 20/30 |
| G grey reference + filled map | 8/30 | 22/30 | 20 | 12/30 |

O vs A: b = 1, c = 11; G vs A: b = 1, c = 10. **Neither beats E1b-zero; the demo keeps
E1b-zero as is.** What went wrong (seen): the outline map is copied as thin blue / red lines
drawn round hands, arms and objects (the model traces it instead of reading it); greying R in
the reference removes the old arm the model was copying but leaves it nothing to anchor on, so it
pastes the filled map (flat blue arms, grey blocks) even more often than A. Kept old arms (third
arms) appear in all three arms in the same cases (alps4 flag, yama1 umbrella, Rembrandt lantern),
plus new ones in O / G: the third arm is not caused by the old arm in the reference.

**E4 placement subset — dropped (2026-12-08, the user).** Clicking wrists on real images and
asking a VLM for one pixel tests the wrong thing; joint editing will be tested on renders with
exact before / after skeletons (E4j, NEXT_STAGE §8), with no pose estimator. Nothing was run.

## E4j — can an LLM / VLM move joints? (rule written before any scene answer, 2026-12-08)

**Question.** Given the scene's joints and a natural instruction (no target pose), can a model
put the arm where the instruction says? This is the joint half of the coarse stage (NEXT_STAGE
§3.1); E4 tested only the op half. Renders, not real images: the skeleton comes from the renderer
(standing in for the reversed detail flow + attribution graph), so no pose estimator is used.

**Design change before any data (2026-12-08, the user, from a CPU check).** As first planned,
every "after" arm would be one of the generator's 5 canonical poses + jitter, described by its own
pose words. A keyword → canonical-pose table then lands a median 0.05 arm lengths from the true
wrist (p90 0.08; elbow angle within ~3°), so no model could beat it. The user chose **mixed
scenes**: most goals come from the scene (where a lookup table cannot follow), with a canonical
subset kept as a parity check. They also chose **body frame**: all joints are given in the target
person's own frame (x = their left, y = their forward, z = up, origin on the floor under them),
and the E4j scenes pose arms in that frame (E1b's `pose_arm` aims in world directions and
ignores the ±30° body turn; E1b data is unchanged).

**Scenes** (`bench/e4j_gen.py`, generator `e4j-2026-12-08a`, seed 20261208 ≠ E1b's 20261202,
`--assets synthetic`, no HDRI, 768 px, 32 samples; rendered in the cloud container with the
`bpy` 5.2.2 wheel + MPFB 2.0.18). One E1b scene (2–4 MPFB people, camera aimed at the target),
one prop on the floor in view, everyone's arms in rest poses (down / side_low / chest, body
frame), then one arm of the target moved. Instructions always name the person (p1..pN, ids
shuffled) and the arm (their left / right). 40 scenes, task counts fixed:

| type | n | instruction (template) | truth |
|---|---|---|---|
| canonical | 10 | "pK moves their left arm so that it is raised straight up." (E1b pose words) | E1b target pose + jitter 0.1 |
| hip | 4 | "… puts their left hand on their left hip." | IK: own hip joint + 13 cm out, 10 cm up; elbow out / back |
| head | 4 | "… puts their left hand on top of their head." | IK: head top + 10 cm to that side, 2 cm down; elbow out / up |
| across | 4 | "… puts their left hand on their right shoulder." | IK: other shoulder + 10 cm forward, 3 cm down; elbow down / forward |
| reach | 5 | "… rests their left hand on p3's shoulder." | IK: nearest person's nearer shoulder + 5 cm up; the arm on that person's side; that person steps closer (≤ 5 cm steps, origins ≥ 0.5 m apart) until the shoulder is within 0.97 arm |
| point_person | 5 | "… points at p3 with their left arm held straight." | straight arm, shoulder → nearest person's head |
| point_object | 4 | "… points at the red ball on the floor with their left arm held straight." | straight arm, shoulder → the prop |
| side_out | 4 | "… holds their left arm straight out to the side at shoulder height." | straight arm along their x |

IK: two bones, lengths from the rig, elbow toward a fixed pole per type. The rig is posed along
the planned bones and the joints are read back after posing; scenes count only if the rendered
arm is within 1 cm of the plan, nothing else moved, and bone lengths are unchanged. The scored
truth is the rendered "after" arm.

**Input** (`bench/e4j_editor.py`, prompt hashed per answer): JSON with every person's joints
(shoulders, elbows, wrists, hand ends, hips, pelvis, neck, head, head top; metres, 2 decimals)
and the prop (kind, colour, position), all in the target's body frame; the target's four arm
bone lengths; the instruction. **Output:** one fenced JSON block
`{"arm": "pK.arm_L|arm_R", "elbow": [x, y, z], "wrist": [x, y, z]}`, parsed strictly (anything
else = failure, raw answer logged). **Fixed step:** the shoulder stays; elbow′ = shoulder + L1 ·
unit(elbow − shoulder), wrist′ = elbow′ + L2 · unit(wrist − elbow).

**Score** (automatic, vs the rendered "after" joints; arm length L = L1 + L2, 0.41–0.59 m on the 40 scenes):
a case **passes** if the arm is right (person and side) AND wrist error ≤ **0.25 L** AND elbow
error ≤ **0.30 L**. Reported per case: wrist / elbow error over L and elbow-angle error. A wrong
arm fails.

**Baseline (keyword → canonical pose).** The named arm, the true shoulder and bone lengths, and
canonical directions with no jitter. Canonical instructions use their own pose word (exact).
Each other instruction type gets the ONE canonical pose (of the 6, `down` included) with the
lowest median wrist error over that type's scenes, **chosen with the truth**: no fixed keyword
table can do better, so the test against it is conservative. Also reported, not tested: the
best canonical pose per case (oracle) and "no move".

**Answerers** (same four as E4, one run each, no prompt tuning on these scenes, all four
pre-registered): Sonnet (subagent at medium effort, only the prompt text in view, like E4),
DeepSeek-chat (API, temperature 0), Qwen3.8-27B (the E4 llama-server settings, temperature 0),
Qwen2.5-VL-7B-Instruct (transformers, greedy, text only). Max 600 new tokens (Qwen3.8 reasoning
off, as in E4).

**Reading** (per answerer, on the 30 non-canonical scenes, paired with the baseline):
b = scenes the model passes and the baseline fails, c = the reverse.

| result | reading |
|---|---|
| b − c ≥ 4 and exact two-sided McNemar p ≤ 0.05, AND ≥ 18/30 non-canonical, AND ≥ 7/10 canonical | **joint editing passes** (text side) |
| beats the baseline as above but misses 18/30 or 7/10 | **partial**: one revision of the prompt / output format, pre-registered before it runs |
| does not beat the baseline | **fails** for that model |

**E4j passes if at least one answerer passes** (best of four: stated, not corrected). If it
passes, the demo's layout arm (the E1b-zero map's blue arm, today drawn by hand) can come from
the LLM's joints. If no answerer beats the baseline, joints for the layout come from a pose library
(the canonical poses) or by hand, and joint editing is not claimed. Reported: the four results side
by side, pass counts per type, unparsed and wrong-arm counts, median wrist error.

**VLM variant (descriptive only, not part of the reading):** the same prompt plus the labelled
"before" render (ids written above the heads): Qwen2.5-VL-7B with the image (`--image`) and Sonnet
with the image. Scored the same way.

Not tested here: real images (joints from a pose estimator), hands and fingers (only the elbow
and wrist move; the hand follows the forearm), body collisions (the scorer does not check whether
an arm passes through the body), several arms or people moving at once.

**E4j — amendment before any answer (2026-12-08, the user, from a probe).**
`bench/e4j_editor.py --probe` scores hand-written, sensible answers on the 40 scenes. This is
habit 1: score reasonable answers before trusting the metric. Findings:
- The E1b pose words do not pin the E1b poses. "Raised straight up" answered literally (arm
  vertical) misses the `high` wrist by a median 0.31 L (0/3 pass). "Raised up to the side" read as
  a straight arm at 45° up and out misses `raise` by 0.48 L (0/2). So the ≥ 7/10 canonical gate
  would test the generator's reading of its own words. **Change: the 10 canonical scenes are
  descriptive only.** The reading uses the 30 scene-goal scenes alone: beat the baseline (b − c ≥ 4,
  p ≤ 0.05) AND ≥ 18/30. A model that misses only the canonical scenes is not "partial".
- The elbow criterion is not just a test of the generator's pole choice. Swivelling the true
  elbow ±30° about the shoulder–wrist line passes 34/34 (17 scenes × 2 signs); ±45° passes 32/34
  (both misses: one sharply bent `reach` arm, 0.32 L).
- Pointing tolerance: a direction off by 10° passes 13/13, and off by 15° passes 0/13
  (0.25 L ≈ 14°).
- `hip`: the wrist at the given hip-joint coordinates (inside the pelvis) fails 0/4; 10 cm
  outside the joint passes 3/4. **Kept** (the user): a hand cannot be inside the pelvis, and
  knowing the joint is internal is part of the test. `head`: the wrist at the head-top joint passes
  4/4; `across`: the wrist at the other shoulder joint passes 4/4; `reach`: the wrist at the other
  person's shoulder joint passes 5/5.

**What the baseline does and does not bind (stated plainly).** On these scenes the keyword
baseline passes 0/30 of the scene-goal cases. "b − c ≥ 4 and p ≤ 0.05" then reduces to b ≥ 6
(6–0: p = 0.031; 5–0: p = 0.0625), so the **18/30 floor is the real bar**. What the baseline
adds is the evidence that no fixed pose table, even one chosen with the truth (the oracle
canonical pose per case also passes 0/30), does any of these. Passing therefore means the
model placed joints a pose library cannot. It does not mean it beat a strong competitor.

**E4j — Sonnet result (2026-12-08): Sonnet passes, so E4j passes** (pre-registered rule; text
side; the other three answerers are still to run and will be reported next to it).
- How it was run: Claude Sonnet as 4 subagents at medium effort, 10 scenes each, the exact
  `--dump-prompts` text plus the system message. Batch 0 had the prompts inline and made 0 tool
  calls. Batches 1–3 each made exactly 1 tool call: reading their own prompt file from an
  otherwise empty folder (checked from the tool-use counts). None could see `runs/e4j/scenes`.
  One run, no prompt tuning. Imported with `--import-answers`
  (`runs/e4j/answers_sonnet.jsonl`), scored with `--score` (`runs/e4j/scores_sonnet.json`).

| answerer | scene-goal pass (of 30) | b | c | McNemar p | canonical* | unparsed | wrong arm | median wrist err (scene-goal) | reading |
|---|---|---|---|---|---|---|---|---|---|
| keyword baseline | 0/30 | | | | 10/10 | | | 0.844 | |
| Sonnet | **27/30** | 27 | 0 | < 0.0001 | 1/10 | 0 | 0 | 0.096 | **passes** |

\* descriptive only (amendment above).

Per type: hip 2/4 · head 4/4 · across 4/4 · reach 5/5 · point_person 4/5 · point_object 4/4 ·
side_out 4/4. Looked at the arms drawn on the "after" renders before recording
(`runs/e4j/overlay_sonnet_{0,1}.png`, green = truth, magenta = Sonnet). The arms coincide on
nearly every pass. The three misses are near misses:
- two `hip` scenes: wrist error 0.28 / 0.29 L, and the elbow straight out to the side where the
  truth has it out and back (elbow error 0.31 L);
- one `point_person` (e4j_032): the arm points about 20° off the person.

Canonical 1/10: the pose words read literally ("raised straight up" = vertical, "raised up to the
side" = a straight arm out and up), exactly as the probe predicted. This is a mismatch between the
generator and its own words, not a reading error.

Reading: **an LLM can place an arm's joints from a scene graph and a natural instruction**,
including goals no pose table reaches (another person's shoulder, a prop on the floor). The
caveats from the amendment stand: the baseline binds only as b ≥ 6, so the 18/30 floor is the
real bar; text side only; renders, not real images. Not yet known: whether a local model
(Qwen3.8-27B) is enough, which decides whether the demo needs an API model for this step.

**E4j — Qwen2.5-VL-7B (text only) result (2026-12-08): fails** (pre-registered rule; run by the
user, transformers, greedy, 600 new tokens; `runs/e4j/answers_qwen25_7b.jsonl`). 0/30 scene-goal,
0/10 canonical; all 40 parsed, none on the wrong arm; median wrist error 1.33 L, worse than not
moving (1.26). The raw answers were read before recording. All 40 were answers to the committed
prompts (prompt hashes match), so the harness is not the cause. 33/40 copy the format example
from the prompt (`[0.25, 0.05, 1.20]` / `[0.30, 0.10, 0.95]`) verbatim. The other 7 copy joints
already in the scene (the arm's own "before" elbow / wrist, or the other arm's, sometimes
mirrored). Reading: **a 7B model does not attempt the geometry at all**, the same split as E4
(7B 31/70 there). With E4j already passed by Sonnet, the open question is unchanged: whether the
local Qwen3.8-27B is enough.

| answerer | scene-goal (of 30) | b | c | p | canonical* | unparsed | wrong arm | median wrist err | reading |
|---|---|---|---|---|---|---|---|---|---|
| Sonnet | 27/30 | 27 | 0 | < 0.0001 | 1/10 | 0 | 0 | 0.096 | passes |
| Qwen2.5-VL-7B (text) | 0/30 | 0 | 0 | 1.0 | 0/10 | 0 | 0 | 1.333 | fails (copies the example) |

**E4j — Qwen3.8-27B and DeepSeek results (2026-12-08): both partial** (pre-registered rule; run
by the user; answers and scores in `runs/e4j/`; raw answers read and arms drawn on the renders
before recording: `runs/e4j/overlay_{qwen_27b,deepseek}.png`). All 80 answers were to the
committed prompts (hashes match); neither copies the format example.

| answerer | scene-goal (of 30) | b | c | p | canonical* | unparsed | wrong arm | median wrist err | reading |
|---|---|---|---|---|---|---|---|---|---|
| Sonnet (subagent) | 27/30 | 27 | 0 | < 0.0001 | 1/10 | 0 | 0 | 0.096 | **passes** |
| DeepSeek (API; logged model `deepseek-flash`) | 17/30 | 17 | 0 | < 0.0001 | 1/10 | 7 | 0 | 0.108 | partial (1 short of 18) |
| Qwen3.8-27B (Q4, local, reasoning off) | 11/30 | 11 | 0 | 0.001 | 3/10 | 1 | 0 | 0.285 | partial |
| Qwen2.5-VL-7B (text only) | 0/30 | 0 | 0 | 1.0 | 0/10 | 0 | 0 | 1.333 | fails |

Per type (hip · head · across · reach · point_person · point_object · side_out):
Sonnet 2/4 · 4/4 · 4/4 · 5/5 · 4/5 · 4/4 · 4/4; DeepSeek 0/4 · 1/4 · 3/4 · 4/5 · 1/5 · 4/4 · 4/4;
Qwen3.8-27B 0/4 · 4/4 · 3/4 · 0/5 · 0/5 · 0/4 · 4/4.

- **DeepSeek's 7 unparsed answers are empty strings** (`raw == ""`; 3 head, 3 point_person,
  1 across): the API returned no content. The model logged is `deepseek-flash`, not the
  `deepseek-chat` the rule names. A reasoning model that uses up the 600-token budget before
  writing any content gives exactly this, but the harness did not log `finish_reason`, so the
  cause is not confirmed. By the rule they count as failures. On the 23 it answered, DeepSeek
  passes 17 (74%).
- **Qwen3.8-27B** misses are systematic:
  - `hip`: the wrist at the hip joint itself, the inside-the-pelvis case the probe flagged
    (0/4, wrist error 0.29–0.39 L).
  - `reach`: the hand stops about 20–35 cm from the shoulder (0/5).
  - Pointing: aimed at the target with a bent arm, or to the wrong side of the body
    (point_person 0/5, point_object 0/4; e.g. e4j_024 / e4j_028 point across the body away from
    the person).
  - Where the goal is a fixed body-relative place (head, other shoulder, out to the side) it
    does as well as Sonnet.
  - 1 unparsed answer: its working ran past 600 tokens before the JSON block.

Reading (rule): **E4j passes on Sonnet**. DeepSeek and Qwen3.8-27B are **partial** (they beat
the baseline, under 18/30). By the rule, a partial allows **one revision of the prompt / output
format, pre-registered before it runs**. Whether to spend it (for example, on the local 27B, so
the demo need not depend on an API) is the user's decision. A local 27B, as prompted here, is
not enough for scene-relative goals: pointing and reaching to other people or objects.

**E4j revision r1 — pre-registered 2026-12-08, before any r1 answer.** The one revision the rule
allows a partial, spent on **Qwen3.8-27B** (user's decision, so the demo can stay local).

- **What changes: the output format only.** The scene graph, instruction, scenes, thresholds and
  pass rule are unchanged; only the prompt's last paragraph is new (`IK_TAIL` in
  `bench/e4j_editor.py`). The model gives `{"arm": "pN.arm_X", "target": [x, y, z],
  "elbow": one of down / out / back / forward / up}`. A two-bone IK step then places the arm:
  - it uses the true shoulder and the true bone lengths;
  - the elbow bends toward the pole the word names (body frame; "out" is the arm's own side);
  - an out-of-reach target gives a straight arm toward it (clamped at 0.999 of full reach).

  The result is scored exactly like a joints answer. The answer may carry no other keys; an
  unknown elbow word or a malformed target counts as unparsed, which is a failure.
- **Why this format:** the 27B's misses were geometry it was asked to do by hand, not reading
  the scene:
  - a reach that stops short;
  - a bent pointing arm;
  - an elbow placed inconsistently with the wrist.

  The IK step is the "fixed step" of the original rule made larger. It is the deterministic
  editor the demo would use anyway. It does not know the task.
- **What the format allows (probe, run before any answer; `--probe --format ik`):**
  - the truth wrist as target with the best elbow word passes 30/30 scene-goal; with "down"
    every time, 22/30 (head and hip need "out" / "up"). The format does not cap the score.
  - Sensible literal answers:
    - head_top with "out" or "up": 4/4 (with "down", 0/4);
    - the other shoulder: 4/4;
    - the neighbour's shoulder, "down": 5/5;
    - the person's head or the object as target (pointing): 4/5 and 4/4;
    - 2 m out to that side: 4/4;
    - hip: the hip joint itself, 0/4 (it is inside the pelvis, as in the first probe); 10 cm
      outside it, 3/4.

    A model that reads every goal literally and sensibly scores about 25–28/30.
- **Runs (two configurations of the same model, both by the user, same server and weights):**
  1. `qwen_27b_ik`: reasoning off (`--reasoning off`, as in the first run), 600 new tokens.
  2. `qwen_27b_ik_think`: reasoning on (server started without `--reasoning off`), 8192 new
     tokens. Reasoning arrives in `reasoning_content` and is not parsed; only `content` is.
     `finish_reason` and the reasoning length are now logged per answer (`api_meta`), so an
     empty answer can be told apart from a truncated one.
- **Reading (same rule):**
  - per case: right arm, wrist ≤ 0.25 L, elbow ≤ 0.30 L;
  - per configuration: b − c ≥ 4 and exact McNemar p ≤ 0.05 against the same keyword baseline,
    and ≥ 18/30 scene-goal;
  - canonical scenes are descriptive only.

  **The 27B passes r1 if either configuration passes; best of two, stated here.** Two tries
  inflate the chance of a lucky pass slightly; with the baseline at 4/30 and the floor at 18/30,
  this is small. If both fall under 18/30, the local 27B is recorded as **not enough for E4j**,
  and the demo uses an API model for this step. There is no r2.
- **DeepSeek is not re-run** (user's decision): it stays **partial at 17/30** by the rule. Its 7
  empty answers are consistent with a reasoning model running out of the 600-token budget
  before writing content. The user judges it would pass with a larger limit. That is recorded as
  a judgment, not a result.

**E4j r1 amendment (2026-12-08, before any r1 answer):**
- The head line above was corrected: the probe tried only "out" and "up"; with "down", 0/4.
- **Decoding for the reasoning-on run** (`qwen_27b_ik_think`):
  - Qwen3-family model cards warn that greedy decoding loops in thinking mode. A loop would hit
    the token cap and come back as an empty answer, which counts as a failure.
  - So this run uses the cards' thinking-mode setting: `--sampling qwen-thinking`, i.e.
    temperature 0.6, top-p 0.95, top-k 20, min-p 0, seed 0, 8192 tokens.
  - It is a single sample per scene, not deterministic, with no re-draws.
  - The reasoning-off run stays greedy (temperature 0, 600 tokens), as in the first run.
- Each answer's `api_meta` records `finish_reason`, the reasoning length, the sampling and
  `max_tokens`.
- The r1 path (`--run --format ik` on the openai backend) was checked offline with faked server
  replies. A JSON block in `content` with separate reasoning parses. An inline `<think>` block is
  stripped. An empty `content` with `finish_reason=length` is unparsed and logged.

**E4j revision r1 — Qwen3.8-27B result (2026-12-08): not enough for E4j** (pre-registered rule;
both runs by the user; `runs/e4j/answers_qwen_27b_ik{,_think}.jsonl`). The raw answers were
read, and the arms drawn on the renders, before recording:
`runs/e4j/overlay_qwen_27b_ik{,_think}.png` (green = rendered truth, red = IK arm, magenta =
the model's target). All 80 prompts match the committed r1 prompt (hashes).

| run | scene-goal (of 30) | b | c | p | canonical* | unparsed | wrong arm | median wrist err | reading |
|---|---|---|---|---|---|---|---|---|---|
| r1 reasoning off (greedy, 600) | 13/30 | 13 | 0 | 0.0002 | 2/10 | 0 | 0 | 0.217 | partial, under 18 |
| r1 reasoning on (sampled, 8192) | 11/30 | 11 | 0 | 0.001 | 1/10 | 22 | 0 | 0.106 | partial, under 18 |
| first run (joints, for reference) | 11/30 | 11 | 0 | 0.001 | 3/10 | 1 | 0 | 0.285 | partial |

Per type (hip · head · across · reach · point_person · point_object · side_out):
- r1 off: 0/4 · 4/4 · 0/4 · 0/5 · 4/5 · 4/4 · 1/4;
- r1 on: 0/4 · 3/4 · 1/4 · 1/5 · 1/5 · 1/4 · 4/4.

Both configurations are under 18/30, so **by the rule the local 27B is not enough for E4j and
the demo uses an API model (Sonnet passed, 27/30) for this step.** There is no r2.

- **The IK format did what it was meant to:**
  - pointing went from 0/9 to 8/9 (reasoning off), because the model aims the target at the
    person or object and the IK step straightens the arm;
  - head stays 4/4.
- **New failures, reasoning off.** The elbow word is close to a constant: "out" 38/40.
  - `across`: the wrist target is exactly on the other shoulder, but "out" flares the elbow
    (elbow error 0.37–0.64; "down" passes 4/4 in the probe). This was 3/4 in the joints format.
  - `side_out`: the target is about one arm length from the shoulder, not far out, so the arm
    bends (1/4).
  - `hip`: the wrist is again at the hip joint inside the pelvis (0/4).
  - `reach`: 4 of 5 targets are exactly the neighbour's **far** shoulder. It is out of reach, so
    the arm is held straight toward it. See the caveat below.
- **Reasoning on:**
  - 22 answers are empty: 15 hit the 8192-token cap after 20–32 k characters of reasoning, and 7
    are the protocol slip below. Answered: 18, passing 11 of the 15 scene-goal among them.
  - When it answers it is accurate (side_out 4/4, reach 1/1). It runs out of budget on most
    scene-relative goals.
  - **Protocol slip:** e4j_000–006 were generated greedy at 600 tokens (`api_meta`), not with the
    registered settings, apparently a first start without the flags that resume then skipped.
    They count as failures here. Only 3 of the 7 are scene-goal, so even with all 7 passing the
    run would be ≤ 14/30; the reading does not depend on it.
- **Caveat (post hoc, does not change the reading):** the `reach` instruction ("rests their
  hand on p3's shoulder") does not say which shoulder; the scenes use the near one. Crediting
  all 5 reach scenes would put the reasoning-off run at exactly 18/30. So the fail is close and
  partly owed to instruction wording plus a near-constant elbow word, not to scene reading. A
  future E4j-style set should name the near shoulder. Sonnet chose the near shoulder 5/5 with
  the same wording.

## E3r — the full pipeline on renders (rule written before any E3r scene or answer, 2026-12-08)

**Change of plan (the user, 2026-12-08).** E3 moves from real images with a hand-made G' to
**renders, with the full pipeline**. On renders, the source skeleton comes from the renderer
(standing in for the reversed detail flow), so no pose estimator enters. The rendered "after"
image exists as a truth for each scene. E3 on real images is not run now.

**Question.** On held-out renders, does the whole two-stage pipeline beat instruction-only
editors at hold edits?
1. An LLM reads the scene graph and a natural instruction. It finds the person, the arm and the
   object, and places the arm's joints.
2. The plan is turned into R and a layout map in the scene's own 3D.
3. The demo's image model (E1b-zero) draws the edit.

**Scenes** (`bench/e3_gen.py`, run by the user with the E1b training set's assets: pack +
HDRI):
- E1b hold scenes (`e1b_gen.build_scene`: 2–4 people, one target, one of 9 objects in one
  hand, the arm re-posed in about 70% of scenes).
- Seed 20261209, held out from E1b training (20261202) and from E4j (20261208).
- 40 generated; **the first 30 with every E1b check ok plus `order_clear`** are frozen by
  `--freeze` before any answer.
- 10 of the 30 are drawn (seeded) for truth panels.

**Instruction.** The person is named by position in the image ("the second person from the
left"; `order_clear` = heads at least 3% of the width apart), plus the object, the person's own
hand and the arm pose. For example: "The person in the middle holds a small green flag in their
left hand, with the arm raised straight up." **The person is not given** to any arm.

**Arms** (one output per scene, seed fixed):
- **P (pipeline):** Sonnet (passed E4 and E4j; a subagent given the prompt text only, as in E4j)
  gets the graph and returns one JSON block: person, arm, object, elbow, wrist.
  - Graph per person: `image_x` of the head, and joints in that person's own body frame.
  - Format errors leave the source unedited, which counts as a fail.
  - `bench/e3_map.py` loads the saved before-scene, aims the named arm along the given
    directions (lengths kept), and places the named object with E1b's grip.
  - From amodal masks: R = dilate(old arm ∪ new arm ∪ object, 1.5% of the image diagonal), and
    the E1b-zero layout map.
  - Then the E1b-zero inpaint (`runs/e1/settings.json`, frozen 2026-12-01: klein-4B, 4 steps,
    guidance 1.0, strength 1.0), crop window = R's bbox + 10%.
  - Prompt: `e1b_prompt` (from the instruction: "the person's left arm raised straight up, the
    hand gripping the pole of a small green flag, 3D render") + E1b-zero's map sentence.
- **O (oracle plan):** the rendered after arm and the true object, through the same builder,
  inpaint and prompt. P and O differ only in the plan.
- **klein / qwen:** instruction-only editors on the whole image, given the instruction text. This
  is arm T's plain call (`fresh_cases.make_editor`; klein-4B; Qwen-Image-Edit-2511 nf4, the
  model card's settings), seed `case_seed(id, 0)`.
- **truth** (10 panels only): the rendered after image, to calibrate the judging.
- R does not cover cast-shadow changes (E1b's renderer-side R did): this is the same for P and
  O, and the old arm's shadow can stay.

**Gate before any answer: the builder check** (`e3_map.py --truth`, on the user's machine,
pack scenes). The builder, fed the rendered after joints and object, must reproduce the
rendered amodal arm and object masks: IoU ≥ 0.98 on all 30. Otherwise the builder is fixed
first. Cloud smoke (synthetic assets, 3 scenes, 2 ok): IoU 1.000 for arm and object on all 3. A
truth-shaped answer through import → builder gives a map identical to O pixel for pixel.

**Early stop.** The user views O on the first 3 cases before the rest run. If all 3 show the
map's flat colours pasted, the run stops and is read as "the map is taken as paint on renders"
(image side; the pipeline is not judged).

*Early-stop result (2026-12-08):* the user viewed O on e3_002–004. One of three (e3_002, the flag) keeps
some of the map's blue arm colour around the hand; e3_003 (book) and e3_004 (microphone) look right.
That is not all 3, so the run continues unchanged. That case is judged like any other (`residue` exists for it).

**Judging.** One blind sitting, judged by the user: 4 arms × 30 + truth × 10 = **130 panels**.
- Each panel shows source | output and the instruction, with no person marked. Arms and scenes
  are shuffled (seed 20261209).
- Verdicts, first that applies: no_object > wrong_owner > **wrong_pose** > anatomy > residue >
  identity > off_target > degraded > clean. `wrong_pose` (new) = not the person's named hand,
  or an arm pose clearly unlike the instruction's. A different but fitting pose is not
  wrong_pose: the rendered pose is one of many right ones.
- Limb labels as in arm T.
- **Edit-right** = clean / off_target / degraded **and** limb not added / shared.

**Reading** (`e3_editor.py --score`; b / c = paired edit-right, exact McNemar):

| result | reading |
|---|---|
| O edit-right < 15/30 | **image side is the bottleneck on renders**; the pipeline is not judged (P vs editors reported only) |
| P beats **both** klein and qwen (each b − c ≥ 4, p ≤ 0.05) | **PASS: the full pipeline beats instruction-only editors on renders**. Reported with it: P ≥ O − 3 → "the LLM stage costs little", else the number of cases it costs |
| else, O beats both | **LLM planning is the bottleneck** |
| otherwise | **FAIL**: structure, even an oracle plan, does not beat instruction-only editors on these renders |

- Truth edit-right < 8/10 is reported as "judging strict" with the reading.
- Reported only: Sonnet's plan against the truth (person, arm, object, joint error;
  `--plan-report`), verdict counts per arm, and repose vs no-repose.
- One run per arm; no prompt changes after the first answer.

**E3r amendment (2026-12-08, before any scene or answer).**
- **`heads_in_frame`** is added to `ok` (generator `e3r-2026-12-08b`): every person's head and
  head top must be in front of the camera and inside the image, 2% of the width from the side
  edges. The position phrase must be resolvable by the editors and the judge from the image,
  not only by the LLM from the graph. Cloud smoke, 15 synthetic scenes: 9 ok. `heads_in_frame`
  rejected 3 (one viewed: a third person cut off at the left edge, so "the person on the right"
  was ambiguous); grip and object visibility rejected 3. So **60 scenes are generated**, still
  the first 30 ok, frozen.
- **An empty R** (the planned arm and object outside the image) leaves the source unedited,
  like an unparsed plan; it is a P failure, logged, and does not stop the run.
- **The answering subagents never see the truth.** `scene.json` holds the target and the
  after joints. Each Sonnet subagent gets the prompt text inline, not a path, and its tool-use
  count is checked; any file read voids that answer, which is re-asked in a fresh subagent.

**E3r plans and early stop (2026-12-08).** Sonnet answers: three subagents, 10 prompts each,
prompt text inline, 0 tool uses each (no answer voided). 30/30 parsed; person, arm and object
right on 30/30 (the image-position phrase read correctly every time); median wrist distance to the
rendered arm 0.30 L (descriptive). `runs/e3/answers_sonnet.jsonl`. Early stop: see above (1 of 3
O outputs keeps some map colour; the run continues).

**E3r amendment 2 — arm PL, the E1b-trained LoRA (2026-12-09, the user; before any PL image).**
- **Arm PL** = P's map through E1b trained arm C, unchanged: `FLUX.2-klein-base-4B` + the
  **final** 3,000-step LoRA (the top-level weights of the training `--out` dir, not a `ckpt_*`),
  28 steps, guidance 4.0, seed 0; the same `R_sonnet` / `map_sonnet`, crop window,
  `e1b_prompt + MAP_SUFFIX` and no-edit rule as P. The LoRA's file hash is logged per output.
- **The main reading stays on P, unchanged.** PL is a secondary test: PL vs P paired on
  edit-right, b − c ≥ 4 and McNemar p ≤ 0.05 → "the LoRA helps the pipeline on renders";
  otherwise no LoRA claim. PL vs klein and PL vs qwen are reported, not a PASS route. If PL beats
  both editors (same rule) while P does not, the label is fixed now: **"passes only with the
  in-domain LoRA, not the headline result"**.
- **In-domain caveat.** The LoRA was trained on renders from the same generator family and the
  same assets (asset version v2: MPFB system assets + Poly Haven HDRIs, procedural props); E3r
  scenes are pack + HDRI too. Scenes are disjoint (E1b seed 20261202, validation `--start
  100000`; E3r seed 20261209, rng = Random(seed·1,000,003 + n)), but props, clothes and
  backgrounds are shared. E1b trained failed on photos mostly through render-look objects
  (`degraded`); on render sources those may simply fit in. So a PL win here **does not reopen the
  E1b-trained KILL on photos**.
- **Sitting:** one blind sitting of **5 arms × 30 + truth × 10 = 160 panels** (panels were not yet
  built; PL is shuffled in with the others). No PL output is viewed before the sitting.

**E3r — result (2026-12-09).** One blind sitting of 160 panels (5 arms × 30 + truth × 10,
shuffled). Claude's first pass (four blind subagents, each opened only its 40 panel images, 40
tool uses each; `key.json` not opened), then the user checked: 10 panels changed (verdicts
clean ↔ degraded / off_target and notes: "arm too long", "fingers cut into the candle", "candle
floating above the palm" …), none moving a panel in or out of edit-right. Scored with
`python bench/e3_editor.py --score`:

| arm | edit-right | verdicts |
|---|---|---|
| P  Sonnet plan + E1b-zero | 7/30 | residue 18, clean 5, wrong_owner 2, anatomy 2, off_target 2, wrong_pose 1 |
| O  oracle plan + E1b-zero | 7/30 | residue 17, clean 5, wrong_owner 3, degraded 2, anatomy 2, wrong_pose 1 |
| klein plain | 13/30 | off_target 10, wrong_owner 10, wrong_pose 6, clean 3, identity 1 |
| qwen plain | 11/30 | wrong_owner 9, wrong_pose 8, clean 7, off_target 3, identity 1, degraded 1, residue 1 |
| **PL** Sonnet plan + E1b LoRA | **21/30** | clean 11, degraded 10, no_object 3, wrong_owner 2, residue 2, wrong_pose 1, anatomy 1 |
| truth (rendered after) | 7/10 | |

Paired: P vs klein b = 4, c = 10; P vs qwen 3 / 7; O vs klein 2 / 8; O vs qwen 5 / 9; P vs O 6 / 6.
**PL vs P b = 15, c = 1, p = 0.0005**; PL vs klein 13 / 5, p = 0.096; PL vs qwen 12 / 2, p = 0.013.

**Reading (rule above): image side is the bottleneck on renders** — the oracle plan through
E1b-zero is edit-right on 7/30 (< 15), so the pipeline is not judged. Note fired: judging strict
(truth 7/10). **Secondary (amendment 2): the LoRA helps the pipeline on renders (PL beats P,
15 vs 1).** PL beats qwen but not klein by the rule (p = 0.096), so the pre-registered label
"passes only with the in-domain LoRA" does **not** apply; the in-domain caveat stands either way.

What the failures are (descriptive):
- **E1b-zero pastes the map on renders.** 35 of P's and O's 60 panels are `residue`, and 33 of
  those notes name flat map colours (flat blue arm, red patch at the object, grey halo); the
  other two are a ghost of the old arm and a grey patch. On photos (E1b-zero, arm A) map paint was
  8 of 12 failures; on renders it is the dominant failure. The LoRA removes it (PL residue 2/30).
- **The plan costs nothing through E1b-zero:** P = O = 7/30, P vs O 6 / 6. Both are swamped by map paint,
  so this says nothing about the plan's cost under the LoRA (there is no oracle+LoRA arm). Sonnet picked the right person,
  arm and object in 30/30.
- **Plain editors fail on targeting, not drawing:** klein and qwen are wrong_owner / wrong_pose on
  16 and 17 of 30 (the position phrase or the named hand missed); klein also changes other people
  (off_target 10).
- **PL's remaining cost is look, not structure:** 10 of its 21 edit-right are `degraded` (prop
  shape, grip, arm length), as on photos; but on render sources they read as fitting the scene.

Truth panels that failed (viewed): e3_039: the render itself hides the mug behind the
neighbour's head, with the arm crossing her. It is a generator case the checks passed and was
judged `no_object`. e3_049: the procedural umbrella's flat, untextured canopy was called
`residue`; the rule "flat colour = residue" also catches render props. e3_017: tagged
`anatomy / added` because of a hand at the hip, which is the person's other hand. That is a rater
error.

**The same two errors, checked in every arm, after the key was opened (sensitivity only; the
ledger is not changed).** The same misreads appear in exactly two non-truth panels, both PL,
both viewed:
- e3_017 PL, panel 0151: the same "hand at hip" note as its truth panel. The raised arm is the
  left; the right hand is at the hip as in the source. Called `anatomy / added`.
- e3_012 PL, panel 0061: a smooth black render-look canopy, not map colour. Called `residue`.
- Not counted: e3_031 PL, panel 0076. Its flat lavender-blue disc for a "grey" umbrella may be
  the map's blue, so it stays.

Counting those two as edit-right gives PL 23/30:
- vs P: 17 / 1;
- vs klein: **13 / 3, p = 0.021**;
- vs qwen: 14 / 2, p = 0.004.

With them, PL would beat both editors while P does not. That would trigger the pre-registered
label **"passes only with the in-domain LoRA, not the headline result"**. As scored, PL vs klein
is p = 0.096 and the label does not apply. **The scored result stands.** The label depends on
these two judgements. **The user re-checked both after unblinding (2026-12-09) and agrees they are
misreads.** So the corrected reading is that PL beats both editors while P does not: **PL passes only
with the in-domain LoRA, not the headline result.** This is an unblinded correction, recorded next to
the scored result rather than in place of it; `ledger.json` is unchanged, and `--score` still prints
p = 0.096. Truth
would be 9/10 under the same corrections. No other arm has these two misreads (searched by note
and by key), and O's `residue` notes all name map colours, so the main reading does not move:
O would need 8 more. At 9/10, truth would also clear the judging-strict note (< 8/10).

Setup check (`runs/e3/generate.jsonl`, parsed):
- 30 records per arm, no duplicates, no no-edit records.
- P and O: frozen klein-4B, 4 steps, guidance 1.0.
- PL: base-4B snapshot `a3b4f48…`, 28 steps, guidance 4.0, LoRA `/data/lora/e1b` (top-level,
  final), one hash `fa7c9bcb0ac5` for all 30.
- klein / qwen: `editor` klein / qwen.
Not from the jsonl, which logs only `editor: qwen`; this comes from the user's session messages:
- Qwen ran in the user's container from the saved NF4 folder (`transformer/` = block0 re-quantised,
  `text_encoder/` NF4). `bitsandbytes` was installed by hand first, and loading crashed once with a
  CUDA driver error and "too many open files". The user then loaded it after running both
  `ulimit -n 65536` and `export HF_ENABLE_PARALLEL_LOADING=false` in the shell (in `/workspace`),
  so which of the two was needed is not known. Versions (user, 2026-12-09): transformers 5.16.1,
  diffusers 0.40.0, bitsandbytes 0.50.2, torch 2.6.0+cu124.

Caveats: one rater pair (Claude first pass + the user's check), one seed, renders only; PL is
in-domain for the LoRA (same generator and assets) and does not reopen the E1b-trained KILL on
photos. There is no oracle + LoRA arm, so PL's 21/30 is not split into plan and image cost
(P = O through E1b-zero, where both are swamped by map paint, says nothing about the plan's cost under the LoRA).

### E3r amendment 3 — arm OL, oracle map + LoRA (rule written 2026-12-09, after sitting 1, before any OL image)

**Question.** How much does Sonnet's plan cost when the LoRA does the inpainting? In sitting 1, P = O
says nothing about that, because E1b-zero buries both arms in map paint.

**Arm OL.** O's R and map (the rendered after arm through the builder), run through exactly PL's
setup: base-4B, final E1b LoRA (sha must be `fa7c9bcb0ac5`), 28 steps, guidance 4.0, same prompt. OL
differs from PL only in the map. `--generate --arm OL` refuses to run unless every setting except the LoRA path
(repo, steps, guidance, LoRA sha, …) matches the logged PL record.

**Sitting 2 (separate, 70 panels).**
- OL 30 + PL 30, re-panelled with new ids and a new order (seed + 1), + the same 10 truth panels.
- OL and PL both carry the LoRA look, so the rater cannot tell them apart. That is why PL is judged
  again here instead of reusing its sitting-1 verdicts.
- Same rubric and edit-right definition. Claude does a blind first pass, then the user checks it.
- First-pass rubric (written before any sitting-2 tag): the same as sitting 1, plus the two lessons
  from the user's check. (1) A hand at the hip or by the side is usually the other, unedited hand:
  count arms per shoulder, against the source. (2) Smooth, evenly coloured render props are not map
  paint. This applies to OL and PL alike. It may move PL away from its sitting-1 calls (0151 and
  0061 type), which the re-rate check counts.
- Panel ids are `s2_0000`…, so they never collide with sitting 1's `panel_…`.
- Caveat: the user has seen the PL panels and the 10 truth panels (including the three failures) in sitting 1.

**Rule (`reading_ol`; b = OL right & PL wrong, c = the reverse; both from sitting 2).**
- OL beats PL (b − c ≥ 4 and McNemar p ≤ 0.05) → **the plan costs OL − PL cases under the LoRA:
  planning is a bottleneck**. Next: look at the cases where OL is right and PL wrong, and name the
  plan error in each.
- Else, if PL ≥ OL − 3 → **the plan costs little under the LoRA**. The remaining failures are on
  the image side, so there is no further plan work on renders.
- Else → **inconclusive**. Report the gap, and run no further diagnostics on it.

**Notes.**
- Truth < 8/10 → judging strict.
- If PL's sitting-2 calls agree with sitting 1 on fewer than 24/30, or PL's edit-right moves by more
  than 3 → re-rating unstable. The note is printed, and the rule's verdict is reported with it.
- OL vs klein / qwen crosses sittings, so it is reported only. Nothing about the editors is ruled
  on in sitting 2.
- Sitting 1 stays as scored. The PL re-rate check compares against the sitting-1 ledger as scored,
  which still has 0151 and 0061 wrong. If sitting 2 calls those two right, that accounts for 2
  disagreements on its own.

**Commands.**
```
python bench/e3_editor.py --generate --arm OL --lora /data/lora/e1b --repo-base /data/hf/hub/models--black-forest-labs--FLUX.2-klein-base-4B/snapshots/a3b4f4849157f664bdbc776fd7453c2783562f4d
python bench/e3_editor.py --panels --sitting 2
python bench/e3_editor.py --review-page --sitting 2     # after Claude's blind first pass
python bench/e3_editor.py --score --sitting 2
```

### E3r amendment 3 — result (2026-12-09)

Sitting 2: Claude did the blind first pass (four taggers, each allowed to read only its own panel
PNGs). The user then checked every panel and changed 12 calls; each changed call is marked `user:`
in `runs/e3/blind2/ledger.json`. Below is the `--score --sitting 2` output on the checked ledger.

| arm | edit-right | verdicts |
|---|---|---|
| OL (oracle map + LoRA) | **27/30** | clean 13, degraded 14, wrong_owner 1, no_object 1, wrong_pose 1 |
| PL (Sonnet map + LoRA), re-rated | **25/30** | clean 14, degraded 11, anatomy 1, residue 1, identity 1, no_object 1, wrong_owner 1 |
| truth | 8/10 (sitting 1: 7) | |

- **OL vs PL:** b = 4, c = 2, p = 0.69.
- **READING (rule fixed before any OL image): the plan costs little under the LoRA.** PL ≥ OL − 3,
  and OL does not beat PL.
- **Note fired: re-rating unstable.** PL's call agrees with sitting 1 on 24/30, which meets the
  floor. But its edit-right count moved from 21 to 25, more than the 3 allowed. The 6 PL calls that
  changed (sitting 1 → sitting 2):
  - e3_017: anatomy → clean (the 0151 misread the user confirmed);
  - e3_003: wrong_pose → degraded;
  - e3_031: residue → degraded;
  - e3_046: no_object → degraded;
  - e3_050: no_object → degraded;
  - e3_029: clean → identity (a misread; see below).

  Apart from e3_017, the changes are mostly the no_object / wrong_pose / residue ↔ degraded line
  moving between sittings. No cause is assigned. e3_012 (the 0061 misread) did not change: it is
  `residue` again.
- **No judging-strict note:** truth is 8/10.
- **OL vs the plain editors** (across sittings, reported only): vs klein 14 / 0, vs qwen 17 / 1.

**Disagreements, viewed after unblinding (sensitivity only; the ledger is unchanged).** All 6 cases
where OL and PL differ were listed. Three of them, all OL-right / PL-wrong, look like rater
inconsistency rather than a difference between the arms:
- **e3_012.** PL (s2_0025) is the same image the user agreed, in sitting 1 (panel 0061), is a
  smooth render-look canopy, not map paint. Here it is `residue` again ("halo outline, flat disc").
  OL (s2_0051) is the same kind of smooth black canopy with a faint halo and was called `degraded`.
  Viewed side by side, PL's canopy is if anything the better one (ribs and shaft visible).
- **e3_039.** OL (s2_0012) and PL (s2_0004) are almost the same picture: the blue-shirt arm crosses
  to the neighbour's face with the mug. This is the bad-render case from sitting 1. The user changed
  OL to `degraded / moved` but left PL at `wrong_owner / shared`.
- **e3_029.** PL (s2_0045) and the truth panel (s2_0034) were both called `identity` ("head turned
  to profile"). Cropped side by side, the head is the same three-quarter pose as in the source, in
  PL, OL and truth alike. It is a misread; OL's panel (s2_0058) was called clean.

If all three are made consistent with the OL calls, OL is 27 and PL is 28 (b = 1, c = 2), and
truth is 9/10. If e3_039 goes the other way (both wrong), OL is 26 and PL is 27. Of the four
OL-right / PL-wrong cases, only e3_034 (a tiny white blob instead of a candle) may be a real
difference between the plans. **Every inconsistency favours PL, so the reading stands under any
correction: the plan costs little under the LoRA.**

**The user re-checked all three after unblinding (2026-12-09) and agrees they are misreads**
(e3_039 as edit-right for both arms, as with OL). These are unblinded corrections, kept next to
the scored result; `ledger.json` is unchanged. With them, and with the two sitting-1 corrections:
- OL 27/30, PL 28/30, OL vs PL 1 / 2 (p = 1.0); truth 9/10.
- The reading is the same: the plan costs little under the LoRA.
- The re-rating note still fires: PL is 23 in sitting 1 and 28 in sitting 2, with the same call
  on 25/30. So the two sittings set the degraded line differently. That is why the OL vs PL
  comparison is made within sitting 2 only.
- The cases where OL and PL still differ are e3_026, e3_034 and e3_038. That is too few to name
  a plan error pattern.

**Setup check:**
- The 30 `*_OL.png` were pushed. Each differs from both its PL and its O image (mean absolute pixel
  difference over the full frame: vs PL min 0.16, mean 1.14; vs O mean 1.47, out of 255; the edit is local).
- `runs/e3/generate.jsonl` (pushed later, parsed):
  - 30 OL records, one per case, none with no_edit.
  - Every OL settings dict equals PL's exactly, the LoRA path included: base-4B snapshot
    `a3b4f48…`, 28 steps, guidance 4.0, LoRA sha `fa7c9bcb0ac5`.
  - Map `O` throughout; window and prompt are identical to arm O's for every case.
  - The script sha is `8224e6d4223b`, the committed `bench/e3_editor.py` of `93de9dd` (with the
    full-settings guard).

**What E3r says, with both sittings:**
- On renders, the image model is what decides the result. Through E1b-zero both plans fail on map
  paint (7/30).
- Through the E1b LoRA, the Sonnet plan comes within 2 of the oracle plan (25 vs 27; level or
  ahead once the three inconsistencies are fixed).
- Against the plain editors, the only within-sitting comparison is PL vs klein in sitting 1: p =
  0.096 as scored, and p = 0.021 with the unblinded corrections. OL vs klein (14 / 0) crosses
  sittings, and sitting 2 rated PL 4 higher than sitting 1, so that gap is probably inflated. It is
  not used as evidence.
- The plan side (Sonnet + builder) is not the bottleneck on renders.

**Review files.** These are the blind sheets as classified, in `runs/e1/e1x/sheets/`; the arm is hidden. `runs/e1/e1x/review.jsonl` holds case, label, cause and note, and has no arm. Edit `primary`/`secondary` there. `runs/e1/e1x/key.json` is the label→arm key; don't open it until the review is done.

**Caveats:**
- In-domain: the LoRA was trained on renders from the same generator and assets. This does not
  reopen the photo KILL.
- One seed; one rater pair.
- The user had seen the PL and truth panels in sitting 1.
- Many of the LoRA's right edits are `degraded` (14 of OL's 27, 11 of PL's 25): flat, untextured
  props, mostly purple or blue umbrella canopies, cut off by the frame.

## E3g — the full part graph as the planner's input (rule written 2026-12-10, before any graph prompt was answered)

**Question (the user, 2026-12-10).** The E3r planner saw only joints: per person, 14 body-frame
joints, the arm bone lengths and the head's `image_x`. Does Sonnet plan as well when it gets the
renderer's full part graph instead?

**Limit, stated up front.** On these 30 cases, joints-only Sonnet is already right on person, arm
and object 30/30, and through the LoRA its plan matches the oracle (E3r amendment 3). So E3g can
show at most that the graph does not hurt. A test where the graph could help needs cases where
joints alone are not enough, such as occluded arms, a hand already holding something, or a sleeve
that must move. Those would be a separate, harder set.

**Input (arm G; code: `bench/e3_graph.py`, `e3_editor.py --graph`).**
- The BEFORE scene's part graph (`e0_render.graph`, from a fresh ID render of each saved
  `scene.blend`, new object hidden) gives:
  - every body part and garment piece per person, as name, kind, and visible / amodal pixel counts;
  - edges: `part_of` (body chain), `attached_to` (garment piece → body part), `occludes` (across
    people, ≥ 50 px).
- Joints: all 18 per person, each with its body-frame 3D position (as before), its 2D image
  position, and a visibility flag (does the ID map show that person at the point?).
  `image_x` is dropped; the 2D joint positions replace it. Knees and ankles are new.
- No-leak rules:
  - instances are renamed `char_N → pN`, the same ids as the joints prompt;
  - palette colours are dropped;
  - `part_of person` edges are folded into each person's part list (lossless);
  - the prompt is asserted free of `char_`, `obj_`, `joints_after`, `target`, `after`.
- Output: exactly the joints arm's block, so `parse_answer`, `plan_score` and `e3_map.py` run
  unchanged. Only the input differs.

**Protocol.** As E3r, except for one change (made before any answer, because the graph prompts are
9–20k characters, median 13.6k, against 2.8k for joints, too long to paste inline):
- Six Sonnet subagents, 5 cases each.
- Each reads its own 5 prompt files, plus `SYSTEM.txt`, from a scratch folder that holds only the
  dumped prompts (`--dump-prompts --graph`; no scene, key or answer files).
- After each run, the file paths it opened are pulled from its transcript. Any path outside its own
  files voids that batch, which is re-asked in a fresh subagent.
Answers go to `runs/e3/answers_sonnet_graph.jsonl`; `--plan-report --tag sonnet_graph`.

**Rule (paired with the joints answers, `answers_sonnet.jsonl`).**
- **PASS (the graph does not hurt):** person, arm and object right on ≥ 29/30, and the median
  wrist error vs the rendered arm ≤ 0.30 + 0.10 = **0.40 L**. → The graph becomes the planner's
  input. No images are generated: the image step cannot tell apart plans that already match the
  oracle.
- **FAIL:** either condition missed → report it and keep the joints prompt. Look at the
  wrong cases before saying why.
- **Images only if plans differ materially:** if ≥ 5 of 30 cases change person, arm or object, or
  move the wrist by > 0.5 L relative to the joints plan, those cases' maps are built and run
  through the LoRA (PL settings) and judged blind against the PL panels. That is a separate,
  pre-registered step if it comes up.
- Reported, not ruled: prompt length; wrist and elbow error per case; how many answers mention
  parts or edges in any reasoning text.

## E3g — result (2026-12-10)

**FAIL by the rule: person, arm and object right on 28/30 (bar ≥ 29; `plan_score` checks the arm's side letter, which is right in all 30, but on the wrong person in 2).** Median wrist error 0.303 L
(bar ≤ 0.40; joints prompt 0.301). The joints prompt stays the planner's input.

| | person | arm side | object | median wrist err |
|---|---|---|---|---|
| joints (`sonnet`) | 30/30 | 30/30 | 30/30 | 0.301 L |
| graph (`sonnet_graph`) | 28/30 | 30/30 (on the wrong person in 2) | 30/30 | 0.303 L |

**The two misses, checked before explaining them.** Both are wrong picks of *which person*, from a
left/right ordering phrase. The prompt's ids and pixel positions were correct: they were checked
against the scene's `image_x`, so the misses are not a mapping bug.

| case | instruction phrase | target | graph answer |
|---|---|---|---|
| e3_004 | "the person on the right" | p2, rightmost (pelvis x ≈ 400) | p1, the leftmost (x ≈ 109) |
| e3_005 | "the second person from the right" | p2 (x ≈ 392) | p3, third from the right (x ≈ 294) |

- In both cases the graph answer picks the target's arm side and object, as written in the
  instruction.
- Both source renders were viewed. Neither phrase is ambiguous in the picture:
  - e3_004: the target is the woman in grey leggings, the rightmost of three, with no one to her right.
  - e3_005: the target is the woman in the striped top and skirt, second of four from the right.
- **Hypothesis, not settled.** The joints prompt gives each person one `image_x` number. The graph
  prompt drops it by design, so image order must be read from 18 per-joint pixel positions inside a
  9–20k character prompt.
  - This fits e3_005, an off-by-one miss, more naturally than e3_004, a full left/right reversal.
  - The reversal may instead be a confusion between image x and the body frame's x (the person's
    own left).
  - The subagents' visible reasoning is a one-line summary and does not say which.
- Unknown: whether the cause is the missing summary, the prompt's length, or a frame confusion. The rule does not
  allow a graph + `image_x` re-run to change this verdict; such a re-run would be a new, separately
  registered arm.

**Images clause: not triggered.**
- Relative to the joints plan, 2/30 cases change person, arm or object (e3_004 and e3_005).
- No case moves the wrist by more than 0.5 L. The largest moves are e3_028 at 0.32 L, e3_003 at
  0.30, e3_027 at 0.28 and e3_030 at 0.25; the rest are ≤ 0.19.
- 2 is below the bar of 5, so no images are generated.

**Reported, not ruled.**
- Prompt length: 9.2k / 13.6k / 19.6k characters (min / median / max), against 2.8k for joints.
- "Mentions parts or edges": 0/30, counted from the transcripts. Each subagent left one short
  thinking summary (137–305 characters), and none names a part, garment, occlusion or edge. No answer
  has text outside its JSON block.
- Per-case wrist and elbow error: `--plan-report --tag sonnet_graph`. Where the person is right, the
  errors are close to the joints arm's, with no systematic gain: e3_003 0.46 → 0.22, e3_030
  0.03 → 0.23.

**Protocol check.**
- Six subagents. Each opened only `SYSTEM.txt` and its own 5 prompt files; the paths were pulled
  from each transcript, with no outside path.
- Answers were extracted from the transcripts by script, not retyped.
- Serving model: `claude-sonnet-5-5` in all six transcripts; no fallback.
- `answers_sonnet_graph.jsonl`: 30 records, `input: graph`, `prompt_sha` of the graph prompt.

**Reading.** On cases that joints alone already solve, the full graph adds nothing measurable. It
costs 2 person-resolution errors, because image order is no longer given directly. The up-front
limit stands: this set cannot show the graph helping. That needs harder cases, such as occluded
arms, an occupied hand, or a sleeve that must move. If such a set is built, its graph arm should
keep a per-person `image_x`.

## E3q — does cutting source ↔ map attention reduce map paint? (rule written 2026-12-11, before any E3q image)

**Question (the user, 2026-12-10/11).** Inside Klein, the source and the map read each other at every
layer (the circled block in `docs/figures/ref_token_marking.svg`). Is that why the map is painted
into the output? If so, cutting that path should reduce `residue`.

**What the code does now (diffusers 0.40.0; 0.43.0 is the same in these files).**
- `Flux2KleinInpaintPipeline` builds one image sequence `[output | source | map]` after the text.
  All three share the H/W grid; only RoPE T differs (0 / 10 / 20).
- The processors get no mask: every token reads every token.
- Outside R, no pixel can change. The latents are reset to the noised source every step, and
  `composite_exact` pastes the source back. So this test is only about what happens inside R.

**Arms.** All use the oracle map and R, with arm O's exact settings (E1b-zero, `runs/e1/settings.json`:
klein-4B, 4 steps, guidance 1.0, seed 0), window and prompt. The script refuses to run if they
differ from arm O's logged settings.

| arm | attention (`bench/e3q_attn.py`) | judged |
|---|---|---|
| F | `open`: the wrapper passes an all-True mask (same masked kernel as Q / Q2) | yes |
| Q | `cut`: source rows cannot read map keys and map rows cannot read source keys | yes |
| Q2 | `iso`: each reference reads only its own tokens (the KV processor's pattern, per reference) | yes |
| Os | stock processors, no mask (a re-run of arm O) | no: reproduction check |

- F, not stock, is the baseline: passing any mask moves SDPA off the flash kernel, so stock vs Q
  would mix the cut with a kernel change.
- **Q's stated limit.** Q blocks only the direct path. Map content still reaches the source in two
  hops (the source reads output and text tokens, which read the map). Q2 closes every path into the
  source, but it is a bigger departure from how the model was trained: its references also stop
  reading text and output.
- **CPU self-test** (`python bench/e3q_attn.py --self-test`, tiny random `Flux2Transformer2DModel`,
  passes on 0.40.0 and 0.43.0) checks:
  - the open wrapper equals stock;
  - in Q and Q2, changing the map leaves the source unchanged after block 0, and the reverse;
  - in Q, map content still reaches the source by the end of the pass (the stated limit);
  - in Q2, it never does;
  - stock leaks in block 0;
  - the mask is right for two text lengths.
- `install` refuses any other diffusers version, any non-native attention backend, and
  non-stock processors.

**Judging.**
- Sitting 3 holds F, Q and Q2 (30 each) plus the 10 truth panels, 100 in all, shuffled with seed
  +2, ids `s3_NNNN`.
- Rubric as E3r: Claude makes the blind first pass, then the user checks it.
- Dropping Q2 is allowed before generation (70 panels); the rule then reads Q alone.

**Automatic residue measure: tried, not used.**
- Two pixel measures were scored against sitting 1's judged O and P panels before the run:
  palette colours, and flat changed pixels that lean blue, red or grey. Their AUC was only 0.61–0.75.
- A render truth image scored up to 0.58: the render props are flat-coloured too.
- So `residue` stays a blind-judged verdict only.

**Rule** (`reading_q`, self-tested). For each cut arm X in (Q, Q2), paired with F:
- **broken** if F beats X on edit-right (b − c ≥ 4 and McNemar p ≤ 0.05), or if X's
  `no_object` + `degraded` count is ≥ 6 above F's;
- else **less paint** if F beats X on residue: b = F residue and X not, c = X residue and F not,
  with b − c ≥ 4 and p ≤ 0.05;
- else **no drop**.

What the arm labels mean:
- **PASS:** at least one arm reduces paint. The source-map block contributes to the mixing in
  zero-shot Klein. Which arm passed sets the next step: Q means the direct path is enough; Q2 only
  means the indirect paths matter too.
- **KILL:** every judged cut arm is "no drop". The paint is not shown to come through the
  source-map block, so it comes from the output reading the map, which only the LoRA has fixed.
  This line ends: no deeper attention diagnostics, no per-layer or per-head sweeps.
- **Inconclusive:** otherwise, i.e. a broken arm and no pass. A broken arm says nothing about
  the block.

**Notes (reported only).**
- Judging strict if the truth panels score below 8/10.
- "Little room" if F has under 10/30 residue.
- `--reproduce` (pixel diffs): stored O vs Os (is the run reproducible?) and Os vs F (the kernel
  effect).

**Power, stated up front.** Arm O had residue on 17/30 in sitting 1. With 30 pairs, only a large
drop clears the bar: for example b = 6, c = 0 (p = 0.031) or b = 8, c = 1 (p = 0.039); b = 7,
c = 1 does not (p = 0.070). A no-drop is therefore "no large effect", not "no effect".

**Scope.**
- Zero-shot Klein, renders, the map as the reference.
- It says nothing about the LoRA (trained with the block open), identity references such as the
  Tokai Teio test, gpt-image (whose architecture is not public), or Qwen (whose references are
  also timestep-0 and named in the prompt).

**E3q amendments 1–2 (2026-12-11, still before any E3q image; from the final review).**
- **1. Paint is judged on its own.** Verdicts are "first that applies", and `no_object`,
  `wrong_owner`, `wrong_pose` and `anatomy` rank above `residue`. A cut that turns a painted arm
  into a mangled one would therefore lower `residue` without removing any paint.
  - Sitting 3's ledger has a separate `paint` field (true / false), called on every panel whatever
    the verdict: is map colour (flat blue arm, red patch, grey halo) visible in the output?
  - The rule's residue counts are counts of `paint`, not `verdict == residue`. The verdict count is
    printed beside them.
  - `load_sitting(3)` refuses a panel without a paint call. The self-test covers residue → anatomy
    with the paint still present.
- **2. No KILL without Q2.** Q alone leaves the two-hop path into the source open, so a Q no-drop
  cannot show that the paint comes from the output reading the map.
  - With Q2 dropped, a Q no-drop reads "inconclusive: the two-hop path is still open".
  - KILL needs Q2 judged and no cut arm reducing paint.
- **Smoke first.** Run `--generate --arm F --limit 1` and report the time per image and peak GPU
  memory. The masked kernel at about 12.8k tokens has not run on a GPU yet. The full run then skips
  the case already done.

## E3q — result (2026-12-11; sitting 3 judged: Claude's blind first pass, checked by the user)

**READING: inconclusive.** Q is "no drop" and Q2 is "broken". By the rule, a broken arm says nothing about the
block, so neither PASS nor KILL.

| arm | paint (rule count) | verdict residue | edit-right | no_object + degraded |
|---|---|---|---|---|
| F (open mask) | 19/30 | 18 | 7/30 | 0 + 3 |
| Q (source ↔ map cut) | 15/30 | 14 | 9/30 | 0 + 3 |
| Q2 (each ref reads only itself) | 29/30 | 20 | 0/30 | 4 + 0 |

- **Q vs F.**
  - Paint: b = 4, c = 0, p = 0.125. That is below the bar (b − c ≥ 4 and p ≤ 0.05), so no drop.
  - Edit-right: b = 1, c = 3. Not broken.
- **Q2 vs F.**
  - Broken on edit-right: b = 7, c = 0, p = 0.016.
  - Its paint went the other way: b = 0, c = 10, p = 0.002.
- **Notes.**
  - Truth is edit-right on 8/10, so no "judging strict" note.
  - F paint is 19 (at least 10), so no "little room" note.
  - F matches arm O in sitting 1: residue 18 vs 17, edit-right 7 vs 7. The masked kernel changes every pixel
    (`--reproduce`: Os vs F differ on 30/30, median mean |diff| 0.023), but not the judged picture.
  - O vs Os are identical on 30/30, so the run reproduces.
  - Smoke-step time and memory: not reported.

**Images behind the numbers** (looked at before recording).
- **Q's four paint drops** (e3_014, e3_029, e3_032, e3_039): Q's image is close to F's in pose, object and owner.
  Only F's small patch is gone: a red disc behind the mug, a red block with a halo behind the book, a small blue
  blob, a blue sleeve.
  - In e3_014 and e3_029 the arm is already raised in the source and only the object is placed. Q is clean.
  - e3_032 and e3_039 keep F's other faults: a second floating book, and the arm in the wrong sleeve.
    F was called `residue` there and Q `wrong_pose` / `wrong_owner`. That gap is between verdicts, not between
    images; the `paint` field (which the rule uses) is the only real difference.
  - So the direction favours Q, but it is four small patches, below the pre-registered power. Read it as
    "no large effect of the direct path".
- **Q2's break** (e.g. e3_004, e3_012, e3_034, where F is clean): Q2 draws the arm as a flat map shape (blue/red
  strip, white fill, blue/red blob beside a bare arm), or as no arm at all.
  - Observation only, from an arm the rule discards: isolating the references made the map copy itself into the
    output far more, not less.
  - Q2 also stops the references reading text and output tokens. This cannot be read as "source ↔ map reading
    suppresses copying" or as the reverse.

**Judging.**
- The user changed 11 of the first pass's 100 calls and no paint call. Every change made the verdict worse:
  - four `clean` → `anatomy`: a third arm, the original arm left in place, which the first pass missed;
  - six `clean` → `degraded`: arm too thick, hand not gripping, wrong shadow;
  - one `wrong_owner` → `anatomy`.
- They fall on the same cases in F and Q (e3_025, e3_033, e3_042, e3_013, e3_045), so they favour neither arm.
- First-pass blind spot for future sittings: check for a leftover original arm before calling `clean`.

**Scope, as stated.** Zero-shot Klein, renders, the map as the reference. This neither supports nor refutes the
source ↔ map mixing idea at a large effect size. It says nothing about identity references (the Tokai Teio
case), gpt-image, Qwen or the LoRA. Under the rule the line is not killed. Whether to continue is the user's call;
any follow-up needs its own kill criterion first.

## E3q2 / E3q-n — two follow-ups to E3q (rules written 2026-12-11, before any QT, QE or new-case image)

**Why (the user, 2026-12-11).** E3q was inconclusive. Q (direct cut) dropped paint on 4 cases with no rise
(below the bar), and Q2 broke. Q2 differs from Q in two ways at once: it closes the two-hop path into the
source, and it stops the references reading the text and the output. Two follow-ups, run in this order:
1. **E3q2** (sitting 4): Q2 with the text kept (QT), plus a new arm from the user (QE).
2. **E3q-n** (sitting 5): Q vs F again on 60 new cases, the last test of the direct path.

### E3q2 — arms (sitting 4)

Blocked (query group → key group) cells. t = text, o = output, s = source, m = map. Masks from
`bench/e3q_attn.build_mask`; figure: `docs/figures/e3q_arms.svg`.

| arm | mode | blocked | count | what still reaches the source from the map |
|---|---|---|---|---|
| F | `open` | none | 0 | direct |
| Q (E3q) | `cut` | s→m, m→s | 2 | two hops (via text or output) |
| Q2 (E3q) | `iso` | s→t, s→o, s→m, m→t, m→o, m→s | 6 | nothing |
| **QT** | `isotext` | s→o, s→m, m→o, m→s | 4 | two hops via the text only |
| **QE** | `refs` | s→t, s→o, m→t, m→o | 4 | direct (source ↔ map open) |

- **QT = "Q2 with text first"**: Q2 with the references' text reads given back. If Q2 broke because the
  references lost the prompt, QT should not break.
- **QE = the user's arm**: the source and map queries cannot read text or output. The circled block stays
  open. QE and Q are disjoint and together make Q2 (QE ∪ Q = Q2).
- QT ∪ QE = Q2 too; they share the two references → output cells.
- The output and text queries read everything in every arm. Outside R, pixels are still pasted back.
- Settings, window, prompt and oracle map exactly as arm O / F (the script refuses otherwise).
- F's images are reused, so QT / QE must also match F's logged settings, diffusers and torch versions
  (`check_vs_f`; refused otherwise). E3q-n renders F and Q fresh.

**CPU self-test** (`python bench/e3q_attn.py --self-test`, diffusers 0.43.0, also 0.40.0 code path),
for each mode:
- the exact blocked cells (and QT ∪ QE = Q2, Q ∪ QE = Q2 disjoint);
- after block 0: QT keeps source and map independent; QE does not (they read each other);
- by the end of the pass: map content reaches the source in QT (two hops via the text) and in QE (directly),
  and never in Q2;
- the map still reaches the output in every mode; the open wrapper equals stock; stock leaks in block 0.

### E3q2 — rule (`reading_q2`, self-tested)

**F is re-judged in sitting 4** and the rule uses sitting 4's F calls, so each comparison is within one sitting.
F's images were seen in sitting 3, so blindness here is to the arm only, not to the image. Report only:
F's paint agreement sitting 3 vs 4 (a note if under 24/30).

Per arm X in (QT, QE), paired with F, the first that applies (same bar as E3q: b − c ≥ 4 and McNemar
p ≤ 0.05; paint = the `paint` field):
1. **broken**: F beats X on edit-right, or X's `no_object` + `degraded` is ≥ 6 above F's;
2. **less paint**: F beats X on paint;
3. **more paint**: X beats F on paint (the reverse, same bar);
4. **no change**.

What each outcome means:

| arm | less paint | more paint | broken | no change |
|---|---|---|---|---|
| QT | closing source ↔ map and the references' reads of the output, text kept, reduces paint. Does **not** single out the circled block from the output cells | the shared ref → output cut raises paint, as in Q2 | Q2's break is not only the lost text | text back removes Q2's break and paint rise; paint does not drop |
| QE | paint comes through the references' outside reads (text, output), not the circled block | the outside cut, not the circled block, caused Q2's rise | the outside cut, not the circled block, caused Q2's break | the references' outside reads do not carry paint |

Labels:
- **PASS** if either arm is "less paint".
- **KILL (mask variants)** if neither is "less paint" and at least one is not broken.
- **VOID** if both are broken.
- **Whatever the label, sitting 4 is the last mask variant.** No further attention-mask arm is added after
  it, and no per-layer or per-head sweep. Only E3q-n (registered below) follows.

Notes (report only): judging strict if truth < 8/10; "little room" if F paint < 10/30; F stability as above.

Power: as E3q (30 pairs; e.g. b = 6, c = 0 passes, b = 7, c = 1 does not). The "more paint" test has the
same bar. Q2's rise (c = 10, b = 0) would clear it.

### E3q-n — Q vs F on new cases (sitting 5)

**Why.** Q's 4 drops with no rise are below the bar at 30 pairs. One more look, on new cases only.

**Cases.**
- 100 new renders: `e3_gen.py --out runs/e3/scenes_n --start 60 --n 100`, same seed and assets as before. Ids
  e3_060…e3_159 never overlap the first 60.
- `--freeze --cases cases_n.json` takes the first **60** ok scenes. It refuses if the folder holds any scene
  numbered below 60 (the first 60 renders). If fewer than 60 are ok (36/60 were before), render more with `--start 160`.
- The 6 unused ok scenes from the first 60 are **not** used: they were drawn under the first freeze, and
  mixing folders gains little.
- 10 truth panels, drawn with seed +5. The builder check (`e3_map.py --truth`, IoU ≥ 0.98) gates the run, as
  in E3r.

**Arms.** F and Q only, as in E3q (same settings and wrapper). Sitting 5: 60 + 60 + 10 = 130 panels, ids
`s5_NNNN`, shuffle seed +4.

**Rule** (`reading_qn`, self-tested). Q vs F on the **60 new pairs alone**:
1. **broken**: F beats Q on edit-right, or Q's `no_object` + `degraded` is ≥ 12 above F's (6 per 30, scaled);
2. **PASS**: F beats Q on paint (b − c ≥ 4, p ≤ 0.05). The source ↔ map block contributes to the mixing in
   zero-shot Klein;
3. **KILL**: otherwise. The source ↔ map line ends: no more cases, arms or diagnostics.

- **No pooling with sitting 3.** Adding cases after seeing an inconclusive result and ruling on the total is
  optional stopping. The pooled 90 pairs are printed as a note only.
- A broken Q here is read "inconclusive", and the line still ends (no third look).
- Power, stated up front (simulated, 60 pairs): if Q drops paint on 4/30 cases and never adds it, P(PASS)
  ≈ 0.83. With one reverse case per 30 it is ≈ 0.36; with 3 drops and 1 reverse per 30, ≈ 0.17. A KILL
  is "no effect the size of sitting 3's best case", not "no effect".

### How the two results read together

| E3q2 | E3q-n | reading |
|---|---|---|
| any | KILL | the direct source ↔ map path is not shown to carry paint. The line ends. A QE / QT PASS then points at the references' outside reads, not the circled block |
| KILL | PASS | the direct path carries some paint (a small effect: about 4 drops in 30). Closing more around the references adds nothing that survives. No more mask variants; whether to use the cut anywhere is the user's call |
| PASS (QT) | PASS | the cut reduces paint, and closing the output path with the text kept does too. The circled block contributes |
| PASS (QE) | PASS | both the circled block and the outside reads carry paint |

Neither result says anything about the LoRA, identity references, gpt-image or Qwen (scope as E3q).

### Judging (both sittings)

- Rubric and paint field as sitting 3. Claude makes the blind first pass; the user checks it.
- First-pass check from sitting 3: **look for a leftover original arm (a third arm) before calling
  `clean`.**
- Smoke first: `--generate --arm QT --limit 1`; report time per image and peak GPU memory (still not
  reported for E3q).

### Commands (user's machine)

E3q2:
```
python bench/e3q_attn.py --self-test
python bench/e3_editor.py --self-test
python bench/e3_editor.py --generate --arm QT --limit 1      # smoke: time / memory, look at the image
python bench/e3_editor.py --generate --arm QT
python bench/e3_editor.py --generate --arm QE
python bench/e3_editor.py --panels --sitting 4               # F (stored images), QT, QE + 10 truth = 100
python bench/e3_editor.py --review-page --sitting 4          # after the first pass
python bench/e3_editor.py --score --sitting 4
```
E3q-n (after sitting 4 is scored):
```
python bench/e3_gen.py --out runs/e3/scenes_n --start 60 --n 100 --assets pack --hdri-dir /data/scene
python bench/e3_editor.py --freeze --cases cases_n.json --scenes runs/e3/scenes_n
python bench/e3_map.py --scenes runs/e3/scenes_n --truth     # builder check: IoU >= 0.98 on the 60
python bench/e3_editor.py --generate --arm F --cases cases_n.json
python bench/e3_editor.py --generate --arm Q --cases cases_n.json
python bench/e3_editor.py --panels --sitting 5               # 130 panels
python bench/e3_editor.py --score --sitting 5
```

## E3q2 — result (sitting 4, scored 2026-12-11)

Blind first pass by Claude without opening the key (commit 0b7e418). The user checked it (eeac2e7) and changed
8 of 100 verdicts, all about cleanliness or anatomy (s4_0001, 0012, 0069, 0071, 0072, 0089, 0096, 0097). No
paint call changed. `--score --sitting 4`:

| arm | paint | edit-right | paint vs F (b / c / p) | edit-right F vs arm (b / c / p) | no_object+degraded |
|---|---|---|---|---|---|
| F  | 19/30 | 7/30 | — | — | 3 |
| QT | 27/30 | 2/30 | 1 / 9 / 0.022 | 7 / 2 / 0.18 | 1 |
| QE | 30/30 | 0/30 | 0 / 11 / 0.001 | 7 / 0 / 0.016 | 1 |

Truth edit-right 9/10. F: paint 19/30 in both sittings 3 and 4, same paint call on 30/30. That checks the
judging only: the F images were the same ones, and the judge was blind only to the arm.

**Reading (pre-registered rule): QT = more paint, QE = broken, so KILL (mask variants).** No attention-mask
variant lowers map paint. No further mask arm is tried (sitting 4 was the last one whatever the label).

What it means:
- **QT raises paint even with text access kept** (9 cases gain paint, 1 loses it). So the cut that Q2,
  QT and QE share, the references not reading the output, is enough on its own to raise paint. Q keeps
  those reads and does not raise paint.
- **QE breaks: 0/30 edit-right, 30/30 paint.** It cuts only the references' outside reads (text and
  output) and leaves the source ↔ map block open. Q2's break therefore came from the outside cut, not
  from the circled block.
- The images agree. Of the cases where F has no paint, 11 gain paint in QT and/or QE. Six were looked at
  (e3_003, 004, 012, 013, 025, 027; order F | QT | QE), and all six show flat map colours in QT and/or QE
  where F has none:
  - e3_004: QT has a blue stripe on the raised arm; QE fills the whole arm region.
  - e3_025: QT has blue/red strips along the arm; QE has a red/blue slab and no arm.
  - e3_027: QT has a blue block for the forearm; QE has a blue disc behind the candle.
  The rises are map colours in the output, not judging noise.
- What the data supports (post hoc; the pre-registered reading is only the KILL above):
  - **Paint** comes from cutting the references' reads of the output. Q to QT adds that cut (and keeps
    text), and paint rises from 15 to 27. Q2, QT and QE all share this cut, and all raise paint.
  - **The break** needs text cut as well. QT keeps text, and its edit-right drop (7 → 2, p = .18) is not a
    break under the rule. QE and Q2 also cut text, and both break.
  - Blocking only source ↔ map (Q) changed nothing measurable on 30 cases.
- What follows (joint-reading table, row E3q2 = KILL): E3q-n alone decides the direct path.
  - KILL: the path is not shown to carry paint, and the line ends.
  - PASS: a small effect (about 4 drops in 30), with no more mask variants.

Scope:
- One base model, one seed per case, 30 cases.
- The judge is Claude, and the user checked every call.
- The smoke time per image and the peak GPU memory were still not reported.

## E3q-n — result (sitting 5, scored 2026-12-11)

Claude made a blind first pass without opening the key (7e27e01, 2e03a29). The user checked it (bf7bf95) and changed
35 of 130 panels: 25 verdicts and 16 limbs, mostly toward `degraded`, `anatomy` and limb `added` (an old arm left
in place). The user changed no paint call. Claude made two edits to the user's file: it restored the s5_0057
instruction (a stray typo), and it set s5_0044's limb from NaN to `removed`, reading the user's note "arm
missing". The verdict there is anatomy, so that edit cannot move the score. `--score --sitting 5`
(`runs/e3/blind5/score.txt`):

| arm | paint | edit-right | no_object+degraded |
|---|---|---|---|
| F | 38/60 | 12/60 | 3 |
| Q | 30/60 | 21/60 | 5 |

- Paint F→Q: b = 8, c = 0, p = 0.0078.
- Edit-right F vs Q: b = 0, c = 9, p = 0.004, so Q is not broken. no_object+degraded is 5 vs 3, well below +12.
- Truth edit-right 10/10.

**Reading (pre-registered rule, the 60 new pairs alone): PASS.** Cutting source ↔ map lowers map paint on new
cases in zero-shot Klein. Joint table, row E3q2 = KILL / E3q-n = PASS: the direct path carries some paint, a
small effect (8 drops in 60 here, about 4 per 30). No more mask variants. Whether to use the cut anywhere is
the user's call.

Checks:
- **Judge sensitivity.** Claude's unchecked first pass gives the same reading: paint b = 8, c = 0, p = 0.0078;
  edit-right b = 0, c = 7. Its truth score was 8/10.
- **Margin.** The checked ledger has s5_0089 (Q, e3_102) and s5_0076 (F, e3_169) as residue with paint false.
  Under the rubric, a grey halo or blue patch could count as paint. Flipping both leaves b = 8. Flipping only
  0089 gives b = 7, c = 0, p = 0.016. Either way it passes; b = 5, c = 0 (p = 0.0625) would not.
- **Images.** All 8 paint-discordant pairs were viewed side by side (F | Q). In each, F has flat map colour
  (a blue arm, a red disc, a blue patch at the hip) and Q has none.
- **What the drops are, by Q's verdict.** This is not the same picture as sitting 3, where the four drops were
  "F's image minus a small paint patch". Here only half look like that:
  - clean edit, 4: e3_075, 124, 125, 171;
  - degraded, 1: e3_132;
  - wrong_pose with the arm left at the hip (less was drawn), 1: e3_091;
  - anatomy with the arm missing, 1: e3_089;
  - residue whose paint call is debatable, 1: e3_102.
- **Pooled with sitting 3** (note only, not ruled; adding cases after an inconclusive look is optional
  stopping): paint b = 12, c = 0, p = 0.0005.

Post hoc, not ruled:
- **Q's edit-right is higher (21 vs 12).** The rule only tests whether Q is broken. Of the 9 cases where
  edit-right differs:
  - 5 are the paint drop counted again, since residue is not edit-right;
  - 3 are F leaving the old arm in place (e3_065, 080, 090).
  Sitting 3 leaned the same way (b = 1, c = 3). This is a single pre-registered sample for paint only, so the
  edit-right gain is an observation, not a result.

Scope:
- One base model (Klein, zero-shot), one seed per case, 60 cases from the same generator and assets.
- The judge is Claude, and the user checked every call.
- Still not reported: smoke time per image, peak GPU memory, and the causes of the 44 failed scenes.
- Nothing here says anything about the LoRA, identity references, gpt-image or Qwen.

## E3q2 — paint shape (post hoc, not ruled; 2026-12-11)

The user asked what the paint in the second row of `e3q_arms.svg` (Q2, QT, QE) actually is. The user's reading
was that Q2 and QT look alike and that QE keeps paint in limb shape. Pixel measures from the existing images
(`bench/e3q_paint_shape.py`, CPU, no model run) and all 30 cases viewed as crops (map | truth | F | Q2 | QT | QE)
say otherwise. Figure: `docs/figures/e3q2_paint_shape.png`. Nothing here changes the ruled E3q2 / E3q-n results.

**1. Q2 and QE make nearly the same image; QT is a different family.** Mean |a − b| inside R (0–255):

| pair | factor changed | mean diff | R pixels within 12 |
|---|---|---|---|
| Q2 vs QE | source ↔ map only | 5.9 | 90% |
| F vs Q | source ↔ map only (refs read everything else) | 9.3 | 81% |
| Q2 vs QT | refs read the text only | 54.2 | 19% |
| F vs QT | refs read output + source ↔ map | 34.2 | 34% |

- Q2 is closer to QE than to QT in 30/30 cases. They share the same hallucinations: the text card in e3_003,
  the bearded face in e3_013, the stray lettering in e3_045.
- The masks were checked in `bench/e3q_attn.py`: `refs` leaves source ↔ map open, `iso` cuts it.

**2. Where the paint sits.** Blueness and redness are scored per pixel. Blue paint is measured on the map's arm
(blue objects left out); red paint on the map's object (red/pink/orange objects left out, since a correctly
drawn red object is not paint). Chance is that region's area share. The rendered target scores 0.4% / 0.1% of R.

| arm | blue: mass, cases | blue on map arm (median) vs chance | red: mass, cases | red on map object vs chance |
|---|---|---|---|---|
| F  | 3.4%, 14/27 | 0.47 vs 0.21 | 0.9%, 9/25  | 0.64 vs 0.10 |
| Q2 | 7.7%, 20/27 | 0.24 vs 0.21 | 4.5%, 21/25 | 0.00 vs 0.06 |
| QT | 8.4%, 23/27 | 0.56 vs 0.21 | 1.6%, 9/25  | 0.03 vs 0.10 |
| QE | 7.8%, 21/27 | 0.24 vs 0.21 | 4.5%, 20/25 | 0.00 vs 0.08 |

- **QT** copies the map in place, as F does but more of it: blue paint follows the map's arm shape (above
  chance in 20/23 cases, above Q2 in 16/19), often with the grey R halo (e3_017, 029, 038). Its red is too
  small to judge.
- **Q2 / QE** put blue at chance with respect to the map's arm. Red is common (20–21/25) and almost never on the
  object. The images show the pattern: the model often draws a plausible arm and object, then fills the rest
  of R with flat map-coloured or white slabs that follow no map shape (e3_029, 038, 042, 032). Lighter or
  shifted hues are common (light blue, orange), and hallucinated content appears (text, a new face).

**3. Reading, by single-factor contrast (post hoc):**
- Source ↔ map is a minor channel whether or not the refs read text and output (5.9 and 9.3).
- Whether the references read the **text** decides the kind of paint. With text, it is a layout copy in the
  map's shapes (F, QT). Without it, it is unstructured map colour plus hallucination (Q2, QE). The prompt
  carries the colour legend in every arm (MAP_SUFFIX: "the blue shape is where the person's arm and hand go,
  the red shape is where the object goes …"). One hypothesis is that the text is what gives the map's tokens
  their role. This is untested, and testing it would be a new arm on a closed line.
- Cutting the references' reads of the **output** goes with more paint (F → QT: blue mass 3.4 → 8.4% of R),
  still in layout shape. Attributing F vs QT to the output cut assumes the effects add (Q ≈ F supports
  that the source ↔ map part is small).
- Scope: 30 cases, one seed, crude colour scores (tinted paint is only partly caught).
- The user confirmed they had swapped QT and QE. With the labels corrected, their observation matches the
  measures: QT keeps paint in limb shape, while Q2 and QE give unstructured paint.

## E3t — does the references' text access decide the paint's kind? (rule written 2026-12-11, before any E3t image)

**Override.** After E3q-n the pre-registered reading said "no more mask variants". On 2026-12-11 the user asked
for this test explicitly, after the post hoc paint-shape note above. This section is that override. It allows
the three renders below and nothing else.

**Hypothesis (from the post hoc note, formed on the first 30 cases only).** When the references read the text
directly, map paint is a layout copy in the map's shapes (F, QT). When they cannot, paint is unstructured map
colour (Q2, QE).

**Cases.** The 60 new cases (`cases_n.json`, `scenes_n`). They have been seen only under F and Q (sitting 5),
never under any text cut. The first 30 cases are calibration only and never enter the ruling.

**Arms** (all through `bench/e3q_attn.py`, arm O's settings; each checked against the sitting-5 F records of
exactly these 60 ids, and refused if they differ):
- Q2 (`iso`) and QT (`isotext`): re-rendered on the new cases. **Test A** is the held-out replication.
- **N** (`notext`, new): the references cannot read the text; everything else is open. N + QT's cut = Q2's,
  disjoint. **Test B**, the generalisation, compares it with F (already rendered).
- The text still reaches the references in N through two hops (the output reads the text, the references read
  the output). Only Q2 vs QT is direct-vs-none with the output path closed. So B tests direct text access
  with the output open.
- 180 new images. No map-only or source-only text split.

**Measure (automatic, frozen in `bench/e3q_paint_shape.py --e3t`, commit of this section).**
- Blue layout share per case = (blueness on the map's arm) / (blueness on map arm + map grey). Cases whose
  object is blue are left out.
- An arm "paints" a case when that blue mass is > 0.5% of R.
- Paired, over cases where both arms paint: b = the first arm's share exceeds the second's by > 0.10; c = the
  reverse.
- Validation on the first 30 cases:
  - the rendered target scores 0.4% of R (no paint);
  - QT vs Q2: b=14, c=3, 19 pairs;
  - F vs Q2: b=9, c=1, 13 pairs;
  - the near-null F vs Q: b=1, c=1, 12 pairs.
- The off-layout metric fires on no panel judged paint-free in sittings 3–4 (0/41). Off-layout paint and pixel
  distances are printed as descriptive only: off-layout mass measures amount (QT scores high on it), not kind.

**Rule** (`reading_t`, self-tested). "Beats" = b − c ≥ 4 and exact McNemar p ≤ 0.05.
1. **A, primary: QT vs Q2.**
   - Fewer than 12 pairs: INCONCLUSIVE, and the line ends.
   - QT does not beat Q2: **KILL**. The post hoc finding does not replicate. No more text-access arms; B is not
     read.
2. **B, read only if A passes: F vs N.**
   - N with ≥ 12 more no-edit cases than F (mean |out − source| inside R < 8): B INCONCLUSIVE ("broken without
     paint").
   - Fewer than 12 pairs: B INCONCLUSIVE.
   - F beats N: **B PASS**. Cutting direct text access unshapes the paint even with the output open.
   - Otherwise **B KILL**. With the output open, text that reaches the references through the output is
     enough. Direct access matters only once the output path is cut.
3. **Whatever the result, this is the last text-access test.** No further arms, splits or diagnostics on this
   line without a new explicit request and a new kill criterion.

**Expected.** If the old-case effect holds, A ≈ b 28, c 6 on ~38 pairs (passes easily). For B there is no prior
estimate: F paints in about half the cases, so expect ~25 pairs. A miss there is likely if N's effect is
weaker than Q2's.

**Looking.** Before any number is recorded, Claude views crops (map | F | Q2 | QT | N) for all 60 cases. Visible
disagreement with the metric is reported next to the result; it does not overrule the rule. No blind sitting:
the measure is automatic, and the user may spot-check.

**Commands** (GPU box, `/workspace`, F for cases_n already in `runs/e3/out`):

    python bench/e3q_attn.py --self-test && python bench/e3_editor.py --self-test
    python bench/e3_editor.py --generate --arm Q2 --cases cases_n.json
    python bench/e3_editor.py --generate --arm QT --cases cases_n.json
    python bench/e3_editor.py --generate --arm N  --cases cases_n.json
    python bench/e3q_paint_shape.py --e3t | tee runs/e3/e3t_score.txt
    # push what Claude needs to view the crops (runs/ is gitignored):
    python -c "import json;ids=json.load(open('runs/e3/cases_n.json'))['ids'];print('\n'.join([f'runs/e3/out/{i}_{a}.png' for i in ids for a in ('F','Q2','QT','N')]+[f'runs/e3/scenes_n/{i}/{f}' for i in ids for f in ('source.png','map_O.png','R_O.png','scene.json')]))" > /tmp/e3t_files
    git add -f $(cat /tmp/e3t_files) runs/e3/cases_n.json runs/e3/e3t_score.txt && git commit -m "E3t renders" && git push origin HEAD:claude/gallant-shannon-dar8t5

Scope: one base model (Klein, zero-shot), one seed per case, the oracle map, a crude colour score (tinted paint
only partly caught). Nothing here bears on the LoRA, identity references, gpt-image or Qwen.

## E3t — result (2026-12-12)

The user rendered Q2, QT and N on the 60 new cases and pushed them (1773d92). Provenance:
- the generation script hash (f63b864892f6) is that of the pre-registration commit 6cc333b;
- F, Q, Q2, QT and N on these cases share one logged settings record (klein-4B, 4 steps, guidance 1.0, seed 0,
  diffusers 0.40.0);
- `bench/e3q_paint_shape.py --e3t`, re-run here, matches `runs/e3/e3t_score.txt`.

| arm | blue paint (cases) | median blue layout share | off-layout paint (descr.) | no-edit |
|---|---|---|---|---|
| F  | 31/58 | 0.59 | 1.84% of R | 1 |
| Q2 | 44/58 | 0.33 | 6.71% | 0 |
| QT | 43/58 | 0.58 | 4.05% | 0 |
| N  | 40/58 | 0.29 | 7.10% | 0 |

- **A, QT vs Q2:** b = 20, c = 6, 35 pairs, p = 0.0094.
- **B, F vs N:** b = 16, c = 5, 27 pairs, p = 0.027.

**Reading (pre-registered rule): A PASS, B PASS.** Direct text access keeps the references' map paint in the
layout's shape. That holds with the output path cut (QT vs Q2), and also with the output and source ↔ map open
(F vs N). Text reaching the references only through the output is not enough.

**Margins are thin.**
- A survives one discordant case flipping (19/7, p = .029) but not two (18/8, p = .076).
- B fails with a single flip (15/6, p = .078) or one more c case (16/6, p = .053).

**Looking** (done before recording; crops map | F | Q2 | QT | N, all 60 cases). Overall the crops agree with the
direction: QT's paint mostly takes the map's shapes (blue arm, red object silhouette, grey R halo), while Q2's
and N's mostly does not. This is a reviewer's impression from the crops, not a blind per-case call. The metric
is noisy in **both** directions:
- **Near-floor pairs** (either arm's blue mass < 1% of R): A b 1/20 (e3_133), c 1/6 (e3_075); B b 2/16 (e3_074,
  075), c 1/5 (e3_113).
- **Against the hypothesis:**
  - Blue clothing inside R counts as paint: A c e3_063, 142, 156, where QT's crop shows little or no map
    colour, but blue denim or a blue shirt gives 3–6% "paint" off the map's arm.
  - Layout copies carried in red and grey are invisible to the blue-only share: A c e3_075, 152.
- **For the hypothesis:**
  - Both arms paint an arm shape and differ mainly in placement: A b e3_072, 093, 100, 170.
  - Small or ambiguous cases: A b e3_091, 117, 133.
- **Missed by design:** white slabs in Q2 / N (e3_085, 097, 122, 127, 138, 171), tinted paint (e3_084), and QT's
  red object silhouettes (e3_076, 097, 127, 169). These are not in any count.
- With margins this thin (B fails on one flip), the ruled PASS for B should be read as "supported, not firm".

**Descriptive (not ruled): N is much closer to Q2 than to F or QT.** Mean |a − b| inside R:
- N vs Q2: 20.3 (57% of R within 12 levels);
- N vs F: 58.9;
- N is closer to Q2 than to F in 60/60 cases, and closer to Q2 than to QT in 60/60.

This is not near-identity: Q2 vs QE was 5.9 (90%) and F vs Q 8.8. But N and Q2 share hallucinations (lettering
in e3_089 and e3_156, the same white slabs). Cutting only the references' text reads moves the image most of the
way from F to Q2. Q2's further cuts (output, source ↔ map) leave about 20 levels. The old-case relations reproduce on the new cases: F vs Q 8.8 (9.3), F vs QT 34.0 (34.2), Q2 vs QT 56.7
(54.2).

What it means, with the E3q results (the ruled part is only the first bullet; the rest is post hoc):
- The references' direct reads of the **text** decide whether map paint is a layout copy or unstructured colour
  plus hallucination (A and B).
- **Both cuts raise the amount**, and the effects do not add:
  - blue-paint cases F 31 → N 40 (text cut) and F 31 → QT 43 (output cut), but only → Q2 44 with both;
  - off-layout paint F 1.8% → N 7.1% vs Q2 6.7%.
- **Source ↔ map** carries a small share (E3q-n).
- Scope: one base model (Klein, zero-shot), one seed, the oracle map, a blue-only automatic share with thin
  margins. Nothing about the LoRA, identity references, gpt-image or Qwen.

**This was the last text-access test** (pre-registered). No further arms on this line without a new request
and a new kill criterion.

## E3o — which reference's read of the output keeps the paint down? (rule written 2026-12-12, before any E3o image)

**Override.** E3t closed the mask line. On 2026-12-12 the user asked for two more arms: "take either source or
map's access to output out". This section allows the two renders below and nothing else.

**Reading of the request.** "Access to output" = a reference *reading* the output (query = reference, key =
output), as in the notation used for QT and QE. The other reading, where the output cannot read the source or
the map (o→s / o→m), is a different experiment and is **not** what is rendered here.

**Arms** (`bench/e3q_attn.py`, arm O's settings; each checked against the sitting-5 F records of exactly the 60
`cases_n` ids, refused otherwise; refused on any other case set):
- **SX** (`srcout`): only source → output is blocked.
- **MX** (`mapout`): only map → output is blocked.
- SX + MX + Q's cut = QT's cut, pairwise disjoint. 120 new images.

**Question.** QT (both references cut from the output, plus the source ↔ map cut) raised the blue paint amount
over F on both case sets. Which single read carries that rise? Q is a built-in control: the source ↔ map cut
alone does not raise the amount on this measure (cases_n b 7, c 8; first 30 b 1, c 5). So "any cut adds paint"
is already partly answered. No prior on which arm; both, one, or neither are all plausible.

**Measure (automatic, frozen in `bench/e3q_paint_shape.py --e3o`, commit of this section).**
- Blue mass per case = blueness on (map arm + map grey) as a fraction of R; cases with a blue object are left out
  (58 of 60). Same blueness as E3t.
- Paired vs F: b = the arm's mass > 2× F's and > 0.5% of R; c = the reverse.
- Calibration, first 30 cases (27 usable): truth vs F b 0, c 11; QT vs F b 13, c 1; Q2 b 12, c 3; QE b 14, c 3;
  Q b 1, c 5.
- Disclosure: the ×2 ratio and the 0.5% floor were chosen with the cases_n F / Q / Q2 / QT / N numbers already in
  view (QT b 22, c 3; N b 25, c 5; Q2 b 29, c 6; Q b 7, c 8). The F, QT and N renders are reused; SX and MX are new.
- **What it cannot see.** Q's judged drop on these exact cases (paint 38 → 30, b 8, c 0) does not show here.
  The measure rules on a *rise* only. A "no detected rise" or a "lowers" call is not evidence of no effect or of
  a reduction. It is blue-only: red, grey and tinted paint and white slabs are missed. Edit-right is not measured;
  that needs a blind sitting, which this test does not include.

**Rule** (`reading_o`, self-tested). "Beats" = b − c ≥ 4 and exact McNemar p ≤ 0.05; two tests at .05, not
corrected (stated, not hidden).
0. Positive control: QT vs F must beat on this measure, or the result is VOID. It already does (22 / 3); this only
   guards against changed files.
1. Per arm: ≥ 12 more no-edit cases than F (mean |out − source| inside R < 8) → that arm is inconclusive. Else the
   arm **raises** if it beats F; **lowers** if F beats it (reported, weak measure); otherwise **no detected rise**.
2. Reading:
   - SX raises, MX does not: **PASS (SX)**. The source's read of the output carries QT's rise.
   - MX raises, SX does not: **PASS (MX)**. The map's read carries it.
   - Both raise: **PASS (both)**. Either reference losing the output is enough.
   - Neither raises: **KILL**. QT's rise needs both reads cut, or needs them with the source ↔ map cut.
   - An inconclusive arm and fewer than two rises: **INCONCLUSIVE**.
3. **Whatever the result, the line ends here.** No o→s / o→m arms, no further splits or diagnostics on
   reference-output access without a new explicit request and a new kill criterion.

**Looking.** Before any number is recorded, Claude views crops (map | F | QT | SX | MX) for all 60 cases and
reports visible disagreement with the measure next to the result (it does not overrule the rule). Layout share
vs F is printed as descriptive (E3t predicts it stays near F's while text access is open).

**Commands** (GPU box, `/workspace`; F, QT and N for cases_n already in `runs/e3/out`):

    python bench/e3q_attn.py --self-test && python bench/e3_editor.py --self-test
    python bench/e3_editor.py --generate --arm SX --cases cases_n.json
    python bench/e3_editor.py --generate --arm MX --cases cases_n.json
    python bench/e3q_paint_shape.py --e3o | tee runs/e3/e3o_score.txt
    git add -f runs/e3/out/*_SX.png runs/e3/out/*_MX.png runs/e3/e3o_score.txt runs/e3/generate.jsonl \
      && git commit -m "E3o renders" && git push origin HEAD:claude/gallant-shannon-dar8t5

Scope: one base model (Klein, zero-shot), one seed per case, the oracle map, a blue-only automatic measure that
sees rises only. Nothing here bears on the LoRA, identity references, gpt-image or Qwen.

## E3o — result (2026-12-12)

**Provenance.** 120 renders (SX, MX on the 60 cases_n ids), pushed by the user in 793a952. Generation script sha
8c554d1d7a31 = `bench/e3_editor.py` at 86d0cc8 (this pre-registration). One settings record (minus `attn`) across
F, QT, N, SX and MX on cases_n. `--e3o` re-run here gives the same output as `runs/e3/e3o_score.txt`. All 60 crops
(map | F | QT | SX | MX) viewed before this section was written.

**Ruled result (`--e3o`).**

| arm | median blue mass | paints | median layout share | no-edit | vs F, more blue paint |
|---|---|---|---|---|---|
| F | 0.87% | 31/58 | 0.59 | 1 | — |
| QT (control) | 4.01% | 43/58 | 0.58 | 0 | b 22, c 3, p .0002 |
| SX | 1.39% | 33/58 | 0.92 | 0 | b 10, c 6, p .45 — no detected rise |
| MX | 3.01% | 43/58 | 0.63 | 4 | b 23, c 6, p .0023 — **raises** |

**Reading (pre-registered): PASS (MX).** The map's read of the output carries QT's rise in *blue* paint.

**The rule's second clause, "the source's does not", is contradicted by the images.** That clause rests on a
blue-only measure, which the pre-registration said misses grey paint.
- SX often paints the map's **grey halo**: flat grey, or a white glow, over the map's grey region.
  - Clear in about 20 of 60 crops: e3_063, 066 (red-tinted), 070, 074, 075, 081, 082 (white), 089, 091, 100,
    111, 117, 119, 128, 129, 132, 149, 152, 155, 169.
  - F shows it in about 8.
  - This is Claude's unblinded look at small crops.
- MX paints blue arms and red objects in the map's shapes (e.g. e3_065, 075, 088, 092, 106, 124, 153, 169, 170).
  It shows little extra grey.

**Post hoc grey measure (descriptive, written after viewing; `--e3o-grey`).**
- Grey mass = pixels with max − min channel < 14 on the map's grey region, where the source had colour, as a
  fraction of R. b = the arm's mass > 2× F's and > 2% of R.

| arm | median grey | > 5% of R | vs F, more grey |
|---|---|---|---|
| F | 2.1% | 19/60 | — |
| truth | 0.9% | 6/60 | b 4, c 20 (truth less: the measure is not blind) |
| Q | 2.1% | 15/60 | b 1, c 6 |
| QT | 5.2% | 31/60 | b 18, c 6 |
| N | 6.6% | 31/60 | b 28, c 11 |
| **SX** | 5.6% | 32/60 | **b 28, c 3** |
| **MX** | 2.4% | 18/60 | b 6, c 9 |

- Noisy: some SX b cases show no visible grey at this size (e3_099, 122, 125, 130, 134, 142, 154).
  - User check (2026-12-12): e3_099, 122 and 134 are **not paint**. The person's clothes are grey in the source,
    so a grey sleeve drawn over the map's grey region counts. This is a known false positive of the measure:
    legitimately grey clothing or objects placed off the map's arm.
  - Without those three, SX vs F is b 25, c 3. The other near-floor cases (e3_125, 130, 142, 154) are unchecked.
- One visible SX halo is scored c: e3_081. User check (2026-12-12): it is a halo; the measure misses it.
- User check (2026-12-12): the clear SX halos e3_063, 074, 119, 128, 152 and 169 are map grey. The "two halves
  leak different map parts" reading stands, but as a post hoc observation checked by eye, not a ruled result.

**What it suggests (post hoc, not ruled).** The two halves of QT's output cut leak different parts of the map:
- **Map cannot read the output (MX) → the map's colour shapes are copied** (blue arm, red object), about as much
  as QT.
- **Source cannot read the output (SX) → the map's grey R region is copied** (halo). Blue is not.
- QT, with both cut, shows both.
- A guess at the route, not tested: the source still reads the map. Without the output to read, the source's
  states lean on the map, and the output reads them back. Q, which cuts source ↔ map, has the least grey
  (b 1, c 6).

**Edits.**
- SX edits look like F's.
- MX has 4 no-edit cases (F 1), below the guard, plus visible misses: e3_063 and 089 (no object), e3_125 (flag
  with no arm).

**Scope.** One base model (Klein, zero-shot), one seed, the oracle map. The ruled measure is blue-only and
rises-only. The grey measure is post hoc and noisy. Nothing about the LoRA, identity references, gpt-image or Qwen.

**The line ends here (pre-registered).** No o→s / o→m arms and no further splits without a new explicit
request and a new kill criterion. The natural next step is a trained mask: RELATED_WORK "Reference ↔ source
blending", EasyControl. That is the user's call.

## E1d — a LoRA on the map tokens only, trained with the map isolated (rule written 2026-12-12, before any E1d training)

**Override.** E1b trained (2026-12-05) ended KILL and closed the image side; the demo uses E1b-zero. On 2026-12-12,
after the E3 mask series and the EasyControl reading (RELATED_WORK "Reference ↔ source blending"), the user asked
to pre-register a trained map-token LoRA with a kill criterion. This section reopens the image side for this one
run, arm D, and nothing else.

**Why this arm (the failure it targets).** E1b's LoRA already fixed paint on the 30 real cases: map colour C 3/30
vs A 9 and B 20. It was killed because its objects came out in the render look: 18 of C's 22 edit-right panels were
`degraded`, clean C 4 vs A 13. The LoRA was trained on renders and touched every token, so the output tokens
learned the render look. EasyControl's claim is that a LoRA on the **condition tokens only** (text and noise
projections untouched), trained with condition tokens unable to query the text or noise, injects the condition
without disturbing the base model. The E3 series adds why the mask matters: zero-shot, the map's reads of the
text and the output decide what of it leaks (E3t, E3o), and cutting them untrained breaks the edit (Q2, QE).
Trained, the LoRA can learn to work without them.

**Hypothesis.** D reads the map as layout (low paint, like C) while the output keeps the base model's look:
more `clean` panels than C.

**Arm D = E1b arm C with exactly two changes** (`bench/e1b_train.py --train --map-lora`, `bench/map_lora.py`):
- (a) **Scope.** Every LoRA delta (E1b's target modules: to_q / to_k / to_v / to_out.0 in the double blocks;
  to_qkv_mlp_proj and attn.to_out in the single blocks) is multiplied by a token gate: 1 on the map tokens, 0 on
  text, output and source. Those tokens see the base weights exactly.
- (b) **Mask** `mapiso` (`bench/e3q_attn.py`): the map reads only the map (m→t, m→o, m→s blocked). Every other row
  is open, so the output and the source still read the map. Same mask in training and at test.
- Everything else is C's: klein-base-4B (snapshot `a3b4f48…`), the same 2,042-pair E1b cache, rank 16, alpha 16,
  3,000 steps, effective batch 4, AdamW 1e-4, the same crops and ×3 weight in R, gradient checkpointing, final
  checkpoint only; at test 28 steps, guidance 4.0, strength 1.0, seed 0, the E1b-zero maps, the frozen prompt +
  MAP_SUFFIX, the recipe R and windows.
- **Confound, stated:** (a) and (b) change together. A PASS or SUPPORTED cannot say which one did it. Separating
  them would take a second ~25 h run; not planned.
- Not changed: the source reference has no LoRA and its row is open (EasyControl's multi-condition block between
  conditions would be a third change).

**Load path (the trap).** `pipe.load_lora_weights` alone applies a LoRA to every token. A gated LoRA dir carries
`map_lora.json`. `--followup map_gated` refuses a dir without it and loads only through `map_lora.load_gated`
(gate + mask). `map_lora` (arm C) refuses a dir with it. The gate and mask are logged with every image.

**CPU checks (pass; tiny random Flux2, diffusers 0.43, peft 0.22).**
- `python bench/map_lora.py --self-test`:
  - B = 0 → the model equals base exactly;
  - at every wrapped layer (both block types) the LoRA delta is exactly 0 off the map tokens and nonzero on them;
  - an ungated LoRA touches every token;
  - save → load into a fresh transformer → `apply` reproduces the trained model.
- `python bench/e1b_train.py --self-test`: a 2-step `--map-lora` run trains the LoRA and keeps the base frozen.
  - It writes the marker into the run and its checkpoints and installs the routed processors.
  - In the trained model, text never reaches the map tokens but still reaches the output, and the delta is 0 off
    the map.
  - Plain training into a gated dir with checkpoints is refused.
- `python bench/e3q_attn.py --self-test`: `mapiso` blocks exactly its three cells. Text, output and source changes
  never reach the map tokens, and the map still reaches the source and the output.
- Not tested here: `pipe.load_lora_weights` on the real pipeline (the test uses `load_lora_into_transformer`, which
  it calls). The GPU smoke must print `gated map LoRA … 60 LoRA layers` (Klein-4B: 5 double × 4 + 20 single × 2)
  and `attention {'mode': 'mapiso', …}`.

**Smoke, then training.**
- Smoke: 5 cached samples, 5 steps, 2 validation pairs (as E1b's smoke). Report peak GPU memory and seconds per step.
  - E1b took 12.7 GB and ~30 s per step on the flash path; the masked kernel may be slower or heavier.
  - If a step takes > 45 s (1.5×), the full run is ≥ 38 h. The user decides whether to start it.
  - Memory fallback, fixed now: as E1b's (768² crops, then rank 8 + 512²). Any fallback is recorded.
- Training sanity (E1b's rule, 8 validation pairs through the gated load path): map colours in ≥ 4/8, or R
  unchanged in ≥ 4/8 → training failed, a bug to fix, not an E1d result.
- Intermediate checkpoints: diagnostic and resume only (E1b's rule).

**Test (frozen).** One blind sitting, 90 panels: A (E1b-zero), C (E1b LoRA) and D on the 30 E1 real cases,
shuffled with a new seed (`SHUFFLE_SEED + 6`), new panel ids.
- A and C are re-judged beside D, which controls rater drift (about ±2 cases, E1b).
- The 30 cases have never been used to tune anything, so reusing them is fine.
- Rubric: E1b's verdicts and limb labels. The map's flat colours inside R are `residue`, never `degraded`, and are
  noted "map colour". Every edited person is checked for a kept old arm before `clean`.
- `clean` = edit-right, verdict `clean`, and no within-R failure (`e1d_clean`): a kept old arm (limb `added` /
  `shared`) is not clean even under verdict `clean`.
- Blinding limit: D's base look may be recognisable against C's render look. The rater does not know which is which.

**Rule** (`e1d_reading`, self-tested; one-sided sign test, as in E1b; "beats" = b − c ≥ 4 and p ≤ 0.05).
1. **PASS:** D meets E1b's bar, edit-right ≥ 24/30 and within-R failure ≤ 7/30 → the image side reopens with D.
2. **Paint guard:** D's map colour ≥ A's → **KILL**. The gate or the mask let the paint back.
3. **SUPPORTED, not enough:** D beats C on `clean` (b = D clean & C not), and D's within-R failures ≤ C's + 3 →
   the routing keeps the base look without losing the layout reading. Any next step is pre-registered first.
4. **Otherwise KILL:** a map-only LoRA with a trained mask does not fix the render look. The image side stays
   closed. No further routing or LoRA variants without a new request and a new kill criterion.
- Reported, not ruled: D vs A on within-R failure; per-domain counts (photo / painting / illustration).
- **Power:** 30 pairs. Beating C on `clean` needs about b 5 c 0, b 7 c 1 or b 9 c 2; b 6 c 1 (p .0625) and b 8 c 2
  (p .055) do not.
  C has 4 clean in E1b, so D needs ~10 or more clean.

**Expected.** If the gate keeps the output tokens on base weights, D's objects should look like the base model's
(B's objects, minus B's map failures), near A's 13 clean. If the map tokens alone cannot carry the layout
(EasyControl trains 100k steps per condition, E1d 3,000), D may fall back towards B: paint up, caught by the
guard.

**Commands** (user's Windows GPU machine, paths from the user 2026-12-12; cache and validation set as in E1b):

    python bench/map_lora.py --self-test && python bench/e1b_train.py --self-test && python bench/e3q_attn.py --self-test
    # smoke: report peak GPU and s/step before the full run
    python bench/e1b_train.py --train --map-lora --cache-dir F:/regionflow-data/cache/e1b_v2d --repo F:/regionflow-data/hf/hub/models--black-forest-labs--FLUX.2-klein-base-4B/snapshots/a3b4f4849157f664bdbc776fd7453c2783562f4d \
        --out F:/regionflow-data/lora/e1d_smoke --steps 5
    python bench/e1b_train.py --sample F:/regionflow-data/datasets/e1b_v2d_val --repo F:/regionflow-data/hf/hub/models--black-forest-labs--FLUX.2-klein-base-4B/snapshots/a3b4f4849157f664bdbc776fd7453c2783562f4d \
        --lora F:/regionflow-data/lora/e1d_smoke --n 2 --out F:/regionflow-data/lora/e1d_smoke/val_sheet.png
    # full run (~25 h at E1b's speed), then the 8-pair sanity sheet (push it for Claude to view)
    python bench/e1b_train.py --train --map-lora --cache-dir F:/regionflow-data/cache/e1b_v2d --repo F:/regionflow-data/hf/hub/models--black-forest-labs--FLUX.2-klein-base-4B/snapshots/a3b4f4849157f664bdbc776fd7453c2783562f4d \
        --out F:/regionflow-data/lora/e1d --save-every 500
    python bench/e1b_train.py --sample F:/regionflow-data/datasets/e1b_v2d_val --repo F:/regionflow-data/hf/hub/models--black-forest-labs--FLUX.2-klein-base-4B/snapshots/a3b4f4849157f664bdbc776fd7453c2783562f4d \
        --lora F:/regionflow-data/lora/e1d --out F:/regionflow-data/lora/e1d/val_sheet.png
    # arm D on the 30 real cases (A = runs/e1/out_map, C = runs/e1/out_map_lora from E1b, on the GPU box), sitting, score
    # if C's 30 images are gone: regenerate them first with E1b's command (logged settings must match E1b's C record):
    #   python bench/e1_inpaint.py --generate --followup map_lora --lora F:/regionflow-data/lora/e1b --repo-base F:/regionflow-data/hf/hub/models--black-forest-labs--FLUX.2-klein-base-4B/snapshots/a3b4f4849157f664bdbc776fd7453c2783562f4d
    python bench/e1_inpaint.py --generate --followup map_gated --lora F:/regionflow-data/lora/e1d --repo-base F:/regionflow-data/hf/hub/models--black-forest-labs--FLUX.2-klein-base-4B/snapshots/a3b4f4849157f664bdbc776fd7453c2783562f4d
    python bench/e1_inpaint.py --panels --followup e1d
    python bench/e1_inpaint.py --score --followup e1d    # after the checked ledger

Scope: one base model (klein-base-4B), one seed, 30 real cases, judged by Claude and checked by the user; the
training data are E1b's renders. Nothing here bears on identity references, gpt-image or Qwen.

**E1d — amendments after the smoke, before the full run (2026-12-12).**
- **Smoke (user, 5 steps, Docker, diffusers 0.40.0):** the gated path ran (`map tokens only, 60 LoRA layers`,
  attention `mapiso`, 5 double + 20 single). **72 s per step** ((361 − 73) / 4), against ~30 s for E1b, so 3,000 steps
  would take ~60 h. Peak memory was printed only to the console. Sheet (2 pairs, 5 steps), viewed: mug drawn in
  the hand, bottle drawn but held low, no map colour. Only the code path was being tested.
- **Fast kernel (same function).** `mapiso` is now computed as two unmasked attention calls: rows before the map
  read every key, map rows read only map keys. diffusers' own Flux2 KV processor splits its reference tokens the same
  way. Both calls can use the flash kernel. Self-test: outputs equal the masked version within 1e-5 and input
  gradients within 1e-4, and every `mapiso` routing check passes on the split path. The logged `attn` gains
  `kernel: split`. Training and test math are unchanged. The smoke is re-run to measure the new speed.
- **Diagnostics (logged only).** Every 10 steps `train_log.jsonl` adds the pre-clip gradient norm (mean, max),
  clipped steps, LoRA A / B norms and peak GPU memory. `<out>/log.html` is rewritten at each log line and reloads
  every 30 s, so it can be opened from disk during the run (`bench/train_log_html.py`).
- Batch stays effective 4 (1 × 4 accumulation), as C and as EasyControl (1 per GPU × 4 GPUs).
- **Go/no-go on the re-run smoke (20 steps, set before it runs):** ≤45 s/step (from the step-10 → step-19 window)
  → launch the full 3,000 steps. Above 45 s → don't launch; first read `peak_gpu_gb` against the card's VRAM (spill into
  shared memory would explain a slowdown better than the kernel). The logged `attn.kernel` must read `split`.
- **Re-run smoke, 20 steps (user, `tmp/lora/e1d_smoke2/`), result: GO.** The log shows `attn.kernel: split`, diffusers 0.40.0
  and 60 gated layers. Speed: **31.3 s/step** over steps 10 → 19 ((623.5 − 341.5) / 9), 31.1 over steps 0 → 10. That is
  under the 45 s rule and matches E1b's ~30 s, so the 72 s came from the masked kernel. Peak GPU 12.7 GB, steady.
  Grad norm before clipping 0.02–0.07, nothing clipped. LoRA B norm 0.31 → 1.46 → 2.00, so the LoRA learns. A drifts
  slightly (151.68 → 151.70). Mean loss 0.18 / 0.136 / 0.178, which is noise at 20 steps. The full run (3,000 steps)
  should take ~26 h. No sample sheet was made for this smoke; the 5-step smoke had already tested sampling.

## E5s — can the detail model's own loss pick the true map? (rule written before any candidate was scored, 2026-12-13)

**Question (NEXT_STAGE §3.3a, route S).** Parsing by search instead of by a trained parser: for candidate graphs
G_1..G_K, compute the detail model's denoising loss on the image given map(G_k), and take the lowest. This is the
"diffusion classifier" idea (Li et al. 2023) with maps as the classes. It needs no new model, but only works if the
loss depends on the map. It is also the gate before any bridge flow (route B): a bridge built from the same
weights would start with the same dependence on the map.

**Scenes.** The 30 E3 test scenes (`runs/e3/cases.json`). Same world as the e1b_v2d training renders: E3 wraps
`e1b_gen` at the same version (`e1b_gen_version` 2026-12-03d, same assets). Different seed (E3 20261209;
`e1b_gen`'s default 20261202), so different scenes, though not a different domain. There is no judging, so their earlier use in sittings does not matter here.
Target = the rendered after image (`target.png`), the truth.

**Candidates** (`bench/e5s.py --build`, E3's map builder `e3_map.build_one`, Blender, built in the cloud
container and committed in `runs/e5s/`). The named person's named arm, with the scene's own object in every
candidate:
- **T** — the truth, from the rendered after-joints through the same builder as every other candidate (not the
  generator's `map.png`). Builder check: arm and object IoU against the rendered after-masks, reported per scene.
- **M** — the person's other arm, the true elbow and wrist offsets from the shoulder mirrored.
- **U / W** — the true arm swung ±40° about the shoulder around the body's left-right axis.
- **P** — another person (nearest by image x), the same arm and offsets.

**Primary measure.** Group S = {T, M, U, W} (K = 4, chance 1/4), scored on **shared** maps. The union of the
four R regions is grey in every candidate, and each candidate's own object (red) and arm (blue) are drawn on
top. Candidates then differ only in where the arm and object are, not in how much source shows. The cost: a grey
area larger than in training, which is the same for every candidate. Fixed per scene:
- **Crop:** the union at the test's scale (`share_crop(union, 0.06, Random(0))`), model area 1024².
- **Scored tokens:** every token touching the union, unweighted.
- **Loss:** the training loss (velocity ε − x0 via `e1b_train.build_inputs`), prompt = scene prompt + the map
  sentence.
- **Draws:** 8 per scene, σ at scheduler indices (j + 0.5)·N/8, ε seeded by (scene, j). Identical for every
  candidate and every model. No σ band is selected afterwards.
- **Top-1:** T has the strictly lowest mean loss over the 8 draws (ties count against T).

**Models.** A = klein-base-4B with no LoRA, open attention (the E1b-zero input). C = the E1b LoRA, open attention
(as tested in E1b). D = the E1d gated LoRA with `mapiso` (via `load_gated`).

**Rule.**
- Per model: **USABLE** if top-1 ≥ 18/30 and one-sided binomial p ≤ .05 against 1/4. **ABOVE-CHANCE** if only the
  binomial holds (≥ 13/30). Otherwise **AT-CHANCE**.
- **ROUTE S SURVIVES** if C or D is USABLE.
- **KILL** if neither C nor D is above chance: route S is closed, and no bridge flow is trained on this evidence.
- **WEAK** otherwise: route S is not usable as is, and the bridge stays unstarted.
- **Learned map reading** is claimed only if C or D beats A (sign test on the discordant scenes, p ≤ .05). If A
  is also USABLE, the signal needs no training, which is good for route S but is not evidence for the LoRAs.

**Reported, not part of the verdict.** Pairwise T vs each of M, U, W. Group P (T vs another person, its own
shared union). The **own**-map variant (each candidate's own R, so R location is part of the signal), top-1 on
group S.

**Interpretation limits.** Renders only, from the training generator's world, so this is a necessary condition,
not a parse of real images. The scene's source image is given as the reference, so this is the *checking* case
(which G' explains the after image, given the before image). A parser from a single image would have no before
image. Candidates are perturbations of the truth, not proposals from an LLM or route O.

**Commands** (GPU box, after E1d's own sitting outputs are generated; each run is about 30 × (4 + 2) × 8 × 2
≈ 2,900 forward passes):

    python bench/e5s.py --self-test
    python bench/e5s.py --score --model A --repo <klein-base-4B snapshot>
    python bench/e5s.py --score --model C --repo <snapshot> --lora F:/regionflow-data/lora/e1b
    python bench/e5s.py --score --model D --repo <snapshot> --lora F:/regionflow-data/lora/e1d
    python bench/e5s.py --report

**E5s candidates built (2026-12-13, before any scoring).** `python bench/e5s.py --build` in the cloud container
(Blender 5.2.2 bpy). 30 scenes × 5 candidates, 9.5 min. Builder check: truth arm and object IoU against the
rendered after-masks = 1.0 on all 30. Every candidate was viewed (contact sheets: target | T | M | U | W | P on
the shared grey): each T matches its target. Inside the crops the scorer uses (`share_crop(union, 0.06,
Random(0))` per group), every group-S candidate shows its arm (≥ 200 px) and its object (≥ 50 px), so no candidate
is told apart by "colour vs none". Only group P (reported only) has P's object outside the crop, in e3_028 and
e3_042. A first note that M was off-frame in four scenes came from the contact sheet's tighter crop
(T ∪ P), not from the candidates, and was corrected before any scoring. Stored: per scene the R and the arm / object masks (`layers_*.npz`) and the unions.
The maps are rebuilt at scoring time by `maps_for` (the builder's own `layout_map`), checked pixel-identical to
the builder's maps and the first shared maps on 6 scenes before those were deleted (`runs/e5s`, 1.7 MB instead
of 180 MB).

**E1d — training and sanity sheet (user, 2026-12-13; `tmp/lora/train_log.jsonl`, `tmp/lora/val_sheet.png`).**
- **Training:** 3,000 steps in 24.6 h (29.5 s/step), peak GPU 12.7 GB flat. No step clipped (pre-clip grad norm mean
  0.03–0.09, max 0.54). LoRA B norm 0.3 → 6.9 (step 250) → 12.8 (1,000) → 20.7 (3,000): still rising, slowing. A drifts
  151.68 → 152.63. Mean loss by quarter 0.168 / 0.168 / 0.159 / 0.156: a small drop, as expected when only the map tokens
  carry the LoRA.
- **Sanity sheet (8 val pairs, viewed):** map colour in 0/8, R unchanged in 0/8, so **training did not fail** by the
  rule. Objects in the hand in all 8 (bottle raised, mug, two candles, two bottles, book, microphone), arm poses close
  to the targets. As with E1b (in-distribution 0/8 did not predict the real cases), this is not an E1d result; the
  blind sitting on the 30 real cases is.

## E1d — result (sitting scored 2026-12-13)

**Reading: KILL** under the pre-registered rule. A LoRA that only writes to the map tokens, trained and tested with
the map isolated (`mapiso`), does not fix the render look. The image side stays closed.

The sitting:
- 90 panels: arms A (base), C (E1b LoRA) and D (E1d), on the 30 E1 real cases, shuffled with SHUFFLE_SEED+6.
- First pass: blind, by Claude, without opening `key.json` (7dde67c).
- Review: the user (9cea206). The user changed 22 verdicts:
  - clean → degraded 14;
  - clean → anatomy 5;
  - degraded → anatomy 1;
  - residue → degraded 2.
- **The review came before unblinding** (user, 2026-12-13: "before seeing the scores"). `key.json` was in the repo, but was not used for the review.
- Twenty of the changes are stricter on render quality ("thin rendered arm", "too many fingers").
- The two residue → degraded changes are the blue-glove helmet panels 0002 (C) and 0038 (D). They match the first pass's call on 0084: a textured glove is not flat paint.
  - Their notes still say "map colour", so C's and D's count of 2 each includes one degraded panel.
  - The guard does not fire either way (≤ 2 vs 8).
- By arm, the review touched A 4 times, C 8 times and D 10 times.
- Scored with `python bench/e1_inpaint.py --score --followup e1d`. Re-run here, it gives the same output.

| arm | edit-right | within-R fail | clean | degraded | map colour |
|---|---|---|---|---|---|
| A base | 17/30 | 13/30 | 12 | 5 | 8 |
| C E1b LoRA | 21/30 | 9/30 | 4 | 17 | 2 |
| D E1d | 20/30 | 10/30 | 3 | 17 | 2 |

Against the rule:
- **PASS:** needs edit-right ≥ 24 and within-R ≤ 7. D has 20 and 10, so it fails.
- **Paint guard:** D's map colour (2) is below A's (8), so the guard does not fire.
- **SUPPORTED:** needs D to beat C on clean. b = 1, c = 2, one-sided sign p = .875, so not met. D's within-R (10) is within C + 3.
- **Reported only:** D vs A on within-R, b = 10, c = 7, p = .315.

**The result does not depend on the review.** On the first-pass ledger alone:
- D: edit-right 22/30, within-R 8/30, clean 11, map colour 2.
- C: 22, 8, 11, 2.
- A: 18, 12, 16, 8.
- D vs C on clean: b = 3, c = 3.

Both ledgers read KILL. In both, D cannot be told apart from C.

What the numbers say, as observations (none of this was ruled):
- **Both LoRAs move the paint into the render.**
  - Map colour falls from 8 to 2 in C and in D.
  - Residue falls from 7 to 0 in C and D on the final ledger, and from 7 to 1 on the first pass.
  - Clean falls from 12 to 3–4 on the final ledger (16 to 11 on the first pass).
  - Degraded rises from 5 to 17 (first pass: 2 to 11).
  - The LoRA stops the flat map colours, but the object it draws in their place looks flat or thin.
- **At n = 30, gating the LoRA to the map tokens and isolating the map made no detectable difference compared with E1b.**
  - D and C match within one or two panels on every column.
  - There are only 3 discordant pairs on clean (6 on the first pass), so this does not rule out a small effect.
  - It also says nothing about the mechanism: a map-only LoRA still reaches the output through attention.
- **Both arms gain on anatomy failures, not on paint.** In A, within-R failures were mostly residue (7). In C and D they are anatomy (5 each) and no_object (2 and 4).

Consequences:
- E1-family map/inpaint LoRA variants (scope, gate, mask) on rendered pairs end here.
- This does not decide the separate render-look route (a throwaway domain-adapter LoRA), which was not tested here. It is left to the user.
- E5s runs unchanged. It scores A, C and D for **map reading** by the model's own loss, not for render quality, so this result neither changes its rule nor predicts it.

## E1r — a throwaway render-look adapter (rule written 2026-12-13, before any E1r training)

**Request.** After the E1d KILL, the user asked (2026-12-13) to pre-register the domain-adapter LoRA.
- E1d's rule 4 closed further LoRA variants "without a new request and a new kill criterion". This is the new request, and the rule below is the new kill criterion.
- It reopens the image side for this one run, arm E, and nothing else.

**Why this arm (the failure it targets).**
- E1b's C and E1d's D both remove the paint (map colour 2/30 vs the base's 8/30).
- But the objects they draw come out flat or thin (clean 3–4/30 vs 12/30).
- E1d showed that keeping the LoRA off the output tokens does not help.
- The remaining explanation is the training targets themselves: every target is a render, so any edit LoRA learns to draw new content in the render look.
- AnimateDiff's domain adapter (Guo et al. 2023, §4.1) is aimed at exactly this:
  1. train a LoRA on the training frames as plain images, so it absorbs their look;
  2. train the motion module with that LoRA loaded;
  3. drop it at inference.
  Here the edit LoRA takes the motion module's place.

**Hypothesis.** With the render look already supplied by the adapter during training, the edit LoRA learns the edit (the map read as layout) but not the look. With the adapter dropped at test, E keeps C's low paint and draws objects in the base look: more `clean` than C.

**Stage 1: the adapter** (`bench/e1b_train.py --train --t2i`, `bench/render_adapter.py`).
- **Data:** the 2,042 target crops of the E1b cache (`e1b_v2d`, the crops C trained on), as plain text-to-image denoising.
  - Only the noisy target tokens and the text are given: no source or map tokens.
  - Every token has weight 1, with no ×3 inside R, because the look is everywhere.
- **Text:** the cached prompt embeddings (the generator template + MAP_SUFFIX).
  - The map sentence names an image that is absent in stage 1.
  - It is kept so the adapter learns the look under the exact text it will run with in stage 2, and so no new cache is needed.
  - The template already ends in "3D render". The adapter is meant to learn *this renderer's* look, not the word.
- **LoRA:** C's target modules, rank 16, alpha 16, AdamW 1e-4, effective batch 4, C's seed.
  - **1,000 steps**, about two passes over the crops. AnimateDiff's adapter is likewise small and short.
  - The run writes `render_adapter.json`. Every edit-LoRA loader refuses a dir that has it.
- **Positive control, before stage 2** (`--adapter-sheet`, blind).
  - 8 validation prompts, crop and seed as `--sample`, text-to-image. Each prompt is run through the base alone and through base + adapter.
  - The two images sit beside the real render target, in a random order per row. The key goes in `<sheet>.key.json`.
  - For each row, the rater writes which tile's look is closer to the render target (the generator's figures, flat Blender shading): `closer: tile1 / tile2`. Then `--adapter-score` reads it.
  - **Rule (paired):** the adapter's tile is picked in ≥ 7/8 rows (one-sided sign p = .035) → ADAPTER OK, stage 2 starts.
  - The prompts end in "3D render", so the base may already look somewhat rendered. The paired form asks whether the adapter moves the image *toward this renderer*, which a rendered-looking base cannot fail.
  - **Otherwise ADAPTER FAILED.** This is not an E1r result. Fixed now: one retry, the same run at 3,000 steps, checked on a new sheet.
  - If the retry also fails, E1r stops as "the adapter could not be made", and nothing is said about the hypothesis.

**Stage 2: arm E** (`--train --adapter <stage-1 dir>`).
- **Arm E = E1b arm C with exactly one change:** the stage-1 adapter is loaded as a second PEFT adapter (`render`), active in every forward and frozen. Only the edit LoRA (`default`) trains and is saved.
- Everything else is C's:
  - klein-base-4B (snapshot `a3b4f48…`), the same cache and crops, ×3 in R;
  - rank 16, 3,000 steps, effective batch 4, AdamW 1e-4, seed `SEED`;
  - every token ungated, flash attention, no mask, final checkpoint only.
- Loading the adapter builds and initialises layers, which uses the torch RNG. The run saves the torch RNG state (CPU and CUDA) before loading the adapter and restores it after. So the edit LoRA's initial weights, every noise draw and the sample order are C's.
  - Self-test: an adapter whose B is 0 leaves the 2-step edit run bit-identical to a plain run (max diff 0). Without the restore the diff is 1.26.
- The dir carries `e1r.json` with the adapter's path and weight hash. Its LoRA loads only through `--followup map_lora_r`; arm C's path (`map_lora`) refuses it, and it refuses C's.
- **At test, the edit LoRA alone, with the adapter never loaded.** Otherwise E1b's C settings apply:
  - 28 steps, guidance 4.0, strength 1.0, seed 0;
  - the E1b-zero maps, the frozen prompt + MAP_SUFFIX, recipe R and windows.
  - The `e1r.json` contents and the LoRA hash are logged with every image.
- **Not D.** D ≈ C on every column, and building on D would add the gate/mask confound and the split kernel. With C as the base, E vs C tests the adapter alone.
- **Known risk:** the edit LoRA may co-adapt with the adapter, so dropping it at test breaks the edit. Edit-right and the PASS bar catch that.

**Amended 2026-12-13, before any stage-1 image or training step** (advisor review of the first draft, 0104579):
- **Resume:** the kind marker is now written into `--out` at the start of a run. Before, a crashed `--t2i` or `--adapter` run could not be resumed.
- **RNG:** the torch RNG is restored after the adapter is loaded. Before, E's init and noise would have differed from C's, adding a second change.
- **Positive control:** now paired (≥ 7/8 rows). Before, it labelled each tile separately (adapter `render` ≥ 5/8, base ≤ 2/8), and a base that looked rendered because of the prompt word would have failed the control for reasons the adapter cannot affect.

**Smoke, sanity, cost.**
- **Stage-2 smoke, 20 steps.** Go if ≤ 45 s/step (E1d's rule). The log must show `E1r: render-look adapter … loaded frozen`.
- **Stage-2 sanity:** E1b's rule on 8 validation pairs, E alone, with no adapter. Map colours in ≥ 4/8, or R unchanged in ≥ 4/8 → training failed: a bug to fix, not a result.
- **Cost:**
  - stage 1: about 2–3 h (one third of C's tokens per step);
  - stage 2: about 26 h (C's speed; the adapter's extra matmuls are small);
  - then one 90-panel sitting.
- The stage-1 sheet costs 16 text-to-image runs.

**Test (frozen).** One blind sitting, 90 panels: A (E1b-zero), C (E1b LoRA) and E on the 30 E1 real cases.
- Shuffled with `SHUFFLE_SEED + 7`, with new panel ids.
- A and C are re-judged beside E.
- **Rubric:** E1d's, with the E1d review's standard written in.
  - `degraded` includes: a thin or flat rendered arm; extra or fused fingers; a card-flat or plate-flat object; plastic or untextured render shading on the new parts.
  - The first pass applies these. Map flat colour inside R stays `residue` with "map colour" in the notes. A textured recolour is not map colour.
- `clean` as in E1d (`e1d_clean`).
- **Order:** Claude's blind first pass, then the user's review, both before `--score`. The reviewed ledger is primary; the first-pass reading is reported beside it.
- Blinding limit: if E draws in the base look, E may be recognisable against C. The rater does not know which is which.

**Rule** (`e1r_reading`, the same function as `e1d_reading` with E in D's place; self-tested to agree with it on every case of E1d's test).
1. **PASS:** E has edit-right ≥ 24/30 and within-R failure ≤ 7/30 → the image side reopens with E.
2. **Paint guard:** E's map colour ≥ A's → **KILL**. Dropping the adapter let the paint back.
3. **SUPPORTED, not enough:** E beats C on `clean` (b − c ≥ 4, one-sided sign p ≤ .05), and E's within-R failures ≤ C's + 3. Any next step is pre-registered first.
4. **Otherwise KILL:** a render-look adapter does not separate the look from the edit.
   - This ends the adapter/LoRA variants on rendered targets.
   - The one image-side route left is route 3: real images as targets, with sources built in reverse (Paint-by-Example / ObjectDrop-style data). It needs its own pre-registration.
- Reported, not ruled: E vs A on within-R failure; the first-pass reading; per-domain counts.
- **Power:** as E1d's. C had 4 clean in E1d's reviewed sitting, so E needs about 10 or more. A difference of b 5 c 0, b 7 c 1 or b 9 c 2 is enough; b 6 c 1 and b 8 c 2 are not.

**Expected.**
- If the look really sits in the targets, E's objects look like A's (≈ 12 clean) with C's low paint.
- If the look comes instead from the task itself (drawing new content into a render-look source crop), E ≈ C, and the rule reads KILL.

**CPU checks (pass; tiny random Flux2, diffusers 0.43, peft 0.22).** `python bench/e1b_train.py --self-test` adds:
- The text-to-image inputs are the target tokens alone, at time-coordinate 0, with weight 1.
- A 2-step `--t2i` run trains, writes its marker (with its checkpoints) and saves 16 keys.
- A 2-step `--adapter` run:
  - the adapter's parameters keep `requires_grad` False and exactly the stage-1 values;
  - both adapters are active in the training forward, and the output differs with and without the adapter;
  - only the edit LoRA is saved: no `render` keys, and its weights differ from the adapter's;
  - `e1r.json` holds the adapter's hash, also in the checkpoints.
- Mixed runs (`--t2i` + `--adapter`, `--map-lora` + `--adapter`) are refused, and so is a plain run into an E1r dir.
- The adapter loaders refuse the wrong kinds of dir.
- `adapter_reading`: 7/8 passes and 6/8 fails.
- A zero adapter leaves the edit run exact (the "one change" check above).
- `--resume` works for both stages. Every run writes its kind marker into `--out` before any checkpoint, and a resumed stage-2 run reproduces the uninterrupted one.
- `python bench/e1_inpaint.py --self-test`: `e1r_reading` agrees with `e1d_reading`. The E1d scorer, refactored into `score_three`, prints exactly its recorded output.
- Not tested here: diffusers 0.40 (the user's box) with two PEFT adapters, and the text-to-image pipeline. The stage-1 sheet and the stage-2 smoke log check them.

**Commands** (user's GPU machine, paths as in E1d):

    python bench/e1b_train.py --self-test && python bench/e1_inpaint.py --self-test
    # stage 1: the adapter (~2-3 h), then the blind positive-control sheet
    python bench/e1b_train.py --train --t2i --cache-dir F:/regionflow-data/cache/e1b_v2d --repo F:/regionflow-data/hf/hub/models--black-forest-labs--FLUX.2-klein-base-4B/snapshots/a3b4f4849157f664bdbc776fd7453c2783562f4d \
        --out F:/regionflow-data/lora/e1r_adapter --save-every 500
    python bench/e1b_train.py --adapter-sheet F:/regionflow-data/datasets/e1b_v2d_val --repo F:/regionflow-data/hf/hub/models--black-forest-labs--FLUX.2-klein-base-4B/snapshots/a3b4f4849157f664bdbc776fd7453c2783562f4d \
        --lora F:/regionflow-data/lora/e1r_adapter --out F:/regionflow-data/lora/e1r_adapter/adapter_sheet.png
    # push adapter_sheet.png + .ledger.json (not .key.json) for the blind choices; after they are filled in:
    python bench/e1b_train.py --adapter-score F:/regionflow-data/lora/e1r_adapter/adapter_sheet.png
    # stage 2 (only after ADAPTER OK): smoke, then the full run (~26 h), then the 8-pair sanity sheet
    python bench/e1b_train.py --train --adapter F:/regionflow-data/lora/e1r_adapter --cache-dir F:/regionflow-data/cache/e1b_v2d --repo F:/regionflow-data/hf/hub/models--black-forest-labs--FLUX.2-klein-base-4B/snapshots/a3b4f4849157f664bdbc776fd7453c2783562f4d \
        --out F:/regionflow-data/lora/e1r_smoke --steps 20
    python bench/e1b_train.py --train --adapter F:/regionflow-data/lora/e1r_adapter --cache-dir F:/regionflow-data/cache/e1b_v2d --repo F:/regionflow-data/hf/hub/models--black-forest-labs--FLUX.2-klein-base-4B/snapshots/a3b4f4849157f664bdbc776fd7453c2783562f4d \
        --out F:/regionflow-data/lora/e1r --save-every 500
    python bench/e1b_train.py --sample F:/regionflow-data/datasets/e1b_v2d_val --repo F:/regionflow-data/hf/hub/models--black-forest-labs--FLUX.2-klein-base-4B/snapshots/a3b4f4849157f664bdbc776fd7453c2783562f4d \
        --lora F:/regionflow-data/lora/e1r --out F:/regionflow-data/lora/e1r/val_sheet.png
    # arm E on the 30 real cases (A, C outputs as in E1d), sitting, score
    python bench/e1_inpaint.py --generate --followup map_lora_r --lora F:/regionflow-data/lora/e1r --repo-base F:/regionflow-data/hf/hub/models--black-forest-labs--FLUX.2-klein-base-4B/snapshots/a3b4f4849157f664bdbc776fd7453c2783562f4d
    python bench/e1_inpaint.py --panels --followup e1r
    python bench/e1_inpaint.py --score --followup e1r    # after the checked ledger

Scope: one base model, one seed, 30 real cases, judged by Claude and checked by the user. The training data are E1b's renders. Nothing here bears on E5s, identity references, gpt-image or Qwen.

## E5s — result (scored by the user 2026-12-13/14, read 2026-12-14)

**Reading: ROUTE S SURVIVES.**
- The scores are in `runs/e5s/scores_{A,C,D}.jsonl` and the report in `e5s_report.txt` (edd0f1f).
- Every meta file carries `script_sha` c1d25b4b65d2, which is `bench/e5s.py` at b2b772f (the self-test fix only).
- D was loaded through `load_gated`: 60 gated layers, `mapiso`, split kernel, diffusers 0.40.0.

| model | top-1 (T strictly lowest of T/M/U/W) | p vs 1/4 | verdict |
|---|---|---|---|
| A base | 28/30 | < .0001 | USABLE |
| C E1b LoRA | 30/30 | < .0001 | USABLE |
| D E1d gated | 30/30 | < .0001 | USABLE |

- **Learned map reading: not claimed.** C vs A and D vs A are each 2 discordant scenes against 0 (sign p = .25).
- A is USABLE, so by the rule the signal needs no training. That is good for route S but is not evidence for the LoRAs.

Reported, not ruled:
- **T vs each other candidate.** A: T beats M in 29/30, U in 28/30, W in 29/30. C and D: 30/30 for each.
- **Group P (T vs another person).** A 29/30; C and D 30/30.
- **Own-map variant** (each candidate's own R, so the grey area also differs). A drops to 13/30; C and D stay at 30/30.

Where the signal sits (post hoc; read from the jsonl on CPU, not part of the rule):
- **By noise level.** The truth wins mostly at high noise.
  - Per draw, T is strictly lowest:
    - at σ = .94 / .81 / .69 / .56: A 28 / 29 / 27 / 21, C 30 / 29 / 29 / 29, D 30 / 30 / 30 / 29;
    - at σ ≤ .44: A 7–9, C 6–25, D 10–28.
  - This is expected. At low noise the image itself decides the prediction and the map matters little.
- **Dropping the highest σ** leaves top-1 at A 28, C 30, D 29.
- **Using only σ ≤ .44:** A 8, C 14, D 20.
- **Margin.** (Next-best mean loss − T's) / T's: median A 0.016, C 0.114, D 0.123.
  - The base separates the truth by about 2%, the LoRAs by about 12%. A's minimum is negative (−0.003): its two misses are near-ties.
  - So the LoRAs widen the margin about sevenfold. The top-1 rule cannot show this, because A is already near the ceiling.
  - This is descriptive only: the rule tested top-1, not margin.

**A trivial baseline solves the same task (post hoc, 2026-12-14, CPU).**
- Method:
  - per scene, threshold |target − source| (summed over RGB, > 15, 30 or 60), inside the scorer's group-S crop;
  - score each candidate by the IoU of its arm ∪ object mask (`layers_*.npz`) with that difference;
  - take the highest.
- Result: **top-1 30/30 at every threshold.**
- So, given the before image, the true layout is the one that covers what changed, and no model is needed to find it.
- E5s therefore shows only a **necessary condition**: the model's loss responds to the map in the right direction. It is not evidence that the model can parse.
- **Own-map contrast** (reported, post hoc): A 13/30 vs C and D 30/30.
  - "A needs no training" holds only under the shared-union design. With plain map(G_k), the grey area moves with the candidate, and the base is confused by it while the LoRAs are not.
  - Any follow-up should use own maps as its primary measure, because own maps are what search would actually render.

**What this does and does not show.**
- It does show that on renders from the training generator's world, given the before image, the model's own loss ranks the true layout first among coarse alternatives:
  - the other arm;
  - the arm swung ±40°;
  - another person.
- **The checking case only.** The source (before) image was given. A parser working from a single image has no before image, which is the case route S finally needs.
- **Coarse candidates.** The alternatives are 40° swings or a different arm. How fine a difference the loss can resolve (for example ±10–20°) is untested.
- **Renders, not real images.**
- **The base already reads layout here.** The signal may partly be the base model's paint tendency (a flat-colour layout copied from the map matches the target's layout better), rather than semantic reading. For search, either works.

**Consequence (NEXT_STAGE §3.3a).**
- Route S is not closed.
- E5s does not justify the bridge flow (route B): the checking case is solvable by a pixel diff. The bridge stays unstarted until the single-image case is tested.
- The next question for S is the single-image case, with own maps and finer candidates. It needs a design choice first: what goes in the source slot (nothing, grey, or the image itself). With the image itself, the model can copy it and the loss may stop depending on the map.

**E1r stage 1 — adapter trained and checked (user 2026-12-14; `tmp/lora/e1r_adapter/`, 3ca18de). Result: ADAPTER OK, stage 2 may start.**
- **Training:** 1,000 steps in 2.5 h (8.9 s/step), peak GPU 9.4 GB.
  - 4,140 image tokens at step 0. No step clipped (grad norm max 0.34).
  - LoRA B norm 0.33 → 8.7 (step 500) → 12.3.
  - Mean loss by quarter 0.487 / 0.474 / 0.463 / 0.471. This is plain text-to-image with no references, so it is far above the edit runs' ~0.16, and noisy.
  - `train_config.json` lists `r_weight` 3.0 as a constant. `--t2i` weights every token 1.
- **Positive control (paired, blind):**
  - Claude picked the tile closer to the render target in each row before reading the user's ledger. The two agreed on 8/8 rows.
  - With the key, the adapter's tile was picked in **8/8** rows (≥ 7 needed) → **ADAPTER OK**. The key records adapter sha 1a6518ec58d2c296.
- **What the sheet shows** (viewed): every adapter tile draws the generator's own figures (logo T-shirts, jeans, full-body render people in rooms).
  - Most base tiles instead draw a blue toy-like arm or a flat-colour diagram. They follow the map sentence ("the blue shape is where the arm goes") literally, with no map image present.
  - So the control was easy: the base also differs from the render look in following MAP_SUFFIX. The adapter learned both the look and to ignore the sentence without a map, which stage 2 never asks of it.

**E1r stage 2: arm E trained, sanity sheet clean (user 2026-12-15; `tmp/lora/e1r/`, cb954e9).**
- **Run:** `e1r.json` and `train_config.json` name the adapter `/data/lora/e1r_adapter`, sha 1a6518ec58d2c296, which is the hash in the stage-1 sheet's key. So the edit LoRA was trained with the checked adapter.
- **Training:** 3,000 steps in 27.5 h (33.0 s/step), peak GPU 12.9 GB, 12,420 image tokens. Nothing clipped (grad norm max 0.53 at step 0, then ≤ 0.33).
- **Loss:** mean by quarter 0.157 / 0.156 / 0.146 / 0.144, close to E1d's (0.168 → 0.156).
- **Smoke:** no separate 20-step smoke was pushed. The full run's 33 s/step is under the 45 s go rule.
- **LoRA norms:** the logged `lora_A_norm` / `lora_B_norm` sum every `lora_A` / `lora_B` tensor, which includes the frozen adapter. B starts at 12.3, the adapter's own final value.
  - The edit LoRA's B norm alone is about √(22.42² − 12.30²) ≈ 18.7 at step 3,000, near D's 20.7.
  - The adapter's part does not change: it is frozen, and the self-test checks that.
- **Sanity sheet (8 validation pairs, E alone, no adapter; viewed):** objects drawn in the hand in 8/8 (bottle raised, mug, two candles, two bottles, book raised, microphone). Map colour 0/8, R unchanged 0/8.
  - So training did not fail by E1b's rule.
  - As with E1b and E1d, an in-distribution sheet does not predict the real cases. The blind sitting does.

**E1r sitting: blind first pass (Claude, 2026-12-15; `runs/e1/blind_e1r/`, panels pushed in c3c6cec).**
- **Blindness:** `key.json` was pushed together with the panels. It was not opened during the first pass, and the scorer, which reads it, has not been run.
- **Ledger:** 90/90 panels judged by the E1d rubric plus E1r's `degraded` additions. Every panel was viewed, with zoom crops where the call depended on detail.
  - Verdicts: clean 37, degraded 25, residue 11, anatomy 7, no_object 5, wrong_owner 5.
  - Limbs: moved 67, unchanged 14, added 8, removed 1.
  - "map colour" appears in the notes of 13 panels: 11 residue and 2 no_object (0010, 0043). The paint guard counts the phrase in any note, whatever the verdict.
- **Changed after the first look:**
  - 0079 (diploma floating, held by no one) was first written `off_target`.
  - 0062 (blossom sprig floating in her hair) was first written `no_object`.
  - Both were moved to `wrong_owner`, following the rubric text "held by someone else or by no one".
- **Review flags for the user:**
  - Borderline owner/object calls: 0062 and 0079 (above).
  - "map colour" judged by eye: 0004 (pale-green card, phrase absent), 0042 (pale white-blue card, phrase absent), 0043 (bright blue card, phrase present), and 0010 (royal-blue arm, phrase present).
  - A pixel check against the map palette (red 220,30,30; blue 40,80,230) settles little:
    - Requested red objects legitimately match the map red.
    - Two panels come within ±12 of a map colour but are not written "map colour": 0070's flat red flag (+1,409 px within ±12 of map red) and the blue gloves in 0018 and 0064 (+477 and +629 px within ±12 of map blue).
    - The gloves were scored `degraded` without the phrase under the textured-recolour rule.
    - 0043's card is azure, not within ±12 of map blue.
  - Earlier borderline calls: 0012 (thin smooth arm, `degraded`) and 0018 (glove recolour, `degraded`).

## E1r — result (sitting scored 2026-12-15)

**Reading: KILL.** On the primary (reviewed) ledger, E ties C, and every route of the pre-registered rule fails.

**Inputs**
- Ledger: the user's review of Claude's blind first pass (`runs/e1/blind_e1r/ledger.json`, a310ad3). The review changed 17 panels.
- Run log: `runs/e1/generate_map_lora_r.jsonl`. All 30 rows share one setting: LoRA `/data/lora/e1r` (sha d72b1ddf9a8d39fa) and E1r marker adapter sha 1a6518ec58d2c296. That adapter sha is the one the stage-1 positive control checked. Base settings are A's and C's (28 steps, guidance 4.0, seed 0).

**Scores, primary (reviewed ledger)**

| arm | edit-right | within-R fail | clean | degraded | anatomy | map colour |
|---|---|---|---|---|---|---|
| A base + map | 18/30 | 12/30 | 14 | 4 | 1 | 8 |
| C E1b LoRA | 20/30 | 10/30 | 5 | 15 | 5 | 1 |
| E E1r (adapter dropped) | 20/30 | 10/30 | 7 | 13 | 6 | 4 |

**The rule, step by step**
- **PASS:** E's edit-right is 20 < 24, so it fails.
- **Paint guard:** E's map colour (4) is below A's (8), so it does not trigger.
- **SUPPORTED:** needs E to beat C on `clean`. Result b=5, c=3 (b−c = 2 < 4), one-sided sign p = 0.363. Within-R is E 10 vs C 10.
- **Outcome:** with no other route passing, the reading is KILL.

**First pass, reported beside the primary**
- Reading: also KILL.
- A: 19 edit-right, 11 within-R fail, 17 clean, map colour 8.
- C: 22, 8, 8, map colour 1.
- E: 21, 9, 12, map colour 4.
- E vs C on clean: b=8, c=4, p = 0.194.

**How the review moved the arms** (counted after unblinding)
- Verdict changes: E 9, C 4, A 3.
- 8 of E's 9 changes went down. Most were `clean` → `degraded` (mis-shaped umbrellas, a balloon not gripped, an odd hand shape) or → `anatomy`. One went up: monet1-bouquet, `degraded` → `clean`.
- So the first pass's edge for E on `clean` (12 vs 8) mostly came from flaws the review caught. The two readings agree on KILL.

**What the arms show**
- **The adapter moved the look a little:**
  - E's map colour, 4/30, sits between C's 1 and A's 8.
  - Its clean count, 7, is a little above C's 5.
- **It did not remove the defects the adapter was meant to fix.** Thin or smooth arms, flat card or plate objects and recoloured gloves appear in C and E alike.
- **Per-scene agreement:** E and C get the same verdict in 16 of 30 scenes.
- **C reproduces across sittings:** C's numbers in E1d were 21/9 on the reviewed ledger, and 20/10 here.
- **Interpretation:** dropping a render-look adapter at test does not stop the edit LoRA from drawing objects the render way.

**Consequence:** as pre-registered, the image side stays closed except route 3 (real targets with sources built in reverse). Route 3 needs its own pre-registration.

## E1q — maps drawn to a standard, plus check-and-redraw (rule written 2026-12-15, before any E1q map or image)

**Question.** Are the E1 failures partly the maps' fault, and does a draft-check-redraw loop fix the rest, with no new training? This is an inference-only test of the C LoRA (E1b) and the base.

**Why (post hoc, from data already seen; motivation only, not evidence).**
- *Gemini test (user, 2026-12-15).* Gemini, given only text, also kept the old arms on the alps6-guitar case: four arms, the same failure as our C and E. It fixed this after one corrective text turn.
  - Pixel check: outside the edit, Gemini's first output equals the source at the WebP-recompression floor (mean |Δ| 0.84 vs floor 0.85 after a 3 px blur). The second output drifts on the faces (1.52).
  - So its output is a full-frame redraw that copies unchanged content almost exactly. Errors accumulate across turns.
- *The hand-drawn layers, all 30 overlays viewed.*
  - `new` is a thin centre-line stroke with a dot for the hand: no arm silhouette, no hand shape.
  - `old` often covers only the hand, not the whole arm that moves. Examples: alps6-guitar, where the arms on the friends' backs are outside R; yama1-umbrella, where the pointing hand stays; grad3-diploma.
  - Several objects are drawn under real size: the guitar is ukulele-sized, and the mug, tea and ice cream are small. On the guitar case, A, C and E all drew a ukulele exactly in the red blob.
  - Measured on the drawn layers: new-arm width / target height has median 0.05 (0.03–0.08).
- *Public facts about Nano Banana* (researcher report; only snippets of Google's pages were reachable):
  - It is native to the Gemini model.
  - The Pro version always "thinks", and may draw up to two interim images before the final one.
  - Nothing is published about how it keeps unchanged regions.

**Map standard (fixed now; the user redraws all 30 `.ora` files to it into `runs/e1/layers_q/`, before any E1q image).**
- **H** = the target's head height. For stylised figures (anime, big heads), use 1/7 of the figure's standing height instead.
- **`obj`:** the whole silhouette at real size, including the part the hand covers. Approximate sizes, in H:

  | object | size |
  |---|---|
  | umbrella canopy | width ≈ 4 |
  | guitar | length ≈ 4.3 (body ≈ 2 wide) |
  | trophy | height ≈ 2 |
  | bouquet, basket | ≈ 1.5 |
  | balloon, lantern, book (tall side), helmet, branch spray | ≈ 1.3 |
  | flag cloth | ≈ 1.5–3 wide |
  | football, soccer ball, candle, wine glass, microphone, diploma roll | ≈ 0.9–1.3 |
  | ice cream, camera, mug | ≈ 0.5–0.8 |
  | teacup | ≈ 0.4 |

- **`new`:** the arm's silhouette, not a stroke: upper arm (if it moves), forearm and hand.
  - Width at least that of the person's own other arm at the same part, sleeve included.
  - The hand is a filled hand shape of palm length ≈ 0.75 H, overlapping the object where it grips.
  - Both arms if the object is held in two hands.
- **`old`:** every pixel of every arm or hand of the target that is not in its final pose, from the shoulder down. This includes arms across other people's shoulders or backs, a pointing hand, and a hand on a strap.
  - `repose` becomes true wherever `old` is non-empty.
- **`extra`:** as before (moving joints, cast shadows), plus any torso area whose outline changes.
- **Check before freezing:**
  1. Claude views overlay sheets of all 30 and lists deviations from this standard.
  2. The user fixes them.
  3. A one-line amendment records the sha256 of each `.ora` file.
  4. Only then is any image generated.
- **Leakage, stated:** the drawer has seen all earlier outputs on these 30 cases, so the redraw is not blind. That is why the held-out set below exists. `bench/attach_cases.json` has only 2 unused hold cases (one is the excluded airforce case), so the held-out set needs new photos.

**Arms** (all FLUX.2-klein-base-4B, E1 crop-window inpaint, 28 steps, guidance 4.0; the C LoRA is the E1b checkpoint already used):
- **C0:** C on the old maps. The existing `out_map_lora` images, re-judged in this sitting.
- **Aq:** the base (A's E1b-zero setting) on the new maps, seed 0.
- **Cq:** C on the new maps, seed 0.
- **Cv:** C on the new maps with check-and-redraw. This is the primary arm. The steps:
  1. **Round 0:** seeds 0–3. Seed 0's image is Cq's, reused.
  2. **Checker:** a VLM sees the source crop, the output crop and the instruction, and answers in JSON:
     - (a) the object is held in the target's hand;
     - (b) no extra or leftover arm or hand on the target (if there is one, also its box);
     - (c) the object is complete and of plausible real size;
     - (d) no flat solid colour patches in the edited area.

     Score = the number of good answers, 0–4.
  3. If the best round-0 score is 4, stop.
  4. **Round 1 (once):**
     - If (b) failed on the best candidate and a box was given, add (box ∩ the target's VLM box, dilated as R) to `old`, rebuild R and the map, and run seeds 0–3 again.
     - Otherwise run seeds 4–7 with the same map.
  5. **Final pick:** the highest score over all candidates. Ties go to round 0 first, then the lowest seed.
  6. At most 8 images per case. The log records every candidate's answers, the round and the pick.
  - The sitting shows only the final image.
- **Checker (frozen now).**
  - Model: `Qwen/Qwen2.5-VL-7B-Instruct`, the `--vlm-repo` default already on disk. Greedy decoding.
  - Input: the source crop and the output crop over the same window, in that order.
  - Prompt, verbatim, with `{instruction}` filled in:

    > Image 1 is the original. Image 2 is an edit of it. The requested edit was: "{instruction}". Answer about the person the edit names, in Image 2 only, as JSON with exactly these keys: {"held": true if that person holds the requested object in their own hand, else false; "extra_arm": true if that person has an extra, duplicated, detached or leftover arm or hand, else false; "extra_arm_box": [x0,y0,x1,y1] in Image 2 pixels around that arm if extra_arm is true, else null; "complete": true if the object is complete and of a plausible real-world size for that person, else false; "flat_patch": true if the edited area contains a flat, untextured patch of solid blue, red or grey, else false}. Output only the JSON.

  - Score = `held` + (not `extra_arm`) + `complete` + (not `flat_patch`), from 0 to 4. Unparseable output scores 0.
- **Checker gate** (habit 1: score the metric on ground truth first). Before any Cv image, run the checker on the 120 distinct outputs already judged in reviewed ledgers:
  - A (`out_map`), C (`out_map_lora`), D (E1d) and E (E1r).
  - A and C appear in both sittings. Their verdict is taken from the E1r reviewed ledger, which uses the later rubric.
  - **Gate:**
    - (i) the outputs it scores 4 have an ok rate (edit-right and no within-R failure) at least 15 points above the overall ok rate;
    - (ii) `extra_arm` flags at least 50% of the reviewed `anatomy` outputs;
    - (iii) `extra_arm` flags at most 25% of the outputs reviewed `clean`.
  - **Gate fails:** Cv is not run, and "checker inadequate" is the result for that factor. One alternative VLM (the user's choice) may be gated once, on the same 120 with the same prompt.
  - Neither the prompt nor the score changes after the gate. The 120 come from the same 30 cases, which is a known optimism.
- **Held-out H (reported, not ruled):** the user may add 8–10 new hold cases (new photos, not seen by any model), with layers drawn to the standard before any image.
  - C0 cannot exist there, so C on stroke-style layers is drawn by the old habit as a reference. Cq and Cv run as on the 30.

**Sitting.** One blind sitting of 120 panels: C0, Aq, Cq and Cv on the 30 cases.
- Shuffled with `SHUFFLE_SEED + 11`, with new panel ids. `key.json` stays unopened until the reviewed ledger is pushed.
- **Rubric:** E1r's, unchanged: `degraded` with the E1r additions; "map colour" in the notes for map paint; `wrong_owner` covers held by no one.
- **Order:** Claude's blind first pass, then the user's review. The reviewed ledger is primary; the first pass is reported beside it.
- **Blinding limit:** new-map arms draw bigger objects, so they may be told apart from C0.

**Rule.**
1. **PASS:** Cv has edit-right ≥ 24/30 and within-R ≤ 7/30.
   - The image side reopens with an inference recipe (maps to the standard plus check-and-redraw) and no new training.
   - If Cq alone also passes, the recipe is the maps alone.
   - Route 3 is then deferred for hold edits.
2. **Paint guards, one per factor:**
   - Cq's map colour > C0's + 3 → KILL of the maps factor. The larger red and blue areas let paint through.
   - Cv's map colour > Cq's + 3 → KILL of the loop. Picking by score let paint through.
3. **SUPPORTED, not enough:**
   - (maps) Cq beats C0 on ok (edit-right and no within-R failure): b − c ≥ 4, one-sided sign p ≤ .05;
   - and/or (loop) Cv beats Cq on ok by the same test.
   - Each supported factor is kept for route 3's test arms. Any next step is pre-registered first.
4. **Otherwise KILL:** neither better maps nor checking moves the 30. Route 3 goes ahead as written in NEXT_STAGE.
- **Reported:** Aq vs Cq on clean and ok; the first-pass reading; per-domain counts; the checker log (rounds, how often round 1 ran, score vs reviewed verdict); the held-out H counts.

**Cost.** Cq and Aq: 60 images (≈ 2 min each, ≈ 2 h). Cv: at most 210 new images (≈ 7 h) plus ≤ 240 checker calls. The gate: 120 checker calls. Plus one 120-panel sitting, and the user's redraw of 30 layer files.

**Amendment (2026-12-15, same day, before any E1q map, layer file or image).** These are advisor-found gaps:
- the checker model and prompt are frozen above, rather than "fixed after the gate";
- the gate covers 120 distinct images, not 180;
- the paint guard is split per factor;
- the gate's criterion (iii) caps false alarms on `clean`.

**Not done yet.** Code (`--layers-dir`, the checker and gate, the Cv loop, the E1q panels and score), its CPU self-test, and the commands. These follow once the user accepts this rule.

**E1q superseded (2026-12-16, the user, before any E1q map or image).** The hand redraw and the VLM checker loop are dropped. The user is not a painter, and VLMs miss errors in busy final images. The better-maps question moves to E1y: Claude draws the maps with code. See NEXT_STAGE "Draft level". Nothing from E1q was run.

## E1x — why does the detail model fail? (categories fixed 2026-12-16, before any failure was classified)

**Question.** For each reviewed failure, is the cause the map or the model? This decides whether better maps (E1y) or better training (route 3, draft-reading data) comes first.

**Scope.**
- The 120 distinct outputs with reviewed verdicts: A, C and E from the E1r reviewed ledger, and D from the E1d reviewed ledger.
- Every output whose reviewed verdict is not `clean` is classified.
- `clean` outputs are skipped.

**Display.**
- For each case, one sheet: source crop | map crop | the failed outputs, each with its reviewed verdict and limb.
- The arm labels are hidden and the order is shuffled per case (seed 20261216), so the cause is judged without knowing the model.
- Claude classifies first. The user reviews. The reviewed classification is primary.

**Causes. Exactly one primary per output** (the cause whose fix would most likely turn the output clean), plus an optional secondary:
- **M1 map wrong:** the map's content contradicts the instruction or the scene. Examples:
  - `old` misses an arm or hand that has to move, and the output keeps it;
  - the object is drawn at the wrong size or shape for its kind;
  - the arm is too short to reach, or belongs to the wrong person.
- **M2 map unclear:** a human cannot tell from the map what pose or object is meant (overlapping strokes, an object that cannot be identified).
- **F followed too literally:** the map is roughly right, but the output copies its crude shape:
  - a stroke-thin arm;
  - a dot-sized or missing hand;
  - an object cut to the blob's outline, or of the blob's wrong size.
- **I map ignored:** the output does not follow a readable map (the object elsewhere or missing, the arm in another pose), with no paint.
- **K model can't draw it:** the map is adequate and followed; the failure is in rendering (fingers, grip contact, texture, style mismatch, plastic or flat shading not traceable to the map's shape).
- **P map paint:** the map's flat colours are copied into the output.
- **G region or composite:** R is too small, so the object is cut at R's edge, or a seam or blend artifact.

**Report.**
- Counts per cause, overall and per verdict.
- Map-side share = M1 + M2 + F.
- Model-side share = I + K + P.
- Region = G.

**Reading (fixed now; descriptive, so no kill rule, but the decision it drives is fixed):**
- Map-side ≥ 50% of failures → E1y (Claude-drawn construction maps) runs before any new training.
- Model-side ≥ 50% → E1y is still run as a cheap check, and draft-reading training / route 3 is prioritised.
- F alone ≥ 25% → the "trained to trace" diagnosis is supported, and step 3 of the draft-level plan (training on coarser-than-target maps) gets priority.

### E1x — result (Claude's first pass, 2026-12-16; waiting for the user's review)

All 91 non-clean outputs were classified on the hidden-arm sheets. The arms were unmasked only after the last line was written. Ledger: `runs/e1/e1x_causes.json`, one row per output with case, arm, reviewed verdict, primary and secondary cause, and a note.

**Primary cause, all 91**

| cause | n |
|---|---|
| M1 map wrong | 30 |
| F followed too literally | 25 |
| M2 map unclear | 15 |
| P map paint | 16 |
| K model can't draw it | 3 |
| I map ignored | 2 |
| G region | 0 |

- **Map-side (M1+M2+F): 70/91 = 77%.**
- Model-side (I+K+P): 21/91 = 23%.
- F as the primary cause: 25/91 = 27%. F as primary or secondary: 58/91.

**By verdict (primary)**
- degraded 49: F 25, M1 12, P 5, M2 4, K 3
- anatomy 17: M1 11, M2 6. Nearly every case is an `old` layer that covers only the hands, so the original arm stays and a third arm appears; the rest are arm strokes that do not reach a shoulder.
- no_object 9: M1 7, P 1, I 1. A cup, mug or trophy drawn as a rectangle comes out as a blank card.
- residue 10: P 10
- wrong_owner 6: M2 5, I 1. A floating hand, or an arm stub with no body.

**By arm (map-side / model-side)**

| arm | map-side | model-side | of which P |
|---|---|---|---|
| A (base) | 4 | 12 | 9 |
| C | 23 | 2 | 2 |
| D | 25 | 2 | 2 |
| E | 18 | 5 | 3 |

The base model fails mostly by pasting map colours. The trained arms almost never do; they fail by drawing what the map says. That is the "trained to trace" pattern.

**Recurring map faults** (from the notes):
1. `old` covers only the hand: guitar, grad3, yama1, icecream.
2. Objects drawn as plain rectangles, ellipses or a disc on a stick, so the output is that shape: a mug as a card, a trophy as a board, a ball as an egg, a branch as a lollipop, a book as a box, a flag as a flat panel.
3. The arm is a thin stroke, or only a dot for the hand, with no shoulder.
4. Overlapping arm and object strokes whose meaning cannot be read: mic, lantern, davinci candle.

**Reading (pre-registered rule):**
- Map-side 77% ≥ 50% → **E1y (Claude-drawn construction maps) runs before any new training.**
- F 27% (25/91) ≥ 25% → the trained-to-trace diagnosis is supported, **provisionally**. Moving 3 rows from F to M1 would put it under the line. The 58/91 "primary or secondary" count is descriptive only, not the pre-registered statistic. Step 3 of the draft-level plan (training on coarser-than-target maps) gets priority after E1y.

**Caveats:**
- One rater. The line between M1 (the shape is wrong for the object) and F (the shape is fine but copied literally) is soft, so their split is less certain than the map/model split.
- K is probably undercounted, because a map fault was always preferred when one was visible.

### E1x — reviewed (user, 2026-12-16): readings confirmed

The user changed one cause. tsurugi-umbrella c went from K to F, with K as secondary: "the arm follows the thickness, length and shape of the map". Five notes were also edited, with no change of cause:
- alps4-flag a and b: "huge arm".
- alps4-flag c: "perfect arm".
- hsm2-bouquet a: "fingers slightly long; others fine".
- hsm2-bouquet c: "generally fine".

The reviewed classification is primary:
- M1 30, F 26, M2 15, P 16, K 2, I 2.
- **Map-side 71/91 = 78%. Model-side 20/91.**
- F = 26/91 = 29%.
- By arm, map-side vs model-side: A 4 vs 12, C 23 vs 2, D 25 vs 2, E 19 vs 4.

**Readings (pre-registered):**
- E1y runs before any training.
- The trained-to-trace diagnosis is supported, so coarser-map training gets priority after E1y.
- The F reading still holds if both hsm2-bouquet outputs the user calls near-fine are dropped: 24/89 = 27%.
- The ledger `runs/e1/e1x_causes.json` now carries the reviewed causes. `first_primary` keeps Claude's first pass.

## E1y — maps drawn to a storyboard standard by Claude (pre-registered 2026-12-16, before any map is drawn)

**Question.** E1x found that 78% of failures come from the maps. If the maps are drawn the way a storyboard draws a scene, does the trained map LoRA C give clean edits more often, at zero shot and with the region held fixed? A storyboard-standard map is simple, but readable on its own: a posed arm with real width that starts at a shoulder, a hand, the object's real silhouette at real scale, a clear front/behind order, and the old pose removed.

**What Claude changes, and what it keeps.**
- Kept from the user's layers (`runs/e1/layers/*.ora`, which are not modified):
  - the person;
  - the hand target (the end of the `new` stroke);
  - the object's placement (the `obj` centroid);
  - the `extra` layer.
- Changed by Claude:
  1. **`old`** covers the whole arm that has to move, from shoulder to hand. This is the E1x anatomy fix.
  2. **`new`** becomes a posed arm: shoulder, elbow and wrist read off the source; upper arm and forearm as tapered shapes, sized to the person; a hand shape that grips the object.
  3. **`obj`** becomes the silhouette of its kind (umbrella, flag on a pole, mug with a handle, guitar, and so on), sized against the person's head or hand.
- Each case's construction is stored as a JSON spec, `bench/e1y_specs.json`, and rasterized to `runs/e1/layers_y/`. Filled palette only: no outlines, because E1m showed the base model traces them.

**One region per case, shared by both new conditions.**
- R_y = disk_dilate(old_y | extra | new_stick | obj_stick | new_y | obj_y, d), with the same d as before.
- The crop window is recomputed from R_y, and the generator checks that R_y lies inside it.
- Stick and construction maps use the same R_y and the same window, so the only difference between them is the paint inside R.

**Conditions** (base-4B with the E1b LoRA, from `runs/e1/generate_map_lora.jsonl`: `/data/lora/e1b`, 28 steps, guidance 4.0, seed 0, `MAP_SUFFIX` unchanged):

| condition | map | R |
|---|---|---|
| **C0** | the user's stick map (existing `out_map_lora` outputs, re-judged) | the original recipe R |
| **Cs** | the user's stick `new`/`obj` | R_y (with the whole-arm `old`) |
| **Cy** | Claude's construction `new`/`obj` | the same R_y |

- Cs vs C0 measures the `old`/region fix. This comparison is reported only, because the region changes too.
- **Cy vs Cs** measures map shape alone. **This is the primary comparison.**

**Legibility gate (before any generation).**
- The rater is the user. Claude drew the maps, so Claude can't rate them.
- 60 map crops: 30 stick and 30 construction, shuffled together (seed 20261217). No prompt and no source image beyond what the map itself shows.
- For each map the user writes three things:
  1. who: which person;
  2. which hand;
  3. what object.
- A map counts as legible when all three match the instruction.
- Stick maps are scored too. That is the manipulation check.
- Gate:
  - Cy legible ≥ 24/30, **and** Cy − Cs ≥ 6.
  - Construction maps that fail may be redrawn **once**, and only those are re-rated.
  - If the gate still fails, E1y stops without generating: Claude's drawing is not at storyboard level. That result is recorded.

**Sitting.**
- 90 blind panels (C0, Cs, Cy), shuffled with seed 20261209, in `runs/e1/blind_e1y`.
- E1r's rubric and its `degraded` standard. "map colour" in notes for flat map paint.
- Claude does a blind first pass. The user's review is primary.
- All 30 cases, including army-flag.

**Rule (fixed now). Paired counts are Cy vs Cs on `clean`, as in E1d/E1r:**
1. **PASS:** Cy edit-right ≥ 24 and within-R ≤ 7 (E1b's bar). Construction-level maps become the standard for the drafting interface, and the image side reopens on them.
2. **KILL (paint guard):** Cy's map-colour count > Cs's. Detailed shapes invite more copying.
3. **SUPPORTED:** Cy beats Cs on clean (b − c ≥ 4, one-sided sign p ≤ .05) and Cy's within-R ≤ Cs's + 3. Better-shaped maps help. Adopt the standard, then step 3 (draft-reading training) to close the rest.
4. **Else KILL:** map shape alone does not fix C at zero shot. Go to step 3, then route 3.

**Expected pattern, written down now:**
- Shape should reduce `degraded` and `no_object` (Cy vs Cs).
- The `old` fix should reduce `anatomy` (Cs and Cy vs C0).
- Flat, untextured objects may persist even with good silhouettes, because C was trained to trace map shapes. If they do, that points to step 3. It does not count against the maps.

**Commands (GPU; for the user to run, once the legibility gate passes):**

    python bench/e1_inpaint.py --generate --followup e1y_stick --lora /data/lora/e1b
    python bench/e1_inpaint.py --generate --followup e1y_constr --lora /data/lora/e1b
    python bench/e1_inpaint.py --panels --followup e1y      # runs/e1/blind_e1y, 90 panels
    python bench/e1_inpaint.py --score --followup e1y

### E1y — maps drawn (amendment, 2026-12-16, before any generation)

- The specs are in `bench/e1y_specs.json`: 30 cases, each with an old-arm chain, a posed arm with a hand, and an object kind, position, size and angle. The drawing code is `bench/e1y_maps.py`.
- To rebuild: `python bench/e1y_maps.py --build`. This writes `runs/e1/layers_y/`, `runs/e1/regions_y/` and `runs/e1/regions_y.json`. Then `--check` asserts the following:
  - Cs and Cy share R_y and the window.
  - The shapes lie inside R_y.
  - The palette is exact.
  - The maps equal the source outside R.
- The legibility kit is in `runs/e1/e1y_legibility/`: 60 shuffled crops (seed 20261217).
  - The user fills `answers.json` (who / which hand / what object). They do not open `key.json`.
  - Claude then writes `marks.json` (ok per map), and `python bench/e1y_maps.py --score-legibility` applies the gate.
- The side-by-side previews (source | stick | construction) are not committed until the rating is done, because seeing the pairs would bias the stick ratings.
- No rule, threshold or condition changed from the pre-registration above.

### E1y — legibility marking rule (amendment, 2026-12-16, before any answer exists)

Claude marks each answer `ok` only if all three parts are right. No partial credit.

- **who.** The answer singles out the instructed person by any means: position ("front centre", "right girl"), clothing, or description. It fails if it names a different person or nobody.
- **which hand.** The answer gives the subject's own left or right, not the side of the image. It is right if it matches the instruction, or, where the instruction says only "raised hand" or similar, the hand the drawn arm belongs to. For two-handed objects (guitar, trophy), "both" is also right.
- **object.** Accepted synonyms per kind:

| kind | accepted |
|---|---|
| flag | flag, banner, pennant |
| umbrella | umbrella, parasol |
| wine glass | wine glass, glass, goblet |
| mug | mug, cup |
| teacup | teacup, cup |
| guitar | guitar, ukulele |
| ball / football | ball, football, soccer ball, rugby ball |
| helmet | helmet |
| trophy | trophy, cup |
| diploma | scroll, diploma, rolled paper, baton |
| balloon | balloon |
| bouquet | bouquet, flowers |
| branch | branch, flowers, twig |
| mic | microphone, mic |
| candle | candle |
| lantern | lantern, lamp |
| book | book |
| camera | camera |
| ice cream | ice cream, cone |
| basket | basket |

  Anything else is wrong. "Blob", "something" and "don't know" are wrong.
- **Blind marking.** Claude marks from a view showing only map id, case id and instruction against the answer. The stick/construction column is removed.

**Order caveat.** Each scene appears twice, and the second map of a pair can be answered from memory. With seed 20261217, 18 of the 30 pairs show the stick map first. That order favours the construction map.

There is also a second bias. The user drew the stick maps and has seen every instruction during the E1x review, which inflates the stick score. The two biases point in opposite directions.

The gate rule is unchanged. A result within about 2 of either threshold is to be read with this caveat in mind.

### E1y — legibility rater changed (amendment, 2026-12-16, before any answer exists)

The user had already seen every map and every case instruction, so a rating by the user would measure memory, not legibility.

The rater is now a fresh worker subagent:
- no conversation context;
- it is given only a scratch copy of the 60 map PNGs and the rating instructions;
- it is told not to read the repository, `key.json`, specs or instructions.

**Caveat.** The rater is the same model family as the drawer, and it is not a human. A pass shows that the maps are legible to a fresh model reader, which is the reader that matters for a VLM-drafted pipeline.

Marking rule and gate unchanged.

### E1y — legibility result (2026-12-16): gate FAIL as registered

The rater was a fresh blind worker. Its answers are in `runs/e1/e1y_legibility/answers_worker.json` and the marks in `marks.json`.

| part right | construction | stick |
|---|---|---|
| who | 25/30 | 25/30 |
| hand | 12/30 | 12/30 |
| object | **29/30** | **16/30** |
| all three (gate) | **10/30** | **5/30** |

**Gate:** construction must reach ≥ 24 and Cy − Cs must be ≥ 6. Construction scored 10 and the margin is 5, so the gate **FAILS**.

**Object, split by which map of a pair came first.**
- Construction seen first: 11/12 right. Stick seen first: 10/18.
- Construction seen second: 18/18. Stick seen second: 6/12.

So the object advantage does not come from memory.

**Reading.** The failure comes from *hand*. The worker answered "?" on 34 of the 60 maps, and the two styles scored the same, 12 vs 12. A tight crop of a person seen from behind, or only partly visible, often cannot show which of the person's own hands is holding the object. This looks like a flaw in how legibility was measured, not evidence about the drawings. *Who* is the same for both styles because it is a property of the case.

The one place where the drawings do differ is *object*, by +13, and that is what E1y was built to test.

One real drawing error turned up: on army-flag the arm is drawn on the soldier's own left, but the instruction says right hand. This is an M1 (map wrong), and it is fixed in any redraw.

**Marking caveats.**
- Marking was **not blind** to the drawing style, as had been pre-registered. Claude marked from a list sorted by case, and the stick-map wrong answers are recognisable.
- Where the instruction names no hand, a named hand was accepted without checking it against the drawn side.
- *Who* was marked by one standard: an appearance that contradicts the instruction is wrong, while position is read relative to the crop.

**Decision for the user (not yet taken).** Either follow the registered rule (redraw the failing construction maps once, then re-rate), or amend the hand criterion. A redraw cannot fix a hand answer limited by the crop. Any re-rating uses a new worker, because a274a01a has now seen all 60 maps.

### E1y — legibility re-rate with full scene (amendment, 2026-12-16, user's choice, before any re-rate answer)

**Correction to the result above.** The army-flag map is *not* a drawing error. The soldier faces the camera, so the hand drawn on image-left is his own right, which matches the instruction. The first rater's "seen from behind" was a misreading of the tight crop. That is the same limitation that this re-rate addresses.

**Re-rate kit.** Built with `python bench/e1y_maps.py --legibility --context` into `runs/e1/e1y_legibility_ctx/`:
- the same 60 maps, in the same order, from the same seed (`key.json` is byte-identical);
- each panel shows the unedited full scene with the edit window boxed in yellow, beside the map crop.

**Rater.** A new fresh worker, not a274a01a. It sees only scratch copies of the 60 panels.

**Marking rule.** Unchanged from above, with these clarifications:
- *hand* is checked against the instruction on the six cases that name one:

| case | hand |
|---|---|
| army | right |
| kon2 | right |
| rambrandt1 | left |
| rambrandt2 | left |
| spb1 | left |
| yama3 | left |

- On the other cases any named hand (not "?") is accepted, as in the first rating.
- *who* is wrong when the stated appearance contradicts the instruction. Position is now read from the full scene.
- Marking is done by a separate fresh worker. It sees each map id with its instruction, the answer and this rule, but not the drawing style and not the maps. That makes the marking blind to drawing style.

**Gate unchanged:** construction ≥ 24/30 and construction − stick ≥ 6. If it fails, the pre-registered redraw follows, then E1y stops.

### E1y — legibility re-rate result (2026-12-16): gate PASS

The rater was a fresh worker that saw the full scene beside each crop. A second fresh worker marked the answers blind to drawing style. Files: `runs/e1/e1y_legibility_ctx/answers_worker.json` and `marks.json`.

| part right | construction | stick |
|---|---|---|
| who | 29 | 29 |
| hand | 29 | 29 |
| object | **28** | **15** |
| all three (gate) | **26/30** | **14/30** |

**Gate:** construction 26 ≥ 24 and margin 12 ≥ 6, so the gate **PASSES**.

**Presentation order.** Construction scored 10/12 when its map came first in the pair and 16/18 when second. Stick scored 9/18 first and 5/12 second. The margin does not come from order.

**With the full scene shown, hand became readable for both drawing styles:** 12 → 29 of 30 for each. This confirms that the first FAIL came from the crop.

**Construction failures:**
- rambrandt2-book: answered right hand, but the instruction says left.
- yama3-icecream: read as "microphone".
- rambrandt1-lantern: read as "bottle".
- hsm1-balloon: the rater named a man. Its stick map of the same case passed on who, so this one is rater noise.

**Stick object misreads:** 15 of 30. The rectangles were read as book, sign board or banner. The ellipses were read as ball or balloon.

**Next:** generate Cs and Cy as registered.

**Pre-generation checks (2026-12-16).**
- For all 60 case × condition pairs, the map that generation builds through `e1y_inputs` is pixel-identical to the map that was rated.
- A CPU dry run with a stubbed pipeline, writing to a scratch root, ran the following path end to end: `--generate --followup e1y_stick`, then `e1y_constr`, then `--panels --followup e1y`. It produced 90 panels, 30 each for C0/Cs/Cy, across 30 cases.

**rambrandt2-book.** The rater named the right hand for both drawing styles, but the map is correct. Tulp faces the viewer, so the arm drawn from image-right is his own left, which matches the instruction. The rater misread it. The maps were left unchanged after the gate.

**alps6-guitar R fix (2026-12-16, user-spotted, before generation).**
- The boy's old right hand, resting on the red-haired girl's far shoulder, was outside R_y. The `old` layer stopped where the arm passes behind her neck. A second `old` chain now covers the re-emerging forearm and hand: `bench/e1y_specs.json`, points (1205,560)→(1262,640). Rebuilt with `--build --only 5`: R 0.104 → 0.112 of the image, window (355,346,1414,1119). `--check` OK.
- R_y and its window are shared by Cs and Cy, so both arms change equally. The blue and red layers are unchanged, so the legibility result stands. The rated kits are kept as they were rated.
- Claude then audited all 30 R_y outlines on the source images for other uncovered parts of a moving arm. None were clear. grad3-diploma is uncertain: a hand outside R at the linked arms on image-right may be the neighbour's.

## E1y-attn — where do the new pixels read from: prompt, map, or both? (written 2026-12-16, before any run)

**Why.** The user asked for attention heat maps for three conditions: prompt only, map only, and map + prompt. E1x put 78% of failures on the map side, with F (followed too literally) at 29% and P (map paint) at 18%. The question is whether the model reads the map as a cell-by-cell pixel template or as a layout.

**Probe.** `bench/e1y_attn.py`.
- It wraps diffusers' `dispatch_attention_fn` (the method of `klein_grounding_probe.py`) and runs the real `e1_inpaint.inpaint` path: R_y, window, 28 steps, guidance 4, seed 0.
- The stock output is unchanged; the self-test checks this bit for bit.

**Conditions.**

| condition | prompt | map | tokens |
|---|---|---|---|
| prompt | recipe prompt only | none | `[text\|out\|src]` |
| map | `MAP_SUFFIX` alone, no instruction (`--map-text empty` gives `""`) | yes | `[text\|out\|src\|map]` |
| both | the E1y setting | yes | `[text\|out\|src\|map]` |

Text mass is split into instruction, suffix, chat template and pad. Text is padded to 512 with no mask, so pad tokens absorb mass.

**Primary statistic.** Out tokens inside R, cond pass, averaged over heads, all blocks and all steps: the mass on the prompt (instruction + suffix) vs the mass on the map. Per-block and per-step curves are exploratory.

**Secondary statistics.**
- Map locality: the mass on the 3×3 map cells around a token's own cell, compared with the uniform 9/n.
- Where the object noun's attention lands.
- Which map cells R reads: blue, red or grey.

**Positive control.** Out→source 3×3 locality must clearly exceed uniform in the summary. If it doesn't, the token indexing is wrong and none of the maps are read.

**Readings (descriptive; no plan changes on this alone).**
- In `both`, if R rows put several times more mass on the map than on the prompt, and the map mass is local (3×3 ≫ uniform), the map is being copied as a pixel template. That supports F/P being caused by the map, and favours coarser maps or anti-copy training (step 3).
- If the prompt mass is at least the map mass and the object word lands outside the red region, the prompt overrides the map. That supports I (map ignored).

**Sequencing.**
- The default runs base-4B, which is not in the E1y sitting.
- With the E1b LoRA and seed 0, the probe reproduces the Cs/Cy outputs exactly. So `--lora` runs only after Claude's blind first pass on `blind_e1y` and the user's review, so that the first pass stays blind.
- Default cases: alps4-flag, byern-trophy, kon1-tea and rambrandt1-lantern, with construction maps. The probe writes only under `runs/e1/attn/`.

    python bench/e1y_attn.py --run                       # base, constr maps, 4 cases, 3 conditions
    python bench/e1y_attn.py --run --map stick           # same with the stick maps
    python bench/e1y_attn.py --render runs/e1/attn/base_constr
    python bench/e1y_attn.py --render runs/e1/attn/base_stick

## Identity failures across all judged sittings (2026-12-16, user's question; from the ledgers + keys)

1333 judged panels were read. `identity` means the referent's face or body changed beyond the edit, or merged with someone. It is 4th or 5th in "first that applies", so these counts are lower bounds.

| where R is | identity verdicts |
|---|---|
| E1 instance mask (whole person) | 9/30 |
| E1 bbox | 15/30 |
| E1 vlm box | 5/29 |
| qwen plain (whole image, no mask) | 19/70 |
| fresh crop-box | 4/71 |
| E3 sittings (5 sittings, all arms) | 5/620 |
| E1 recipe (tight arm R + exact paste-back) | **0/30** |
| every map sitting (E1b, E1d, E1m, E1r, map, wide: 480 panels; verdict available) | **0/480** |

**Reading.**
- Klein does change identity when it is allowed to repaint the person. A tight region plus `composite_exact` prevents this by construction, because the face is rarely inside R.
- The notes in the map sittings mostly say "face kept". The only near-identity problems there are seams: hair smeared where R meets the source (yama4), and a branch placed on the hair (kon2).
- **Consequence for the next design:** whatever is *drawn* (for example, a whole figure), the *repainted* region must stay tight.

## E1y-attn — result, base model (2026-12-16; user's run, diffusers 0.40.0; 4 cases × 3 conditions × {constr, stick})

`runs/e1/attn/base_{constr,stick}/`: panels, `summary.json`. Only the base model was run; it is not in the E1y sitting. Attention is not causation, and with 4 cases this is descriptive.

**Positive control passes.** Out→source 3×3 locality is 0.044, against a uniform 0.0034 (13×). The indexing is right.

**Primary.** R rows, cond pass, all blocks and steps:

| condition | instr | suffix | template | pad | out | src | map | map 3×3 |
|---|---|---|---|---|---|---|---|---|
| prompt | .023 | — | .088 | .263 | .530 | .096 | — | — |
| map | — | .029 | .084 | .263 | .493 | .074 | .057 | .024 |
| both (constr) | .017 | .023 | .089 | .245 | .508 | .089 | .029 | .007 |
| both (stick) | .017 | .023 | .089 | .244 | .510 | .092 | .025 | .004 |

In `both`, the prompt (.040) and the map (.029) get similar small shares. Most attention goes to the output's own tokens (≈50%) and to text padding (≈25%, an attention sink). Adding the prompt halves the map share and cuts map locality 3–5×.

**By map colour** (both, constr, mean of 4 cases):

| cells | instr+suffix | map | map 3×3 | src | object word | hand/arm word |
|---|---|---|---|---|---|---|
| red (object) | .049 | .027 | .005 | .051 | **.004** | .001 |
| blue (arm) | .043 | .036 | .011 | .061 | .001 | .001 |
| grey | .037 | .027 | .006 | .102 | .001 | .001 |

**Readings.**
1. **The object is anchored by the prompt and by the map.** The object noun's attention lands on the red shape (4× grey, in every case). In the panels the object is rendered as a real object in all 4 cases.
2. **The arm is anchored by the map only.**
   - The hand/arm word does not localise: it is flat at about .001 over every colour.
   - Where the arm cells keep reading the map locally once the prompt is added, the arm comes out painted blue. In rambrandt1, blue cells go from map .063 to .056 and 3×3 from .029 to .026, so the prompt changes almost nothing there, and the arm is flat blue; alps4 keeps a blue hand stub.
   - Where the arm cells' map reading drops, the arm is rendered (kon1: a real sleeve).
   - This is a candidate mechanism for the base model's arm paint (E1x P): no text token claims the arm region.
3. **With the map alone, the base model pastes the map**, flat colours included, in all 4 cases. The map is read along the shape edges.
4. **Grey is sometimes kept as grey** even with the prompt: kon1 and byern-trophy show leftover grey or blue areas around the rendered parts.
5. **Stick vs construction:** the patterns are similar. Construction maps are read slightly more (.029 vs .025) and more locally (.007 vs .004).

**Next, already registered:** the `--lora /data/lora/e1b` run, after the E1y blind pass and review. Does training make the arm cells stop copying the map, or give the arm a text anchor?

## E1z — whole figure in the map, repaint only the arm (pre-registered 2026-12-16, before any figure is drawn)

**Why.**
- The user: Claude cannot place joints or limb widths by eye (joints too high or low, limbs too thick or thin). Drawing the whole figure keeps them consistent.
- The identity table above shows the repainted region must stay tight. So the figure is drawn in the *map* outside R as a pose guide, and only R is repainted; the composite discards the guide.

**Step 1: measured joints (user's machine; huggingface weights are blocked in the cloud container).**
- `python bench/e1z_pose.py` runs ViTPose on each case's person box. It writes `runs/e1/pose/keypoints.json` and overlay sheets.
- Limb widths come from the Sa2VA person masks (`runs/fresh/attach_masks`) if present, otherwise from body proportions (logged).
- Claude checks all 30 overlays before using any keypoint. A case whose arm joints are wrong is flagged and keeps Claude's hand-placed joints, logged per case.

**Arms.** All use the E1b LoRA (arm C) with E1y's settings.

| arm | map content outside R | arm inside R | R | prompt suffix |
|---|---|---|---|---|
| Cy′ | source (as E1y) | E1y construction arm | R_z | MAP_SUFFIX + figure sentence |
| Cf | whole-figure guide | E1y construction arm | R_z | same |
| Cz | whole-figure guide | arm re-placed from the measured shoulder and bone lengths; angles follow the E1y intent; widths measured | R_z | same |

- **R_z** = R_y ∪ disk_dilate(Cz's new arm | object, d), shared by all three arms, with the window recomputed.
- **Cy′ is regenerated**, so the suffix sentence and R_z are not confounds.
- **Readings:** Cf − Cy′ is the effect of the figure context. Cz − Cf is the effect of measured joints.

**Figure style (default; the user may change it before any map is drawn).**
- A yellow (240,200,0) outline mannequin: head, torso, all limbs, the moving arm in its *new* pose. Outline width about 0.6% of the image diagonal.
- It is drawn over the source outside R. Inside R, only grey, blue and red appear, exactly as in E1y.
- Why an outline: the base attention run showed map-only reads concentrate on shape edges and paste flat colour. A filled mannequin next to R is the higher paint risk.
- Figure sentence appended to the suffix: " The yellow outline outside the grey area shows the person's whole body pose; it is a guide only, do not draw it."

**Checks before generation (CPU).**
- `check_built` variant: the map equals the source outside R ∪ figure; the composite equals the source outside R_z.
- The figure never enters R.
- Cy′ and Cf have identical in-R map content.
- No legibility gate: the in-R content of Cy′ and Cf is the E1y construction map, which passed. Cz's in-R arm changes, so the same blind worker legibility protocol runs on Cz vs Cf as a diagnostic only.

**Sitting.** `blind_e1z`: 90 panels (Cy′, Cf, Cz), shuffle seed SHUFFLE_SEED+9, E1y rubric plus a new note tag "figure colour" (yellow inside R).

**Rule (fixed now).**
1. **KILL (paint guard):** figure colour inside R in more than 3 of 30 Cf or Cz outputs.
2. **SUPPORTED (figure):** Cf vs Cy′ on clean, b − c ≥ 4 and sign-test p ≤ .05, and Cf within-R ≤ Cy′ within-R + 3.
3. **SUPPORTED (joints):** the same rule, Cz vs Cf.
4. **NULL:** neither, so the whole-figure guide is not worth its cost, and step 3 (coarser-map training) comes next.

**Sequencing.** E1y's blind pass comes first: the alps6 regeneration, then `blind_e1y`. E1z maps use only the sources, so drawing them does not touch the E1y outputs.

## E1y-attn — result, trained LoRAs E1d and E1r (2026-12-16; user's runs, diffusers 0.40.0; 4 cases, construction maps)

`runs/e1/attn/e1{d,r}_constr/`. Neither LoRA is in the E1y sitting (its arms use E1b), so these outputs do not unblind `blind_e1y`. E1d has no `prompt` row: its gate acts on map tokens only, and with no map it is the base model (bca599d). E1r is the edit LoRA trained with the render adapter, run with the adapter dropped, as in its sitting. Descriptive; 4 cases; attention is not causation.

**Positive control passes:** out→source 3×3 is .070–.109 against a uniform .0034.

**Primary** (R rows, cond pass, all blocks and steps):

| model | condition | instr | suffix | pad | out | src | map | map 3×3 |
|---|---|---|---|---|---|---|---|---|
| base | both | .017 | .023 | .245 | .508 | .089 | .029 | .007 |
| E1d | both | .017 | .020 | .219 | .457 | .123 | .082 | .014 |
| E1r | both | .017 | .021 | .233 | .468 | .148 | .028 | .010 |
| base | map | — | .029 | .263 | .493 | .074 | .057 | .024 |
| E1d | map | — | .027 | .230 | .435 | .149 | .081 | .013 |
| E1r | map | — | .030 | .245 | .462 | .151 | .034 | .013 |
| base | prompt | .023 | — | .263 | .530 | .096 | — | — |
| E1r | prompt | .019 | — | .250 | .453 | .192 | — | — |

**By map colour, `both`** (range over the 4 cases; per case: `python bench/e1y_attn_colour.py`):

| cells | model | map | src | object word | limb word |
|---|---|---|---|---|---|
| red | base | .023–.032 | .024–.072 | .003–.007 | .0005–.003 |
| red | E1d | .090–.111 | .031–.043 | .004–.009 | ≤.001 |
| red | E1r | .032–.051 | .037–.047 | .009–.010 | ≤.001 |
| blue | base | .022–.056 | .023–.116 | ≤.0014 | .0007–.0017 |
| blue | E1d | .082–.094 | .080–.130 | ≤.001 | **.002–.004** |
| blue | E1r | .028–.041 | .051–.140 | ≤.001 | **.003–.004** |
| grey | base | .020–.047 | .028–.152 | ≤.0013 | ≤.0014 |
| grey | E1d | .075–.082 | .118–.162 | ≤.001 | ≤.001 |
| grey | E1r | .021–.028 | .166–.194 | ≤.001 | ≤.001 |

**Readings.**
1. **Training gives the arm a text anchor.** In the base model the limb word was flat (blue ≈ grey). In both LoRAs it lands on the blue cells, 2–6× grey, in all 4 cases (base 0.5–1.7×). This holds for E1d too, whose text and output tokens use base weights: the change reaches them through what the trained map tokens carry. In the `both` outputs neither LoRA leaves blue paint (base: rambrandt1 flat blue arm, alps4 blue stub). This answers the question the base result left open, for these two LoRAs; whether E1b does the same waits for the E1y blind pass.
2. **Grey is learned as "fill from the source".** Grey cells read the source 1–6× more than in the base (E1r .17–.19; the largest change is kon1, where the base grey read .03). No leftover grey in any LoRA output (base: kon1, byern-trophy).
3. **E1d reads the map 3× more, but less selectively**: map share ≈.08 on every colour, grey included, and the "looks at MAP" heat covers the whole image. E1r reads the map at the base level but more locally (3×3/map .36 vs base .24; E1d .17).
4. **Map without the instruction.** The base pasted everything. E1r still pastes: flat blue arms and red objects (kon1, byern-trophy, rambrandt1; alps4 a flat red flag). E1d pastes only the object (flat red cup, lantern, trophy; alps4's flag came out blue) and renders the arm as an arm (kon1, alps4) or leaves it dark (rambrandt1). So in E1d the blue → arm reading is in the map tokens; the red → object reading still needs the word.
5. **E1r with no map** draws the object where the instruction says (alps4 small flag, byern-trophy a held trophy, kon1 a cup with a new sleeve; rambrandt1 unchanged), reading the source twice as much as the base (.19 vs .10).
6. **Not a quality result.** The `both` outputs show the known E1d/E1r look (rambrandt1 arm missing in both; E1r kon1 sleeve flat with an outline). These do not change the E1d or E1r KILL readings, which were scored on 30 cases blind.

**For the plan.** The arm-paint mechanism found in the base (no word claims the arm) is fixed by any of the trained LoRAs, including the map-token-only one. What the LoRAs did not fix is the look (E1d, E1r KILL), so the attention side and the look side are separate problems. The E1b run remains held until after the E1y blind pass and review.

### E1y — Claude's blind first pass (2026-12-16; 87 of 90 panels)

- **Done without `key.json`.** Each case's three panels were viewed side by side (grouped by instruction, ordered by panel number) with zoomed crops of the target. No crop used R or any arm-specific information. Rubric: E1r's, with `degraded` per `E1R_DEGRADED`; "map colour" in notes. Old-arm checks at zoom where a hand could be kept (alps3, yama1, yama3, grad1, grad3, rambrandt1, spb3). Conventions from the reviewed E1d/E1r ledgers kept: grad1's empty bracelet hand → `wrong_owner`; grad3's kept crossed arms → `anatomy`; textured blue glove (spb1) → `degraded` with "map colour".
- **alps6 not rated (panels 0005, 0040, 0051).** Before rating, a check showed the regeneration had not happened: the generate logs still have one alps6 row each, with the old window (365,346,1298,1119). Two of the three alps6 panels are byte-identical to the committed old-window outputs, and none changes a single pixel of the corrected R outside the old window. (The check compared panels to files without the key and reports counts only.) The likely cause is that the generator skips a case whose `_recipe.png` exists.
- **Fix:** `--repanel --case <id>` rebuilds one case's three panels in place, from the key, without reshuffling or touching the ledger. It refuses unless the last Cs and Cy log rows carry the current R_y window (today it refuses for alps6, as it should). The three panels are then rated blind, and the user reviews all 90.
- No score yet: `--score` needs all 90, and the user's review is primary.
- **alps6 rated (2026-12-16, after the user's regeneration and `--repanel`).** Both generate logs now end with an alps6 row with window (355,346,1414,1119). Two of the three panels repaint the corrected R beyond the old window and match the new outputs. All three are `anatomy added`: two hands on the guitar while his right sleeve stays around the left friend's shoulder. **Blinding note:** the push changed only panels 0005 and 0051, so 0040 is identifiable as C0 from the diff stat. It was rated by the same standard as the other two and gets the same verdict, but this is recorded. The first pass is complete (90/90).

## E1y — result (scored 2026-12-16; `--score --followup e1y`)

**Reading: KILL** under the pre-registered rule. Map shape alone does not fix C at zero shot. Per the rule: step 3 (draft-reading training), then route 3.

**Inputs.**
- Ledger: the user's review (27f3186) of Claude's blind first pass (dc7b33b + c1defda).
- The review changed 20 verdicts plus 2 limb labels. By arm (counted after unblinding): Cy 10, Cs 6, C0 4.
- Most changes are stricter on quality: hands too small, arm too thin, three fingers, basket floating. Seven are new `anatomy added` calls: alps5, kon1, kon2, monet2 ×2, spb3, yama4.

**Scores, primary (reviewed ledger).**

| arm | edit-right | within-R fail | clean | degraded | anatomy | no_object | residue | map colour |
|---|---|---|---|---|---|---|---|---|
| C0 (stick, original R) | 20/30 | 10/30 | 3 | 17 | 5 | 2 | 1 | 2 |
| Cs (stick, R_y) | 15/30 | 15/30 | 1 | 14 | 6 | 4 | 4 | 7 |
| Cy (construction, R_y) | 17/30 | 13/30 | 2 | 15 | 11 | 0 | 1 | 2 |

**The rule, step by step.**
1. **PASS:** fails. Cy edit-right is 17 < 24.
2. **Paint guard:** not hit. Cy map colour 2 ≤ Cs 7.
3. **SUPPORTED:** fails. Cy vs Cs on clean: b=2, c=1, one-sided sign p = 0.50.
4. **Else KILL.**

**Claude's first pass, beside the primary:** also KILL.
- Cy: 21 edit-right, 9 within-R fail, clean 6.
- Cs: 15, 15, clean 4.
- Cy vs Cs on clean: b=6, c=4, p = 0.38.

**What the construction maps did change (Cy vs Cs; descriptive).**
- **Object recognisable every time.** no_object 0 vs 4.
- **Less flat paint.** map colour 2 vs 7, and residue 1 vs 4. The stick maps' blue discs and rectangles (kon2, yama5, rambrandt2, army) are gone.
- **No clean edits came out of either.** Clean stays at 1–3/30 in every arm. Degraded is 14–17 in every arm: flat flags, umbrellas, mugs, thin arms, small hands. The look problem that killed E1b, E1d and E1r is unchanged by better maps.

**The old-arm fix backfired (Cs vs C0, reported only because R differs).**
- Within-R failures go up: C0 10 → Cs 15 (b=2, c=7).
- With Cy, anatomy rises to 11/30, almost all `added`: the old arm or hand is still there next to the new one (alps3, yama3, grad3, kon1, rambrandt1, alps6, …).

**Why the old arm survives: a hypothesis, not a finding** (CPU check after unblinding; amended the same day after review).
- **Measure.** Inside `old_y ∩ R`, the share of pixels where the output is within 45 (RGB sum) of the source. This is a new metric, and the threshold has not been checked against ground truth.
- **Split.** Cy cases judged `anatomy`: 0.63 (n=11). Cy's other cases: 0.35 (n=15). Cs: 0.72 vs 0.43.
  - This split mostly restates the verdict. A visible old arm *looks like* the source whether it was copied from the source tokens or redrawn from context.
- **The real evidence is 4 near-pixel copies** (≥ 0.8): grad3 .92, kon1 .93, rambrandt1 .85, alps6 .84. A pixel match is hard to get from a prior. So in those 4, the old arm was most likely copied from the source tokens.
- **Evidence against a general mechanism.** E1m arm G (base model, all of R greyed in the image given to the model) still produced third arms in the same cases as A (alps4, yama1, Rembrandt lantern). That log concluded "the third arm is not caused by the old arm in the reference".
  - Differences now: E1b LoRA instead of base, and `old_y` covers the whole moving arm.
- **The E1d/E1r attention result does not apply directly.** There, grey cells read the source more. But every E1y arm used **E1b**, whose attention run is the next probe.
  - Test: in Cy anatomy cases, do the grey cells over `old_y` read the source cell beneath them (src 3×3) more than in non-anatomy cases?

**Consequences.**
- E1y is closed. The drafting standard does not become construction-level maps on this evidence, though their object and paint gains are noted.
- **E1z (whole figure in the map) needs a decision before any maps are drawn.** Its rule tests clean (b − c ≥ 4). With every arm at clean 1–3/30, it can hardly pass. Its target (joint placement) is also not the failure that dominates here: the old arm restored from the source, and the render look.
- **What the data points at (hypothesis).** If the E1b attention run shows old_y cells copying the source, step 3 training should teach "the old arm goes away" while the source still shows it, for example with pairs whose source shows the old pose and whose target does not.
  - Removing the old arm from the source at inference was already tried as E1m G (base model, all of R greyed): it pasted more map, and third arms stayed. A retry with E1b and `old_y` only would be a new arm, and needs its own pre-registration and a reason to expect a different result.

### E1z — dropped (2026-12-16, the user), before any figure map was drawn or any pose was read

- **Why.** After E1y, every arm sits at clean 1–3/30. E1z's SUPPORTED routes need b − c ≥ 4 on clean, so they could hardly pass.
- **Its target is not the main failure.** E1z addresses joint placement. The failures that dominate E1y are the render look and kept old arms.
- **Nothing was generated or judged.**
- **Kept for later use.** `bench/e1z_pose.py` (ViTPose keypoints) is kept and unused; it may serve step 3's data or the drafting interface.

### E1y-attn — E1b, and the user's three claims (2026-12-17)

**Run.** The E1b LoRA with construction maps on 5 Cy anatomy cases: alps3, grad3, kon1, rambrandt1, yama3 (`runs/e1/attn/e1b_constr`, pushed by the user).
- Each attention run's `both_out.png` is identical inside R to its rated E1y output, cropped to the logged window. Mean absolute difference 0.0 in all 5; the same case's `prompt_out` gives 18–44.
- The R grid used in the attention run matches the E1y region (99–100% of cells).
- `runs/e1/attn/compare.html` now has all 5 runs. Cases overlap only partly: E1b shares kon1 and rambrandt1 with the other runs.
- Numbers come from `bench/e1y_attn_claims.py` (claims 1–3) and an inline CPU check (old arm). Cond pass, mean over all steps.

**The user's claims** (2026-12-17, after reading the comparison page):
- The model should read the source outside R more, to preserve other information.
- The map should give the position, but it dictates shape, thickness, position and size.
- The grey part of the map does not attract the model: R should read less of the source under it, and rarely does.

**Claim 1: R reads mostly the source inside R.** Confirmed as a description. Locality explains it.
- Share of R rows' source attention that lands inside R: 0.78–0.80 for base, 0.83–0.85 for every LoRA, against an R area share of about 0.48.
- The share is flat across the three step thirds: the model never lets go of the old content during denoising.
- **Locality null.** Each case was fitted so its own-3×3 share matches the observed one.
  - 3×3 plus uniform gives 0.70–0.78; a Gaussian kernel gives 0.85–0.95.
  - The observed 0.81–0.88 sits between the two. So "R reads its own position" fully explains the number. These records cannot show a preference for the old content beyond locality.
- **Source mass.** Every LoRA roughly doubles the source mass on R rows (base 0.09 → 0.15).

**Claim 2: the map draws attention by its shape.** Confirmed per area. Raw mass is small.
- Map attention per unit area (share / area share):
  - red and blue cells: base 1.8–2.5, E1b 2.9–3.2, E1r 2.7–3.1, E1d 1.9–2.0;
  - grey: 1.0–1.2;
  - the photo outside R in the map: 0.5–0.9.
- *Map* attention on grey cells runs at exactly their area rate: neither avoided nor sought out. E1b and E1r training sharpened the pull of the coloured shape; E1d did not. (Claim 3, about the *source* under grey, is tested below.)
- **The outputs do follow the map's shape, thickness, position and size; the attention mass behind that is small.** On R rows: map 0.03–0.08, source 0.09–0.15, own output (self) about 0.45–0.5.
  - Influence per unit of attention is not something this probe measures.
- **The map is read outside R too.** Out-of-R rows read the map about as much as R rows: 0.035–0.10.
  - Adding the map lowers their source mass: base 0.136 → 0.115, E1b 0.212 → 0.193.

**Claim 3: the grey does not cut source reading under it.** Confirmed, and worse than stated: grey *raises* it.
- Test: the per-area density of R rows' source attention, with source keys split by their map label, `prompt` → `both`.

| model | under grey | under colour | outside R |
|---|---|---|---|
| base | 1.75 → 1.88 | 1.49 → 1.13 | 0.42 → 0.42 |
| E1b | 1.74 → 2.04 | 1.82 → 0.89 | 0.28 → 0.30 |
| E1r | 1.76 → 2.09 | 1.86 → 0.96 | 0.32 → 0.32 |
| E1d | → 2.05 | → 1.11 | → 0.31 (no `prompt` run) |

- Under colour, the map takes over from the source. Under grey, the source is read more once the map is there. Outside R does not move: claim 1's "read outside more" does not happen.
- The overall share of R's source attention that falls inside R is unchanged by the map (base .78 → .73/.78, E1b .85 → .85/.85, E1r .84 → .83/.83).

**The pre-stated E1b test: the old arm.**
- Measure: for R cells over `old_y` versus the other R cells, the own-3×3 share of source attention, and the source mass.
- The pre-stated contrast (anatomy cases against non-anatomy cases) cannot be run: this run holds anatomy cases only.
- Substitute, descriptive only (n = 5): the near-copy cases from the old-arm metric against the other two.

E1b, `both`, old-arm cells against other R cells:

| case | near-copy | own-3×3 share | source mass |
|---|---|---|---|
| grad3 | .92 | .61 vs .54 | .175 vs .146 |
| kon1 | .93 | .62 vs .49 | .171 vs .126 |
| rambrandt1 | .85 | .61 vs .54 | .199 vs .165 |
| alps3 | not a copy | .47 vs .51 | .136 vs .149 |
| yama3 | not a copy | .51 vs .48 | .150 vs .150 |

- **In these 3 cases the gap appears or grows when the map is added.** With no map (`prompt`), they show no gap or the reverse (kon1 .45 vs .57). In alps3 the gap goes the other way.
- **Not specific to E1b.**
  - The base model shows the same old-over-other gap in `both` (alps4 .60/.53, byern .54/.41, rambrandt1 .55/.48).
  - E1r shows it too (byern, kon1, rambrandt1).
  - Those runs have no measured copy. So the gap is a property of the grey-over-old layout, and whether it turns into a copy depends on more than this.
- **Reading.** The copy hypothesis is consistent with the data, but at n = 3 against 2 it stays a hypothesis.
  - E1m G (base model, R greyed in the source image) remains evidence against it as the whole story.

**What would test claims 1 and 3 directly.** These have not been pre-registered.
- An inference-time key mask: drop the source keys inside R (or inside `old_y`) for R queries, so R can only read the source around it.
  - This differs from E1m G. Greying keeps the keys, which carry grey plus position; a mask removes them.
- Claim 2 (map = position, not shape) is a data choice for step 3: pair coarse maps (blob or box) with real-shape targets, so shape has to come from the prior.

### E1k — isolate the old arm's source tokens (pre-registered 2026-12-17, the user's request, before any image)

**Question.** Are kept old arms copied from the source tokens under them? Second question: does cutting the source inside R help or hurt (the user's claims 1 and 3, "E1y-attn — E1b")?

**Intervention** (`bench/e1k_isolate.py`, inference only, E1b LoRA).
- A chosen set of source token cells is cut off. Every row except those source tokens themselves gets False on their keys:
  - in every double and single block;
  - in the cond and the uncond pass.
- No other token can read them, by any number of hops, so their content is removed in effect. The rest of the source, the map and the text stay readable.
- **Not E1m G.** G greyed R's pixels in the source image, so the keys stayed and carried grey plus position. Here the keys are gone.
- **Not the narrow version.** Blocking the keys only for output rows inside R leaks: every other row reads them, and R reads those rows. The self-test shows this: the narrow mask lets a change reach the output (max 4–7e-3 on the tiny model), and the isolation does not (0.0).

**Arms.** 30 cases, 90 panels. Everything else is exactly E1y's Cy: E1b LoRA, construction map, R_y, window, MAP_SUFFIX, E1b settings, seed 0.

| arm | isolated source cells |
|---|---|
| O | none: the same processors and masked-attention kernel, everything readable. This is the control, so kernel differences cancel. |
| Xo | cells touching `old_y` (any overlap, `pool_mask > 0`, so the arm's edge cells cannot leak): median 6% of the window, 16% of R's cells |
| XR | cells touching R_y (any overlap): median 50% of the window |

- 4 cases have no `old_y`: army, hsm1, nasdaq, spb1. There Xo is O. Both are generated and rated, but the score requires the two outputs to be bit-identical (a determinism check on the masked path) and uses O's verdict for Xo there, so these 4 are ties by construction. The rater will see 4 duplicate pairs; that is a small leak about which arms differ, accepted.
- **Kernel check, reported only.** Mean absolute difference inside R between O and E1y's Cy outputs (same inputs, masked against stock kernel).

**Rating.** A fresh blind sitting, `blind_e1k`, with E1y's rubric and standard; `degraded` includes E1R_DEGRADED. The E1y verdicts are not reused.

**Primary outcome, per case: `kept`** = verdict `anatomy`, or limb `added` / `shared` (old arm beside a new one), or limb `unchanged` (old arm still in its old pose, no new arm: the copy outcome in its purest form). Clean is not used: it sits at 1–3/30 in every arm.

**Primary test.** Xo against O on `kept`, paired. b = cases where O kept and Xo did not; c = the reverse.
- The test passes if b − c ≥ 4 and the one-sided sign p ≤ .05.
- **Guards.** Xo's count of `no_object`, `residue`, `map colour`, `degraded` and limb `removed` (no arm drawn at all, which `kept` would score as a win) may each exceed O's by at most 3.

**Readings, fixed now.**
- **KILL** (the test fails): isolating the source cells over `old_y` does not remove kept old arms.
  - Source-token copying is dropped as the fix. Caveat: the tokens are VAE latents, and the FLUX.2 VAE encoder has self-attention in its mid block, so every latent cell carries some information from the old arm's pixels; token isolation is not pixel removal, and KILL does not rule out copying through the readable cells.
  - Step 3 data teaches removal without relying on hiding the source.
- **MECHANISM SUPPORTED, MASK NOT USABLE** (the test passes, a guard fails): the old arm is read from the source, but hiding it costs too much. Step 3 teaches the removal instead.
- **SUPPORTED** (the test passes, the guards hold): kept old arms are read from the source tokens. Isolating `old_y` joins the inference recipe, and step 3 keeps it.

**Secondary, reported, does not change the reading.** XR against O on `kept`, with the same test and guards plus `identity`. XR removes the clothing and body detail that should carry over inside R, so identity is the cost to watch.

**Checks done here (CPU).**
- `python bench/e1k_isolate.py --self-test`:
  - the mask layout;
  - O equals stock;
  - the mask applies in every block;
  - a change in the isolated cells reaches no other token (0.0);
  - a readable cell still reaches the output;
  - the narrow version leaks.
- `python bench/e1_inpaint.py --self-test`:
  - the reading rule and the `kept` definition;
  - cells on all 30 real cases: O empty, Xo inside XR, and Xo empty exactly in the 4 cases above.
- At generation, each image refuses unless the mask was applied in 2 × 28 × (all blocks) attention calls.

**Commands (the user, GPU).**
```bash
python bench/e1_inpaint.py --generate --followup e1k_open --lora /data/lora/e1b
python bench/e1_inpaint.py --generate --followup e1k_old --lora /data/lora/e1b
python bench/e1_inpaint.py --generate --followup e1k_r --lora /data/lora/e1b
python bench/e1_inpaint.py --panels --followup e1k
```
- Then rate `runs/e1/blind_e1k/ledger.json` blind. Do not open `key.json`.
- Score: `python bench/e1_inpaint.py --score --followup e1k`.

**Amendment (2026-12-17, same day, before any image; advisor review).** `kept` now includes limb `unchanged`; limb `removed` joins the guards; the 4 no-old-arm cases are ties by construction with a bit-identity check; the KILL wording is narrowed with the VAE caveat. The scoring path was run end to end on a synthetic ledger (CPU).

### E1k — outputs and panels checked (2026-12-17, before any rating; no image viewed, key not printed)

- **Generation logs.** 30 cases per arm. All rows carry the current `e1_inpaint.py` hash (40d2d15b415b) and the E1b LoRA.
  - The mask was applied in 1400 attention calls per image: 2 passes × 28 steps × 25 blocks.
  - Isolated cells: O 0 in every case; Xo 0 in exactly 4 cases; XR > 0 in all 30.
- **The 4 no-old-arm cases.** Xo is bit-identical to O in all 4. The masked path is deterministic, and the tie rule holds.
- **Kernel check.** O against E1y's Cy, inside R: mean absolute difference 0.7 (max 6.8), with no case bit-identical. The masked kernel shifts the image slightly; O is the control, so this cancels.
- **Size of each intervention inside R, relative to O.**
  - Xo: mean 10.6, smallest 2.9 (26 cases). Some cases barely move.
  - XR: mean 33.7, smallest 12.9.
- **Outside R** every arm equals the source exactly (max difference 0).
- **Panels.** Rebuilt from the outputs in a scratch folder with the registered seed: all 90 are byte-identical to the pushed panels, `key.json` is identical, and each (case, arm) appears once.

### E1k — Claude's blind first pass (2026-12-17; `key.json` not opened)

All 90 panels rated into `runs/e1/blind_e1k/ledger.json` (verdict, limb, notes). The verdicts were read from the images: the source | output panel plus a crop of the R window with R and `old_y` outlined, zoomed where needed. The case name was taken from each panel's instruction, not from the key.

- **Pooled counts (arms unknown).**
  - Verdicts: degraded 40, identity 15, residue 12, anatomy 10, clean 8, wrong_owner 5.
  - Limbs: moved 76, added 9, removed 5.
- **Conventions carried over from the user's reviewed E1y ledger.**
  - A correct edit in a no-old case gets limb `moved`.
  - yama1's unheld bag (mostly outside R) is `degraded`, limb `moved`.
- **Corrections made during the pass.**
  - nemzeti was first called `wrong_owner` from the crop. The full scene shows the boxed target holds the pole, so it was changed to `degraded`, limb `moved`.
- **Consistency pass after the advisor's review (still blind).**
  - 0060 and 0087: the new hand holds the object but is attached to no body. Re-rated `wrong_owner` with limb `removed`, as 0064.
  - 0019: the arm has glossy plastic shading, the same as 0081. Re-rated `degraded`.
  - 0089 stays `clean`: the hand is painted in style, and the glossy fruit is still shaded and textured.
- **Flag for review: 0004 counts as `kept` through verdict `anatomy` even though the old arm is gone.** The extra hand belongs to the neighbour.
  - Under the pre-registered rule, `kept` = verdict `anatomy` whatever the limb.
  - It is the only `anatomy` entry with limb `moved`; the other 9 are `added`.
- **Map colour.** For jackets that could be map blue, the share of R within L1 < 90 of the map blue (40,80,230) was measured.
  - Clear map colour is `residue`.
  - Borderline shares (about 0.03) were judged by eye and noted.
- **Duplicates.** The no-old duplicates (army, hsm1, nasdaq, spb1) were rated without matching them. Afterwards, pairs with byte-identical outputs were found by hashing the output half: the 4 pairs got the same verdict and limb. The score uses O's verdict for Xo regardless.
- **Next.** The user reviews the ledger, then scores it with `python bench/e1_inpaint.py --score --followup e1k`.

## E1k — result (scored 2026-12-18; `--score --followup e1k`)

**Ledger.** The user's review of Claude's blind first pass (`runs/e1/blind_e1k/ledger.json`, 37545c6) changed 17 panels: 9 Xo, 5 O and 3 XR.
- 15 changes raise a verdict: 11 to `anatomy` (0007, 0010, 0014, 0015, 0020, 0022, 0034, 0039, 0071, 0074, 0083) and 4 to `identity` (0072, 0073, 0075, 0081).
- 0031 changes only the limb: residue with `moved` → `added`.
- 0089 changes clean → degraded.
- The review changed verdicts and limbs but not the notes. Where a verdict changed, the note is still the first-pass text.

The score was reproduced on CPU from the pushed ledger and matches the user's output.

| arm | kept | edit-right | clean | map colour | anatomy | identity | residue | degraded | wrong_owner |
|---|---|---|---|---|---|---|---|---|---|
| O  | 10/30 | 14 | 3 | 2 | 10 | 3 | 2 | 11 | 1 |
| Xo |  8/30 | 13 | 2 | 3 |  7 | 5 | 3 | 11 | 2 |
| XR |  4/30 |  7 | 0 | 6 |  4 | 11 | 6 | 7 | 2 |

**Primary, Xo vs O on kept: b = 4, c = 2, p = .344. KILL.**
- b = 4 cases where only O kept the old arm: alps6, grad3, spb3, yama3.
- c = 2 cases where only Xo kept it: yama1, yama4.
- No guard failed.
- Reading, as pre-registered: cutting the source cells over `old_y` off from every other token does not remove kept old arms. Copying from the source tokens is dropped as the fix.
- Caveat: the VAE latents mix in neighbouring and global pixels, so token isolation is not pixel removal.

**Secondary, XR vs O on kept: b = 7, c = 1, p = .035. MECHANISM SUPPORTED, MASK NOT USABLE.**
- Hiding all of R does cut kept arms, from 10 to 4.
- But identity rose from 3 to 11, residue from 2 to 6 and map colour from 2 to 6. Edit-right fell from 14 to 7 and clean from 3 to 0.
- So the old arm is read from the source within R. On the reviewed ledger Xo does not cut it, which points beyond `old_y`. On the first pass Xo does cut it (see below), so where in R it is read is not settled. Either way, hiding R costs the person's look.

**Judge sensitivity (reported beside the primary, as in E1y). The reading flips with the rater.**
- The scorer was run on Claude's unreviewed first pass (63d7da3); the ledger was then restored.
  - Kept: O 7, Xo 2, XR 1.
  - Xo vs O: b = 5, c = 0, p = .031. All guards hold: residue 3 vs 3, map colour 3 vs 2, degraded 16 vs 14, removed 2 vs 1.
  - Reading: **SUPPORTED**.
- The review raised Xo kept from 2 to 8, and O from 7 to 10.
  - Six of the review's 9 Xo changes made a panel kept. Five became `anatomy` with limb `added` (0014, 0015, 0020, 0034, 0071).
  - The sixth, 0031, is kept through its limb: residue, `moved` → `added`.
  - The images are the same; the raters disagree on the new arm. The first pass read it as the target's old arm, moved and badly rendered, so `degraded`. The review read it as an extra limb, so `anatomy`. Example: yama4 Xo, 0071 — a yellow sleeve that does not join her jacket at the shoulder.
  - This is a rubric ambiguity (moved-but-detached vs added), not a difference in what is visible.
- Both ledgers agree on three points:
  - XR vs O cuts kept arms: b = 7, c = 1, p = .035 in both.
  - XR fails its identity and map-colour guards.
  - About half of all outputs are `degraded` or `identity`, whichever arm made them.
- The map-colour guard counts notes, not verdicts. It flags any note containing "map colour", so it also counts 0080 (alps6 Xo, `identity`, "borderline map colour") on both ledgers.
  - No reading moves: Xo is 3 vs 2, inside the margin.
  - The scorer is left as registered.
- The pre-registered record is the reviewed ledger, so the result is **KILL**. It is a weak KILL: the Xo effect is not settled, and the result should not be quoted as evidence that `old_y` source tokens play no role. No re-rating after unblinding. A future test of the copy hypothesis would need the rubric to separate a detached moved arm from an added one first.

**What this leaves.**
- Hiding the source at inference is not the fix. XR shows that the information is there, but taking it away also takes the look.
- Step 3 (NEXT_STAGE) teaches removal in training data instead.
- Kernel check, O vs E1y Cy inside R: mean absolute difference 0.7 (max 6.8), n = 30.

## Renders: all LoRAs side by side, and where they attend (written 2026-12-19, before any new run; descriptive)

**Why.** On the 30 E3 render scenes the E1b LoRA does what the map says: the arm goes on blue; the object goes on red, in the prompted colour; and the old arm under grey is removed.
- Kept old arms (verdict `anatomy`, or limb `added` / `shared`) in the reviewed E3 sittings: OL 0/30, PL 2/30 (sitting 2) and 2/30 (sitting 1), E1b-zero O 3/30.
- On photos, E1k's O (the same E1b LoRA) kept 10/30.
- Limb `unchanged` is left out here: in E3 it mostly marks scenes whose pose does not change (raise → raise).
- See `runs/e3/look.html`.

The user asked to see every LoRA on renders, then their attention. E1d and E1r have never been run on renders before; these are their first render outputs.

**Arms** (`bench/e3_editor.py`, look arms; never in a sitting):
- OB, OD and OR are OL with only the model changed. `look_settings` refuses any other difference from OL's logged settings, including the base snapshot (it defaults to OL's), and refuses the wrong LoRA kind.
  - OB: base-4B, no LoRA.
  - OD: the E1d gated LoRA, through `load_gated`.
  - OR: the E1r edit LoRA, adapter dropped as in its sitting.
- Viewed with `bench/e3_look.py`. CPU self-tests pass, including a check against the real OL record.

**Attention** (`bench/e1y_attn.py --e3`). It uses the E3 oracle map, R and `e1b_prompt`, exactly as the oracle arms read them. The default is 4 scenes where the old arm moves out from under grey: e3_003 (book), e3_017 (ball), e3_016 (bottle), e3_027 (candle). Runs go to `runs/e1/attn/<model>_render/`. `--render` and `--compare` read only the run dir, so they handle render runs unchanged.

**Per-colour readout** (`bench/e1y_attn_claims.py`, from existing records):
- keys: the share of R pixels' map attention on blue / red / grey map cells, and its density;
- rows: R pixels grouped by their own map colour, with their map mass, their source mass, and the share on the 3×3 map cells and on the 3×3 source cells at their own position.
- **Own-3×3 source on grey pixels is the direct copy signal: the pixel reading the old content right beneath it.**

**Photo reference** (existing construction-map runs, `both` condition). The case sets differ: E1b has 5 cases and the others 4, with 2 shared.

| model | key density red / blue / grey | grey pixels: map, src, own-3×3 map, **own-3×3 src** | blue pixels: map, src, own-3×3 map, own-3×3 src |
|---|---|---|---|
| base | 1.3 / 2.1 / 1.0 | 0.027, 0.102, 0.006, **0.056** | 0.036, 0.061, 0.011, 0.028 |
| E1b  | 3.6 / 2.6 / 1.0 | 0.025, 0.177, 0.007, **0.108** | 0.040, 0.085, 0.017, 0.034 |
| E1d  | 2.2 / 1.7 / 1.2 | 0.078, 0.144, 0.011, **0.085** | 0.087, 0.097, 0.019, 0.046 |
| E1r  | 3.1 / 2.4 / 1.1 | 0.025, 0.178, 0.008, **0.104** | 0.034, 0.097, 0.015, 0.042 |

- On photos every LoRA raises how much grey pixels read the source right beneath them, by +0.03 to +0.05 over the base.
- Grey pixels hardly read the map at their own position (0.006–0.011).
- The training taught the model to read under grey more, not less.

**How it will be read (written before the render runs; descriptive, n = 4, no kill).** Compare within each domain: Δ = LoRA − base on grey pixels' own-3×3 source share. Photos: E1b +0.052, E1r +0.048, E1d +0.029.
- **Grey learned as "remove".** Render Δ ≤ +0.01 for E1b: the LoRA does not raise copying under grey on renders, where it removes the old arm.
- **Removal comes from the domain, not from reading grey.** Render Δ ≥ +0.03 for E1b, like photos: the LoRA reads under grey just as much, yet removes the arm on renders. The removal must then come from what it learned about render scenes, not from attending to the grey.
- Between +0.01 and +0.03: unclear.
- Secondary, read the same way: grey pixels' own-3×3 map share, and blue pixels' own-3×3 map share (does each pixel read the map where it is).

**Commands (GPU, the user):**
```
python bench/e3_editor.py --generate --arm OB
python bench/e3_editor.py --generate --arm OD --lora /data/lora/e1d
python bench/e3_editor.py --generate --arm OR --lora /data/lora/e1r
python bench/e3_look.py --arms O OB OL OD OR PL
python bench/e1y_attn.py --run --e3
python bench/e1y_attn.py --run --e3 --lora /data/lora/e1b
python bench/e1y_attn.py --run --e3 --lora /data/lora/e1d
python bench/e1y_attn.py --run --e3 --lora /data/lora/e1r
python bench/e1y_attn.py --render runs/e1/attn/base_render
python bench/e1y_attn.py --render runs/e1/attn/e1b_render
python bench/e1y_attn.py --render runs/e1/attn/e1d_render
python bench/e1y_attn.py --render runs/e1/attn/e1r_render
python bench/e1y_attn.py --compare runs/e1/attn
python bench/e1y_attn_claims.py base_render e1b_render e1d_render e1r_render base_constr e1b_constr e1d_constr e1r_constr
```

## Coarse drafts — the drawing rule on E3 scenes (2026-12-22; built and run on CPU by Claude; not a pre-registration)

**What.** Step 2 of `map_design.md`: one rule that draws coarse layout drafts for training scenes, E3 scenes and photos. Code `bench/drafts.py`; specs, sheets and `audit.json` in `runs/e3/drafts/`. No model was run.

**Inputs.** Each E3 scene was re-posed with the `e3_map.py --truth` path on a temporary copy (`bpy` 5.2.2 wheel) to read the object's axis. The re-posed arm and object masks match the saved ones exactly (IoU 1.0) in 30/30.

**Widths.** Fixed shares of the side-on upper-arm length. The E3 medians (shoulder .42, elbow .36, wrist .21) agree with the 20 arms drawn for E1y photos (.40, .34, .24).

**Correction (same day, after an advisor review).** The first version of this entry said the region R was widened "mostly" by shadows. That was wrong: 10 of its 22 widened scenes had real geometry sticking out, and several "shadows" were the object's blurred edge. Where that happened, the grey bulged out at the true object position and so gave it away. Changes:
- shadows are counted as in `e1b_gen.finish`, only away from the moving parts;
- R gets a fixed extra margin around the draft object and hand (8% of the arm unit + 8% of the object's length), the same in training and testing;
- yellow closes the gaps between fingers, and patches too small to matter are dropped;
- in scenes where the arm stays, only the old open hand is yellow, outside the draft (the first version left these scenes empty). The user agreed to this on 2026-12-22.

**Audit of the current version, 30 scenes, seed 0** (`audit.json`; other draws in brackets):

| Check | Value |
|---|---|
| IoU of draft vs exact, median | arm .68, object .51 |
| Scenes where real geometry widens R | 2/30 (7/90 over seeds 0–2, 31/90 with no extra margin; seed 7, not used for tuning: 2/30) |
| Worst share of the true arm and object outside R before widening | 4.9% (seed 7: 6.7%) |
| Scenes where only a cast shadow widens R | 10/30 |
| R area vs the exact map's R, median | 1.26× (1.20× over seeds 0–2) |
| Yellow on the true new arm, worst scene | 12.2% over seeds 0–2, 14.2% for seed 7; median 0.4% |
| Least visible object | 51% |
| Yellow maps | 18 of 19 scenes where the arm moves (in e3_006 the old arm is hidden), 5 of 11 where it stays |

The extra margin was chosen from four values (0, .05/.03, .05/.06, .08/.08) after .12/.12 covered too much of the shirts in the photo drafts.

**Photos.** The same rule was drawn on six E1 cases (`photos.png`): five photos and one painting. Joints, grip and angle come from the E1y specs; widths and object size come from the rule. Two real-size objects land badly because the specs were made for smaller ones: the tsurugi umbrella leaves the frame, and the football is larger than in E1y. The wine photo's `old` mask still misses the fingers.

**Fixed after looking at the sheets.** Umbrellas seen from below were drawn side on (48% of the shape missed); a bottle floated off the hand; the hand hid the mugs; object angles varied too much (sd 8° → 5°).

**Limits.**
- E3 has no saved after-edit part labels, so small body changes such as shirt folds are not counted. The training scenes have both ID images.
- Cast shadows put grey patches on bystanders and the ground (e3_045). The current LoRA was trained with the same kind of patches.
- The rule draws one arm. Two-handed objects (guitar, trophy) are not covered.
- The rule was tuned on these 30 scenes, so they cannot test it independently.
- **Frozen by the user, 2026-12-22**, fingerprint `e890393ce62fc97b` (`drafts.RULE_SHA`, checked by the self-test). `audit.json` and the sheets are unchanged by the freeze.

### Rebuilding the training scenes (script built and tested on synthetic scenes, 2026-12-22; the real pilot has not run)

**What.** `bench/drafts_rebuild.py` recovers the joints, the prop axis and the part key of E1b training scenes. It runs `e1b_gen.one_sample()` unchanged and copies the saved images in place of rendering, so no GPU is needed.

**Limits, fixed before the pilot.** A scene is accepted if all recorded fields equal `meta.json`, IoU ≥ 0.98 for arm, object (against `map.png`) and R (against `R.png`), and ≥ 98% of the old arm visible in the saved ID image lies on the rebuilt old arm. The pilot is 20 varied scenes. More than 1 rejected → the rebuild is not used, and a new set is generated with joint dumps.

**Tested in the cloud** on synthetic v1 scenes (384 px, `bpy` 5.2.2, MPFB 2.0.18), not on the real v2 set:
- 10 different scenes rebuilt; all match exactly (IoU 1.0, every field equal). A longer run of 14 hit a time limit after 9.
- A wrong seed is rejected. A swapped before-ID image is rejected by the old-arm check only (26% on the arm); R alone scored 0.986 and would have passed.
- The dataset folder is not modified.

**Command (the user; CPU, where the training set was generated):**

    python bench/drafts_rebuild.py --data <training set folder> --hdri-dir /data/scene --pilot 20

It writes `runs/drafts_pilot/`: `checks.json`, sheets, `audit.json` and the per-scene specs and masks.

### Rebuild pilot — result (2026-12-23; the user's run on the real v2 set, read by Claude)

**MATCH, 20/20.** Every recorded field is equal, IoU is 1.0 for arm, object and R in all 20 scenes, and all of the visible old arm lies on the rebuilt one. No draft is cut by C's training crop. The existing training scenes can be used; no new dataset is needed. The pilot covers 20 of 2,042 scenes, so the full build must run the same checks per scene.

**Drafts on these 20 scenes** (not used for tuning): IoU arm .71, object .46; real geometry widens R in 1/20 (a flag, 5.7% outside); R 1.14× the exact one; yellow in 13/13 scenes where the arm moves and 1/7 where it stays; worst yellow on the true new arm 10.7%, on the true object 10.5%.

**Two faults found by looking at the sheets. Both fixed the same day at the user's request; see below.**
1. **Books seen edge-on are drawn as wide books** (sample_02204 IoU .18; e3_003). `make_spec` measures the length of the book's width vector on screen, not its extent across the book: e3_003 records 0.86, the true value is 0.42. `make_spec` is not covered by the rule's fingerprint, which was a gap in the freeze. Books are 234 of the 2,042 scenes; how many are edge-on is not known. Tried in scratch: taking the principal axes of the projected face fixes e3_003 but turns a face-on book wrongly (e3_032), so it should apply only when the book is strongly skewed.
2. **Old fingers often get no yellow when the arm stays.** The smallest-patch limit (0.05 of the arm unit squared), added to drop crumbs, also drops real fingers (sample_00287, sample_01398). At 0.03, yellow appears in 10 instead of 6 of the 18 such scenes in E3 and the pilot, with no more overlap on the true arm or object. In the other 8, little or nothing of the old hand is left outside the draft.

### Second freeze (2026-12-23, the user's request)

- **Edge-on books:** `book_pose` draws the principal axes of the projected face when the sine between its two projected edges is below 0.7. Other books are untouched.
- **Smallest yellow patch:** 0.05 → 0.03 of the arm unit squared.
- **Fingerprint** `aa198ceb57eb8f15`. It now also covers `make_spec` and `book_pose`, the gap in the first freeze. The rebuild script refuses to run if it does not match.

**Effect on the 30 E3 scenes:** only three change. e3_003's book overlaps the true one by .61 instead of .40; e3_018 and e3_019 get yellow on the old hand. The other maps and the photo sheet are identical.

**Check on E3 books that were not used for the fix** (6 other scenes and 13 from `scenes_n`): 2 count as edge-on, e3_123 (.44 → .68) and e3_116 (.45 → .60). The other 17 are unchanged; in 3 of them the book is out of frame. A book seen from its short end stays rough (e3_131, .25), because the rule keeps objects at a readable minimum size.

### Second-freeze pilot rerun (2026-12-23)

**MATCH 20/20** on the same E1b v2d scenes with the Windows Blender 5.2 installation, original assets and HDRIs. The [checks](runs/drafts_pilot/checks.json) match the first run exactly. All arm, object and R IoUs are 1.0, all visible old-arm pixels match and no training crop cuts the draft. All 20 saved scene specs and the [audit](runs/drafts_pilot/audit.json) carry rule `aa198ceb57eb8f15`. The underlying part masks are unchanged.

Only four scene audit rows changed. In [the two book scenes](runs/drafts_pilot/sheet_4.png), draft object IoU rose from 0.176 to 0.589 for sample_02204 and from 0.459 to 0.560 for sample_02231. The median across 20 objects rose from 0.458 to 0.520. The smaller patch limit added 124 yellow pixels in [sample_00287](runs/drafts_pilot/sheet_1.png) and 326 in [sample_01398](runs/drafts_pilot/sheet_2.png). Yellow now appears in 3/7 fixed poses and all 13 moves. Maximum overlap with the true arm and object remains 10.7% and 10.5% of yellow respectively. These are draft checks on reused scenes. They give no estimate of edit quality on photos.

### Fresh photo inputs (2026-12-23, preparation only)

[Source list and review sheets](runs/fresh/drafts/README.md) cover 60 intended pose changes and 20 fixed-pose controls, reserved from training. Source hand points and possible one-handed edits are provided for annotation. Masks, draft geometry, prompts and settings still require review before the generation freeze. No baseline has been run.

## Render comparison result (2026-12-23, descriptive)

**The 19 December rule gives UNCLEAR.** Under grey, E1b increased attention to the corresponding 3×3 source neighbourhood by **+0.028938** over base. The value lies between +0.010 and +0.030 before rounding. Neither proposed explanation for removal meets its threshold. This comparison has no pass or kill decision.

[Illustrated report and per-scene breakdown](runs/e1/attn/render_results.md) · [All eight readouts](runs/e1/attn/render_claims.txt) · [Gallery](runs/e3/look.html) · [Shared-scale attention](runs/e1/attn/compare.html)

The user ran the GPU jobs. CPU checks of the saved outputs confirmed 30 matched oracle scenes per model, 44 attention condition records and 16/16 pixel-identical matches between the full-condition outputs and the corresponding editor crops. OB, OD and OR have no blind scores. O uses a different base and PL a different layout.

### Planned comparisons

Each number averages four scene means for the conditional pass of `both` on 003, 017, 016 and 027. Local refers to the 3×3 neighbourhood at the query position.

| Model | Grey to local source | Δ vs base | Grey to local map | Blue to local map |
|---|---:|---:|---:|---:|
| OB (base) | 0.056775 | — | 0.003796 | 0.005663 |
| OL (E1b) | 0.085713 | +0.028938 | 0.008981 | 0.025065 |
| OD (E1d) | 0.077162 | +0.020387 | 0.012445 | 0.024589 |
| OR (E1r) | 0.084435 | +0.027659 | 0.009064 | 0.020043 |

The secondary E1b local map increases are +0.005185 on grey (low band) and +0.019403 on blue (intermediate). The earlier construction reference gives +0.051403 for grey to local source using unrounded data. Its base and E1b sets share only an illustration and a painting. The difference between that estimate and the render estimate cannot isolate photo transfer.

### Exploratory checks and limits

The planned “direct copy” interpretation is too strong. Attention measures access to source information. It cannot establish copying. Only 366/2,560 grey query cells cover the visible old arm. There the mean local source share fell from 0.04778 (OB) to 0.02429 (OL), while other grey cells rose from 0.05874 to 0.09653. Dropping scene 017 shrinks the old-arm difference from −0.02349 to −0.00349.

Among 19 pose changes, median per-scene RGB absolute error against the target on visible old-arm pixels under grey was 44.12 for OB, 10.01 for OL, 10.68 for OD and 12.76 for OR (0–255). All three LoRAs also reduced mean error inside R on the 11 fixed-pose controls. These results describe fidelity to render targets. They do not score anatomy or establish that yellow would help on photos. Keep the previous E1 decisions and the fresh-photo gate in [map_design.md](map_design.md).

### Claude's look at all 30 scenes (2026-12-23, unblinded; not a verdict)

The report's per-image errors and grey attention averages were recomputed from the pushed files and match. The old-arm split was not recomputed.

On the 19 scenes where the arm moves:
- **OB (base, no LoRA) leaves the old arm in 10:** 003, 012, 017, 023, 025, 026, 027, 033, 049, 050. In most of these a new arm or map paint is added beside it.
- **OL, OD and OR leave no complete old arm in any of the 19.** OD has a smear of old sleeve in 039.
- **All three LoRAs give the arm to the wrong person in 006:** the raised sleeve gets the front woman's stripes instead of the blue of the person behind her. The old arm is almost entirely hidden there (8 visible pixels).

**What this supports (corrected the same day; see "The old arm inside the grey" below).** With exact maps **and the edit prompt** on renders, the LoRAs learned to clear the old arm, and the base model did not have that. The first version said "from grey alone". That was wrong: the full outputs always had the prompt too. Old arms kept on photos (E1k O: 5 of 17 photos under the broad rule) then point to transfer, mask coverage or map precision rather than to grey being unreadable. The first version also said this lowers the expected gain from yellow. The later check does not settle that either way.

### The old arm inside the grey: heat maps and all conditions (2026-12-23, Claude; post hoc, descriptive)

Script `bench/e1y_attn_oldarm.py`, table `runs/e1/attn/oldarm.json`, figure `runs/e1/attn/source_heat_by_condition.jpg`. The render report's old-arm split was reproduced in all 16 rows. It covered map + prompt only; this adds the map-only runs and the E1 runs.

**Readout.** Attention of an output cell on the 3×3 source cells beneath it. Ratio = grey cells on the old arm / other grey cells. Near 1 the old arm is read like any other source; near 0.2 it is skipped.

| LoRA runs (E1b, E1d, E1r) | Runs | Ratio, range | Old arm read as normal (ratio ≥ 0.8) |
|---|---:|---|---:|
| Renders, map + prompt | 12 | 0.13–0.49 | 0 |
| Renders, map only | 12 | 0.16–1.17 | 4 |
| E1 images, map + prompt | 13 | 0.40–1.19 | 9 |
| E1 images, map only | 13 | 0.94–1.18 | 13 |

**What the pictures show.**
1. **On renders the LoRAs find the old arm by themselves.** The source heat map goes dark in the shape of the old arm inside the grey, while the rest of the grey keeps reading the source, as it should to restore the background. No label told them where the arm was.
2. **The edit prompt matters.** With the map but no edit prompt, the old arm or part of it stays in 4 of 12 render outputs (E1b 017, E1d 003, E1r 003, E1r 017 in part). With the prompt, 0 of 12. Same map and seed. In all four the ratio is 0.87 or more.
3. **On E1 images the dark arm shape mostly does not form.** The ratio is about 1 in 9 of 13 with the prompt and in 13 of 13 without. Where it drops (E1d kon1 0.40, alps4 0.53 and 0.56, alps3 0.74), the old hand is gone in E1d kon1 and the arm is partly replaced in alps3.

**Why the 19 December rule read UNCLEAR.** It averaged over all grey. Most grey is margin and vacated background, where reading the source is correct, so a rise there hides the drop on the arm. The registered reading stands. The rule was badly aimed.

**Limits.** The readout describes what an output did; it is not a cause. The five E1b cases on E1 images were chosen because they kept the arm. The E1 set mixes photos, paintings and anime, its maps are drawn, and its prompts are worded differently from training ("the person's left arm held out forward, the hand gripping …"). Four render scenes; 016 has only 15 old-arm cells.

**What it means for yellow.** It cuts both ways. Yellow would give the missing information on photos: which part of the grey is the old arm. But on training renders the LoRA already finds the arm without help, so it may learn to ignore yellow.

## E1k looked at again: hiding the old arm did remove it (2026-12-23, Claude; post hoc, unblinded)

**The registered result stands: E1k is a KILL on the reviewed ledger.** This is about what its label measured.

While building the prompt test below, a measure of whether the source's fine detail survives on the old arm (`survival` in `bench/prompt_test.py`) was run on E1k's saved outputs. On the 19 one-arm cases with a usable old mask, the old arm is copied in 7 with O and in **0** with Xo (sign p = .008).

[Side by side](runs/e1/e1k_old_arm_look.jpg), for those 7 and alps6: the old arm or hand is gone in all 8 Xo outputs. In alps3 only the fingers outside R remain, which must be restored. The Xo outputs still have other faults. Three of the 8 were even counted as `kept`, because the new arm joins the body badly (alps3, kon1, rambrandt1: `anatomy`). In two more the new hand has no body (grad1, yama3: `wrong_owner`).

So the label `kept` mixed two things: the old arm is still there, and the new arm is badly attached. The E1k log already named this ambiguity for the raters. The conclusion "cutting the source cells over `old_y` does not remove kept old arms" does not hold for these images. What does hold: it does not make the edit good. The clothing where the arm was is sometimes redrawn badly (grad3, rambrandt1).

This was found after unblinding, on images seen many times, so it needs a fresh test. Proposal in [discuss.md](discuss.md).

## Prompt wording (pre-registered 2026-12-23, before any image; inference only)

**Question.** On renders the edit prompt helps the LoRA clear the old arm ("The old arm inside the grey"). Training prompts follow one pattern, "the person's left arm held out forward, the hand gripping a closed orange book, 3D render". The E1 prompts are worded freely. Is that why old arms stay on the E1 images?

**Setup.** `bench/prompt_test.py`. E1b LoRA, seed 0, E1b settings, `MAP_SUFFIX` unchanged. Only the prompt changes.

| Part | Images | Has already been made | New |
|---|---|---|---|
| R, mechanism | 18 E3 scenes where the arm moves and is visible, oracle map | OL, training wording | E1-style wording |
| E, benefit | 30 E1 images, E1y construction map | Cy, E1 wording | training wording |

- The training sentence is built in code from the generator's own template, with its five pose phrases. Claude read each arm's side from the image; four are uncertain (grad1, nasdaq, botticelli, davinci1). The image's own medium replaces "3D render".
- It is a bundle. Training wording also drops sleeve colours, backgrounds and removal hints such as "no trekking pole".
- Before generating, the script repeats one logged output per part and stops if the machine no longer reproduces it.
- None of the 80 fresh photos is used.

**Automatic measure, `copied`.** Correlation of the brightness gradients of output and source on the visible old arm, at least 4 px from the new arm and object; copied = 0.6 or more. On known answers: true targets 0/18, LoRA outputs whose old arm is gone 0/54, base outputs with the old arm gone 0/8, base outputs with the old arm kept 8/10. The limit was set after seeing these. It misses an old arm that was redrawn rather than copied.

**Cases counted in part E: 19,** 7 of them copied with E1 wording (alps3, grad1, grad3, spb3, kon1, yama3, rambrandt1). Left out before any new image: 4 with no old arm, 1 whose old arm is almost covered (monet1), 3 with two arms, which the template has no sentence for, and 3 more whose old mask lies on something that should stay (yama4, botticelli, monet2). They are generated and reported.

**Readings, fixed now.**
- **Part R.** Scenes copied with E1-style wording and not with training wording, less the reverse: 5 or more, wording matters on renders; 1 or fewer, it does not; otherwise unclear. Claude also looks at all 18 pairs. If the count by eye differs by 3 or more, the reading is unclear.
- **Part E.** One-sided sign test, p ≤ .05. That needs at least 5 of the 7 repaired with none broken. **KILL otherwise:** no panels and no more wording variants. A KILL means no *large* effect; a small one cannot be seen here.
- **If part E passes:** a blind sitting of 60 panels, Claude first and then the user. Training wording is adopted only if `kept` falls and none of `no_object`, `residue`, map colour, `degraded`, `identity`, `wrong_owner` or `removed` rises by more than 3.

**What it decides.** The wording of the 80 fresh prompts: training wording if adopted, otherwise E1 wording. It should run before those prompts are frozen.

Commands are in [command.md](command.md).

## Fresh photos: first look (2026-12-23, Claude; no output exists)

All four review sheets were viewed. The second-freeze pilot sheets were viewed too: the edge-on book in sample_02204 is now a thin strip along the true book. The marked arm is visible in all 60 move photos, and the objects are one-handed. Points for the user are in [discuss.md](discuss.md).

**Photos left out: 33 of 80** (23 move, 10 stay). Judged by title, clothing and setting: 28 show or probably show public people, 4 show very little clothing, 1 runner may be under 18. The list is in [discuss.md](discuss.md), question 3.

**Masks and drafts for the other 47** (37 move, 10 stay): `bench/fresh_drafts.py`, `bench/fresh_specs.json`, `runs/fresh/drafts/review_01.jpg` to `review_10.jpg`. The old arm is outlined by hand from shoulder to fingers; the new arm and object go through the frozen drawing rule, without random changes. All sheets were viewed. The script's checks pass on all 47: the marked hand point lies in the old mask, R covers the whole old mask, the object stays in frame, and at least 40% of the old arm is vacated in every move photo. In 8 of the 10 stay photos the new hand and object cover the old hand, so there is no yellow. Nothing is frozen.

**Gate for a smaller set.** With 37 move photos the smallest number of failures that leaves an 80% chance of a pass is 16 (43%), against 19 of 60 (32%), under the same assumption (50% repaired, 3% newly broken).

**After the Codex review (2026-12-23).** M001, M002, M010 and M018 were redrawn. Polygons marked `keep` are now also taken out of R, so those pixels are restored from the source; before, they only held back yellow. `runs/fresh/drafts/drafts_check.json` lists vacated share and empty yellow for each photo. The proposed paired test of C against Xo, with its rule, is in [discuss.md](discuss.md) and is **not registered yet**.

**Prompt test, notes made while it runs, before any result.** Codex questions whether the raised hand in grad1 belongs to the target; it cannot be traced in the crowd. The registered count keeps it, and the result is also reported without it. `survival` grows its mask by 3 px after the 4 px gap, so it can include background; without the growth every calibration count and the 7 baseline cases are the same.

**Fresh input review and replacement candidates, 23 December 2026, before generation.** Codex reviewed sheets 01–10 from 2891331. All 188 saved masks for the first 47 inputs matched a CPU rebuild. M001 and M029 have some old pixels within four source pixels of the boundary after foreground protection. See [the review](discuss.md) for suggested corrections. The [active list](runs/fresh/drafts/cases.json) now proposes M061–M083 and S021–S030 in place of the [33 held inputs](runs/fresh/drafts/held_out.json). All 113 sources remain excluded from training and smoke tests. No exact file or decoded RGB duplicates were found among them or against the 153 reference images. This restores the intended 60 moves and 20 controls pending review. No freeze or change of gate is implied.

**All 80 active inputs are drawn (2026-12-23, 60 moves + 20 controls).** Sheets `review_01.jpg` to `review_16.jpg`, numbers in `drafts_check.json`. No check is open. The lowest vacated share is 41.1% (M020). Yellow is empty in 13 of 20 controls. After the second Codex review M016, M020, M021, M026, M058, M060, S002, S008 and S018 were changed. Nothing is frozen yet: the prompts wait for the prompt test.

## Fresh baseline and Xo (pre-registered 2026-12-23, before any fresh image; reviewed by Codex in discuss.md)

**Questions.** (1) How often does the current LoRA fail on fresh photos, and is training worth it? (2) Does hiding the old arm from the model remove it, without harm?

**Arms, 60 moves + 20 controls each.** Same photo, prompt, R, grey draft, crop, sampler and seed (E1b LoRA, E1b settings, seed 0). Both run through the E1k attention processors.

| Arm | Source cells hidden from every other token |
|---|---|
| C | none |
| Xo | every cell touching the `old` mask; for controls that is the open hand only |

The script logs how many hidden cells also touch protected (`keep`) areas, for controls too, whether or not yellow is empty.

**One blind sitting of 160 panels.** Claude first, then Codex reviews on the user's behalf (the user may review as well), then the score. The reviewed ledger is primary. Until the score, nobody opens the images in `C/` or `Xo/`, makes contact sheets from them or comments on them by arm; `--panels` does the mechanical checks. Each label is yes / no:
- `old_remains`: a recognisable part of the old arm, hand, sleeve or worn item is still at its old place **inside R**. Parts outside R must be restored and do not count. A new arm drawn over the old place does not count. A leftover held object (M060's orange strip and thread) or a cast shadow (M041) alone does not count either: write `prop` or `shadow` in the notes, the same for both arms. If still unclear at full zoom: yes.
- `pose_success`: no if the pose **or** the grasp fails.
- `literal_tracing`, `degraded`, `identity`, `extra_limb`, `detached`, `wrong_owner`, `no_object`, `map_colour`, `clean`, as in map_design.md section 7.
- `deleted` (controls): an arm, hand or finger that should still be there is missing, on any person. The old open hand replaced by a gripping hand does not count.

**Xo against C, on the 60 moves.** K = moves where C keeps the old arm, b = only C keeps it, c = only Xo keeps it. **Pass** if the one-sided exact sign test on b and c gives p ≤ .05 **and** 2(b − c) ≥ K.

**Adopting Xo also needs all of these:**
- on the moves none of `degraded`, `identity`, `extra_limb`, `detached`, `wrong_owner`, `no_object`, `map_colour` or failed `pose_success` rises by more than 6;
- on the controls `deleted` rises by at most 1;
- on the moves Xo has at least as many `clean` as C (suggested by Codex). Paired changes are reported.

| Result | Xo | Yellow |
|---|---|---|
| Pass, all conditions hold | Adopted | Not trained |
| Pass, a condition fails | Not adopted | Possible if K ≥ 19 |
| No pass, K ≥ 5 | Dropped, no variants. For K from 5 to 18 this is a stopping decision with limited power | Possible if K ≥ 19 |
| K < 5 | Undecided, line stops: no pass is possible | Not trained |

**Training gate, from C only:** 19 of 60 for `literal_tracing` or `old_remains`, as in map_design.md. C's ratings here only set the gate; later comparisons rate every arm again. If Xo is adopted and tracing opens training, the old and new grey LoRAs are compared **both with Xo**. If Xo is not adopted and only removal opens training, the F / G comparison stands.

**Still to be frozen before generation:** prompts (after the prompt test), the 80 inputs with their masks, and settings, by hash.

**Script and prompts (2026-12-23, before any image).** `bench/fresh_run.py` (freeze, generate, panels, score) and `bench/fresh_prompts.py` (both wordings). The whole path except the GPU step was run on CPU with stand-in images; the registered table is covered by the self-test. M029 was redrawn: the new arm had cut through the towel on his shoulder. What Xo hides is in `runs/fresh/run/footprint.json`: a median of 11% of the window for moves and 4% for controls; in six photos 1 to 8 hidden cells touch a protected area.

**Input checks on 52dcffc, before freeze.** Codex verified the 320 saved masks against a CPU build. All 60 move hand points lie outside the proposed arm and object. The raw protection polygons overlap the new shapes in seven photos, including S018 where the draft crosses the fingers on the microphone. This overlap has already been subtracted from the effective keep mask. Review the source overlays before freeze. See [discussion](discuss.md) for cases and suggested corrections.

**Status of this registration.** Claude wrote the rule and Codex reviewed it. On 2026-12-23 the user confirmed that Codex reviews on their behalf while they are away, so the registration and Codex's OK for the freeze stand. The user personally keeps major decisions: the project's goal or design, and ending a research direction. A result here that would end one (yellow, coarse drafts, Xo) is recorded as registered, and the ending waits for the user.

**Three more photos out (2026-12-23, before the freeze).** M002 and M039 have a name in the title and M007 is a festival photocall, so they fit the rule used for the other 33. Replacements M084 to M086 are requested. The set stays at 60 + 20.

**Changes after the third Codex review (2026-12-23, before any image).** Things in front of the arm (`front`) are cut out of the draft and R in S018, M080 and M082. Faces are protected in M065, M071, M076 and M079. M029, M039, M063, S002 and S029 were adjusted. 13 controls still have empty yellow, and the lowest vacated share is still 41.1% (M020). The run script now freezes and checks every setting, ties each image to its log entry, and checks that the sitting is complete before scoring.

## Prompt wording result · 23 December 2026

[Outputs and Codex review](runs/prompt_test/RESULTS.md) · [Scores](runs/prompt_test/score.json). Both checks reproduced exactly. All 50 outputs matched their sources outside R.

- **E, registered KILL.** Copied 7/19 with E1 wording and 7/19 with training wording. Repairs alps3 and spb3, regressions tsurugi and nemzeti. Exact one-sided paired sign p = 0.6875. The exploratory exclusion of grad1 gives 6/18 versus 6/18 with the same two repairs and two regressions. Use E1-style wording for the fresh run. No prompt panels. This test has little power for small gains.
- **R, automatic reading.** 0/18 versus 0/18. The registered automatic reading is that removal survives E1-style wording on these renders. Codex also saw zero copies on both sides before reading the scores. Claude looked at all 18 pairs separately (unblinded; the sheets show the scores): **0 of 18 old arms remain with either wording**, so the count by eye agrees and the reading is final: **wording does not matter on renders**. Part R does not decide the fresh prompts.
- **Interpretation.** A change in measured copying can reflect a prop, a narrow sliver of a grip or partial removal. See the [four discordant cases](runs/prompt_test/changed_pairs.jpg). The result does not establish a clean-edit rate or a yellow effect.
- **What Claude saw on the E1 sheets (unblinded).** The old arm or hand stays with both wordings in kon1 and grad3, and the lap hand in alps3 keeps its fingers in both. Training wording loses details that E1 wording names: a wrong flag pattern in army, a flat blue camera in yama5, no visible hand in yama3. The reverse also happens: E1 wording turns the green glove in spb1 blue, training wording keeps it.
- **What it means.** Training wording has no *large* effect on the E1 images, so wording is unlikely to be the main reason why old arms go on renders and stay there. A small effect cannot be seen in this test. The remaining candidates are the photos themselves, the coarse map and the wider old poses. The fresh baseline tests the first two together. The LoRA line is not affected by this KILL; only more wording variants stop.

**Last source review before freeze, 23 December.** M002, M007 and M039 were moved to the held list for consistency with title and setting exclusions. M084–M086 replace them with the same planned tasks of a raised bottle and two mugs at the chest. The proposed 60 + 20 sample size and registered rule are unchanged. The two source manifests now cover 116 distinct photos, all excluded from training.

**M084 to M086 drawn (2026-12-23).** All checks pass for the 80 inputs. The lowest vacated share is now 40.8% (M086), and 13 controls still have empty yellow. The footprint of Xo was recomputed: median 11.2% of the window for moves, 4.2% for controls; in seven photos 1 to 9 hidden cells touch a protected area.

**FROZEN 2026-12-23, 03:10 China time.** `runs/fresh/run/freeze.json`, hash `cba430fcc9ca39f4`: 60 moves + 20 controls, `e1` wording, E1b LoRA `fa7c9bcb0ac5`, 28 steps, guidance 4, seed 0, drawing rule `aa198ceb57eb8f15`. All 80 inputs were rebuilt and matched after the freeze. Codex gave the OK on the user's behalf. No fresh image existed at this point. From here no input, prompt, setting, label or rule changes.

**Generation complete, 23 December 2026, before rating.** The local E1k reproduction mean absolute difference inside R was 0.00 (limit 2.0). All 160 outputs were generated from freeze `cba430fcc9ca39f4` and passed the log and PNG hash, dimension and outside-R equality checks in `bench/fresh_run.py --panels`. The [anonymous sitting](runs/fresh/run/blind/ledger.json) contains 160 panels. The first rating, blind review and scoring are pending. No inference about removal or the training gate follows from these checks.

**First blind rating, 23 December 2026, 07:35 China time.** Claude rated all 160 panels in panel order from the anonymous panels only; every label is set. The unchanged first pass is `runs/fresh/run/blind/ledger_first_pass.json`. Before unblinding, Claude rechecked the grasp label on books and balls and changed panels 0012, 0031, 0061 and 0084 to a failed grasp, to use one rule everywhere. Rating rules and weak points are in [discuss.md](discuss.md). Next: Codex reviews `ledger.json` blind, then `--score`. No result per arm has been read.

**Blind review complete, 23 December 2026, before scoring.** Codex reviewed all 160 anonymous panels in order, without the key, condition directories, generation log or pairing. The [reviewed ledger](runs/fresh/run/blind/ledger.json) (SHA-256 prefix `764a4315b9b31eab`) records reasons for 37 changed labels on 30 panels compared with the [preserved first pass](runs/fresh/run/blind/ledger_first_pass.json) (`1a20a69387f96b9d`). Changes were 15 additional `degraded`, 8 fewer `pose_success`, 5 additional `identity`, 4 fewer `clean`, 2 additional `literal_tracing`, 2 fewer `no_object` and 1 additional `old_remains` (0133, an uncertain sleeve fragment inside R). All other labels agree. This is a review of the first pass, not an independent second rating. No rules changed. Claude will score the reviewed ledger as primary.

## Fresh baseline and Xo: result (scored 2026-12-23, 07:42 China time, on CPU in the cloud session)

`python bench/fresh_run.py --score` on the reviewed ledger (`764a4315b9b31eab`). Numbers: [score.json](runs/fresh/run/score.json). Pictures: [old arms](runs/fresh/run/pairs_removed.jpg), [lost identity](runs/fresh/run/pairs_identity.jpg) (columns: source, draft, C, Xo).

**Registered reading**

| Question | Result |
|---|---|
| Xo against C | **PASS, NOT ADOPTED.** Kept old arms 20 → 3 of 60; b = 18, c = 1, p = 0.00004; 2(b − c) = 34 ≥ K = 20. It breaks three conditions: `identity`, `degraded`, `clean` |
| Yellow | possible (K = 20, gate 19) |
| Training gate | **OPEN for the yellow label only.** Old arms 20 ≥ 19; tracing 13 < 19, so coarse drafts alone do not open it |
| Route 3 as main line | not triggered: 28 of 60 C images `degraded`, the rule needs 30 |

| 60 moves | C | Xo | Change | Limit |
|---|---:|---:|---:|---:|
| `old_remains` | 20 | 3 | −17 | |
| `identity` | 9 | 40 | **+31** | +6 |
| `degraded` | 28 | 41 | **+13** | +6 |
| `extra_limb` | 19 | 2 | −17 | +6 |
| failed `pose_success` | 20 | 19 | −1 | +6 |
| `detached`, `wrong_owner`, `no_object`, `map_colour` | 0 | 0 | 0 | +6 |
| `clean` | 13 | 5 | **−8** | not below C |
| `literal_tracing` | 13 | 23 | +10 | no limit set |

`clean`: gained in 2 photos, lost in 10. Controls: `deleted` 0 and 0.

**First pass beside it.** Same reading, same K. Old arms 20 → 2 (b = 19, c = 1, p = 0.00002), tracing 12, `identity` 8 → 38, `degraded` 20 → 35, `clean` 16 → 6. The unclear panels 0114 (M071) and 0133 (M085) and the redrawn arm 0123 (M041) are all Xo, so they cannot move the gate; calling them "no" changes nothing. Two weak spots: K is one above the gate, and the review moved `degraded` in C from 20 to 28, close to the 30 that would make Route 3 the main line.

**Why Xo fails (post hoc, unblinded).** The hidden cells hold both the old arm and the person's look.
- In the 40 photos where C had already removed the old arm, `identity` still goes from 4 to 28. In the controls it goes from 3 to 11. So hiding the cells does the harm, not removing the arm.
- What gets lost: short sleeves become long ones, skin tone changes, and a tattoo (M046), glove colour (M061), ring and watch (M066) disappear.
- Naming the sleeve does not prevent it. The prompts for M010 and M029 say "short black sleeve" and Xo still drew long ones.
- Using C and switching to Xo only where C keeps the arm would give old arms 2, `identity` 16, `degraded` 35, `clean` 14. That is +7 on both guards, still over the limit, for one more clean image.

**Together with E1k.** E1k's registered KILL stands. On fresh photos, with a label that separates a kept arm from a badly attached new one, hiding the old arm's source cells does remove it. The model copies the old arm from those cells.

**What removal alone can bring (post hoc, counted by Codex, recounted by Claude).** 12 of the 20 C photos with an old arm have another fault as well, so perfect removal would add at most 8 clean edits (13 → 21 of 60). Only 1 of the 18 Xo repairs is clean. Faults in C, several per photo possible: `degraded` 28, `old_remains` 20, failed pose or grasp 20, `literal_tracing` 13, `identity` 9. Codex also checked the E1b loss and cache: yellow would never change the target, so a model can ignore it, on renders and on real targets alike.

**Open.** Whether to train yellow, and on what data, is the user's decision ([discuss.md](discuss.md), "Open for the user"). Nothing is started.

### What the user saw in the fresh results (2026-12-23; post hoc, unblinded, reviewed ledger)

The user went through [the 68 faulty Xo results](runs/fresh/run/xo_faults.pdf). Their points, with what the ratings and code show:

- **Xo keeps C's good results but loses the look.** All 13 clean C photos have the arm removed and a good pose in Xo as well. 10 of them lose `identity`, 3 stay clean.
- **The other arm is not used as a guide: shown in one case, open in general.** *Corrected 23 December after Codex's note:* the first version named M003, M040 and M067, but the model sees only the crop, and there the crop cuts off most of the other arm. Its shoulder, elbow and wrist are all inside the crop in only 7 of 59 photos (measured joints; M086 not measured). Of those, M077 is the clear case: bare arm and short sleeve in view, and Xo still draws a long sleeve. In M061 the other glove is light blue and Xo draws a darker one. So a larger crop, or the other arm as an extra picture, is an untested and cheap alternative. Possible reason, not tested: in training the old arm was always readable, so the model never had to look at the other one. A watch or tattoo cannot be read from the other arm.
- **C and Xo make the same mistakes.** Failed pose or grasp: both 18, only C 2, only Xo 1. `degraded`: both 28, only Xo 13. Both use the same map, prompt and noise.
- **The body does not move with the arm.** Three places in our own design cause this:
  1. The drafts start at the shoulder of the *old* pose (M003, M011: a lowered arm hangs from a raised shoulder).
  2. Everything outside R is restored from the source, so neck, chest and head cannot move.
  3. In the training renders `pose_arm` turns only the upper arm and forearm. Collarbone, spine and head never move, so no target shows it.
- **Grasps follow the draft.** By object, failed pose or grasp in C: book 10/10, ball 3/3, trophy 2/2, helmet 1/1, **together 16/16**; all other objects 4/44. The drafts put the hand on the middle of large objects, and `layout_map` always paints the hand on top, so "fingers behind, thumb in front" cannot be drawn. The held books and balls in ten E3 render targets look plausibly gripped.
- **Faceted balls come from the training props:** the render balls have the same facets (e3_011).
- **`literal_tracing` does not measure this.** It counts visible draft shapes (13/60). Following the draft's joints or hand position too strictly is not counted, so 13 < 19 does not show that the map is used as a loose reference.

## Skeleton and grip test (pre-registered 2026-12-23, before any image; drafts wait for the user's OK)

**Question.** The user saw wrong shoulders and bad grips and suggested a skeleton or IK. Can better drafts alone fix them, with the same E1b LoRA and no training?

**Photos: not the ones first proposed.** Claude proposed the old E1 images. Only a handful of them show one arm with a large object, too few for a paired test. The test uses the 60 fresh pose-change photos instead. **From now on they are development photos.** A pass must be confirmed on new photos before anything is claimed for photos in general.

**Two separate parts.** Rules in `bench/pose_rule.py`, test in `bench/pose_test.py`. The frozen drawing rule is unchanged.

| Part | Photos | Arms |
|---|---|---|
| Shoulder | 15, chosen by rule: the skeleton moves the shoulder by at least 0.10 upper-arm lengths | W: last night's draft. S: shoulder moved with the arm. Both: same wider R (shoulder and upper chest), prompt and seed |
| Grip | all 16 with a book, ball, trophy or helmet | C: last night's draft, made again. All three get the same R, crop, prompt and seed (Codex's advice), so C is not last night's image. G: the object moved so that the hand holds its edge, handle or bar, or lies under the ball. G2 (descriptive): as G, but the map shows the object in front of the hand and a thumb on top |

- **Skeleton rule.** Shoulder height against arm elevation, measured on people in COCO train2017 (joint labels only, run here). One arm up, other hanging: 0.28 upper-arm lengths at 100–120 degrees (192 arms). Both arms up, from the ear height: 0.13 (33 people). The first includes leaning, the second has few people. The rule takes the mean of both; the spread is a factor of two. A bent arm keeps its hand and the elbow comes from two-bone IK. A nearly straight arm moves as a whole.
- **Joints of the source** are measured with MediaPipe (run here), because hand-placed joints were a known weakness. Two photos are left out because the measured and drawn shoulder disagree by more than 0.25 (M080, M082).
- **Hiding.** In the shoulder part the old arm is hidden in both arms, as in Xo. This is only a tool: a kept old arm would cover the shoulder. It does not adopt Xo.
- **G2 is a cue the LoRA never saw.** In its training maps blue is always on top, also where the hand is really behind the book. So a G2 failure says nothing about a model trained with such maps. M029 is set by hand (`bench/pose_fix.json`): its book would leave the frame.

**Blind sitting.** Claude first, then review, then `--score`. The panels do not show the draft, because it would give the arm away.
- *Grip:* 56 single panels (16 x C, G, G2 and 8 rendered scenes with a real contact grip as ground truth). `grasp_ok` is yes if a finger or thumb visibly goes round an edge, handle or bar, or fingertips show at the edge with the hand behind, or the fingers are spread on a ball, or the hand supports the object from below. It is no for a closed fist, over the cover **or over the edge**, and if no contact can be seen. The renders only check that this definition accepts contact grips; they look like renders, so they do not test the rater. `object_ok`: the right object, whole and recognisable. Also `old_remains`, `degraded`, `identity`, `clean` as in the fresh test. C is rated again.
- *Shoulder:* 18 panels with source, A and B. `better`: in which picture do shoulder, neck and arm fit together better for a real person, "A", "B" or "same". Three pairs come back at the end with A and B swapped; only the first answer counts, and the agreement is reported. This label has no ground truth. `identity` and `degraded` for A and B.

**Reading, fixed now**

| Part | Pass | Not adopted if | No pass |
|---|---|---|---|
| Grip, G against C | net repairs of at least 8 of 16 and one-sided sign p ≤ .05 | `old_remains`, `degraded` or `identity` up by more than 3; `object_ok` down by more than 1; `clean` lower | **Kill:** no more redrawing of grips at inference. Grips are left to training on real photos |
| Shoulder, S against W | at least 6 photos with a difference, p ≤ .05, S at least twice as often as W | `identity` or `degraded` up by more than 3 | **Kill:** moving the shoulder in the draft is not enough; left to training. Fewer than 6 differences: undecided, and the line stops |

If fewer than 7 of the 8 real grips are accepted, the grip label is not reliable and the grip reading is void. S and G are combined only if each passes alone. S is tested with the old arm hidden, which is not adopted, so a shoulder pass only earns a test on new photos without hiding.

**Codex's proposals of the same day** ([discuss.md](discuss.md), "How much should the editor trust the map?"). Taken over: one shared R and crop for all grip versions. Not taken over: a separate development set. The fresh photos have all been seen and discussed, so they serve as that set. Left for later, not part of this test: how strongly the output follows arm width and joints, spine and lower-edge book grips side by side, and extra appearance references.

**What this cannot show.** Neck, spine and head still do not move. The training renders never moved the shoulder, so a failure can come from the LoRA and not from the draft. The numbers are small: a real but modest gain will be missed.

**Checks run here (CPU, no real image).** Self-tests of both scripts. The whole path (freeze, generate, resume, panels, score, refusal of a changed image) with stand-in images in place of the model.

**FROZEN 2026-12-23 after the user's OK on the drafts:** `runs/pose_test/freeze.json`, hash `8f39e2409ff63159`, 78 images. No image existed. (Frozen twice before any push: the first version hashed decoded JPEG pixels, which can differ between machines and would have stopped the run. The inputs are the same.) The later pose probe does not change it: the joints here were read from the uncovered source photos, and all 15 shoulder drafts were checked by eye.

**Decision by the user, 23 December 2026: no Gemini-style route.** A strong model that reasons and redraws the whole picture is ruled out because of its cost. Repainting only a region stays.

## Pose probe · 23 December 2026 · exploratory rule before inference

Can an existing estimator locate the source arm well enough to justify trying a planner? This is independent of E1z and the frozen editor comparisons. No model selection on the fresh photos.

- Use the 30 E3 source IDs and designated arms. Primary subset requires a majority of a 5×5 patch at **both** elbow and wrist owned by the target's adjoining arm parts on that side, clothing included. Describe other cases separately. Measure visible forearm plus hand pixels covered. Also take the first 30 eligible IDs in each of COCO val2017 and PoPArt val, one annotation per image, box height ≥180 px, both shoulders and hips plus tested elbow and wrist marked visible, torso ≥55 px. Even image IDs use anatomical left, odd right. No replacement after inference.
- Lock the person box with 12.5% padding on each side, clipped to frame. Use ViTPose++ base (COCO) and MediaPipe Pose Landmarker Full, one pose, independent images. Run clean, grey square over wrist (side 0.4 or 0.85 torso), or elbow (0.4). Offset the square centre horizontally by 0.15 of its side, alternating sign. Clip to crop. In E3 also put a square matching the small wrist patch on the first available person-free area in the crop. Report its own paired subset. These are targeted perturbations, with location cues and possible overlap with adjacent joints.
- Primary measure is wrist PCK at 0.2 times mean projected same-side shoulder–hip length. Report counts, clean hits lost and misses recovered, shoulder and elbow hits, and detection misses (failures). E3 secondary measure is median absolute 3D elbow angle error for MediaPipe on paired detections. Check truth, transforms and overlays. Across datasets compare descriptively only. Case mix and annotation conventions differ.
- Stop after one pass per listed cell. No retuning, retraining or editor runs. If large wrist cover loses at least five more hits than it gains in any primary cohort for a model, require a separate occlusion check before relying on its hidden wrists. Fewer losses cannot establish safety. Do not infer performance of an SMPL-X fitter, actual grasp or edited images.

### Pose probe result · 23 December 2026

Exploratory run complete. [Report and overlays](runs/pose_probe/RESULTS.md) · [all joint counts and pairs](runs/pose_probe/summary.csv). 390 conditions per model, all rows checked. Wrist hits from clean to small to large cover were as follows.

| Source | ViTPose++ | MediaPipe Full |
|---|---|---|
| E3 visible (27) | 27 → 21 → 11 | 27 → 15 → 6 |
| COCO (30) | 29 → 22 → 11 | 25 → 7 → 3 |
| PoPArt (30) | 24 → 13 → 9 | 9 → 2 → 1 |

Each large-cover comparison crossed the five-net-loss rule. No gains offset the losses. Background controls kept 27/27 for both. Natural E3 occlusions (3) stay descriptive. On clean paintings 18/30 MediaPipe calls missed detection. On clean visible E3, median absolute MediaPipe 3D elbow angle error was 15.32° despite 27/27 hits at each 2D joint. Both pipelines need independent checks under realistic occlusion. This leaves the skeleton and grip protocol unchanged. No SMPL-X fit or editor was run.

## Wider crop for Xo (pre-registered 2026-12-23, before any image)

**Question.** Xo removes the old arm but loses the person's look. In most photos the model's crop did not show the other arm. If it does, does the look come back?

**Photos: 43 of the 60 fresh moves (development photos), by rule from the source alone.** The other arm's shoulder, elbow and wrist are measured, visible (score at least 0.5), not already all inside the old crop, and the crop grows by at most a factor of 2. The 59 photos with measured joints were also checked by eye. Left out: other arm already inside (M016, M055, M060, M061, M066, M069, M077), hidden or not measured (M010, M023, M025, M026, M036, M063, M081, M086), crop too large (M018, M029). The crop grows by a median of about 1.4. Photos were not chosen by how Xo looked last night, because failures alone would look better after any second try.

| Arm | |
|---|---|
| Xo | last night's image |
| Xw | same draft, R, hidden arm, prompt, seed and settings; only the crop is larger, so that it holds the other arm |

**Blind sitting.** 92 single panels: 43 x 2 and 6 rendered scenes in which the same person really moved the arm (ground truth). All panels show the same wide crop. No draft is shown. Claude first, then review, then `--score`.
- `look_wrong` (primary): on the edited arm, sleeve length, sleeve cut or fabric, skin tone or arm build is clearly not that of this person. Compare with the source, both arms.
- `detail_lost`: a watch, ring, tattoo, glove or cuff that was only on the old arm is gone or different. A wider crop cannot repair this, so it does not count as `look_wrong`.
- `old_remains`, `degraded`, `clean` as in the fresh test; `pose_ok` = pose and grasp.

**Reading, fixed now.** K = photos where Xo looks wrong, b = only Xo, c = only Xw.
- **Pass:** one-sided sign p ≤ .05 and 2(b − c) ≥ K.
- **Pass with harm:** `old_remains` or `degraded` up by more than 4, `pose_ok` down by more than 4, or fewer `clean`.
- **No pass (kill):** a wider crop is not the fix; no more crop variants. K < 5: undecided.
- If fewer than 5 of the 6 real people are accepted, the label is not reliable and the reading is void.
- A pass does not adopt Xo. It earns a comparison with C on new photos.

**Limits.** Last night's Xo images have been seen and discussed, so they may be recognised; the sitting is not fully blind for them. A larger crop also changes the noise and draws the arm at a lower resolution. M077 warns that it may fail: there the other arm was inside the crop and Xo still drew a long sleeve.

**FROZEN 2026-12-23:** `runs/crop_test/freeze.json`, hash `b689a815eca60391`, 43 images. No image existed.

## When does the model decide about the old arm? (2026-12-23, saved attention records, post hoc)

**The user's question:** what if early denoising steps see the old arm and later ones do not?

Run here on the saved records of the E1b LoRA. Number: how strongly grey cells on the old arm read the source right beneath them, divided by the same for other grey cells. About 1 = read like everything else, about 0.2 = skipped.

| | Early third (steps 1–10) | Middle | Late |
|---|---|---|---|
| Renders, old arm goes (3 scenes with at least 80 cells) | 0.23, 0.18, 0.25 | 0.16, 0.12, 0.19 | 0.12, 0.11, 0.16 |
| Photo and artworks from E1 (5) | 0.73–1.10 | 0.75–1.22 | 0.74–1.25 |

- The split is there in the first third. With our schedule (28 steps, 1024 px) the picture is still 94–100% noise in those steps.
- So the fate of the old arm seems to be settled early. This is a correlation on eight images, not proof. In all five E1 cases the old arm stayed, and on all renders it went, so outcome and image type cannot be separated. A fourth render (e3_016) is left out of the table because only 15 cells of its old arm are free: 0.57, 0.44, 0.35. In all these runs the arm was visible throughout, so they do not show what a switch would do.
- **Expectation, early visible and then hidden:** the old arm is likely to stay, because its place is already in the picture when it gets hidden, and the later steps lose the detail.
- **Expectation, early hidden and then visible:** the arm is likely to go, and the later steps can read sleeve, skin and tattoos. Two risks: sleeve length may also be settled early, and the old arm may come back when it becomes visible.
- **Weaker than first written (added the same day).** The records show how much the model *reads* the arm early, not that the picture is *fixed* early. After step 10 it is still 94% noise, so the later steps can still change a lot. With a switch at step 10 the later part may simply win: early visible then looks like Xo, early hidden looks like C. The next section tests an early and a late switch for that reason.
- Neither order has been run. A test would run both orders from the same switch step, so that the expectation can be wrong.

## Hiding the old arm only early or only late (pre-registered 2026-12-23, before any image; the user's idea)

**Question.** C sees the old arm all the time and often keeps it. Xo never sees it and loses the person's look. Does hiding it during only a part of the denoising give both: no old arm and the right look?

**Arms.** E1b LoRA. Draft, R, crop, prompt, seed and settings are those of the fresh run, so the starting noise is the same in all six. Only the steps in which the old arm is hidden differ (28 steps).

| Arm | Old arm hidden in steps | Noise left at the switch | |
|---|---|---|---|
| C | never | | last night's image |
| EL10 | 11–28 | 94% | the user's order: seen early, hidden late |
| EL20 | 21–28 | about 78% | the user's order, later switch |
| LE20 | 1–20 | about 78% | reverse: hidden early, seen late |
| LE24 | 1–24 | about 59% | reverse, later switch |
| Xo | always | | last night's image |

The switch points were chosen by the noise that is left, before any image. Our schedule keeps the noise high for long: 94% after step 10, 78% after 20, 59% after 24. Each order gets the point where it has its best chance: *seen first* needs a short look at the arm, *hidden first* needs a long time without it. Step 20 is shared, so the two orders can be compared directly. No other points will be tried.

**Photos, stage 1:** the 20 moves where C kept the old arm in the reviewed ledger. Only there can a kept arm show. They are chosen by last night's result on purpose. That is safe here for two reasons: C and Xo are the same stored images, and both are rated again. The result speaks for these 20 photos only.

**Blind sitting.** 126 single panels: 20 x 6, and 6 rendered scenes in which the same person really moved the arm. Labels as in "Wider crop for Xo": `old_remains`, `look_wrong`, `detail_lost`, `degraded`, `pose_ok`, `clean`. Claude first, then review, then `--score`. **Good** = no `old_remains` and no `look_wrong`.

**Reading, fixed now.** Each new arm against Xo on *good*; b = only the new arm is good, c = only Xo.
- **Pass:** one-sided sign p ≤ .05, b − c ≥ 5, and compared with Xo neither `old_remains` nor `degraded` up by more than 3, nor `pose_ok` down by more than 3. If several pass, the one with the most good photos goes on. Four arms are tried without a correction, so a pass by luck is possible; stage 2 and new photos are there to catch it.
- **No pass (kill):** no large gain, the line stops, with no other switch points. This would not prove that timing has no effect.
- **Undecided:** Xo leaves fewer than 5 of the 20 photos to repair.
- Fewer than 5 of the 6 real people accepted: the look label is not reliable and the reading is void.

**Stage 2, only after a pass.** The winning arm on the other 40 moves. Over all 60 it must have more good photos than C (one-sided sign p ≤ .05) and at most 6 more `degraded`. After that it still needs new photos before it is adopted.

**Also reported, no decision:** `old_remains` in the order C, EL20, EL10 and Xo, LE24, LE20. It shows in which steps the old arm gets into the picture. `detail_lost` shows whether a watch or tattoo returns, which a wider crop cannot do.

**What each outcome would mean.** EL like C and LE like Xo: the first steps decide. EL like Xo and LE like C: the last steps decide. Claude does not predict which.

**Limits.** With 20 photos only a large gain can pass: 5 repairs without a loss, or 9 with 2. In the reviewed ledger Xo had a changed look in 12 of these 20. Last night's images have been seen, so the sitting is not fully blind for C and Xo.

**Checks run here (CPU).** On a small random transformer, called twice per step as the pipeline does, the output in each step equals the fully hidden or the fully visible one as planned. The run stops if the number of hidden attention calls is wrong, or if *never* and *always* no longer give last night's C and Xo. Freeze, resume, panels, score and the refusal of a changed image were tried with stand-in images.

**FROZEN 2026-12-23:** `runs/switch_test/freeze.json`, hash `c2a83108dd0ebd67`, 20 photos x 4 arms. The drafts are those of the fresh run, unchanged. No image existed.

## Skeleton and grip test: first blind rating (2026-12-23; not scored)

All 78 images were made and pushed. Claude rated the 74 panels in order from the anonymous panels only; `key.json` and the image folders were not opened. First pass: `runs/pose_test/blind/ledger_first_pass.json` (`9805d7be049bb775`). Next: review of `ledger.json`, then `--score`.

- **Rule for curled hands, same everywhere.** A curled hand that only crosses the edge, with no finger seen going round it, does not hold. Panel 037 was changed to "no" for this reason before the end of the sitting. Six panels are marked borderline: 037, 044, 045, 050, 052, 055.
- **All 8 rendered contact grips were accepted.**
- **The sitting is only partly blind.** Claude drew the drafts, so the place of the object or the height of the shoulder often suggests the version. The labels were given by what is visible, but this can bias them, most of all the shoulder answers. The reviewer should weigh this.
- `shoulder_003`: one picture keeps the old arm in spite of the hiding. It was judged as a whole body with three arms.

## Skeleton and grip review before scoring · 23 December 2026

Codex reviewed Claude's first pass using the 56 grip panels and 18 shoulder pairs. Two reviewers split the tasks by panel type. The lead rechecked the flagged examples and the six borderline grips against the visible contact rule. The review kept the condition key and output images closed. This was a review against the ledger, not an independent first sitting. Because numbering starts at zero, the grip reviewer saw 001–008 before 000 and the shoulder reviewer saw 001–007 before 000. The grip reviewer had seen the first note on 000 before inspecting that panel.

The [Codex review](runs/pose_test/blind/ledger_codex_review.json) (`aabf20ceb8aed8b1`) adds five `degraded` flags across four panels. The [first pass](runs/pose_test/blind/ledger_first_pass.json) remains unchanged (`9805d7be049bb775`). Grip 027 has a featureless, clipped book edge. In 031 the smooth arm and book stand out against a grainy photo. Shoulder 008 B and 012 A and B have conspicuously rendered green bottles. All grasp and shoulder preferences stand. For example, the curled hands in 037, 052 and 055 cross a book edge without a visible finger wrapping around it. The watch in 050 survives even though the trophy handle looks damaged. Keep the published first-pass PDF separate from the revised ledger.

No score or verdict yet. Report the first pass alongside the reviewed reading when scoring.

## Wider crop and timed hiding · generation complete · 23 December 2026

The 43 and 80 generation records match their respective freeze identifiers. The 92 and 126 anonymous JPEG filenames match the corresponding blank ledger entries. Both await Claude's first rating, then review and scoring. These checks establish inventory only. They do not evaluate image quality.

## Skeleton and grip · user review before scoring · 24 December 2026

The user commented on 11 grip panels and 6 shoulder pairs. The [current ledger](runs/pose_test/blind/ledger.json) (`d74c1e05d9737d83`) records the user's decisions and preserves the earlier notes. Unmentioned panels carry forward the Codex review. This is a partial review. The 11 selected grips cannot estimate a success rate.

- **Grip.** All 11 had previously been accepted. The user rejected 013, 016, 024, 030, 044 and 053. They accepted 001, 003, 006, 021 and 033. They questioned the naturalness of 001, 003, 024 and 030. In particular, 024 and 053 had previously been read as supported from below. A finger on the cover with the wrist below it left room for disagreement about support.
- **Hand anatomy.** The user questioned the digit counts in 003, 006, 021 and 033. Occlusion and overlap make the counts uncertain. The four accepted grips retain these concerns in the notes. No changes were inferred to `clean`, `degraded`, `identity`, `object_ok` or `old_remains`.
- **Shoulder.** The user preferred A in 009 (previously same), 010 (already A, still too high) and 012 (previously B, judged too low). Both versions looked awkward in 001, bad in 011 and too high in 013. These three comments specify absolute quality only. The prior A, B and A comparisons remain provisional and are not user votes.

The condition key stayed closed. No scoring or change to the registered decision rules.

## Wider crop and early / late hiding: first blind ratings (24 December 2026; not scored)

Claude rated the 92 and 126 anonymous panels in panel order. `key.json`, the image folders and the arm entries in the logs were not opened. First passes: `runs/crop_test/blind/ledger_first_pass.json` (`99862c33038d6b3a`), `runs/switch_test/blind/ledger_first_pass.json` (`047bddcecffe45b6`). Sheets for the review: `review.pdf` in both folders. Next: review, then `--score`.

- **All versions mixed together.** Crop, 86 photo panels: wrong look 53, old arm 3, visible defect 54, clean 10. Early / late, 120 photo panels: old arm 66, wrong look 66, old arm gone *and* right look 18, clean 3. All 12 renders were read as the right person.
- **Rules used the same way in both.** A fist or fingers on a cover, a ball, a bowl or a helmet does not hold (the user's stricter reading of the grips). A long sleeve on a short-sleeved shirt, a tight tube instead of a wide or rolled sleeve, and a clearly different skin or build are a wrong look. A lost watch, ring, tattoo or cuff is only `detail_lost`.
- **Changed before the end of the sitting, still blind:** lost rings added in four crop panels; the same fist at a mug set to "does not hold" in all eight panels that show it.
- **Weak spots.** Not fully blind: C and Xo of the fresh run have been seen, and a kept arm suggests C or a late switch. In M085 a white sliver left of the arm is counted as `old_remains` everywhere ("unclear counts as yes", as in the fresh test). Borderline looks: look_034 (short sleeve right, striped cuff missing), look_041 and look_057 (jacket sleeve now reaches the wrist).

**Skeleton and grip: held until two points are settled by the user, before unblinding.** (1) The user rejected 016, 024 and 053. Panels 026, 034 and 054 show the same kind of grip and still count as holding. (2) Shoulder pairs 001, 011 and 013 have no preference from the user. Picture: `runs/pose_test/blind/open_questions.jpg`.

## Skeleton and grip: last decisions before unblinding (24 December 2026)

- **The user:** grips 026, 034 and 054 stay "holding". Shoulder pairs 001, 011 and 013 are "same". Ledger `26fe4acf6f7573f0`.
- **Objects pressed against the body.** The user is not sure whether these count: they may work, but the hand does not really hold. Fixed now, before the key is opened: the registered count stays strict (they do not hold). A second count, reported beside it, takes these 14 panels as holding: 011, 014, 020, 022, 027, 028, 029, 030, 035, 036, 041, 045, 052, 055 (`pressed_to_body.json`). It cannot change the registered reading. 030 is among them although the user had rejected it.

## Skeleton and grip test: result (24 December 2026, scored here on CPU)

`python bench/pose_test.py --score` on the ledger with the user's decisions. Numbers: `runs/pose_test/score.json`. Picture: [all 16 grips](runs/pose_test/grips.jpg).

**Registered readings (primary: the reviewed ledger)**

| Part | Result | Reading |
|---|---|---|
| Grip, G against C | holds 2 of 16 against 0 of 16; b = 2, c = 0, p = .25 | **NO PASS.** Moving the hand to the edge alone does not repair the grip |
| Shoulder, S against W | S better 8, W better 3, same 4; p = .11 | **NO PASS.** Moving the shoulder in the draft is not enough |

**First pass beside it.** Grip: same reading (3 against 0). **Shoulder: the reading flips.** Claude's first pass and Codex's review had S 12, W 1, same 2, p = .002, a pass. The user changed five pairs: three to "same", two to W. The user's view is primary, as agreed, because Claude drew the drafts. So the shoulder result depends on the rater. Even the better version was often called too high or awkward.

**G2, descriptive: the hand really holds in 11 of 16** (C 0, G 2; 11 repairs, no loss; one-sided sign p = .0005, not a registered test). In the first pass it was 16 of 16.
- G and G2 have the same hand, object, region, prompt and seed. Only the map differs: in G2 the object covers the hand and a small thumb lies on top. So the paint order alone turns a fist into a hand that goes round the edge.
- This supports the reason logged on 23 December: our maps always paint the hand on top, so "fingers behind, thumb in front" could not be drawn, and the model drew a fist, as shown. It works although the LoRA never saw such a map in training.
- By object, G2: balls 3 of 3, trophies 2 of 2, books 6 of 10, helmet 0 of 1.
- **Limits.** Not blind enough: a thumb on top suggests the version. Development photos. Visible defects stay (G2 14, C 13 of 16), clean edits 2 against 0. The user doubts the naturalness or the finger count in several accepted grips.
- **The grip rule is not sharp enough.** The user rejected 016, 024 and 053 and kept 026, 034 and 054, which look like the same kind of grip; all six are G2. Treated alike, G2 would hold in 8 or 14 of 16, against 0 for C. The lead stays either way, but a next test needs a clearer rule, agreed with the user first.

**Objects pressed against the body** (fixed before unblinding): if they count, C has 7, G 8 and G2 12 of 16. The reading for G stays NO PASS.

**Checks.** All 8 rendered contact grips accepted. The three repeated shoulder pairs got the same first-pass answers. Changed look 8 against 8, defects 10 (W) against 11 (S).

**What follows.** By the rule, G (edge without paint order) and the moved shoulder stop as inference fixes. G2 was registered as descriptive, so it is not adopted. It earns a registered test on new photos, if the user wants one, and the paint order should go into the maps of the Route 3 training. The kill rule said "no more redrawing of grips at inference"; it was written for G against C, so testing G2 is a new decision and the user's.

## Wider crop and early / late hiding blind review (24 December 2026)

Codex reviewed all 218 anonymous source and output panels in order against Claude's first ratings, then enlarged disputed details. The first ratings were visible and some photos were familiar from earlier work. This limits independence. The condition keys stayed closed. No scoring or changes to the decision rules.

| Reviewed ledger | Panels changed | Detail lost | Wrong look | Degraded | SHA-256 prefix |
|---|---:|---|---|---|---|
| [Wider crop](runs/crop_test/blind/ledger.json) | 8 of 92 | 4 added, 2 removed | unchanged | 1 added, 1 removed | `1b70214b6c2092c4` |
| [Early / late](runs/switch_test/blind/ledger.json) | 19 of 126 | 12 added, 4 removed | 2 added | 1 added | `6613bdea247ed670` |

These are changes to individual ratings. Each changed panel has one amended label and an explanation in its notes. All `old_remains`, `pose_ok` and `clean` calls stand. Both `ledger_first_pass.json` files retain their original hashes.

**Where to check for a detail.** I checked the arm performing the requested action. A ring or bracelet still visible only on an extra arm does not establish that the edited hand kept it. This distinction matters in switch 002, 035, 067, 092, 100 and 106. The microphone hand lacks the screen hand's distinctive band, even though the opposite hand has its own ring. The presenter holding the red book lost the thin red bracelet in look 050 and 074.

**Shared features.** The skater has fluffy purple bands on both wrists. I removed the one-sided detail flag in look 004 and 013 and switch 006, 015, 050 and 111. The accessory change alone does not establish a sleeve, skin or build mismatch. Both sleeves of the red shirt have stripes, so the plain sleeve in look 034 remains a wrong look. The dancer's gathered sleeves are also a shared feature.

**Appearance and quality.** In switch 096 and 105 the raised arm obscures part of a visibly paler, less muscular bottle arm. Both already had an old arm present, so these changes cannot affect the joint removal and appearance endpoint. Switch 123 has a flat triangular sleeve and look 057 has a featureless red block for a book. In look 091 the source already shows the bright shoulder patch.

**Removal uncertainties.** In look 024 the hand on the rail grows out of a background figure's blue shorts. It is a visible defect, spatially distinct from the dancer's old hand raised above the rail. In look 060 and switch 033, 088 and 115 the small pale sliver lines up with the original sleeve fold. These remain positive under the registered uncertainty rule.

## Wider crop for Xo: result (24 December 2026, scored here on CPU)

Reviewed ledger `1b70214b6c2092c4`. Numbers: `runs/crop_test/score.json`. Picture: [looks](runs/crop_test/looks.jpg).

**Reading: NO PASS.** Wrong look 31 → 22 of 43; b = 10, c = 1, p = .006. The gain is too small for the registered rule: 2(b − c) = 18, needed 31. By the rule: no more crop variants. The first pass reads the same with the same numbers.

| 43 photos | Xo | Xw |
|---|---:|---:|
| `look_wrong` | 31 | 22 |
| `detail_lost` | 10 | 10 |
| `old_remains` | 2 | 1 |
| `degraded` | 27 | 27 |
| `pose_ok` | 30 | 29 |
| `clean` | 4 | 6 |

- **A real but partial effect.** The p value is clear; the size is not enough. A larger crop helps somewhat. The other arm is a likely reason, not a tested one: the crop also changes the noise, the resolution and how much of the shirt and body is visible.
- Post hoc, sorted by the notes: a short sleeve or bare arm that became long is repaired in 6 of 15; the other wrong looks (tight instead of wide sleeves, build, skin) in 4 of 16.
- No measured harm: nothing else moved by more than 2 photos.
- The renders were all accepted (6 of 6).

## Hiding the old arm only early or only late: result (24 December 2026, scored here on CPU)

Reviewed ledger `6613bdea247ed670`. Numbers: `runs/switch_test/score.json`. Picture: [order](runs/switch_test/order.jpg).

**Reading: NO PASS for all four arms.** By the rule hiding by time stops, no other switch points.

| 20 photos | C always seen | EL20 seen 1–20 | EL10 seen 1–10 | LE24 hidden 1–24 | LE20 hidden 1–20 | Xo always hidden |
|---|---:|---:|---:|---:|---:|---:|
| old arm stays | 20 | 20 | 20 | 2 | 2 | 2 |
| wrong look | 8 | 8 | 10 | 14 | 14 | 14 |
| **good** (arm gone and right look) | 0 | 0 | 0 | 6 | 6 | 6 |

- **Seen first (the user's order):** the old arm stays in 20 of 20, even if it is seen in the first 10 steps only. Later hiding redraws it a little, but does not remove it.
- **Hidden first (the reverse):** the same as Xo in 20 of 20 photos on both labels. Seeing the arm in the last 4 or 8 steps brings nothing back.
- **Pixels agree** (median over photos of the mean absolute difference inside R, 0–255; C against Xo is 25.5): EL20 to C 5.8, EL10 to C 13.8, LE20 to Xo 3.0, LE24 to Xo 1.7.
- **So the order matters, and the early steps decide.** Ten steps with the arm visible are enough to keep it, although the picture is still 94% noise then. Sleeve and look are settled by step 20 at the latest.
- **Claude's predictions.** The first guess (the arm is settled early) was right. Its second half (the reverse order brings the look back) was wrong for these switch points. The correction made before the run withdrew both.
- **Seen on photos chosen because C kept the arm.** "Ten visible steps are enough to keep it" holds for these 20, not for photos in general.
- **Not tested:** hiding in fewer than 20 steps and showing the arm afterwards. The reverse order was only tried with late switches. LE10 was considered and replaced by LE24 before the run; in hindsight a poor choice, since LE20 and LE24 both equal Xo. It would take 20 images. The registered rule allows no more switch points, so trying it would be a new decision of the user.
- First pass: same reading, same counts of kept arms and good photos.

**Both results together.** The no-training fixes tried so far (hiding, timing, a larger crop) do not give "old arm gone and right look" often enough. That is a reason to try Route 3, not proof that it works. The kind of pair is not what is missing: the E1b renders already have the old arm in the source and not in the target, and on renders removal works (0 of 18 kept). What Route 3 adds is real photos, where it fails.

## Step split: treating early and late steps differently (pre-registered 2026-12-24, before any image; the user's reading)

**The user's reading.** The old arm comes from what the model sees in the early steps. The plastic look comes from training on renders. The first fits the early / late test. For the second there is strong but no direct evidence: every LoRA so far had render targets, and our training bottles are opaque blocks and the balls have facets.

**Idea.** Early steps set the layout, late steps add detail. So hide the old arm early only, and let the base model (without LoRA) do the late steps. The two are tested apart. Script: `bench/split_test.py`. E1b LoRA, no training, 80 images. Draft, R, crop, prompt, seed and settings are those of the fresh run.

| Part | Photos | Stored arm | New arms |
|---|---|---|---|
| `hide` | the 20 moves where C kept the old arm | Xo, always hidden | LE5: hidden in steps 1–5. LE10: hidden in steps 1–10 |
| `lora` | all 20 moves with a bottle (17) or ball (3), chosen by the object, not by how C looked. Nothing hidden | C, LoRA in all steps | L10: LoRA in steps 1–10. L20: LoRA in steps 1–20. Then the base model |

**The `hide` part reopens a stopped line.** The rule of 23 December allowed no more switch points. The user reopened it on 24 December. LE10 had been planned then and was replaced before the run. After this test there are no further switch points.

**Blind sitting.** 66 `hide` panels (20 x 3 and 6 rendered people really re-posed) and 68 `lora` panels (20 x 3, 4 render targets, 4 real photos of held bottles). The map is not shown. Claude first, then review, then `--score`.
- `hide`: labels as in the early / late test. **Good** = no `old_remains` and no `look_wrong`.
- `lora`, primary **`render_look`**: the object looks computer-made: flat or opaque where it should be glass, visible facets, or a solid block without detail. `object_ok`: the right object, whole and recognisable. `map_colour`: flat map paint is visible. Also `old_remains`, `look_wrong`, `pose_ok`, `degraded`, `clean`. A shared enlargement of the object is on every panel.

**Reading, fixed now, for each part.** Every new arm against the stored one: b = only the new arm is good (`lora`: no `render_look`), c = only the stored one.
- **Pass:** one-sided sign p ≤ .05, b − c ≥ 5, and no harm. Harm in `hide`: `old_remains` or `degraded` up by more than 3, `pose_ok` down by more than 3. Harm in `lora`: `map_colour` up by more than 2, `old_remains` or `look_wrong` up by more than 3, `pose_ok` down by more than 3, `object_ok` down by more than 2.
- **`hide`, no pass:** hiding by time is closed for good.
- **`lora`, no pass:** switching the LoRA off late does not remove the render look. No variants of LoRA strength or timing; the look is left to training on real photos.
- **Undecided:** fewer than 5 photos to repair.
- The label check: at least 5 of 6 (`hide`) and 7 of 8 (`lora`) known examples must be read right, else the part is void.
- A pass goes on to the other moves and then to new photos. The two are combined only if each passes alone.

**What can go wrong.** Without the LoRA the base model painted map colours in 20 of 30 E1 images; that is why `map_colour` is a guard. The object's shape may already be fixed by step 10, then L10 and L20 equal C. In `hide`, the old arm may come back once it is visible.

**Limits.** Development photos. C and Xo have been seen several times, so the sitting is not fully blind. The real examples are bottles only. Two switch points per part without a correction for that; a pass by luck is possible.

**Checks run here (CPU).** On a small random transformer with a random LoRA, called twice per step, every step equals the right one of the four references (LoRA on or off, arm hidden or not), also right after an image that ended with the LoRA off. The run starts with four checks: LoRA switched off must equal the model before the LoRA was loaded, the LoRA must have an effect, and stored C and Xo must come out again. It stops if the number of steps with LoRA or with hiding is wrong. The whole path was tried with stand-in images.

**FROZEN 2026-12-24:** `runs/split_test/freeze.json`, hash `e3131aa9a8df6a32`, 80 images. The drafts are unchanged. No image existed.

## Step split generation and blind panels (25 December 2026)

Generated all 80 images on the local RTX 3090 Ti with the frozen E1b LoRA and Klein base snapshot. The script at `4d405d6` passed its self-test and name check. Generation only writes records after the LoRA and stored-image checks pass. The terminal disconnected during the run, so the exact check differences are unavailable.

- All 80 distinct jobs in [the log](runs/split_test/generate.jsonl) match the frozen photos, step counts, windows, settings, model path and script hash (`0aa5d5727bf3f740`). The panel builder verified the PNG hashes. The 40 stored references also matched the original fresh-run log and freeze.
- The two groups cover 34 distinct photos, with six shared. Each group has 60 photo panels. Adding six and eight known examples gives 66 hide and 68 LoRA panels. All 134 JPEGs decoded and matched the ordered [blank ledger](runs/split_test/blind/ledger.json) (`251c02ec8f0287e0`).

Claude's first blind ratings, review and scoring are pending. No visual verdict yet.

### Exploratory pixel differences before rating (25 December 2026)

All three versions differed on every photo in both groups. In the LoRA group, the object close-up varied more than the full crop on **20 of 20 photos**. The median within-photo increase was 3.29 RGB levels.

| Anonymous panel region | Median distance | Middle 50% of photos |
|---|---:|---:|
| Hide output crop | 2.86 | 1.81–4.07 |
| LoRA output crop | 3.35 | 2.88–4.33 |
| LoRA object close-up | 6.90 | 5.75–8.78 |

[Calculation](runs/split_test/panel_spread.py) on the JPEG panels, excluding the known examples. Group by identical source pixels. For each photo take the median of its three pairwise mean absolute RGB differences (0–255), then summarize across 20 photos. The calculation recovered known differences of 10, 20 and 30 and zero for identical tiles in a synthetic check. The key stayed closed.

The wider crop includes unchanged surroundings. Zoom, resampling and JPEG compression also affect these numbers. They show that the outputs vary around the object. They cannot identify a better setting or establish removal, appearance or realism. The two groups have different photo selections.

## Step split: first blind ratings (25 December 2026; not scored)

Claude rated all 134 anonymous panels in panel order. `key.json` and the image folders were not opened. Of `generate.jsonl` only the script hash, freeze hash and model path were printed. The section above was read after the first pass was saved: `runs/split_test/blind/ledger_first_pass.json` (`1eb4b3a62eca4795`). Sheets for the review: `review_hide.pdf`, `review_lora.pdf`. Next: review, then `--score`.

- **All versions mixed.** `hide`, 60 photo panels: old arm 5, wrong look 34, both right 25, visible defect 30, clean 9. `lora`, 60 photo panels: `render_look` 33, map colour 0, old arm 18, wrong look 14, visible defect 37, clean 14.
- **Known examples.** 6 of 6 rendered people read as the right person. `render_look`: 4 of 4 renders yes, 4 of 4 real bottles no.
- **How `render_look` was used.** Yes: opaque like paint or plastic, facets, or a solid block. No: see-through or glossy glass with a real neck and base. Smooth balls without facets: no.
- **Unclear cases, for the review.** `hide` 003, 040, 045, 046, 048, 065. `lora` 006, 010, 019, 023, 024, 037, 039, 044, 059, 066.
- **Changed before the end of the sitting, still blind.** hide_061 was first counted as an old hand ("unclear counts as yes"). At full zoom the finger-like shapes continue toes that the source already shows, as in hide_059 and hide_060, so it is no longer counted.
- **Weak spots.** C and Xo have been seen before, so the sitting is not fully blind.

## Step split: the user's review (25 December 2026, before unblinding)

Reviewed ledger `dd09906f8414bcb7`. The key was closed until this was pushed.
- **`hide`:** 009 is a wrong look (loose sleeves became tight). 031 is a wrong look (shoulder too high). 049, 052 and 061 could be looser but pass.
- **Remark, labels unchanged:** in 032, 047 and 062 the arm should be thicker. These are the three versions of one photo and all have the same label, so counting them as wrong would not change any comparison between versions. It is reported beside the score.
- **`lora`:** 003, 014, 035, 037, 039 and 049 do not look real: `render_look` yes. Claude had them as real. `degraded` and `clean` follow, as for the other computer-made objects.
- Panels the user did not name keep the first rating, including the other unclear ones.

## Step split: result (25 December 2026, scored here on CPU)

Ledger with the user's review `dd09906f8414bcb7`, pushed before the key was opened. The user did the review, so the request to Codex was withdrawn. Numbers: `runs/split_test/score.json`. Pictures of all 40 comparisons: [old arm](runs/split_test/arm.jpg), [object](runs/split_test/object.jpg).

**Part `hide`: PASS for LE5** (old arm hidden in steps 1–5 only). LE10: no pass.

| 20 photos where C kept the arm | Xo, hidden always | LE10, hidden 1–10 | LE5, hidden 1–5 |
|---|---:|---:|---:|
| **good** (arm gone and right look) | 5 | 7 | **11** |
| old arm stays | 2 | 1 | 2 |
| wrong look | 15 | 13 | 8 |
| visible defect | 11 | 10 | 9 |
| pose and grasp right | 14 | 14 | 14 |
| clean | 1 | 3 | 5 |

LE5 against Xo: b = 7, c = 1, p = .035. LE10: b = 2, c = 0, p = .25. The one loss is M082, where the old arm came back.

**Part `lora`: PASS for L10** (LoRA in steps 1–10, then the base model). L20: no pass.

| 20 bottles and balls | C, LoRA always | L20, LoRA 1–20 | L10, LoRA 1–10 |
|---|---:|---:|---:|
| **looks computer-made** | 18 | 17 | **4** |
| map colour visible | 0 | 0 | 0 |
| old arm stays | 6 | 6 | 6 |
| wrong look | 5 | 5 | 4 |
| pose and grasp right | 15 | 15 | 15 |
| visible defect | 18 | 18 | 6 |
| clean | 2 | 2 | 8 |

L10 against C: b = 14, c = 0, p = .00006. L20: b = 1, c = 0, p = .5.

**How firm.**
- The first pass gives the same readings (LE5 b = 7, c = 1; L10 b = 16, c = 0). Known examples 6 of 6 and 8 of 8.
- **L10 is firm.** If every unclear panel left is read against it, it still passes (b = 11, c = 0).
- **LE5 passes narrowly: one different rating would undo it** (6 to 1 gives p = .0625). One of the seven repairs is M054 (hide_061), which Claude first read as "old arm stays" and changed while still blind, before the first pass was saved. The first pass is therefore no independent support, and its seven repairs are not the same photos (M049 there, M021 after the review). With the unclear panels read against it: b = 6, c = 2, p = .14. A lead to confirm. Two switch points were tried without a correction, as registered.
- Counting the three thin arms of M063 as wrong (the user's remark) changes no comparison.

**What it says.**
- Both parts of the user's reading hold up. The old arm is decided very early: hiding it in 5 of 28 steps is enough in 18 of 20 photos. After that the model can look at the arm for sleeve and skin.
- The LoRA brings in the plastic look, mostly in steps 11–20. That its render training is the reason is very likely, but not tested separately. The arm and object stay where the map puts them without the LoRA after step 10. The base model alone had painted map colours; here it did not.
- **Seen in the pictures, not a registered count:** in the three ball photos the fist opens into a hand with L10. It still does not count as holding.
- The rule "no more switch points" stands.

**Limits.** Development photos, one seed. The `hide` photos were chosen because C kept the arm. `lora` covers bottles and balls only. L10 does not remove the old arm (6 of 20, as C). The two were not tried together. The rating is not fully blind, since C and Xo had been seen before.

**What follows by the rule.** Both go on to the other moves and then to new photos. Each passed alone, so they may be combined (old arm hidden in steps 1–5, LoRA in steps 1–10).

## Combined step test: both settings together (pre-registered 2026-12-26, before any image; asked for by the user)

**Question.** Hiding the old arm in steps 1–5 (LE5) and switching the LoRA off after step 10 (L10) each passed alone. Do they work together, on all 60 moves? Script: `bench/combo_test.py`. No training, 60 images.

- **C** (stored): nothing hidden, LoRA in all steps.
- **B** (new): old arm hidden in steps 1–5, LoRA in steps 1–10, then the base model alone, which sees everything. Draft, R, crop, prompt, seed and settings are those of the fresh run.

**Blind sitting.** 137 panels: 60 x 2, 9 render targets, 8 real photos (4 bottles, 2 books, a mug, a cup). Each has a close-up of the object. The map is not shown. Claude first, then review, then `--score`.

**Labels** (true / false)
- `old_remains`, `detail_lost`, `degraded`, `pose_ok`, `clean`: as before. Grip rule: a fist or fingers on a cover, ball or bowl does not hold; "pressed against the body" goes into the notes.
- `look_wrong`: sleeve length or cut, skin, or build clearly not this person's. A loose sleeve that became tight counts. A thinner arm counts only when it is clear (the user left it as a remark).
- `shoulder_off` (new): the shoulder is clearly too high, too low or misplaced. The user called this a wrong look on 25 December. It has its own label because it shows mainly once the old arm is gone.
- `render_look`: the object looks computer-made. Bottle: opaque, faceted or solid. Ball: facets. Book: a slab without pages or binding. Camera or microphone: a block without parts. Mug or cup: flat, without rim, inside or shading. Others alike. **Unclear counts as yes, in both versions** (the user was stricter than Claude on six objects).
- `object_ok`: the right object, whole and recognisable. `map_colour`: flat map paint is visible.

**Right** = object ok, and no old arm, wrong look, shoulder off, computer-made object or map colour. The grip is not part of it; `pose_ok` and `clean` are reported beside it.

**Reading, fixed now.** b = only B is right, c = only C is right.
- **Gain:** one-sided sign p ≤ .05 and b − c ≥ 10 on the 60, and b ≥ c on the 26 photos that were not in the step split.
- **Harm:** `look_wrong` up by more than 5, `map_colour` up by more than 3, `pose_ok` down by more than 4, `object_ok` down by more than 3.

| Outcome | What follows |
|---|---|
| **PASS:** gain, no harm, and old arms and computer-made objects each at most half of C's | B is the setting for new photos and for the 3D hand test |
| Old arms not halved, or harm | The hiding is dropped; L10 alone goes on |
| Computer-made objects not halved | Not used together; L10 stays a lead for bottles and balls only |
| No gain | Not used together; L10 alone stays the lead |

In every case: no further step variants. The label check needs 5 of 6 known looks and 15 of 17 known objects.

**What can go wrong.** From step 11 the base model sees the old arm without the LoRA and may bring it back.

**Limits.** Development photos, one seed. C kept no old arm in any of the 26 unused photos, so they cannot confirm its removal. They show harm to the look, and whether the plastic fix reaches books, mugs and cameras. Removal is tested on the same 20 photos on which LE5 was chosen, so its narrow pass still needs new photos. A kept arm or a plastic object hints at C. The real photos show the same picture twice and are easy to spot; they check the label, not the blinding.

**Checks run here (CPU).** Self-test of the readings and of the switching, step by step on a small transformer. The whole path with stand-in images. The run starts by making stored C, LE5 and L10 of M075 again, writes the differences to `checks.jsonl`, and stops if one is off or if a step count is wrong.

**FROZEN 2026-12-26:** `runs/combo_test/freeze.json`, hash `90975af1f33e26e0`, 60 images. The drafts are unchanged. No image existed.

## Combined step test: first blind ratings (26 December 2026; not scored)

60 images generated on the user's machine (script `158c54ca1e027b16`, freeze `90975af1f33e26e0`). The start-up checks made stored C, LE5 and L10 of M075 again with a difference of 0.0. Claude rated all 137 anonymous panels in panel order. `key.json` and `runs/combo_test/B` were not opened. First pass: `runs/combo_test/blind/ledger_first_pass.json` (`060f1faebb30b9fd`). Sheets for the user's review: `review.pdf`. Next: review, then `--score`.

- **Both versions mixed, 120 photo panels:** right 42. Old arm 22, wrong look 24, shoulder off 1, computer-made object 59, object lost 1, map colour 0. Pose and grasp right 85, clean 32.
- **Known examples:** 17 of 17 objects and 6 of 6 looks read right.
- **Computer-made by object:** 18 bottles, 15 books, 9 mugs, 4 balls, 3 cameras, 10 others.
- **Unclear, for the review:** 002, 039, 043, 046, 049, 056, 059, 064, 067, 070, 076, 077, 085, 087, 097, 099, 100, 117, 125, 126, 131, 134.
- **How the rules were used.** Books without visible pages count as computer-made, also with a spine line. Plain mugs count as real when they have a rim or soft shading. Two earlier decisions of the user were kept for the same look: the ribbed bottle of 046 is real, the glass-neck bottle of 099 is not.
- **Weak spots.** C has been seen before. A kept arm, a solid bottle or a slab hints at C.

## Combined step test · user review before unblinding (26 December 2026)

The user commented on 17 panels and applied a stricter standard to hands as overall quality improved. Codex inspected all 17 anonymous panels. The [reviewed ledger](runs/combo_test/blind/ledger.json) (`d59e96cca2c42583`) keeps the original notes and adds the user's observations. All other panels retain the [first pass](runs/combo_test/blind/ledger_first_pass.json) (`060f1faebb30b9fd`). The key and condition images stayed closed.

How the comments were mapped to labels, fixed before scoring:

- 001 already has a flat mug flag. 005 is accepted despite the unusual hold. In 016 the shoulder is acceptable, clearing `shoulder_off` and restoring `clean`.
- 002 and 106 have long fingers, 004 two apparent thumbs, 022 a finger merging into the mug and 058 six digits. These are visible defects. A digit defect alone does not reverse a visible hold.
- 014, 036 and 049 have awkward wrist rotation. Count a visible defect and keep the grasp when the hand encircles the object. Also report the guard with all three counted as failed poses as a sensitivity check.
- 079 and 093 swap hand laterality in opposite directions. These fail pose and have a visible defect. The sleeve, skin and build label is unchanged.
- 031 fails grasp because the fingers curl up against the cup. 097 does not hold the mug. The fists against the helmet in 063 and the book in 136 already failed.

The mapping adds nine `degraded` flags and removes four `pose_ok` calls. Nine edits lose `clean` and one gains it. Only 016 changes the registered primary endpoint. The review is selective, so the frequency of the comments cannot estimate the prevalence of hand defects. Report first-pass and reviewed counts separately.

## Combined step test result (26 December 2026)

**PASS on the 60 development photos.** Use B for the next test on new photos and the posed 3D hand comparison. B hides the old arm for steps 1–5 and uses the LoRA for steps 1–10 of 28. C keeps the arm visible and uses the LoRA throughout. No further step variants.

The [review](runs/combo_test/blind/ledger.json) was pushed in `33fbe81` before unblinding. The [registered score](runs/combo_test/score.json) covers 60 complete pairs and 17 known examples. The frozen inputs and all 120 output hashes matched. The known labels passed at 6/6 for appearance and 17/17 for objects.

| Count out of 60 | C first | B first | C reviewed | B reviewed |
|---|---:|---:|---:|---:|
| **Right by the registered rule** | 7 | 35 | **7** | **36** |
| Old arm present | 20 | 2 | 20 | 2 |
| Computer-made object | 48 | 11 | 48 | 11 |
| Wrong look | 11 | 13 | 11 | 13 |
| Misplaced shoulder | 0 | 1 | 0 | 0 |
| Detail lost | 2 | 4 | 2 | 4 |
| Object OK | 59 | 60 | 59 | 60 |
| Map colour | 0 | 0 | 0 | 0 |
| Pose and grasp OK | 41 | 44 | 39 | 42 |
| Visible defect | 48 | 14 | 48 | 23 |
| Clean | 7 | 25 | 6 | 18 |

- **Primary comparison.** B alone was right on 30 photos and C alone on one. Net +29, one-sided exact sign p = 1.49 × 10⁻⁸ (rounded to 0.0 in the JSON). Both error counts more than halved and all four harm checks passed. The first pass also passed, 29 wins to one loss.
- **26 photos outside the step split.** Right rose from 5 to 15, with 11 wins and one loss (p = .00317). C had no old arms left on these 26. Confirmation of removal on unseen photos remains open. All 60 are development photos with one seed.
- **Review sensitivity.** The user flagged hand defects that the first pass missed. Only the accepted shoulder in 016 changed the primary count. Counting the three twisted wrists as failed poses gives 39 vs 39 for pose and grasp, still a pass. The user selected 14 B panels and three C panels for comment. The review cannot measure how often either version has a hand defect.

### Where the grasp fails (exploratory)

Of B's 36 primary successes, 18 were clean. Of the remaining 18, nine failed pose or grasp, seven passed pose with a visible defect and two lost a detail. On all 60, pose and grasp improved in five photos and worsened in two. The large primary gain does not establish a comparable grasp gain.

[All 16 paired examples with the shared draft](runs/combo_test/grips.jpg) cover ten books, three balls, two trophies and one helmet. Pose and grasp passed on **0/16 in both settings**. These account for 16 of B's 18 pose failures. In 136 the book gained visible pages while the fist stayed on the cover. In 063 the fist rests against the helmet shell. All three ball hands opened with B, but the registered rule still rejects a hand pressing on the front of the ball.

One plausible contributor is the representation. [The draft](bench/drafts.py#L94) supplies a rounded hand without a separate thumb, [the shape builder](bench/e1y_maps.py#L328) merges palm and fingers, and [the map](bench/e1_inpaint.py) paints that entire hand over the object. It gives no explicit finger contacts or thumb side. This comparison held the map fixed, so it cannot identify the cause. In the planned hand test, check which fingers wrap behind the object, where the thumb opposes them and whether the wrist fits the correct arm.

### Check of the score by Claude (27 December 2026, after unblinding, on CPU)

- **Reproduced.** `python bench/combo_test.py --score` on the reviewed ledger (`d59e96cca2c42583`) gives the pushed `score.json` byte for byte. Only the labels described in the review differ from the first pass, in 17 panels.
- **Unclear panels.** All 22 panels marked unclear in the first pass read against B (B computer-made, C real and right look): still PASS, right 9 → 30, b = 23, c = 2, p = .00001. On the 26 photos outside the step split this reading gives b = 5, c = 2, p = .23. So the main result is firm; on those 26 photos alone it depends on the unclear panels.
- **Old arm.** On the 20 photos where C kept it, B keeps it in 2 (M041, M082) and is fully right in 12.
- **Right and also holding** (not registered): C 6, B 27 of 60.
- **What is still wrong in B, 24 photos:** wrong look 13 (mostly a long sleeve on a bare forearm), computer-made object 11, old arm 2; two photos have two faults. Look is the only count that did not improve (C 11, B 13).

## Hands in the combined setting: the user's observation and what our code says (27 December 2026, after unblinding, exploratory)

**The user:** many hands are closed like a fist; the hand twists when the person tries to hold; sometimes the edited hand is the wrong one (two left or two right hands). Claude looked at all 60 B outputs again, by eye and not blind.

- **Fists.** Of the 16 books, balls, trophies and the helmet: 6 clear fists (M020, M026, M029, M051, M060, M070), 3 half curled (M015, M017, M078), 7 open or flat. Around bottles, stems and microphones closed fingers are right.
- **Twisted wrists.** Flagged by the user: M004, M074, M075. Claude's first pass had missed them.
- **Wrong hand.** Flagged by the user: M028 (B), M071 (C). Claude cannot give a reliable count of the others by eye.

**Read in the code.**
- **The draft asks for a closed hand.** `bench/drafts.py`: the hand length is that of a "closed hand" and the thumb is switched off (`thumb: 0`). The shape is a rounded mitten, painted on top of the object.
- **Nothing says which hand it is.** The mitten looks the same for left and right. Only 2 of the 60 prompts contain "left" or "right", none mentions fingers or a thumb.
- **Training favours closed hands.** 6 of the 9 object types are held as a pole through a closed hand (`e1b_gen.OBJECTS`).
- **Training may teach twisted wrists.** For poles, `roll_hand_upright` turns the hand bone alone until the knuckle line points up. It has no limit and does not turn the forearm. How often this gives an unnatural wrist in the training images has not been measured.

These are likely causes, not tested ones. Every map in this test had the same mitten.

**For the 3D hand test:** the hand comes from the correct side of the body, with a visible thumb; the fingers open to the object's size and close on its edge or handle; the wrist stays within a natural range, the forearm and elbow turn instead. New labels: fist on the object, twisted wrist, wrong hand, finger count.

## 3D hand maps: built for review (27 December 2026; no test registered, nothing generated)

Asked for by the user. `bench/hand_map.py` draws a third map for the 16 books, balls, trophies and the helmet. Sheet: `runs/hand_map/hand_maps.pdf`; maps: `runs/hand_map/maps/`; numbers: `runs/hand_map/facts.json`. CPU, numpy, no outside hand model.

- **The hand.** Palm, four fingers with three joints, thumb, at adult size (scaled by the draft's arm). Left or right comes from the measured body side. Fingers close until they touch the object; the thumb looks for a free path; a depth test decides what is seen.
- **Same for all three maps:** shoulder, elbow, wrist, object shape and size, colours, prompt, and the repaint area R (the union of the three).
- **Different:** the hand's shape, what covers what, and where the object sits. A hand can only hold a book at the chest from below, so the book stands higher than in G2.
- **Grip by pose.** Book at the chest: stands on the open palm, thumb in front (M020, M026, M051, M060). Book held up: lower edge between thumb and fingers (M015, M073, M078, M080). Arm hanging: upper edge (M029, M068). Ball: rests on the open palm. Trophy: closed round the near handle. Helmet: hooked round the face-mask bar.
- **Limits kept.** Forearm turn at most 90 degrees outwards, 80 inwards (60 more for a straight hanging arm, from the shoulder); wrist bend at most 45. Largest used: 90 and 31. The seven palm-up grips need the full quarter turn, the end of the forearm's natural range; the three hanging arms share it with the shoulder.
- **Found on the way.** For a hand coming to the chest from the side, G2 puts the thumb in front at the book's side edge. With the correct hand, that needs the forearm turned by 180 degrees and the thumb pointing down. So G2 itself asked for a twisted hand there.

**Known weak points.** On the four palm-up books the thumb tip stays 8 mm in front of the cover; in M026 and M051 its base overlaps the edge by 6 to 7 mm. Both are in depth and do not show in the map. The trophy handle is drawn too small for four fingers (overlap up to 14 mm). In M029 the lower part of the book leaves the picture. In M026 the book reaches the chin. In M065 and M070 the thumb is about 14 px wide at the model's size, less than one 16 px cell. The hand is made of simple rounded parts, so palm and back of the hand look the same in the flat map; only the thumb side and what is hidden tell them apart.

**Open for the user:** the maps, and one sentence for the grip rule: *it holds if the object is between thumb and fingers, rests on the open hand, or the fingers close round a handle; a fist or a flat hand on the front does not.* After that the test is registered and frozen.

### 3D hand maps, second version: books held as people hold them (27 December 2026)

**The user's correction**, with a photo of their own hand (not stored here): nobody holds a book on four stretched fingers unless it is too thick to grab. The usual hold: the edge sits deep in the hand, the thumb runs up one cover, the fingers bend round onto the other.

All ten book maps were rebuilt; this replaces the book grips and the thumb-gap note above. Balls, trophies and the helmet are unchanged.
- **Book at the chest (M020, M026, M051, M060):** four bent fingers on the lower front cover, thumb behind. Reason: the drafts' forearm is shorter than a real one, so it is taken to point towards the camera (assumed forearm length 0.90 of the upper arm), and then the fingers come round the front.
- **Book held up (M015, M073, M078, M080) and arm hanging (M029, M068):** thumb on the front, fingers bent round behind, the hand tipped back by 35 degrees so the edge sits deep in it.
- **Checks:** in all ten the thumb and all four fingers touch the book and none goes into it. Forearm turn at most 90, wrist bend at most 40 (limit 45).
- **Still open:** M029 leaves the picture below. In M020, M026 and M051 the book comes close to the chin. The trophy handles are drawn too small for four fingers.

**Grip rule, new proposal:** *it holds if thumb and fingers are on opposite sides of the object, or the fingers close round a handle; a ball may also rest on the open hand. A fist, a flat hand on the front, or a book balanced on stretched fingers does not count.*

### 3D hand maps, third version: trophies held by the stem (27 December 2026)

**The user's correction:** nobody holds a trophy by one handle with one hand; one grabs the centre. M017 and M065 now have the hand closed round the stem between cup and base: thumb up, fingers round the front, thumb behind. Forearm turn 27 and 10 degrees, wrist bend 22 and 32.
- The drawn stem is 6 cm high and a fist 7.5 cm, so the little finger lies on the flare of the base (overlap 15 to 16 mm in depth; the index finger 6 mm in M017). The fingers are in front there, so the map is not affected.
- The cup now stands above the hand; in M065 its rim reaches the chin.
- The repaint area of all three maps of these two photos changed with it. The other 14 photos are pixel for pixel as in the second version.
- In the grip rule "handle" becomes "handle or stem".

### 3D hand maps, fourth version: nothing cuts through (27 December 2026)

**The user's correction:** on the helmet (M070) the hand cut through the bars. True, and hidden by the check: it allowed 11 mm of overlap for the bars because they are drawn thick, and it never looked at the palm or the arm.
- **Helmet.** The cross bar lies in the crook of the fingers; index and middle finger pass on one side of the middle upright, ring and little finger on the other. The special allowance is gone.
- **Check.** Palm and arm are now checked in all maps, too. Allowed: 5 mm for fingers and thumb, 6 mm for the palm (skin gives way).
- **Palm.** It had been 6 to 12 mm inside most books and all balls. The object is now moved out of the palm before the fingers close. In the flat maps this shifts the object by a few pixels.
- **Trophies.** A small search finds the place with the least overlap. All five fingers are free now (before: little finger 15 to 16 mm). The ball of the thumb is still 12 mm inside the cup, because the stem is 6 cm and a fist 7.5; it lies in front there and does not change the map.
- **Result:** 13 of 16 maps have no remark. The others: M017 and M065 (above), M029 (book leaves the picture).

### CPU verification of hand maps at 1ccab07 (27 December 2026, before registration)

The self-test and name check passed. Rebuilding the sheet in a temporary directory reproduced all 48 PNG maps, all four JPEG pages and `facts.json` byte for byte. The PDF bytes differed. All three maps match the source outside their shared R, and the rebuilt R includes every pixel of the prior C/G2 union on all 16 cases.

**The reported bend and the rendered bend use different forearms.** In [hand_map.py](bench/hand_map.py), `arm_axes` uses projected joints for most grips and infers depth from forearm length for wrap and stem. In `pose`, rendering and collision checks put the elbow 60 mm behind the wrist for every grip. I measured the angle between the hand axis and the actual elbow-to-wrist vector in the returned capsules. For a returned pose `m`, the cosine is `m["frame"][0] @ unit(-m["parts"]["arm"][-1][0])` because the wrist is the origin. A straight synthetic continuation gives 0°, perpendicular axes 90°.

| Book grip | Photo IDs in order | Reported bend (°) | Rendered bend (°) |
|---|---|---|---|
| Lower | M015, M073, M078, M080 | 35, 35, 35, 35 | 53.62, 49.57, 49.58, 54.84 |
| Upper | M029, M068 | 35, 35 | 62.99, 49.00 |
| Wrap | M020, M026, M051, M060 | 40, 25, 37, 35 | 49.21, 46.65, 50.32, 48.81 |

All ten book rigs exceed the script's 45° limit under the rendered geometry. The other six span 24.74° to 38.50°. This discrepancy concerns the modelled joints. Real wrist depth cannot be inferred from these maps alone. Use one forearm vector for posture, rendering and collision checks before relying on the limit.

**Foreground accounting.** The two nonzero `hidden_by_foreground` entries (M026, 2,510 pixels and M065, 819) are intersections with the earlier C protection mask. All these pixels lie inside the final shared R and none intersects `front`. The count does not measure final foreground occlusion.

**What the warnings cover.** The 13 unflagged cases passed the implemented checks. Contact allows a 4 mm radius expansion or a thumb gap up to 6 mm. The two trophy palms still exceed the 6 mm allowance (M017 12.4 mm, M065 12.3 mm), and M029 is cropped. On the review sheets the helmet bar and individual digits are more distinct in the shaded view than in the two-colour map. No grip success rate is available before inference and review.

## Hand map test: blob, G2 or posed 3D hand (pre-registered 27 December 2026, before any image; maps and grip rule approved by the user)

**Question.** The user's reading: the model fills in what the map leaves out, so the map has to carry the grip. Does a map with a posed 3D hand give better hands than today's rounded hand (blob) and than G2 (object in front, simple thumb)? Script: `bench/hand_test.py`. No training.

**Reopened by the user.** On 24 December the rule stopped grip redrawing at inference (edge alone, G against C). The user asked for this test after G2's descriptive result and the combined test.

**Images.** 16 photos (10 books, 3 balls, 2 trophies, 1 helmet) x 3 maps = 48, all new. All use the combined setting: old arm hidden in steps 1–5, LoRA in steps 1–10. Photo, prompt, seed, repaint area and window are the same for the three maps of a photo. The maps are the approved pictures, saved as label files (`runs/hand_test/layers`); the 3D code does not run on the GPU machine.

**Blind sitting.** 62 panels: 48, 8 rendered contact grips (known to hold), 6 images of the combined test with faults the user flagged. Each panel has the source, the output, a close-up of the hand (same square for all versions) and of the object, and says which hand is asked for. Claude rates the hands alone first, then the rest. **Then the user reviews all 48 hands, not a selection**; that ledger is primary.

**Labels**
- `holds`: thumb and fingers on opposite sides of the object, or the fingers closed round a handle, stem or bar. A ball may also rest on the open hand. A fist, a flat hand on the front, or a book balanced on stretched fingers does not count (rule approved by the user).
- `fist`: closed hand on the front of the object, holding nothing.
- `wrong_hand`: visibly a left hand on a right arm or the reverse. `twisted_wrist`: the hand is turned or bent as a wrist cannot do or would not do here. `digits_wrong`: visibly too many or too few fingers, or two thumbs. **What the object hides is not a fault.** These three need a visible error.
- `object_ok`: right object, whole and recognisable; cut only by the picture's edge is fine (M029). The other labels are those of the combined test; for `render_look` unclear counts as yes.

**Primary: good hand** = `holds` and no `wrong_hand`, `twisted_wrist` or `digits_wrong`. Its parts and `fist` are reported one by one.

**Reading, fixed now.** Comparisons G3 – blob, G3 – G2, G2 – blob. A win: one-sided sign p ≤ .05, b − c ≥ 5, and no harm. Harm: `old_remains`, `look_wrong`, `render_look` or `map_colour` up by more than 2, or `object_ok` down by more than 2.

| Result | What follows |
|---|---|
| G3 beats the blob and G2 | **PASS.** The 3D hand goes on to new photos and into the graph and the training maps |
| otherwise, G2 beats the blob | The simple map is enough: G2 goes on. No proof that the 3D hand adds anything |
| otherwise, G3 beats the blob | G3 goes on to new photos, but is not shown to be better than G2 |
| none | No more hand maps at inference; hands are left to the training data |

If G3 still gives wrong or twisted hands, the training renders are checked for them next. The label check needs 7 of 8 known holds and 5 of 6 known faults.

**Limits.** Not really blind: the object sits in a different place in each version. The 16 development photos are the ones the maps were tuned on, with one seed. G3 changes the hand's shape, what covers what, the place of the object and the kind of grip at once, so a win is for the whole map. 16 photos show only large differences. In M065 and M070 the drawn fingers are thinner than one 16 px model cell.

**Checks run here (CPU).** Self-test; the whole path with stand-in images; the saved labels give back the approved maps exactly. The run first makes the stored combined image of M075 again and stops if it differs.

**FROZEN 27 December 2026:** `runs/hand_test/freeze.json`, hash `6c754305092fe679`, 48 images. No image existed.

### One forearm: answer to the CPU verification (27 December 2026, before any image)

The verification at `5b33041` is right: the wrist angle was measured against one forearm, but the drawing and the overlap check put the elbow a fixed 60 mm behind the wrist. Checked again with one forearm for all three (in a copy; the approved code stays as it is, so that it still gives the frozen maps):
- **The wrist angles hold:** all 16 are the reported ones, 13 to 40 degrees. No new overlap.
- **The maps hold:** at most 12 pixels differ per map, all from the arm drawing. The approved maps are the frozen ones, unchanged.
- **What stays open:** a photo does not show how far a forearm points towards the camera. For the held-up and hanging books the forearm is taken as lying in the picture plane. If it pointed towards the camera as strongly as its length allows, the wrist would bend 77 degrees in M015, 97 in M029 and 81 in M080, 51 in M073 and M078; if away, 7 to 27. M016 would reach 58. These photos are watched for `twisted_wrist`.
- The count `hidden_by_foreground` in `facts.json` is not a measure of final occlusion, as the verification says. Nothing uses it.

### Hand map test generation and blind panels (27 December 2026)

Ran `bench/hand_test.py` (script `a6bd23339b458c6f`, freeze `6c754305092fe679`) on the local RTX 3090 Ti. The name checks and the hand map, hand test and step split self-tests passed. Each of the 48 frozen label maps reconstructed the approved image exactly. All three versions shared the repaint area, old-arm mask and protected pixels for each photo. All 14 control assets were readable.

- [M075 reproduction](runs/hand_test/checks.jsonl) gave mean absolute RGB difference 0.000 inside R against the stored combined setting (limit 2.0).
- All 48 generations passed the step-count checks. The [log](runs/hand_test/generate.jsonl) (`cca85cc50ea81734`) contains exactly one entry for each photo and map. Settings, model, window, freeze, script and saved PNG hashes matched. All 48 hashes are distinct.
- The 48 outputs, eight known holds and six known faults gave 62 readable anonymous panels matching the ordered [blank ledger](runs/hand_test/blind/ledger.json) (`347698199192f89a`). The condition key stayed closed.

These checks establish complete generation. Grip quality awaits Claude's first blind ratings of the hands and then the remaining labels, followed by the user's review of all 48 generated hands. Preserve the first pass and score only after review.

### Hand map test: first blind ratings (27 December 2026; not scored)

Claude rated all 62 anonymous panels: the hands alone first, with 24 of them enlarged, then the other labels. The hand labels did not change in the second pass. `key.json` and the three image folders were not opened; of `generate.jsonl` only the script and freeze hashes were printed. First pass: `runs/hand_test/blind/ledger_first_pass.json` (`9527e2005a2cd3b1`). Sheets for the user: `review.pdf` (54 panels: the 48 new hands and 6 older ones). Next: the user reviews all hands, then `--score`.

- **All versions mixed, the 50 panels with a large object** (48 new, 2 older ones that cannot be told apart here): holds 30, good hand 25, fist 9, wrong hand 2, twisted wrist 0, wrong finger count 6. Computer-made object 21, wrong look 6, object not recognisable 2, old arm 0, map colour 0.
- **Known holds:** 8 of 8.
- **Known faults are a weak check this time.** Claude recognised the four bottles (004, 012, 033, 047) from the user's review of 26 December and labelled them accordingly.
- **Unclear, for the review:** 002, 003, 018, 020, 023, 026, 027, 041, 043, 044, 045, 052, 053, 057.
- **How the rules were used.** An open hand that presses a ball from the front or the side does not hold (027, 043, 045). Fingers closed at a trophy handle hold (018); fingers lying over it do not (052). Three fingers where four should be seen count as a wrong finger count (020, 053). Books without visible pages count as computer-made. The two helmets drawn as a ball with bars (003, 041) count as not recognisable.
- **M015, M029, M080** were watched for twisted wrists: none seen.
- **Not blind in practice.** Where the object sits and what lies in front hint at the version.

### Hand map test: the user's review, part 1 (27 December 2026; key closed, ledger not changed yet)

The user's words, with a photo of their own left hand (not stored here): "This is what left hand should look like when holding something. 011 013"; "023 is holding the book with 3 fingers, other 2 bent"; "008 pass"; "039 weird looking"; "041 a finger cutting into that thing, and the thing doesn't look like a football helmet too".

- **Planned labels:** 008 passes (`digits_wrong` off). 023 holds and stays a good hand. 039 is not a good hand. 041 is not a good hand (a finger runs into the bar); its object already counts as not recognisable.
- **Open, asked before unblinding:** are 011 and 013 wrong or right? Compared with the photo, the finger order fits a left hand (little finger on the left, index on the right), but the wrist comes in from the side and the thumb is hidden. 044 and 049 show the same grip mirrored, with a right hand, and should get the same answer.
- Also open: whether all other hands were looked at.

### Hand map test: the user's review, part 2 (27 December 2026, before unblinding)

Reviewed ledger `7692a0d845665968`. The key was closed until this was pushed.
- 011, 013, 044 and 049 are wrong (the user, for all four): `wrong_hand`.
- 008 passes: `digits_wrong` off. 023 unchanged. 039 "weird looking": put down as `twisted_wrist`, the closest label. 041: `holds` off.
- The other hands keep the first rating. The registration asks for a review of all 48 hands. The user was asked whether all were looked at and confirmed it after the score.

### Hand map test: result (27 December 2026, scored here on CPU)

`python bench/hand_test.py --score` on the reviewed ledger `7692a0d845665968`, pushed before the key was opened. Numbers: `runs/hand_test/score.json`. Picture: [all 48 hands](runs/hand_test/hands.jpg).

**Reading by the registered rule: the simple map is enough. G2 goes on. There is no proof that the 3D hand adds anything.**

| 16 photos | blob | G2 | 3D hand (G3) |
|---|---:|---:|---:|
| **good hand** | 0 | **10** | **10** |
| holds | 0 | 14 | 15 |
| fist | 7 | 0 | 0 |
| wrong hand | 0 | 1 | 4 |
| twisted wrist | 0 | 1 | 0 |
| wrong finger count | 2 | 2 | 1 |
| object ok | 16 | 15 | 15 |
| computer-made object | 5 | 7 | 9 |
| wrong look | 2 | 2 | 2 |
| clean | 0 | 2 | 3 |

- **G2 against the blob:** b = 10, c = 0, p = .001, no harm. A win.
- **G3 against the blob:** b = 10, c = 0, p = .001, but harm: computer-made objects 9 against 5 (allowed: 2 more). Not a win.
- **G3 against G2:** b = 3, c = 3. No difference shown.

**How firm.**
- The first pass gives the same reading (good hands 0, 10, 15; G3 against G2 6 to 1, p = .0625).
- The user's verdict on the four chest books does not decide it: with those four counted as right, G3 has 14 good hands against 10 (5 to 1, p = .11), and the reading is the same.
- **G2's better grip is firm.** Without its two unclear wins (018, 026) it is still 8 to 0, p = .004. Only if the three flat hands on the blob's balls (027, 043, 045) also counted as holding, against the approved rule, would it be 7 to 2, p = .09.
- **The harm check is the tight part.** G2 has 7 computer-made objects against 5, and 2 more is the limit. One more would have made it "gain with harm". The user's review hardly touched the objects, and the user had been stricter than Claude on them before.
- Known holds 8 of 8. Known faults 6 of 6, but Claude had recognised four of them.
- The user confirmed afterwards (27 December) that they had looked at all 48 hands. The review is complete, as registered.

**What it says.**
- The user's reading holds for the grip: with the same model, setting, prompt and seed, the map alone takes the hands from holding in 0 of 16 to 14 or 15 of 16, and the fists from 7 to 0.
- It is not shown that the finer hand (joints, finger shapes) adds anything over the simple thumb.
- **Post hoc: G3 fails in one grip.** All four `wrong_hand` cases are the four chest books, the grip with the fingers in front and the thumb hidden (0 of 4 good; G2 2 of 4). On the other 12 photos G3 has 10 good hands, G2 8. That grip was Claude's design; the user's review says that it does not look right.
- **The likely cause is our map, not the training** (measured after the score, not tested). In the user's photo the wrist runs in line with the fingers. In the chest-book maps the hand is bent sideways at the wrist by 14 to 35 degrees, and by 57 to 62 if the forearm lies in the picture plane, as the flat map shows it. The other books and the balls have no sideways bend. A real wrist bends much less sideways than up and down, but the code used one limit of 45 degrees for all directions.
- Post hoc, in favour of the 3D hand: held-up and hanging books 6 of 6 good (G2 5 of 6), balls 3 of 3 (G2 2 of 3). Holding the trophy by the stem, the user's correction, gave a good hand in M017 (G2 does not hold there).
- More computer-made objects with G3 are books without pages (blob 4, G2 5, G3 7 of 10) and the helmet. The cause was not tested.
- The helmet fails with all three maps.

**What follows by the rule.** G2 goes on to new photos. Since G3 gave wrong hands, the rule also sends the training renders to a check for wrong hands and twisted wrists. The better reason for it are the earlier cases with the blob map (M028 wrong hand; M004, M074, M075 twisted), not the four chest books.

**Limits.** 16 development photos on which the maps were tuned, one seed, and not blind in practice.

### Does the graph matter, and is the pipeline reusable? (asked by the user, 27 December 2026)

- **On photos the graph has not been used.** The specs of the 80 fresh photos (`bench/fresh_specs.json`: outline of the old arm, new shoulder, elbow, wrist and hand, place of the object, protected parts) and the prompts were made by hand by Claude. So were the grips of the 3D hand (`hand_map.GRIPS`, one entry per photo). The photo tests show what the image side does with a good map. They say nothing about whether a graph can make that map.
- **On renders the whole chain ran by itself:** E3r, plan by Sonnet from joints, 25 of 30 right against 27 with the true plan. There the 3D scene was known. The full part graph as planner input was not better than joints (E3g: FAIL, person 28 against 30 of 30, same wrist error).
- **What the photo tests do show:** facts of the kind a graph holds matter a lot when they reach the map. "Object in front of the fingers, thumb on top" took holding from 0 to 14 of 16. That the graph is the best way to get them is not shown.
- **Reusable as it is:** the combined setting, the LoRA, the drawing rule, most of G2. **Not reusable:** the specs, the prompts, the grip per photo.
- **A test that would answer it** (proposed, not registered): new photos, image side fixed, three sources of the spec: by hand, a VLM alone, a VLM with a graph (parsed parts, contacts, order, rule checks). The choice is the user's.

### Design direction from the user: the graph designs the hand, no renderer (27 December 2026; not registered)

**The user:** a renderer is not the ideal way to a hand reference. Better if the graph lets an LLM or VLM design a pseudo-3D hand that follows ground truth and restrictions and moves like a real human.

- **What exists.** The hand maps on photos did not use Blender: `bench/hand_map.py` is a small numpy skeleton with joint limits, contact and front/back order. Blender made the training renders and the E3 scenes. What is missing is the graph part: the grip of every photo was chosen by hand (`GRIPS`), with three corrections by the user.
- **Division of labour, proposed.** The VLM names relations only: which hand, which grip, which edge or part is held, what lies in front, what must stay. It gives no finger coordinates. A small solver turns them into joints within human limits and paints the flat map. Checks send a failed answer back with the reason (wrong side, wrist beyond its limit, no contact, cut-through).
- **What must improve.** Wrist limits per direction (sideways much less than up and down; the chest books failed there). Limits and usual grips from measured human data, not from Claude's guesses; sources and licences are to be checked.
- **What it has to show.** The detailed hand was not better than G2, so more detail is not the goal. The result would be: the same good hands as with maps made by hand, without anyone drawing or choosing, also for new objects.

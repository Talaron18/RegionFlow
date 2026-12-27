# Does grey tell the editor to remove an arm?

**23 December 2026 · E3 renders · descriptive comparison**

The three LoRAs recovered the regions vacated by an arm much more closely than the base model on these renders. **The planned attention test was inconclusive.** The E1b increment was +0.028938, just below the upper threshold of +0.030. A follow-up split shows why the average over grey can be misleading. Most grey cells lie outside the visible old limb.

## What changed in the images

![Matched crops of the four attention cases and an additional umbrella example](../../e3/render_examples.jpg)

The first four rows are the scenes chosen before the attention runs. Row 031 illustrates an appearance difference found during inspection. All columns in a row use the same oracle crop.

- **003, book.** OB places orange and layout colours near the hanging arm. All three LoRAs bring the book to the chest, continue the striped sleeve and fill the space beside the refrigerator.
- **017, ball.** OB paints a raised blue arm while leaving the lower hand visible. The LoRAs raise the black sleeve and restore the area in front of the second person. This scene drives much of the old-arm attention difference below.
- **016, bottle.** OB raises the arm but leaves blue paint. Moving the arm and avoiding map residue are distinct outcomes.
- **027, candle.** OB draws a candle and a blue forearm while the original hand is still visible. The LoRAs restore the background and draw a dark sleeve.
- **031, umbrella.** OR draws ribs absent from the smooth target canopy. Similar details appear in 012 and 045. They can raise pixel error even when the object looks plausible. These examples cannot establish better photo quality.

[All 30 scenes](../../e3/look.html) · [Generation log](../../e3/generate.jsonl) · [Attention comparison](compare.html) · [Eight-run readout](render_claims.txt). Download the HTML pages and open them locally. The images are embedded.

### Controls and integrity

OB is the base model, OL the original E1b LoRA, OD the E1d gated LoRA with map isolation, and OR the E1r edit LoRA with the render adapter dropped. Each has 30 outputs. The [log](../../e3/generate.jsonl) matches the base snapshot, prompt, oracle layout, crop, 28 steps, guidance 4, strength 1, seed 0 and feather 4 across these arms. O uses the distilled four-step model. PL uses the planner's layout. Both are context columns. **OB, OD and OR have no blind scores.** Existing verdicts belong to the earlier sittings only.

The four attention scenes have 44 condition records. Base, E1b and E1r each have 12, and E1d has 8 because a map-only gate has no effect without the map. All 16 `both_out.png` images equal their corresponding OB, OL, OD or OR crops pixel for pixel. Source and map crops also match. The GPU runs used diffusers 0.40.0. The additional checks and tabulations used the saved data on CPU.

## Planned attention comparison

The [19 December rule](../../../MODERN_BASE_EVAL.md#renders-all-loras-side-by-side-and-where-they-attend-written-2026-12-19-before-any-new-run-descriptive) uses the `both` condition, conditional pass. For output cells inside R whose map label is grey, average the attention mass assigned to the 3×3 source neighbourhood at the same position. Average across the four scenes with equal weight. Compare each model to OB within the render domain. The primary contrast is OL minus OB. There is no pass or kill decision.

| Model | Grey → local source | Δ vs OB | Grey → local map | Blue → local map | Blue → local source | R → all map keys |
|---|---:|---:|---:|---:|---:|---:|
| OB | 0.056775 | — | 0.003796 | 0.005663 | 0.037302 | 0.029704 |
| OL | 0.085713 | +0.028938 | 0.008981 | 0.025065 | 0.011301 | 0.032656 |
| OD | 0.077162 | +0.020387 | 0.012445 | 0.024589 | 0.010485 | 0.086975 |
| OR | 0.084435 | +0.027659 | 0.009064 | 0.020043 | 0.012924 | 0.030206 |

**The registered reading is UNCLEAR.** The unrounded OL delta lies strictly between +0.010 and +0.030. Rounding it to two decimals before applying the rule would change the verdict. The secondary OL changes in local map attention were +0.005185 on grey and +0.019403 on blue. Blue cells read the local map more and the local source less in all three LoRA averages. OD reads considerably more total map mass than OL or OR despite similar visible poses. Attention mass alone cannot tell whether the output copied pixels.

The earlier “photo” reference is a mixed E1 construction set. Base, E1d and E1r have four cases each, E1b has five. Only kon1 and rambrandt1 overlap between base and E1b, an illustration and a painting. Their full-set E1b minus base difference is +0.051403 (previously +0.052 from rounded inputs). The contrast is unpaired. These samples cannot separate a domain effect from differences in case selection, draft precision or mask coverage.

## Exploratory split of grey cells

[Per-scene measurements](render_regions.csv) · [Probe implementation](../../../bench/e1y_attn_claims.py) · [Visible part masks](../../../bench/drafts.py)

Split the same grey query cells by visible membership in the moving arm before editing. Decode the target person's selected upper arm, forearm and hand, including sleeves, from `graph_before_id.png` via `drafts.visible`. Crop to the oracle window and resize the binary mask to the recorded attention grid by nearest neighbour. Intersect it with `in_r` and the probe's grey label. Measure the same `nb3_src` on each subset. The 3×3 key neighbourhood can cross the limb edge.

| Scene | Old / grey cells | Δ all grey, OL − OB | Old, OB → OL | Other grey, OB → OL |
|---|---:|---:|---:|---:|
| 003 | 145 / 642 | +0.01909 | 0.03176 → 0.01730 | 0.07198 → 0.10086 |
| 017 | 117 / 759 | −0.00172 | 0.09513 → 0.01164 | 0.06975 → 0.08293 |
| 016 | 15 / 603 | +0.06858 | 0.02481 → 0.04924 | 0.03926 → 0.10897 |
| 027 | 89 / 556 | +0.02980 | 0.03944 → 0.01899 | 0.05397 → 0.09335 |

| Equal-scene mean | OB | OL | OD | OR |
|---|---:|---:|---:|---:|
| Grey on visible old arm | 0.04778 | 0.02429 | 0.02198 | 0.02680 |
| Remaining grey | 0.05874 | 0.09653 | 0.08706 | 0.09470 |

Only 366 of 2,560 grey cells (14.3%) lie on the visible old arm. All three LoRAs read less local source there in three scenes and more in 016, where only 15 cells qualify. They read more local source on the remaining grey in all four scenes. Excluding 017 as a sensitivity check shrinks the old-arm OL delta from −0.02349 to −0.00349. The split is useful for diagnosing the aggregate, but it cannot replace the registered result or establish a removal mechanism.

## Exploratory image checks

[Per-image values](../../e3/render_pixels.csv) · [Blue score](../../../bench/e3q_paint_shape.py)

Compare RGB channels on the 0–255 scale against the paired Blender target. For each scene average absolute error over pixels and channels in the indicated mask. The first column averages those scene means across all 30 cases. The second takes the median over the 19 pose changes, restricted to visible old-arm pixels that are grey in the oracle map. The other 11 poses stay fixed. All visible old-arm pixels were inside R in the 19 moving cases. Generated pixels outside R matched the source exactly for the oracle arms.

| Image | Mean MAE inside R, 30 | Median MAE on vacated arm, 19 | Blue signal above threshold, 27 |
|---|---:|---:|---:|
| Target | 0.00 | 0.00 | 4 |
| Unedited source | 24.27 | 39.50 | 4 |
| O | 29.05 | 35.84 | 13 |
| OB | 33.61 | 44.12 | 22 |
| OL | 8.47 | 10.01 | 3 |
| OD | 10.68 | 10.68 | 4 |
| OR | 11.79 | 12.76 | 3 |

The advantage inside R also appears in the 11 fixed-pose controls. In OB, OL, OD and OR order, mean errors were 29.74, 7.49, 8.80 and 9.70 there, versus 35.84, 9.04, 11.77 and 13.00 on the 19 pose changes. Improvements across R therefore extend beyond removing an arm.

On the vacated region OL, OD and OR had smaller errors than OB in 18, 19 and 18 cases respectively. Scene 006 has only one qualifying pixel. Omitting it gives medians of 42.04 for OB, 9.90 for OL, 10.42 for OD and 11.94 for OR. This metric rewards resemblance to one specific target. It cannot certify anatomy, ownership, grasp or perceptual quality.

The existing blue score sums clipped blue excess on blue and grey map regions, divides by R area and flags values above 0.005. Exclude three blue-object scenes. Four targets trigger it, so these counts measure a colour signal. They cannot serve as human residue verdicts. A blue shirt or prop can contribute.

## Decision

Close the descriptive comparison. Keep the mask audit and fresh-photo baseline ahead of training. Use the existing gate in [map_design.md](../../../map_design.md). The probes used exact render layouts without yellow. They cannot determine whether yellow helps or whether a coarse draft transfers to photos. Keep the earlier E1 decisions unchanged.

# RegionFlow map design

**Design proposal · 2026-12-22**

**First check whether the mask allows the old hand to disappear.** Audit coverage, repair incomplete masks and rerun the existing E1b LoRA before spending another training run. Then run that LoRA on fresh photos to measure retained arms, literal tracing and visual quality. Test coarse drafts next (Step 3), and an explicit removal label only if old arms still survive often enough to measure. Defer tight boundaries and the richer palette.

The edit mask controls **where** pixels may change. The layout map describes **what** should happen there. Grey currently covers both the old arm and the blending margin. That ambiguity is real, but the evidence does not establish it as the main cause of retained arms.

This document describes the existing implementation and proposes experiments. It does not change the frozen E1 or E3 protocols. See [NEXT_STAGE.md](NEXT_STAGE.md#8-immediate-next-step) for the project plan and [MODERN_BASE_EVAL.md](MODERN_BASE_EVAL.md) for registered results.

## 1. How the current maps are drawn

### Real images

In the original E1 workflow, the user paints four layers in Krita or GIMP using the files in [runs/e1/layers](runs/e1/layers). The [preparation script](bench/e1_prep.py) creates the OpenRaster files. The footprint of each layer carries its meaning.

| Layer | What the user marks |
|---|---|
| `old` | The hand, arm or previously held object that must disappear |
| `new` | The hand and any moving forearm or sleeve in the final pose |
| `obj` | The approximate footprint of the new object |
| `extra` | Moving joints and areas affected by cast shadows |

For E1y, Claude supplied per-image [construction parameters](bench/e1y_specs.json) in source-image coordinates. [Python drawing code](bench/e1y_maps.py#L334) joins shoulder, elbow and wrist with tapered segments, adds a simplified palm and optional thumb, and places a parameterised object silhouette. Additional strokes extend the original `old` mask. E1k uses this same construction map.

The person mask identifies an instance. The current construction workflow still relies on the annotator and the geometric specification for individual limb contours, widths and occlusions.

### Blender scenes

The [E1b training generator](bench/e1b_gen.py#L726) uses projected masks for the arm, sleeve and object, including hidden parts of their silhouettes. It also includes changes in visible part labels and cast shadows when building the training region.

The [E3r map builder](bench/e3_map.py#L62) uses the planner's arm directions or the oracle pose. Blender poses the rig, places the prop in the hand and computes the old arm, new arm and object masks. This path can build the region without rendering the target image. Both paths collapse the available part information into the same three colours.

## 2. Who sets the boundary?

[The inpainting pipeline](bench/e1_inpaint.py#L417) receives the source as `image`, the layout map as `image_reference` and a binary region R as `mask_image`. Python computes R before generation. The final compositor blends along its inner edge with a 4 px Gaussian blur and restores the source exactly outside R.

The [original E1 recipe](bench/e1_inpaint.py#L152) uses a disk with a radius equal to 1.5% of the full image diagonal, rounded to the nearest pixel.

```text
d = round(0.015 × sqrt(width² + height²))
R = dilate(old ∪ new ∪ obj ∪ extra, d)
```

The [E1y comparison](bench/e1y_maps.py#L372) deliberately gives the stick and construction maps the same region.

```text
old_y = original_old ∪ additional_old_strokes
R_y   = dilate(old_y ∪ extra ∪ stick_new ∪ stick_obj ∪ new_y ∪ obj_y, d)
```

This controls for region size in the comparison. It also carries any excess area from the stick drawing into the construction condition. A production mask could omit those obsolete footprints after checking that the new annotations cover the intended edit.

The [layout encoder](bench/e1_inpaint.py#L382) fills R with grey, paints the object red and paints the arm blue last. Blue wins where the arm overlaps the object. The prompt explains red and blue. It gives no explicit removal instruction for grey.

| Final map value | Meaning |
|---|---|
| Source RGB | Outside R |
| Blue (40, 80, 230) | New arm and hand |
| Red (220, 30, 30) | New object outside the blue footprint |
| Grey (128, 128, 128) | Everything else inside R |

## 3. Worked example — T-alps3-wine

![Source, stick map and construction map for the wine glass case](runs/e1/e1y_previews/02_T-alps3-wine.png)

In the [construction output](runs/e1/out_e1y_constr/02_T-alps3-wine_recipe.png), the new hand holds the glass while the original arm with the watch remains on her lap. The edge of R cuts through the old hand. Some fingers lie outside R and the compositor must restore those pixels exactly. The same problem is visible in the [E1k open control](runs/e1/out_e1k_open/02_T-alps3-wine_recipe.png). The source is 1620 × 1080 px and the [dilation radius](runs/e1/regions_y.json) is 29 px. The specified wrist width is 32 px.

The following counts come from the saved [region](runs/e1/regions_y/02_T-alps3-wine.png) and [part masks](runs/e1/layers_y). Count each pixel in R once, giving priority to the new arm, then the object, then the old mask.

| Region | Pixels | Share of R |
|---|---:|---:|
| New arm and hand | 13,277 | 19.25% |
| Visible map label for the glass | 3,143 | 4.56% |
| Old mask outside both new footprints | 11,588 | 16.80% |
| Remaining grey area | 40,960 | 59.39% |
| **Total** | **68,968** | **100%** |

Grey covers **76.19%** of this edit region. The old mask already identifies a useful subset of those pixels. The remaining grey area includes margins and other possible changes. Its size alone cannot tell us how much is safe to preserve. The uncovered fingers explain why a complete removal was impossible. They do not explain why the model retained the forearm inside R.

## 4. What the existing evidence supports

The same E1b LoRA and grey convention already support removal on renders. The reviewed E3r sittings recorded 0/30 retained arms with oracle layouts (OL) and 2/30 with planner layouts (PL). The E1k open control (O) recorded 10/30 under its original `kept` rule. These counts come from different tasks and scoring conventions.

- Of the [30 E3 scenes](runs/e3/cases.json), 19 have `repose=true` in their scene metadata. The other 11 keep the original pose. The E3 comparison excludes unchanged limbs, which are often correct in these scenes.
- The [30 E1 cases](runs/e1/cases.json) include 17 photos, 7 paintings and 6 illustrations. E1k counts any `anatomy` verdict or an `added`, `shared` or `unchanged` limb as kept. A detached new arm can receive that verdict even if the old one is gone.
- Image domain, old-mask coverage, draft precision and occlusion complexity all change across these sets. A LoRA trained on yellow labels in the same render domain could face the same transfer problem.

**Claude's post hoc, unblinded inspection** of the ten E1k O cases (2026-12-22) suggests three distinct failure modes. Preserve the [reviewed ledger](runs/e1/blind_e1k/ledger.json) and the registered 10/30 result. Use these observations to design the next test.

| Observation | Cases | Count |
|---|---|---:|
| R cuts through the old hand or something it holds | alps3 (wine), grad3, yama3 | 3 |
| R appears to cover the arm and the old arm remains | alps6, spb3, kon1, rambrandt1 | 4 |
| The old arm appears gone and another defect remains | alps5, kon2, monet2 | 3 |

The E1k O control also had only 3/30 clean outputs and 11/30 degraded outputs. A successful removal can still leave a poorly rendered hand or object. Keep appearance quality as a separate outcome.

## 5. Next experiment — coverage before training

### Audit all 30 development inputs

Inspect the source, instruction, old layer, proposed layout and R without consulting generated outputs. Record the visible old arm, sleeve, wrist, fingers and any held item that must move or disappear. For an existing prop, specify whether it moves, stays with another hand or leaves the scene. Mark protected foreground, joint clearance, distance to the edge of R and overlap between old and proposed poses.

Check two masks independently. An incomplete R can force original pixels back into the output. An incomplete old layer can leave a visible piece of the arm unmarked even when R is large enough. Yellow could make this second error worse by suggesting that unmarked pixels may stay.

### Repair and rerun the existing grey model

1. Save revised layers and regions separately. Preserve the original cases, settings and outputs. Repair missing coverage and protect unrelated foreground people. Keep the current dilation policy.
2. Rerun E1b on affected cases with the E1k O settings. Hold the source, target draft, prompt, sampling parameters and seed fixed. At fixed R, changing only the old layer has no effect on the current grey encoder. Rerun only when an actual model input changes.
3. Use one crop window large enough for both masks. If a repair changes the crop, regenerate the original-mask control in that same window. Otherwise a scale change could masquerade as a mask effect.
4. Review paired outputs for retained source parts, new limb defects and collateral edits. Report the affected cases and regressions. Treat the rerun as exploratory because these failures informed the repairs.

### Keep the outer boundary generous

With the current 4 px feather, an ideal straight edge leaves roughly 31% of the source contribution 2 px inside R and 16% at 4 px. The actual values depend on shape and rasterisation. A narrow margin can preserve a ghost of the old fingers. A boundary fitted to the exact target can also leak the silhouette that Step 3 asks the model to infer. E1x attributed 26 of 91 non-clean outputs to tracing the draft too literally.

Keep detailed part IDs, ownership and visibility in the underlying data for checks and future supervision. Defer separate colours for sleeves, fingers, handles and revealed surfaces. More contours could encourage tracing, and leaked brown or pink paint would be hard to distinguish from skin, wood or clothing.

### Finish the render comparison

The local generation log on 2026-12-22 contains 30 outputs each for OB, OD and OR. These additional runs are local and have no registered verdicts. Compare the base (OB) with E1b (OL), E1d (OD) and E1r (OR) on the same oracle layouts. Separate scenes that require movement from unchanged-pose controls. Check whether the base removes the original limb and whether it actually completes the requested edit.

Finish the planned attention readout on the four registered scenes. Source attention under grey can coexist with successful removal. Attention alone cannot identify copying or prove that grey carries a learned instruction. Keep this comparison descriptive and avoid further inference-mask variants.

## 6. Step 3 — two matched runs, trained one at a time

Reuse E1b as the baseline. Budget roughly 25 GPU-hours per new run at the earlier E1b throughput, about 50 hours if both run. These are estimates. Skip a separate exact-map yellow training run.

Work in this order, so that a failed step saves the next run:

1. Run C, the existing LoRA, on the fresh photos (section 7). This needs no training.
2. Check that C shows enough tracing to test F. Pilot the reconstruction and drafts, then train F and score it against C if the checks pass.
3. Train G only if F passes and still keeps old arms often enough to test yellow.

| Arm | Training geometry | Removal encoding | Purpose |
|---|---|---|---|
| C · existing E1b | Exact render silhouettes | Grey | Existing baseline |
| F · Draft Grey | Coarse drafts | Grey | F vs C tests training on coarse drafts and draft-based R |
| G · Draft Yellow | Same coarse drafts as F | Yellow | G vs F tests explicit removal conditioning |

Build one set of drafts from the same scenes. Reuse the geometry, random perturbations, sample order, initialisation, targets, crop windows, R and training settings for F and G. Keep the existing E1b recipe wherever possible and document any differences that limit the F vs C interpretation.

### Rebuild 20 training scenes and make coarse drafts

The 2,042 training scenes were generated on 2026-12-04. The [joint dump](bench/e1b_gen.py#L359) was added on 2026-12-08, so these scenes have no saved skeletons. Each has a part-ID image before and after the edit, but the key from colour to part name was not saved.

The [generator](bench/e1b_gen.py#L635) seeds each scene from the original run seed and sample index. Reuse the same generator version (`2026-12-03d`), assets, HDRIs and arguments. Reproducibility is unverified. Include large pose changes, foreshortening, occlusion by another person, long sleeves, adjacent arms, large and slender props, and no-repose cases.

1. Rebuild both posed states without rerendering RGB. Call `joint_dump()` after posing each state and save the colour-to-part key. The ordinary `one_sample()` path does not call this helper.
2. Check the scene metadata, target person, side, pose, prop and assets. Decode the saved before and after ID images with the recovered key. Compare the visible old hand, arm and sleeve with the rebuilt geometry, accounting for occlusion. A correct final pose alone cannot validate the source of yellow.
3. Compare projected final masks with the saved red and blue regions in `map.png`. Measure arm and object IoU separately, applying blue over red at overlaps. On no-repose cases verify the arm pose is unchanged while allowing the hand to grip the prop.
4. Draw tapered capsules from the projected joints and a simplified prop. Inspect source, visible old mask, exact map, draft and target together. Freeze the approximation and perturbation rules before training.

Set matching tolerances and the maximum acceptable rejection rate before the pilot. If the rebuild is unreliable, generate a new set with both joint dumps and disclose the dataset change in F vs C. Otherwise log rejected IDs and use identical accepted scenes for F and G. Report any difference from C's original sample set.

### Build R from the draft

The current training R includes the exact arm and object footprints, changed part labels and shadows, plus a margin. Its edge can reveal parts of the target silhouette even with a coarse draft. For F and G, build it from the old arm and the draft:

```text
R_draft = dilate(old ∪ new_draft ∪ object_draft, d)
missed  = changed_pixels − R_draft
R       = R_draft ∪ dilate(missed, d)
```

`changed_pixels` covers changed part labels, the final arm and object, and cast shadows, as in the current generator. The second step keeps every real change inside R, but it follows the target locally. Record how often it is needed, and make the drafts more generous if it is common. At test time, build R from the old layer, the draft and the `extra` layer with the same dilation.

Audit the correction before training. Report separately how often missed geometry and shadow-only changes trigger expansion. Inspect the largest corrections, including thin objects.

| Check | Measurement |
|---|---|
| Correction frequency | Fraction of scenes where R differs from R_draft |
| Correction area | Added pixels divided by final R area, per scene |
| Missed geometry | Fraction of the exact final arm and object union outside R_draft, before correction |

The [training cache](bench/e1b_train.py#L175) uses R to choose the crop and to assign 3× loss weights inside R. A change in R can alter effective object resolution as well as the grey boundary. Compare crop scales and R area fractions with C. Verify identical crop boxes, resized dimensions and token weights between F and G. Use distinct caches so existing sample files cannot silently retain an earlier map or prompt.

Interpret F vs C as the combined effect of draft geometry and the associated region, crop and weighting changes.

### Paint the removal label

For G, paint only the visible source footprint that should disappear. Use the **draft** to determine where new content takes priority.

```text
yellow = (old_visible ∩ R) − (new_draft ∪ object_draft ∪ protected_foreground)
```

Use no yellow when nothing must disappear. Keep blue for the proposed arm, red for the object and grey for the remaining editable area. Keep exact target contours out of the yellow construction and audit any target-derived expansion of R. Explain yellow consistently in training and inference. G vs F then measures the label and its instruction together.

**Check for conflicting supervision.** A narrow draft can label pixels yellow where the final arm or object still belongs. For each nonempty yellow mask, report the fraction overlapping the exact final arm and the fraction overlapping the exact object. Inspect high-overlap examples. Count empty masks separately, and verify that no-repose controls requiring no removal have no yellow. Use exact overlaps only for diagnosis. Cutting the true outlines out of yellow would leak the target.

At test time give C, F and G the same construction geometry, source, R, crop, seed, sampling steps and guidance. C and F see the same grey reference. G adds the removal label and its explanation. G vs C measures the combined change.

### Small render check before training F

Choose a fixed subset of held-out E3 scenes before inspecting draft outputs. Run C with coarse drafts and compare with the existing exact-map OL outputs. Hold R, crop, prompt and sampler settings fixed. Check that R contains both layouts. If a larger region is needed, rerun both conditions with that shared region and crop.

Record tracing, old-arm removal and grasp separately. A decline with the same render source points to layout sensitivity. Strong results on these drafts would shift attention toward photo-specific coverage, occlusion and appearance. The shared oracle region can still carry shape cues. Treat this as one descriptive check, then stop. It cannot establish transfer to photos.

## 7. Fresh evaluation and stopping rules

Select new photos from the **inputs alone** before seeing any output. Require a clearly visible old limb, a requested pose change and enough separation to judge the vacated area. Freeze the separation criterion, masks and drafts before generation. Include a separate no-repose control set to catch unnecessary deletion. Report results for this targeted population separately from the mixed E1 development set.

### Run C on the fresh photos first

Start with a proposed **60 fresh pose-change photos** and a separate no-repose control group. Freeze both counts before generation. Only alps6 and spb3 are photos among the four development cases where R appears to cover the old arm and it still remains. The E1x tracing count of 26/91 was measured among failed outputs across earlier arms. Neither observation estimates the error rate on this new set.

Rate C before committing training time. Record `literal_tracing` for F feasibility, `old_remains` for preliminary G budgeting, and `degraded` and `clean` for the remaining appearance problem. Keep every case after seeing C. Blindly rerate both arms together in each subsequent comparison.

**F feasibility.** At the proposed paired threshold, even four tracing fixes with zero regressions cannot pass if the baseline labels hold on rerating. If C shows fewer than five tracing cases, skip F and G on this set and prioritise Route 3. With exactly five cases, all five must improve and none may regress. Before seeing C, specify plausible tracing repair and regression rates and a minimum power for F. Do not assume that yellow's removal rates apply to tracing. Record a skipped test as insufficient opportunity to measure a gain.

### Budget G using the observed F baseline

For planning before F, assume yellow fixes 50% of retained arms and introduces retention in 3% of the other cases. The table gives the chance of meeting both b − c ≥ 4 and a one-sided exact paired sign-test p ≤ 0.05 under those assumptions, averaging over the unknown number of failures. Here b counts repairs and c counts regressions.

| Assumed F retention rate | 30 photos | 60 photos | 90 photos |
|---|---:|---:|---:|
| 25% | 19.5% | 55.4% | 78.1% |
| 40% | 57.0% | 92.9% | 99.1% |
| 60% | 90.9% | 99.9% | ≈100% |

Once F passes, use its reviewed count K of retained arms among N pose-change photos. Exclude no-repose controls from N. C informs the budget, but F determines whether to train G. For this fixed set, assume independent counts b ~ Binomial(K, 0.50) and c ~ Binomial(N − K, 0.03). Sum the joint probabilities of all pairs satisfying both thresholds. The smallest K giving at least 80% conditional power is shown below.

| N | Minimum K | K / N | Conditional power at that K |
|---:|---:|---:|---:|
| 30 | 15 | 50.0% | 82.1% |
| 60 | 19 | 31.7% | 82.0% |
| 90 | 22 | 24.4% | 80.7% |

These are exact calculations under assumed effect sizes. They do not predict whether yellow works or account for quality guards. For the proposed 60 photos, skip G if F retains fewer than 19 old arms. Freeze the gate before rating. If the same cases determine eligibility and the final comparison, report the selection and possible regression to the mean. Confirm any gain on an independent set before claiming generalisation.

### Labels and rules

Use independent labels so one output can succeed at removal and fail at anatomy.

| Label | Question for the blind review |
|---|---|
| `old_remains` | Does a recognisable part that should have disappeared remain at its original position? |
| `literal_tracing` | Does the output reproduce a crude draft feature, such as a stroke-width forearm or a blob-shaped object? |
| `degraded` | Is there a visible quality defect, such as a flat render-like object or implausible texture? |
| `extra_limb` | Is there an additional limb? |
| `detached` | Does the new limb fail to connect to the body? |
| `wrong_owner` | Is the limb or object attached to the wrong person? |
| `pose_success` | Did the intended pose and grasp occur? |
| `clean` | Is the overall edit visually acceptable? |

Before running, register the sample size, exclusions, ambiguous-case rule, paired comparisons, minimum effect, quality guards and stopping decisions in [MODERN_BASE_EVAL.md](MODERN_BASE_EVAL.md). When judging tracing, show the same draft geometry for each arm and hide model identities. Use the reviewed blind ledger as primary and report first-pass disagreements. Calibrate any automated measure on ground truth before relying on it.

- **Coverage rerun.** Decide in advance which repairs qualify for rerunning. End the diagnosis after the paired review. Keep the old scores intact.
- **C on fresh photos.** Report all four baseline rates and apply the F feasibility check. Keep the G decision open until F is rated.
- **F vs C.** Score whether coarse training reduces literal tracing while preserving placement, ownership and grip. Freeze the tracing rubric before rating C. Proposed rule, to be fixed in the registration:
  - **Pass:** literal tracing falls by b − c ≥ 4 with one-sided p ≤ 0.05, and no guard (`old_remains`, `wrong_owner`, failed pose or grasp, lost identity, degraded quality) rises by more than 3 cases in 30 (scale this to the fresh sample size).
  - **Fail:** stop the coarse-draft line, do not train G, and move to Route 3.
  - **Pass, but F's `old_remains` rate is below the gate:** keep F and skip G.
- **G vs F.** Use `old_remains` as the primary outcome with b − c ≥ 4 and one-sided p ≤ 0.05. Freeze numerical guard limits before generation. Guard against lost identity, extra or detached limbs, missing objects, paint leakage, degraded quality and deletion in no-repose controls. Drop yellow if it misses the registered improvement threshold or violates a guard.

With a one-sided exact paired sign test at 0.05, four improvements and zero regressions give p = 0.0625. Five and zero give p = 0.03125. If only four development cases still have genuine removal failures after repair, even a perfect fix cannot clear that threshold.

## 8. What follows

Carry forward any supported structural change that passes its quality guards. Report `clean` separately from `edit-right`. In parallel, pilot the [Route 3 real-target data plan](NEXT_STAGE.md) with 50 reverse-built pairs and the proposed 40/50 quality gate. Real-target supervision addresses the render look, which may persist even when the model removes the old arm and follows the draft correctly.

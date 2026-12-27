# RegionFlow map design

**Design proposal · 2026-12-22**

**First check whether the mask allows the old hand to disappear.** Audit coverage, repair incomplete masks and rerun the existing E1b LoRA. Next, fix one drawing rule for coarse drafts and use it everywhere. Then measure E1b on fresh photos, and train only if that baseline fails often enough for a gain to be visible. If it does, one LoRA tests both ideas: coarse drafts and an explicit removal label. Defer tight boundaries and the richer palette.

### Plan at a glance

| Step | What runs | Cost | Decision |
|---|---|---|---|
| 1. Coverage (section 5) | Audit 30 cases, repair masks, rerun E1b on the repaired ones | Masks by hand, short inference | Produces the written mask standard. One round only |
| 2. Drafts (section 6) | Fix the drawing rule on E3 scenes, then rebuild 20 training scenes | CPU | Stop if the drafts are unreadable. Make a new dataset if the rebuild does not match |
| 3. Render check (section 6) | E1b with coarse drafts on held-out E3 scenes | Inference | Descriptive. One look |
| 4. Baseline (section 7) | E1b on 60 fresh photos and 20 controls | Inference, 80 panels | Train only if tracing or old arms reach the gate |
| 5. Train (section 6) | One LoRA that reads drafts with grey or with yellow | About 25 GPU-hours | Validation sanity check first |
| 6. Final sitting (section 7) | E1b, new LoRA with grey, new LoRA with yellow | Inference, 240 panels | Registered pass rules |

The [Route 3](NEXT_STAGE.md) data pilot runs alongside and does not wait for these steps (section 8).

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
5. Write down the mask standard that comes out of the repairs. `old` covers every visible part of the moving arm, including sleeve, wrist and fingers, and any held item that must leave. R contains all of it plus the margin. Hands or objects that stay are listed as protected. All fresh photos follow this standard.

### Keep the outer boundary generous

With the current 4 px feather, an ideal straight edge leaves roughly 31% of the source contribution 2 px inside R and 16% at 4 px. The actual values depend on shape and rasterisation. A narrow margin can preserve a ghost of the old fingers. A boundary fitted to the exact target can also leak the silhouette that Step 3 asks the model to infer. E1x attributed 26 of 91 non-clean outputs to tracing the map too literally. Those outputs came from E1d and E1r sittings that used the older stick maps, and all 26 were judged `degraded`.

Keep detailed part IDs, ownership and visibility in the underlying data for checks and future supervision. Defer separate colours for sleeves, fingers, handles and revealed surfaces. More contours could encourage tracing, and leaked brown or pink paint would be hard to distinguish from skin, wood or clothing.

### What the render comparison settled (2026-12-23)

The [matched images and attention report](runs/e1/attn/render_results.md) show that OB can move the arm yet leave blue paint or the original hand. On 19 pose changes the median RGB error against the target in the vacated arm region was 44.12 for OB, 10.01 for OL, 10.68 for OD and 12.76 for OR. These exploratory measurements use exact oracle maps. OB, OD and OR have no blind verdicts.

The planned E1b increase in local source attention under grey was +0.028938, inside the unclear interval. Only 14.3% of grey cells in the four probes covered the visible old arm. An exploratory split found lower mean local source attention there and higher attention elsewhere in grey. One scene accounts for much of the decrease. In future checks, keep the old-arm mask separate from the margin even when both are encoded grey. The runs did not test yellow. Keep the fresh-photo gate below.

A later check covered every condition ([figure](runs/e1/attn/source_heat_by_condition.jpg), [script](bench/e1y_attn_oldarm.py)). On renders with the map and the prompt, the LoRAs stop reading the source exactly along the old arm, without any label. Without the edit prompt the old arm stays in 4 of 12 outputs. On the E1 images that arm shape forms in only 4 of 13 runs. So the failure on photos is that the model does not pick out the old arm inside the grey, and the prompt is part of how it does so.

## 6. Step 3 — one LoRA, two ways to read a draft

| Arm | Weights | Trained on | Map at test | Purpose |
|---|---|---|---|---|
| C | Existing E1b | Exact render silhouettes, grey | Draft with grey | Baseline |
| F | New LoRA | Coarse drafts, grey or yellow | Draft with grey | F vs C tests training on coarse drafts |
| G | Same new LoRA as F | Coarse drafts, grey or yellow | Draft with grey and yellow | G vs F tests the removal label |

Train once. For each training sample, choose the grey map or the yellow map with equal probability, each with its own prompt. At test time, run the same weights both ways.

**Why one run instead of two.** Separate runs would cost about 50 GPU-hours, and G vs F would also include the difference between two trainings. One run costs about 25, and G and F then differ only in the map and its instruction. It also tests yellow when old arms are common but tracing is rare, which a sequence of F and then G would miss.

**What it costs.** Each map type gets about half of the 12,000 training draws. F is also no longer a pure grey model: learning yellow could make its grey mode worse at removal, and G would then look good only against a weakened F. G must therefore also keep no more old arms than C. If F or G passes and a clean estimate matters, separate runs can follow.

### Use one drawing rule everywhere

The model must see the same kind of draft in training and in testing. Use one piece of code for the training scenes, the E3 scenes and the fresh photos. Start from [the E1y drawing code](bench/e1y_maps.py#L314), which already draws tapered arms, a mitten hand and most props. 
**Built and frozen 2026-12-22, frozen again 2026-12-23 after two fixes (the user):** [bench/drafts.py](bench/drafts.py), with [contact sheets of all 30 E3 scenes and six E1 cases](runs/e3/drafts). It includes usual real sizes for the photo objects. The self-test holds a fingerprint of the rule (`aa198ceb57eb8f15`), which now also covers the step from a posed rig to the draft's inputs, and fails if the code or a constant changes. The rule draws one arm, so two-handed objects are left out of the fresh set.

- **Arm:** tapered capsules through shoulder, elbow, wrist and hand end. Widths are fixed shares of the upper-arm length *as if seen side on* (shoulder 0.42, elbow 0.35, wrist 0.23, hand 0.30). The projected length would fail for an arm pointing at the camera. The target's own width never enters.
- **Object:** the E1y silhouette at its real size, placed at the grip and turned along the object's axis. It must touch the hand, and at least half of it must stay visible. A book seen edge-on is drawn as the thin strip it shows.
- **Perturbation:** small random changes to joints, widths, object size and angle, fixed by a seed per scene. Photo drafts get none.

Tune the rule on the [E3 scenes](runs/e3/scenes) first. Their `scene.json` stores the joints before and after the edit. The object's axis comes from re-posing the scene in Blender, which runs on CPU and reproduced the saved arm and object masks exactly in 30 of 30. Inspect the source, exact map, draft and target together. **Freeze the rule here.** Every later step uses it unchanged.

### Rebuild 20 training scenes

The 2,042 training scenes were generated on 2026-12-04. The [joint dump](bench/e1b_gen.py#L359) was added on 2026-12-08, so these scenes have no saved skeletons. Each has a part-ID image before and after the edit, but the key from colour to part name was not saved.

The [generator](bench/e1b_gen.py#L635) seeds each scene from the original run seed and sample index. Reuse the same generator version (`2026-12-03d`), assets, HDRIs and arguments. The real 20-scene pilot matched exactly (2026-12-23, 20/20). The script is [bench/drafts_rebuild.py](bench/drafts_rebuild.py). It runs the generator's own `one_sample()` and hands it the saved images instead of rendering. On a small synthetic set made in the cloud, every scene it finished matched exactly. Include large pose changes, foreshortening, occlusion by another person, long sleeves, adjacent arms, large and slender props, and no-repose cases.

1. Rebuild both posed states without rerendering RGB. Call `joint_dump()` after posing each state and save the colour-to-part key. The ordinary `one_sample()` path does not call this helper.
2. Check the scene metadata, target person, side, pose, prop and assets. Decode the saved before and after ID images with the recovered key. Compare the visible old hand, arm and sleeve with the rebuilt geometry, accounting for occlusion. A correct final pose alone cannot validate the source of yellow.
3. Compare projected final masks with the saved red and blue regions in `map.png`. Measure arm and object IoU separately, applying blue over red at overlaps. On no-repose cases verify the arm pose is unchanged while allowing the hand to grip the prop.
4. Draw the frozen draft and inspect source, visible old mask, exact map, draft and target together.

**Limits, set before the pilot:** all recorded fields equal; IoU at least 0.98 for the arm, the object and R; at least 98% of the visible old arm on the rebuilt one; at most 1 of 20 scenes rejected. If the rebuild is unreliable, generate a new set with both joint dumps and disclose the dataset change in F vs C. Otherwise log the rejected IDs and report the difference from C's sample set.

### Change only the map in the training cache

In training, R reaches the model only as the grey area of the map. It also sets the crop box and the 3× loss weights, but the model never sees those. So [the cache](bench/e1b_train.py#L149) can keep C's crop box, output size, source latents, target latents and loss weights. Encode two new maps per scene, grey and yellow, and their prompts. F vs C then compares only the drafts, their grey area and the added yellow samples.

- Use a new cache folder. The current code skips a sample file that already exists, so an old folder would silently keep the exact maps.
- Choose grey or yellow with a separate random generator. If no scene is rejected, the scene order, noise and noise levels then match C's.
- Reject a scene if C's crop cuts through the draft arm or object. If the crop cuts only grey, clip it and count it.

### Build R from the draft

The exact R is the target silhouette plus a margin, so its grey edge would reveal the shape even with a coarse draft. Build the grey area from the old arm and the draft:

```text
R_draft = dilate(old ∪ new_draft, d) ∪ dilate(object_draft, d + a)
a       = 8% of the arm unit + 8% of the object's length
missed  = changed_pixels − R_draft
R       = R_draft ∪ dilate(missed, d)
```

`changed_pixels` covers changed part labels, the final arm and object, and cast shadows, as in the current generator. The second step keeps every real change inside R, but it follows the target locally. At test time, build R from the old layer, the draft and the `extra` layer with the same margins.

The extra margin `a` keeps the grey from pointing at the true object. Without it, real geometry stuck out in 31 of 90 test draws, and the grey bulged exactly there. With it, 7 of 90. The region grows to about 1.2 times the exact one. A larger margin covers more of the person's clothes, which costs identity.

Audit this correction before training. Separate missed geometry from shadow-only changes, and inspect the largest corrections, including thin objects. If missed geometry is common, make the drafts more generous.

| Check | Measurement |
|---|---|
| Correction frequency | Fraction of scenes where R differs from R_draft |
| Correction area | Added pixels divided by final R area, per scene |
| Missed geometry | Fraction of the exact final arm and object union outside R_draft, before correction |

### Paint the removal label

For the yellow map, paint only the visible source footprint that should disappear. Use the **draft** to determine where new content takes priority.

```text
yellow = (grow(old_visible) ∩ R) − grow(new_draft ∪ object_draft) − protected_foreground
```

`grow(old_visible)` closes the gaps between fingers. A pixel-exact outline would be finer than any hand-drawn photo mask. The gap around the draft keeps yellow off the new shoulder, and small leftover scraps are dropped. Other people are protected.

When the arm stays in place, only the old open hand is yellow, because a gripping hand replaces it. (Decided by the user, 2026-12-22.) Without it, training would show unmarked fingers disappearing. The photo controls in section 7 follow the same rule. Use no yellow when nothing must disappear. Keep blue for the proposed arm, red for the object and grey for the remaining editable area. Use the same yellow instruction in training and inference, including when the scene has no yellow. G vs F then measures the label and its instruction together.

**Check for conflicting supervision.** A narrow draft can label pixels yellow where the final arm or object still belongs. For each nonempty yellow mask, report the fraction overlapping the exact final arm and the fraction overlapping the exact object. Inspect high-overlap examples. Count empty masks separately. In no-repose scenes, verify that yellow covers only the old hand, never the forearm or upper arm. Use exact overlaps only for diagnosis. Cutting the true outlines out of yellow would leak the target.

### Small render check before any training

Choose a fixed subset of held-out E3 scenes that include a pose change. Run C with the frozen drafts and compare with the existing exact-map OL outputs. Hold R, crop, prompt and sampler settings fixed. Check that R contains both layouts. If a larger region is needed, rerun both conditions with that shared region and crop.

Record tracing, old-arm removal and grasp separately. A decline with the same render source points to layout sensitivity. Strong results on these drafts would shift attention toward photo-specific coverage, occlusion and appearance. The shared oracle region can still carry shape cues. Treat this as one descriptive check, then stop. It cannot establish transfer to photos.

After training, repeat the E1b sanity check on eight validation scenes in both map modes. Map colours or an unchanged R in four or more is a bug to fix before any photo is generated.

## 7. Fresh evaluation and stopping rules

### The fresh set

Use **60 pose-change photos and 20 no-repose controls** (proposed). Select them from the inputs alone, before seeing any output. Require a clearly visible old limb, a requested pose change and enough separation to judge the vacated area. The controls catch unnecessary deletion. Report this targeted set separately from the mixed E1 development set.

- **Source:** photos never used in E1, E3 or the smoke tests. Keep them out of Route 3's training data as well.
- **Preparation:** Claude writes the draft parameters and first masks, as in E1y. The user corrects the masks against the standard from section 5.
- **Frozen before generation:** the photo list, masks, drafts, prompts and settings. Do not add or drop cases after seeing outputs.

C, F and G get the same draft geometry, source, R, crop, seed, sampling steps and guidance. C and F see the same grey map. G adds yellow and its instruction.

### Baseline: should we train at all?

Run C on the frozen set and rate it. On the 60 pose-change photos, count `literal_tracing` and `old_remains`. Also report `degraded` and `clean`. Keep the 20 controls out of these counts.

A gain can only show where the baseline fails. The table gives the smallest number of baseline failures K that leaves at least an 80% chance of a pass, for 60 photos. A repair is a failure fixed. A regression is a new failure in a case that was fine.

| Assumed repair rate | Assumed regression rate | Minimum K of 60 | Chance of a pass at that K |
|---:|---:|---:|---:|
| 50% | 3% | 19 | 82.0% |
| 50% | 5% | 22 | 82.8% |
| 60% | 5% | 19 | 84.8% |
| 70% | 5% | 16 | 82.7% |

These are exact calculations under assumed effects. They do not predict whether either idea works, and they ignore the quality guards. For the 50% and 3% assumption, the minimum K is 15 with 30 photos and 22 with 90.

**Proposed gate: 19 of 60 for either outcome.** For tracing this assumes 60% repaired and 5% regressed. For old arms it assumes 50% and 3%. Freeze the gate before rating.

| Tracing in C | Old arms kept in C | Action |
|---|---|---|
| 19 or more | 19 or more | Train. Both tests are primary |
| 19 or more | Fewer | Train. F vs C is primary, G vs F is descriptive |
| Fewer | 19 or more | Train. G vs F is primary, F vs C is descriptive |
| Fewer | Fewer | Do not train. Record "too few failures to measure a gain" and move to Route 3 |

**The last row is a likely outcome.** Among the 17 development photos, E1k O kept 5 under the broad rule. In only 2 of them, alps6 and spb3, did R appear to cover an old arm that stayed. The gate needs 32%. The fresh set requires a pose change, so its rate may be higher. The E1x tracing count came from stick maps, so it does not predict tracing with these drafts.

**Optional check before collecting photos.** Rate `literal_tracing` on the 30 existing E1k O outputs. This needs no GPU. It is post hoc and may only inform the choice of 60 or 90 photos.

### Labels

Use independent labels so one output can succeed at removal and fail at anatomy.

| Label | Question for the blind review |
|---|---|
| `old_remains` | Does a recognisable part that should have disappeared remain at its original position? |
| `literal_tracing` | Does the output reproduce a crude draft feature, such as a mitten hand, a capsule-shaped forearm or a blob-shaped object? |
| `degraded` | Is there a visible quality defect, such as a flat render-like object or implausible texture? |
| `identity` | Has the person's face, clothing or skin changed where it should not? |
| `extra_limb` | Is there an additional limb? |
| `detached` | Does the new limb fail to connect to the body? |
| `wrong_owner` | Is the limb or object attached to the wrong person? |
| `no_object` | Is the requested object missing? |
| `map_colour` | Is map paint visible? |
| `pose_success` | Did the intended pose and grasp occur? |
| `clean` | Is the overall edit visually acceptable? |

Freeze the rubric, with example images, before rating C. When judging tracing, show the same draft geometry for each arm and hide model identities. Use the reviewed blind ledger as primary and report first-pass disagreements. Calibrate any automated measure on ground truth before relying on it.

### Final sitting and pass rules

If the gate opens, show C, F and G together in one blind sitting of 240 panels. Rate C again there, because the comparisons need all arms judged under the same conditions. With the 80 baseline panels, that makes 320 in total.

Both tests use a one-sided exact paired sign test at p ≤ 0.05 on the 60 pose-change photos. Five repairs and no regressions pass (p = 0.031). Four and none do not (p = 0.063). With one regression, seven repairs are needed.

- **F vs C, tracing.** Pass if `literal_tracing` falls and the guards hold.
- **G vs F, removal.** Pass if `old_remains` falls, the guards hold, and G keeps no more old arms than C.
- **Guards (proposed).** On the 60 photos, none of these may rise by more than 6 cases: `old_remains` (F vs C only), `identity`, `extra_limb`, `detached`, `wrong_owner`, `no_object`, `map_colour`, `degraded`, failed pose or grasp. On the 20 controls, wrongly deleted arms may rise by at most 1.
- **Fail with enough cases:** if the sitting's own baseline for that test has 19 or more failures, a missed pass stops that idea. Do not add a deeper diagnostic.
- **Fail with too few cases:** record it as inconclusive and stop anyway. Do not add photos after seeing the results.

| F vs C | G vs F | What we keep |
|---|---|---|
| Pass | Pass | Drafts and yellow |
| Pass | No pass | Drafts, no map label |
| No pass | Pass | Yellow, only if G also beats C on `old_remains` and holds the guards against C |
| No pass | No pass | Neither. Move to Route 3 |

Before the baseline runs, register the sample, exclusions, ambiguous-case rule, gate, guards and stopping decisions in [MODERN_BASE_EVAL.md](MODERN_BASE_EVAL.md). If a gain passes, confirm it on an independent set before claiming that it generalises.

## 8. What follows

**Neither test fixes the render look.** E1k O had 3/30 clean outputs and 11/30 degraded ones. Its flat, render-like objects come from training on render targets, and the new LoRA would use the same targets. Report `clean` separately and do not expect a large rise.

Pilot the [Route 3 real-target data plan](NEXT_STAGE.md) alongside steps 1 to 4, with 50 reverse-built pairs and the proposed 40/50 quality gate. If at least half of C's fresh photos are `degraded`, treat Route 3 as the main line whatever the gate says.

Carry any change that passes into Route 3's maps. Both the drawing rule and the removal label apply to real targets too, so this work is not tied to renders.

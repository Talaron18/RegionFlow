# RegionFlow map design

**Design proposal · 2026-12-22**

The current layout map shows where to draw the new arm and object. It gives the same grey label to the old arm, newly exposed surfaces and the space allowed for blending. Can the detail model execute a pose change more reliably if it knows **which parts move, what must disappear and what should become visible**?

The first experiment should separate two decisions. The edit mask controls **where** pixels may change. The layout map describes **what** should happen there. We can test a tighter boundary and richer labels independently.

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

In the [construction output](runs/e1/out_e1y_constr/02_T-alps3-wine_recipe.png), the new hand holds the glass while the original arm with the watch remains on the table. The source is 1620 × 1080 px and the [dilation radius](runs/e1/regions_y.json) is 29 px. The specified wrist width is 32 px.

The following counts come from the saved [region](runs/e1/regions_y/02_T-alps3-wine.png) and [part masks](runs/e1/layers_y). Count each pixel in R once, giving priority to the new arm, then the object, then the old mask.

| Region | Pixels | Share of R |
|---|---:|---:|
| New arm and hand | 13,277 | 19.25% |
| Visible map label for the glass | 3,143 | 4.56% |
| Old mask outside both new footprints | 11,588 | 16.80% |
| Remaining grey area | 40,960 | 59.39% |
| **Total** | **68,968** | **100%** |

Grey covers **76.19%** of this edit region. The old mask already identifies a useful subset of those pixels. The remaining grey area includes margins and other possible changes. Its size alone cannot tell us how much is safe to preserve. This is a single example and does not establish why the model retained the arm.

## 4. Proposed representation

Keep three aligned sets of labels derived from the source graph G and the edited graph G′. Store part IDs, owner IDs and visibility separately from the colours used to display them.

| Representation | Question it answers | Example |
|---|---|---|
| Source parts | What is visible here now, and who owns it? | The woman's watch and forearm |
| Target parts | What should be visible here after the edit? | Her raised hand around the glass stem |
| Edit operations | How does the visible content change? | Vacate the old forearm position and reveal the table |

The graph retains attachment and ownership, including which hand holds which object. A shared hand colour alone cannot distinguish two people's hands. Keep hidden geometry for planning and use the intended frontmost surface when drawing visible labels. This lets fingers pass in front of a handle while other fingers remain behind it.

### First test — one additional removal label

Keep the current source and single layout reference. Start with the existing masks.

```text
remove_candidate = (old ∩ R) − (new ∪ obj)
remove           = remove_candidate − protected_foreground
```

Mark the exposed old footprint yellow. Keep the existing red and blue labels and explain yellow in the prompt. Protect any unchanged foreground occluder. Review ambiguous overlaps manually when visibility labels are missing. An empty old mask produces no removal label.

This tests whether an explicit removal instruction reduces retained arms. It does not require the model to know the exact surface behind every arm.

### Richer part and operation labels

The following palette is a proposal for inspection. Introduce labels in stages so each experiment has a clear interpretation.

| Colour | Part or operation |
|---|---|
| Dark blue / light blue | Upper arm / forearm |
| Green | Hand and fingers |
| Purple | Visible sleeve moving with the arm |
| Red / orange | Object body / handle or grip area |
| Yellow | Old content to remove when the revealed surface is unknown |
| Brown / pink | Reveal clothing / reveal background |
| Grey | Transition area for local blending |
| Original RGB | Preserve |

A separate operation view can distinguish `KEEP`, `REMOVE`, `MOVE`, `ADD`, `REVEAL` and `BLEND`. Removal and reveal can occur at the same pixel. Keep both facts in the underlying layers. In a single combined map, draw the known revealed surface in preference to generic removal.

Blender can supervise hidden surfaces. On photographs, the content behind an arm often requires inference. Mark uncertain regions explicitly and evaluate with the information available at inference time. Reserve exact target-derived labels for oracle comparisons.

## 5. More precise edit boundaries

1. **Identify the moving parts.** On photos, combine the target instance, pose landmarks and human part segmentation. Check the sleeve, wrist, hand, previous prop and overlapping people. Compare estimates with manual masks before relying on them.
2. **Build the core edit region.** Include visible old and new footprints, changed contacts and newly exposed surfaces. On renders, compare visible part IDs before and after. Include motion within the same part ID, joint deformation and shadow changes that an ID difference misses.
3. **Add local margins.** Use the width of each part and the uncertainty of its boundary. Allow more room near the shoulder and less around a narrow handle. Keep cast shadows in a separate mask.
4. **Protect unchanged pixels.** Separate the core, transition and preserve regions. Clip the transition band against unchanged foreground people and objects. Verify exact preservation outside the final mask.

Candidate margins for a visual pilot are 2–4 source pixels around fingers and handles, 10% of local width at the palm, 10–15% at the forearm and 20–30% at the shoulder. These are starting values. Check them across image scales and inspect the interaction with the current 4 px feather, which could suppress edits near a tight boundary.

## 6. Validation plan

### Inspect maps before training

Start with `T-alps3-wine`, `T-alps5-mug`, `T-alps6-guitar`, `T-tsurugi-umbrella` and a scene with overlapping people. Show the source, the four variants below and a separate source-parts / target-parts / operations view.

| Variant | Boundary | Labels |
|---|---|---|
| A | Existing E1y | Existing red, blue and grey |
| B | Part-specific | Existing red, blue and grey |
| C | Existing E1y | Explicit removal |
| D | Part-specific | Explicit removal |

Check that the old hand is covered, the shoulder stays connected, the grip is readable and the correct person's limbs are protected. Include no-repose cases to catch accidental removal. Fix label or visibility errors before spending a training run.

### Train and evaluate

- Generate matched Blender labels for the proposed conditions. Keep the source, target, crop window, seed, model settings and training budget fixed across comparisons. Use the same generation and compositing mask policy within each label comparison.
- Train on the new colour semantics. The existing LoRA has only seen the original palette. A zero-shot recolouring alone cannot establish whether the new representation is learnable.
- Compare C with A and D with B for removal. Compare B with A and D with C for boundaries. Test finer arm, sleeve, hand and grip labels separately once the removal comparison is complete. Keep draft coarseness and training domain fixed in this experiment.
- Use reviewed blind ratings for retained or extra limbs, identity, ownership, grip, missing objects, residue, colour leakage and visual quality. Report `clean` separately from `edit-right`. Check any automatic metric against ground truth first.
- Before generation, register the primary paired comparison, numerical success threshold, quality guards and stopping rule in [MODERN_BASE_EVAL.md](MODERN_BASE_EVAL.md). Stop the removal approach if it fails the agreed improvement threshold or damages preservation beyond the guard limits.

Treat the repeatedly inspected E1 cases as development examples. Confirm any improvement on fresh images with frozen inputs and report photos, paintings and illustrations separately. The key question is whether exposing more of the graph's edit information improves the final image while preserving the rest of the scene.

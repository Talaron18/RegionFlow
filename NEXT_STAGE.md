# Next stage: two-stage graph editing with a reversible detail flow

Status (updated 2026-12-26; plan written 2026-11-24). **§8 is the live part.** Its dated status lines override
§§1–7, which are the original design.
- **Built:**
  - the render pipeline (`bench/e0_render.py`, `bench/e1b_gen.py`);
  - the map builder and the full pipeline on renders (`bench/e3_*.py`), with Sonnet as the coarse planner (E4j);
  - three trained map LoRAs: E1b, E1d (gated) and E1r (render-look adapter).
- **What the evaluation says:**
  - On renders, the pipeline works with a LoRA (E3r: OL 27/30 edit-right).
  - On photos, no map or LoRA variant has passed. The zero-shot map (E1b-zero) helped but did not pass; E1b, E1d,
    E1r, E1y and E1k were killed. Kept old arms and the render look are the main failures.
- **Now:** the draft-level plan in §8. Step 2 (construction maps) read KILL; step 3 (train on coarse drafts) is
  next. The [render comparison](runs/e1/attn/render_results.md) is complete. The grey attention test was inconclusive.
  A later check shows the LoRAs pick out the old arm inside the grey on renders, with help from the prompt, and mostly fail to on E1 images.
- **Fresh photos (2026-12-23):** E1b keeps the old arm in 20 of 60 and gives 13 clean edits. Hiding the old arm in the source
  removes it (3 of 60 left) but loses sleeves, skin and tattoos, so it is not adopted. The training gate is open for the
  yellow label only; whether and on what data to train it is open for the user (`discuss.md`).
- **Ruled out by the user (2026-12-23):** a Gemini-style strong model that reasons and redraws the whole picture (cost).
- **Tried without training (2026-12-24), none passed:** moved shoulder, hand at the edge, wider crop, hiding the old arm early or
  late. One lead: a map that paints the object in front of the hand gives real grips (11 of 16 against 0, descriptive).
- **Passed without training (2026-12-25), development photos:** old arm hidden in steps 1–5 only, and LoRA off after step 10.
- **Combined setting B passed (2026-12-26).** Use B on new photos and for the posed 3D hand test. See §8.
- **Parked:** the reversible detail flow in the title (§8 item 6).

Evidence is in `MODERN_BASE_EVAL.md` (measured) and `RELATED_WORK.md` (prior art), and the status of every test is
in `RESEARCH_CHECKLIST.md`. Older plans are in `docs/archive/`.

**Objective.** A demo model that works on a small set, used to make the case to the tutor
(and for compute). It must show that an explicit part graph fixes the failures current
editors make on multi-person attachment edits. Light, style and scale are later work.

---

## 1. Why: what the evaluation established

| finding | evidence |
|---|---|
| Picking the referred instance is solved by segment-then-paste | Sa2VA finds the target 137/151 (RefEdit-Bench), 64/70 (arm T); MIRAGE does the same in-sampler |
| What remains is attachment: an object that must go to one person's body | arm T, same people: clothing controls pass, attachment fails — klein crop-box 7 vs 0 discordant pairs (registered test met). Qwen plain 6 vs 0, but the registered "pattern holds" test is **not met** on Qwen (owner + anatomy 35% of failures, needs ≥ 50%; reading mixed, post hoc): Qwen's attach failures are mostly preservation (`identity`), not attachment |
| Failure mode depends on the editor | klein crop-box (user-judged): A 29/45 = 64%, mostly **wrong owner** / invented holder (5/5 invented holders failed). Qwen plain (Claude-judged, user-checked): A 22/45 = 49%, mostly **identity**: right person, redrawn (15/45) |
| Region rules cannot fix it | paste, crop-box, attribution, erase-then-redraw only keep or cut what the editor drew |
| Structure given zero-shot is ignored | stick-figure reference: 0/8 with, 0/8 without |
| Not explained by hand visibility | occluded / low-contrast hand: 9/15 vs 9/15 |
| VLM judges miss it | our judge missed sibling leakage; MPIE-Bench finds VLM checklists > 0.95 on anatomically broken images |

The common cause, in the user's terms: editors have no notion of **parts** — that a sleeve
moves with the forearm, a glove with the hand, a handle belongs to the umbrella, and that each
hand ends one arm of one person. A pose solver gives joints; a segmenter gives instance masks;
neither gives attachment and ownership. So the condition must combine them.

## 2. The representation: a part graph

The graph is the single source of truth. Nodes:

| node | examples | attributes |
|---|---|---|
| instance | `girl_3`, `umbrella_1`, `chair_2` | class, name, appearance code (§3.3) |
| part | `girl_3.forearm_L`, `girl_3.glove_L`, `girl_3.jacket.sleeve_L`, `umbrella_1.handle` | visible mask (every pixel has exactly one owner, outlines and thin strands included), amodal mask (full extent incl. hidden), cast-shadow mask |
| joint | `girl_3.wrist_L` | 2D position, visible / hidden |

Edges:

| edge | meaning |
|---|---|
| `part_of` | glove_L → hand_L → forearm_L → girl_3; handle → umbrella_1 |
| `attached_to` | sleeve_L skinned to forearm_L; glove_L to hand_L (moves with it) |
| `holds` / `rests_on` | girl_3.hand_L holds umbrella_1.handle; cat_1 rests_on girl_3.shoulder_R |
| `occludes` | girl_2.arm_R in front of girl_3.torso; a property of the **pose**, not the asset: re-derived (renders) or rewritten by the LLM (real images) after every re-pose |
| side | every paired part carries L / R from the person's own view |

**Rules** checked by a program on any edited graph, before rendering: each person has two arms
and two hands; each hand ends one arm of one person; a held object touches exactly one hand;
a part not named by the edit keeps its mask; **a hand that is re-posed while it `holds`
something must resolve that edge** — the held object moves with the hand, is put down
(`rests_on` something), is passed to the other hand, or is removed — and the LLM must say
which (found while drawing E1 case 1, 2026-12-01: raising the pole hand leaves a pole
standing on its own unless the edit removes it). These rules check G', **not pixels**: they cannot
catch a third arm drawn inside R (the guitar case). A pixel-side check is needed too; a pose
estimator run on the output (count arms/hands per person, hand on the object) is the candidate,
untested — score it before trusting it (habit 1) on the 140 already-judged arm-T outputs (klein
crop-box + Qwen plain; `anatomy` vs `clean` verdicts are the labels), per domain: pose estimators
are weaker on illustrations and paintings; use it only where it agrees with the user's verdicts.

**Three views of the same graph**

| view | consumer | why |
|---|---|---|
| JSON | the coarse model (LLM/VLM) | reads it and writes edits as code |
| **map image** | the detail model | part IDs colour-coded per instance + joints, given as extra reference tokens |
| masks | the compositor | parts the edit does not touch are pasted back from the source |

Map image, not text, for the detail model (research, 2026-11-24): map-as-tokens with a LoRA is
verified on FLUX (OminiControl: canny, depth, colourization); segmentation maps are learnable
from ~1k images (ControlNet); text-graph conditioning needed 540k pairs and a GNN for a modest
gain and does not edit (LAION-SG). No existing label set has attachment edges (LIP/CIHP have
L/R arms but sleeves inside "upper clothes"; PASCAL-Part has objects).

## 3. The model

**Division of labour (user, 2026-11-26).** Editing — deciding *which* parts change, where an
object goes, whose hand holds it, how an arm moves — is reasoning and geometry. Language models
are already good at it; image models are hard to train for it and fail at it (§1). So the
**language model does all of the editing**, on the graph. The **image model only does what it
was trained for**: follow a prompt and generate pixels, inside the region the graph says has
changed. Image models are not taught to edit.

```
                 ┌──────────────── coarse stage (LLM/VLM) ──────┐
source image ──► │ parse:  image → part graph G  (+ appearance) │
instruction  ──► │ edit:   G, instruction → G'  (graph ops)     │
                 │ check:  rules(G') else reject / retry        │
                 │ plan:   changed region R = parts(G') Δ G,    │
                 │         a prompt per region, map(G') in R    │
                 └──────────────────┬───────────────────────────┘
                                    │ R, prompts, map(G')
                 ┌──────────────── detail stage (image model) ──┐
source image ──► │ generate inside R only, from the prompt      │
                 │   (+ map(G') as guidance, only if needed)    │ ──► edited image
                 │ outside R: source pixels, untouched          │
                 └──────────────────────────────────────────────┘
```

Consequences:
- Neighbour changes outside R become impossible by construction: the image model cannot write
  outside R. **Wrong owner is not impossible** (corrected after E1, 2026-12-02): R puts the
  edit on the right person, but the inpainter can still leave the object unheld (floating,
  lying) — E1's recipe arm had 6/30 `wrong_owner`.
- Identity of the referent outside the edited parts is kept the same way (R excludes the face
  unless the edit names it). This targets Qwen's main failure.
- What is left for the image model is drawing a hand holding an umbrella in a region whose
  shape already says where the arm and hand are. That is ordinary prompted inpainting — the
  task image models are trained on — not instruction editing.
- Training the image model becomes optional (§3.2), not the core of the method.

### 3.1 Coarse stage
- **Edit** (`G, instruction → G'`): an LLM/VLM writes graph operations as code:
  `attach(umbrella_1.handle, girl_3.hand_L)`, `rotate(girl_3.shoulder_L, ...)`,
  `recolor(girl_3.jacket, red)`, `place(cat_1, girl_3.shoulder_R)`. A deterministic step
  redraws the map. Testable on text alone with the 70 arm-T instructions.
- **Parse** (`image → G`): the hard step on real images. For the demo it is replaced by
  hand-made graphs on a handful of real cases and by ground truth on renders.

### 3.2 Detail stage
Order of preference, cheapest first:
1. **Zero-shot inpainting** with the LLM's region and prompt: `Flux2KleinInpaintPipeline`
   (in diffusers 0.43) or Qwen's inpaint pipeline. No training.
2. **Map as guidance, no training**: the map region drawn as an extra reference image, or a
   pose control where one exists (FLUX.2-dev Fun ControlNet Union has pose; none found for
   klein).
3. **LoRA, only if 1–2 draw the wrong structure inside R** (e.g. a third arm inside the
   region): klein-base-4B, map as an extra reference (OminiControl-style), trained on rendered
   pairs (§4). Fallback: a ControlNet-style branch.

**Preservation is explicit**: outside R the output is the source, pixel for pixel (every
graph-based editor found keeps unedited content by masks or compositing, never by
conditioning alone). A thin feathered border blends R into the source.

### 3.3 Reversibility
The user's idea: image → sketch → edit sketch → image, one model for parsing, editing and
generation. What it requires:
1. **An encoder, trained with the renderer.** Inverting a flow model gives noise, not
   structure; the sketch must come from a parser trained so that render(parse(x)) ≈ x
   (TRELLIS also has a separate encoder for its structured latent).
2. **Appearance codes per node.** A graph says "girl in a yellow jacket", not her face. Each
   instance/part carries a code from the source image; edits copy codes for untouched nodes.
3. **Cycle check as a training signal**: parse(render(G)) ≈ G on renders, where G is known.

**Out of the demo's scope (2026-12-01).** Reversibility asks for one model that parses as well
as generates, which pulls against §3's division of labour, and the demo's objective (§ top)
does not need it. It is kept as later work (E5), not cut. When it is taken up, it is shown
first on renders (where G is ground truth); a general real-image parser is later still.

#### 3.3a Three routes to `image → G` (added 2026-12-13, user discussion)

| route | what parses | training | first test |
|---|---|---|---|
| **O** off-the-shelf | 3D human-mesh estimator + segmenter + VLM labels and ownership; the mesh is re-posed by the existing builder | none | parsed R vs hand-drawn R on the 30 E1 real cases (not yet pre-registered) |
| **S** search with the detail model | candidate graphs (from an LLM, route O, or perturbations) ranked by the detail model's own denoising loss on the image given map(G_k); keep the lowest | none beyond the map-reading LoRA | **E5s: SURVIVES** (2026-12-14: top-1 A 28, C 30, D 30 of 30; but a pixel diff also gets 30/30: a necessary condition only) |
| **B** bridge flow | one flow between (map ⊕ appearance code) and image; forward generates, backward parses | a new flow, end to end | only after E5s passes |

**Route S** follows "diffusion classifier" (Li et al. 2023): a conditional model's denoising error, compared across
conditions, works as a classifier with no extra training. Here the conditions are maps. It proposes nothing on its
own, so it acts as a checker on candidates from elsewhere (LLM, route O). It only works if the loss depends on the
map. The base model mostly paints the map rather than reading it (E1b-zero), so the test is on the map-reading LoRAs
C (E1b) and D (E1d), with the base (A) as control. Cost: K candidates × draws × forward passes per image, so
for now a test, not a per-edit tool.

**Route B** — the user's formula (2026-12-13): Result = x_σ − σ·(Source − Result) is the rectified-flow
path x_σ = (1 − σ)·Result + σ·Source rearranged. With Source = noise it is klein's own training; with
Source = an image it is a bridge (I²SB, DDBM, latent bridge matching). One equation then covers generation and
editing. It also gives reversibility, which noise as the start does not: if the start end is a map, running
the ODE backward from an image lands on a map. What this project already learned about it:
- **Gate A** (`transport/pairflow.py`, `docs/archive/STATUS_REVIEW.md`, `STAGE1_REPORT.md`) trained exactly the
  image → image bridge (z_src → z_tgt, "noise never enters", SD3, rank-16 LoRA): **negative, blurry**. Causes:
  (1) one source has many valid results, and an MSE-trained deterministic bridge regresses to their mean; a little
  noise at the start (Direction A, σ₀ > 0) did not fix it alone; (2) starting from a clean image bypasses the
  pretrained noise → image prior, so a LoRA cannot turn klein into a bridge.
- **The map version has the same averaging problem in the forward direction.** One map fits many images, so a
  deterministic map → image flow blurs. The usual fix is to start from (map, z) with z an appearance code or
  noise. The backward run then returns (map, z), and the map is read off. Training pairs fix the map part, so this
  split is supervised, and the non-identifiability of unsupervised latents (Locatello et al. 2019) does not apply.
- **Trade-off to measure:** more noise in z gives sharper generation, but the backward run returns the map less
  exactly. Flow matching also keeps the end distributions, not each pairing (paths must not cross), and the ODE
  solver only approximately reverses.
- **Cost:** a new flow trained end to end, not a LoRA, which is Gate A's second lesson.
- **Order:** E5s first. If klein + a map LoRA cannot tell the true map from a swung arm by its own loss, a bridge
  built from the same weights starts from the same weakness. If E5s passes, a small bridge on renders, scored both
  ways (map recovery vs the true G; generation sharp vs blur), each with a kill criterion fixed before training.
- **E5s result (2026-12-14): route S survives** (MODERN_BASE_EVAL "E5s — result").
  - All three models rank the true map first: base 28/30, LoRAs 30/30.
  - Post hoc: with each candidate's own map, base 13/30 vs LoRAs 30/30; the LoRAs' margin is about 12% vs the base's 2%.
  - **But a before/after pixel-diff IoU also gets 30/30.** The checking case needs no model, so E5s is only a necessary condition.
  - The real parse, from a single image without the before image (own maps, finer candidates), is untested.
  - The bridge stays unstarted until that is tested.

### 3.4 Lessons from the puppet test: move geometry, never move pixels

The user's Bunny Puppet (2026-11-26): one illustration cut into 13 rigid jointed parts. Small
rotations look fine; past a safe range it breaks, in five ways, all caused by transplanting
pixels:

| artefact | cause | rule for this design |
|---|---|---|
| soft filled patches where a part left (cheek behind the peace sign) | **disocclusion**: those pixels were never drawn | R includes the uncovered area, and it is generated, never filled from neighbours |
| ghost fragments left behind or dragged along | **ownership errors** at cut lines (outline strokes, hair strands, ribbon tips, shadows) | part masks give every pixel one owner; R is dilated so stray edge pixels are regenerated |
| wedge gaps / double overlaps at the pivot | **rigid parts**: real shoulders, sleeves, knees bend and fold | R includes a disc around every joint that moved |
| wrong layer in front | **fixed draw order**; depth order changes with pose | `occludes` is per pose and checked by a rule (§2) |
| shadow stays, or shading rotates with the part | **lighting baked into pixels** | old and new cast shadows / contact shading are inside R |

Consequences:
1. This supports §3's division of labour. Moving geometry (the graph) is easy and exact;
   moving pixels is what fails. The image model is never handed a cut-and-pasted composite to
   "clean up"; it regenerates R from the source outside R plus prompt (and map). A composite
   may serve at most as a weak hint.
2. **Region recipe** (replaces "parts(G') Δ G" in the diagram):
   `R = dilate( amodal(old parts) ∪ amodal(new parts) ∪ joint discs ∪ old/new shadows )`,
   feathered at the border. Outside R the output equals the source — "no residue outside R"
   is checked by program (pixel diff), not by eye.
3. The failure is a cliff, and its size is measurable before generating anything: the
   **disoccluded fraction** of R (pixels uncovered by the move and never visible in the
   source). Report it per case; quality is read against it.
4. Renders give amodal masks, exact ownership, per-pose depth and per-part shadows for free —
   exactly what a cut-out lacks — so §4's pairs teach the cases puppets fail on.
5. A puppet is a cheap generator of E1 inputs: pose a part, take the new footprint, compute R
   and the disoccluded fraction, then ask the inpainter to fill it.

### 3.5 Lessons from Live2D textures (learn, don't copy)

A Live2D texture atlas (user's example, 2026-12-01) cuts one character into ~80 pieces: most
of them face (eyes, lids, brows, several mouths, blush) and hair strands; few for the body;
hands drawn **several times in different poses**; the staff a separate piece.

What it does right, and what we take:
1. **Pieces are painted in full, hidden parts included** (whole face under the fringe, neck
   under the chin, sleeve and arm overlapping with margin). The artist solves disocclusion in
   advance. That is the amodal mask of §2; on renders it is free, on real images the detail
   model does it on demand by generating R.
2. **Overlap margins hide seams**: the cuff overlaps the arm. Our dilation of R is the same trick.
3. **Hands are swapped, not bent**: open, pointing and fist are separate drawings. Hand pose
   is a discrete state, too hard to deform. For us the hand that holds is generated, never
   warped.
4. **Granularity follows what moves**: fine where the rig animates (face, hair), coarse
   elsewhere.

What we do not copy:
1. **A fixed rig with parameter ranges.** Live2D moves only within what was drawn (the
   puppet's safe range); new poses, new objects, and holding need new art. We regenerate
   R, so a pose is not limited by the drawing.
2. **Many fixed parts.** Each part is a boundary the detail model would have to respect, and
   80 of them would burden it. The graph keeps one coarse level (instance → limbs, hands,
   garments, held objects); finer parts are created only where an edit lands, and the
   detail model sees the parts inside R, not the whole atlas.

## 4. Training data from 3D assets

Why renders: they give the full graph for free — per-part ID pass, depth, 2D bone projections
including hidden joints, the scene hierarchy as ownership. The same asset placed several times
gives same-kind siblings with distinct names; camera moves give overlaps; rigs re-pose easily.
**Edit pairs are exact**: render, apply one graph op, render again from the same camera;
everything not edited is identical.

| op | how in Blender |
|---|---|
| attach | parent prop to `hand_L` bone (+ pose the arm) |
| re-pose | rotate shoulder / elbow bones |
| in-body | swap a clothing material |
| place | parent an animal to a shoulder / lap |

Pipeline (research, 2026-11-24): Blender **5.2.2 LTS** (user's version; the research looked at
4.2 docs, and MPFB2 was stated for ≥ 4.2 — compatibility with 5.x to be checked in E0),
**Cycles (OptiX) headless** —
EEVEE needs an OpenGL display. Exact IDs from object / material index passes (Cryptomatte is
anti-aliased; alpha-blended hair drops out). Joints: bone head → `world_to_camera_view`,
visibility by `scene.ray_cast` against depth. No ready-made pipeline fits: BlenderProc and
Kubric have no humans; BEDLAM / AGORA / SURREAL are SMPL-based and licence-gated.

Assets (CC0 for anything released): **MPFB2** humans with clothes as separate skinned meshes
(confirm clothing licence), Quaternius animals, Kenney and Poly Haven props. Avoid for
release: SMPL-X / AMASS (non-commercial), Mixamo (reported to bar ML training), Ready Player
Me (CC BY-NC-SA).

Work needed: split clothing into per-part objects/materials, occlusion test for joints,
`occludes` edges from IDs + depth, L/R naming, a diff mask for shadow changes in "unchanged"
regions after re-posing.

## 5. Experiments, in order of risk (kill rules fixed before each runs)

**Order (revised 2026-12-01).** E1 comes first: it needs no renders and not even a full graph,
only a hand-drawn region R and a prompt on the arm-T attach cases that already exist, and it is
the cheapest step that can confirm or kill the thesis. Renders (E0) are needed only for E1b and
E5, so E0 waits on E1's result.

| step | question | pass | stop |
|---|---|---|---|
| **E1 region + zero-shot inpaint** | on real arm-T attach cases: hand-drawn R (§3.4 recipe) and a prompt; klein inpaint fills R | owner is right by construction, so owner is **not** scored. **Within-R score**: no added/shared limb, object held by the named hand, edit happens, no residue at old footprint / joints (§3.4); read against the disoccluded fraction of R | structure wrong inside R in most cases → E1b (then E0) |
| E1-abl. where R comes from | same inpainter, same prompt, same cases; R = §3.4 recipe vs (target's instance mask ∪ object footprint) vs (target's bbox ∪ object footprint) — the object footprint is in all three, so the only difference is the part-level shape (hand/arm + joint discs vs whole person); and vs a **VLM-predicted box** (BrushEdit's add path, its own prompt) — the region prior work actually uses | the recipe beats both on the within-R score (below) | no difference → the part graph adds nothing over an MLLM-picked mask (BrushEdit-style, §7); say so |
| E0 render smoke (only if E1 → E1b) | do IDs, joints (with visibility), graph JSON and one attach pair come out right? | all correct on 1 scene, viewed | IDs or joints wrong → fix before any scale-up |
| E1b-zero (2026-12-02) | does a layout map given as `image_reference` (no training) make the inpainter draw the object in the named hand? | ≥ 24/30 edit-right, ≤ 7/30 within-R (incl. wrong owner) | rules in MODERN_BASE_EVAL.md "E1b-zero"; not helping → E0 + LoRA once |
| E1b map guidance / LoRA | does the image model draw the right structure inside R when given map(G')? rendered pairs, held-out scenes | clearly better than E1 without the map | map ignored → ControlNet branch once; if still equal, the image-side route is closed (the LLM side still stands) |
| E2 copy check (only if E1b trains a LoRA) | does it edit, or copy the source? | edits happen at the rate the pairs demand | copying → change pair design (OminiControl §4.3) |
| E3 real images | 10–20 arm-T cases with hand-made G' | beats the baselines **given the same hand-drawn R** — klein crop-box cropped to R's bbox and pasted back inside R; Qwen plain (it takes no mask) pasted back inside R — on owner + anatomy + identity, blind-judged by the user; against instruction-only klein crop-box / Qwen plain it is reported as an **upper bound** (oracle structure), not a win | synthetic gains vanish on real → renders premise fails, part-graph idea does not |
| E4 coarse editor | LLM writes graph ops for the 70 arm-T instructions | ops correct on most, rules catch the rest; **and** where it moves joints, the new joint positions land within a set distance of a hand-placed reference on a small subset (LLMs are weakest at 2D placement) | — |
| E5 reversibility (later; outside the demo, §3.3) | parse(render(G)) ≈ G on renders; then the full loop | — | — |
| **E5s** search parse (2026-12-13, §3.3a route S) | on 30 E3 renders, does the detail model's own loss rank the true map first among 4 (truth, other arm, arm swung ±40°)? A / C / D | C or D top-1 ≥ 18/30 (binomial p ≤ .05 vs 1/4) | neither C nor D above chance → route S closed, no bridge training on this evidence |

**E1 details fixed before the first E1 image is generated** — written 2026-12-01: `MODERN_BASE_EVAL.md`, "E1 — region + zero-shot inpaint" (30 hold cases, four region arms, pass ≥ 24/30 edit-right with ≤ 7/30 within-R failures; E1b if ≥ 15/30). Original spec (in a dated section of
`MODERN_BASE_EVAL.md`): n (which aimed attach cases); the pass threshold on the within-R score,
compared only with klein crop-box's rate of `anatomy` + added/shared-limb failures (its `wrong_owner`
failures are excluded: E1 cannot make them, and counting them would inflate E1's lead); the identity rule (same as
arm T); the judge — **the user, blind** (my eye missed small face and accessory changes in the
Qwen sitting). Cases are split into **no re-pose** (the hand is already where the object goes;
R = hand + object footprint) and **re-pose** (arm moves; larger R, disocclusion), reported
separately, to locate the §3.4 cliff. In re-pose cases the prompt must say where the arm goes
(R gives the inpainter an empty region with no layout inside it); an arm drawn in the wrong
place, or an extra arm, there is the signal for E1b.

**Pipeline facts** (read from the diffusers 0.43.0 source, 2026-12-01; not run):
`Flux2KleinInpaintPipeline(prompt, image, image_reference, mask_image, strength=0.8,
padding_mask_crop, guidance_scale=8.0, num_inference_steps=50, ...)`; the docstring examples
use `FLUX.2-klein-base-9B`; an `is_distilled` config disables CFG. Fixed in E1's section before
the run: the checkpoint (distilled 4B or base 4B) with its steps and guidance; **`strength=1.0`**
(0.8 keeps 20% of the source structure in R, so the old arm ghosts through — the puppet
residue); `padding_mask_crop` (zooms into R like crop-box; fix or test both). `image_reference`
makes E1b option 2 (map as reference, no training) cheap to try; note its example uses the
reference for appearance, so a map may be copied as colours rather than read as structure.

Numbers for the other "pass" columns are set when each test set exists, before the run. With
hand-made G', E1 and E3 do not test the LLM; only E4 does.

## 6. Risks

1. **The LoRA ignores the map** (OminiControl: FLUX "tends to ignore the condition"; our
   stick-figure test). Mitigation: pairs where ignoring the map costs the loss; no-map
   baseline; ControlNet-style fallback.
2. **Sim-to-real.** No published number found for structure transferring from renders to
   photos for diffusion; LightLab (relighting) found synthetic-only generalizes poorly, real +
   synthetic best. Mitigation: edit a real source image; mix real reconstruction pairs.
3. **Parsing real images** is the hardest part; the demo avoids it.
4. **24 GB for klein-base LoRA with two references** is unverified.
5. **Re-posing** changes shadows in "unchanged" regions of renders (diff mask).
6. **Licences** of assets for any released data.

## 7. Closest prior work (to position against)

OminiControl (map as tokens + LoRA on FLUX), ControlNet, PartEdit (learned token per part,
edits one part), SGEdit (scene graph + masks, per-image fine-tune), LAION-SG / SDXL-SG
(text scene graphs), Spatial CoT (coordinate layouts in Qwen-Image-Edit), MIRAGE
(VLM-planned regions), HOI-Edit / MPIE-Bench (interaction and anatomy evaluation).
**MLLM-planned mask + caption → inpainting** — what a reviewer will say the method "just" is.
Read 2026-12-01 (BrushEdit paper HTML + repo code, via a summarising fetch; others from
abstracts/snippets only):
- **BrushEdit** (arXiv 2412.10316): a VLM (Qwen2-VL default, GPT-4o recommended) picks one of
  add / remove / local / background / global and a target noun. Mask: remove/local/background →
  GroundingDINO + SAM on the noun; **add → a VLM-predicted rectangle** (no detector path; on a
  parse failure it asks the user to draw). Inpainter: BrushNet on SD1.5. Composite: 21×21 blurred
  mask remapped to 0.5·blur + 0.5, so pixels outside the mask are still 50 % generated (not exact
  preservation). Benchmarks PIE-Bench / BrushBench / EditBench; no multi-person, referring,
  body-part or anatomy cases, no failure analysis of the planner.
- Same family: InstructEdit (ChatGPT + Grounded-SAM + DiffEdit-style), LMD (LLM box layout,
  generation), RPG (MLLM regional prompts, generation), GenArtist (MLLM agent calling detectors
  and LaMa / AnyDoor), SmartEdit (MLLM + diffusion trained jointly; SAM only for data),
  Inst-Inpaint (mask-free removal). All are object- or box-level; none model parts, hidden extents
  or attachment.

Where we differ, and what E1-abl. must show: for an **add / attach** edit the object does not
exist yet, so prior work's region is a noun's mask or an LLM-guessed box. Ours is derived from
the part graph (old ∪ new amodal part footprints ∪ joint discs ∪ shadows), and the source is
kept exactly outside R. The claim stands only if that R beats a box- or instance-level region
on attach cases (the bbox ∪ object arm stands for BrushEdit's add path).
**E1 result (2026-12-02):** the E1-abl. comparison with BrushEdit's VLM box is **void**:
Qwen2.5-VL answered in `[x1, y1, x2, y2]`, BrushEdit's parser read `[x, y, w, h]`, so the box
was oversized (MODERN_BASE_EVAL.md, "E1 — failure sort"). The question "does the graph-derived
region beat a box-level region on attach cases" is still open. What the part-level region did
show is preservation: 0 `identity` failures vs 9 (instance) and 15 (box) — descriptive, and
partly by construction since those arms regenerate the whole person. Not found:
editing through a part graph with attachment edges, or rendered multi-person hand–object edit
pairs with per-part labels.

## 8. Immediate next step

**26 December 2026.** On 60 development photos, hiding the old arm for steps 1–5 and using the LoRA for steps 1–10
together raised the registered right count from 7 to 36 and clean edits from 6 to 18. Use this setting (B) for new photos
and the posed 3D hand comparison. No further timing variants. [The same 16 grasps failed in both settings](runs/combo_test/grips.jpg).
The hand test still needs a registered grip rule. See MODERN_BASE_EVAL “Combined step test result”.

**27 December 2026.** Hand map test: with setting B, a map with the object in front of the hand (G2) gives good hands in 10 of 16
large-object photos, today's blob in 0, the posed 3D hand also in 10. G2 goes on to new photos. The training renders are to be
checked for wrong hands and twisted wrists. See MODERN_BASE_EVAL “Hand map test: result”.
- **Later (the user):** multi-target editing, after editing one target is finished.
- **Open (the user):** does the graph matter? On photos every spec was made by hand so far. See MODERN_BASE_EVAL “Does the graph matter”.

**E4j built (2026-12-08):** scenes, harness and the rule are in (MODERN_BASE_EVAL.md "E4j").
The rule changed before any data. The first plan's "after" poses were the generator's 5 canonical
poses, and a keyword table lands within 0.05 arm lengths of those (CPU check), so no model could
beat it. The 40 scenes are mixed instead: 10 canonical as a parity check, plus 30 whose goal comes
from the scene (hip, head, other shoulder, a neighbour's shoulder, point at a person or prop,
arm out to the side). All joints are in the target's body frame. The baseline gets 0/30 on the
non-canonical scenes. **Sonnet passes (27/30), so E4j passes**; DeepSeek (17/30; 7 empty API replies) and Qwen3.8-27B
(11/30; fails pointing and reaching) are partial; Qwen2.5-VL-7B fails (0/30, copies the format
example). **Revision r1 (IK format) for the 27B: not enough** (13/30 reasoning off, 11/30 reasoning on; 15
reasoning-on answers hit the 8192-token cap). By the rule the demo uses an API model (Sonnet) for the joint-editing
step. Post-hoc caveat: "p3's shoulder" is ambiguous and the 27B chose the far one 4/5; crediting reach gives exactly 18/30.
E4j itself is closed: passed on Sonnet.

**E3 moves to renders, the full pipeline (2026-12-08, the user; rule in MODERN_BASE_EVAL.md "E3r").**
Held-out E1b hold scenes (pack + HDRI, rendered by the user). Sonnet plans the edit from the graph and a
natural instruction that names the person by position only. `bench/e3_map.py` turns the plan into R and the
layout map in the scene's 3D. E1b-zero draws the edit. The comparison is the oracle plan and the
instruction-only klein and Qwen, in one blind sitting of 130 panels.
Code: `bench/e3_gen.py`, `bench/e3_map.py`, `bench/e3_editor.py`. Next: the user generates the scenes and
runs the builder check.

**E3r result (2026-12-09; MODERN_BASE_EVAL.md "E3r — result").** By the rule, **the image side is the
bottleneck on renders**: the oracle plan through E1b-zero is edit-right on 7/30, the same as the Sonnet plan
(7/30). The cause is that E1b-zero pastes the map (35 of 60 P and O panels). The plan side holds: Sonnet chose
the right person, arm and object in 30/30, and P = O. The plain editors miss the target (klein 13/30, qwen
11/30; wrong owner or wrong hand in about 16 of 30 each). The secondary arm PL (the same plan, drawn with the
E1b LoRA) is edit-right on 21/30 and beats P 15 to 1. It is in-domain for the LoRA, so it does not reopen the
photo KILL. It has the most edit-right panels and beats P and qwen by the rule, but not klein (p = 0.096). The user
re-checked two panels after unblinding and agrees they are misreads. Corrected, PL beats klein too
(13 / 3, p = 0.021), which gives the pre-registered label: **PL passes only with the in-domain LoRA, not
the headline result.** Still open: whether the LoRA route should be reopened for photos by another means
(more photo-like props or data).

**Next: E3r amendment 3 (2026-12-09).** Arm OL = oracle map + the same LoRA, judged against PL in a
second sitting (70 panels). It measures what Sonnet's plan costs under the LoRA. Rule and commands in
MODERN_BASE_EVAL.md "E3r amendment 3".

**E3r amendment 3 result (2026-12-09).** **The plan costs little under the LoRA.** The oracle map plus the
LoRA (OL) is edit-right on 27/30 and the Sonnet map plus the LoRA (PL) on 25/30; OL does not beat PL (4 / 2,
p = 0.69). With three misreads the user confirmed after unblinding, PL is 28 and OL 27 (1 / 2). On renders, the Sonnet plan and the builder are not the bottleneck; the image model is. Against the
plain editors, the within-sitting evidence is still only PL vs klein in sitting 1 (p = 0.096 as scored, 0.021
with the unblinded corrections). This is in-domain for
the LoRA and does not reopen the photo KILL. So the open question is the one already named: how to get the
LoRA's effect on photos.

**E3g result (2026-12-10; MODERN_BASE_EVAL.md "E3g — result").** Giving Sonnet the full part graph
(parts, garments, part_of / attached_to / occludes edges, 18 joints with 2D position and visibility)
instead of the joints JSON **fails the pre-registered rule**: person 28/30 (bar 29). Arm and object are 30/30,
and the median wrist error is unchanged (0.303 vs 0.301 L). Both misses are "on the right" / "second from the right" picks: e3_004 a full
reversal, e3_005 off by one; neither phrase is ambiguous in the render. The cause is not settled. Hypotheses:
- the graph prompt has no per-person `image_x`, so order must be read from joint pixels in a 9–20k character
  prompt;
- the prompt's length;
- a confusion between image x and body x.

The joints prompt stays. On this set the graph can only fail to help. A test where it could help needs harder
cases (occlusion, occupied hand, sleeve), and keeping `image_x` there is worth trying as its own arm.

**E3q result (2026-12-11; MODERN_BASE_EVAL.md "E3q — result"): inconclusive.**
- Cutting the direct source ↔ map path (Q) lowered paint from 19 to 15/30: b=4, c=0, p=0.125, below the bar.
  The four cases are F's image minus a small paint patch.
- Isolating every reference (Q2) broke the edit (edit-right 0 vs 7/30), and its paint rose to 29/30. Q2 also cuts
  the references off from text and output, so it says nothing about the block.
- No PASS and no KILL. Whether to continue the line (for example a larger-n Q run, or a Q2 variant that keeps the
  text) is the user's decision, with a kill criterion written first.

**E3q line closed (2026-12-11).** E3q2 = KILL (mask variants), E3q-n = PASS (Q lowers paint on 60 new cases,
b=8 c=0 p=.0078; see MODERN_BASE_EVAL "E3q-n — result"). Pre-registered reading: the direct source ↔ map path
carries a small share of the paint. No more mask variants (this also closes the one-direction split). Whether
to use the Q cut anywhere is the user's call; any new arm needs an explicit override and a new kill criterion.

**E3t done 2026-12-12: A PASS, B PASS (thin margins; MODERN_BASE_EVAL "E3t — result"). Line closed.** Was: The user asked for a text-access test after the post hoc paint-shape
note (MODERN_BASE_EVAL "E3q2 — paint shape"). Rule in MODERN_BASE_EVAL "E3t":
- On the 60 new cases: QT vs Q2 (held-out replication, primary), then F vs N (refs cannot read the text, all
  else open), read only if the replication passes.
- Automatic measure: blue layout share. A failed replication ends the line. Whatever the result, it is the
  last text-access test.
- The user renders Q2, QT and N (commands in the section); Claude views every crop before recording numbers.

**E1r: KILL (scored 2026-12-15).** Arm E (C trained with a frozen render-look adapter, dropped at test) ties C: edit-right 20/30 each, within-R 10/30 each, clean 7 vs 5 (sign p .36). Its map colour is 4/30, under the base's 8/30, but objects still render flat or thin. The render-look route is closed. The only image-side route left is route 3, real targets with sources built in reverse, and it needs its own pre-registration (MODERN_BASE_EVAL "E1r — result").

### Draft level: hand over at construction, not at gesture (user + Claude, 2026-12-16)

**Diagnosis.**
- *Your SVG test:* an LLM writing SVG drafted thumbnails, gesture and construction well (steps 1–3), and produced garbage at rough sketch and line art (step 4). LLMs plan structure well and cannot draw.
- *Our maps are at the gesture level:* a stroke for an arm, a dot for a hand, a blob for the object. The detail model is asked to jump from gesture straight to the final render.
- *The detail model traces what it is given:*
  - E1m: outline maps were copied as thin lines.
  - E1r/E1d: thin arms, ukulele-sized guitars, objects the exact shape of the blob.
  - E1b trained on maps that are the target's exact silhouette, so the C LoRA learned "map shape = final shape".
- *Review:* drafts are what a model can review, not finished images. Busy final images hide errors from VLMs and from Claude's own blind pass (the user changed 17 of 90 verdicts, mostly to `degraded`/`anatomy`).
- *A good draft looks like the storyboard the user shared (2026-12-16):*
  - a pencil sketch with the pose, the hands' action and the object's size and shape readable at a glance;
  - per-panel notes ("the small finger pushes the piston");
  - no colour, no texture.

**Plan, in order (each step pre-registered before it runs):**
1. **Failure causes (E1x).** Classify every reviewed non-clean output of E1d and E1r by cause, with categories fixed before looking. CPU only; Claude first, then the user's review. This says how much of the failure is the map's fault and how much the model's.
2. **Better-shaped maps, same format (replaces E1q's hand redraw and checker loop).**
   - Claude draws the 30 maps with code, as construction drafts in C's filled-map format: tapered upper arm and forearm at real width, a hand shape with fingers gripping, the object silhouette at real size, and `old` covering every arm that moves.
   - Zero-shot C and the base, compared with the stick maps.
   - This answers "does a better map fix the degraded results?" The format stays filled because the base traces lines (E1m).
   - Because Claude drafts them with a fixed tool, this is also a first test of "can an LLM/VLM make the draft".
3. **Train the detail model to read drafts, not trace them.**
   - Render E1b-style data where the map is deliberately coarser than the target: capsules and ellipsoids from the 3D skeleton, or storyboard-like line sketches from Blender Freestyle.
   - The model then has to flesh out the volume instead of copying the silhouette.
4. **The LLM drafting interface.**
   - The LLM outputs construction parameters: keypoints, limb widths, a hand type and orientation, an object type with real size, and a note.
   - Fixed code renders the draft. A VLM reviews the draft over the source (a simple picture), not the final image.
5. **Route 3** (real targets) follows, if steps 1–2 say the model, not the map, is the limit.

**Status after E1y (2026-12-16): step 2 is done, reading KILL.**
- Construction maps fixed the missing objects and most of the map paint.
- Clean stays at 1–3/30 in every arm, and kept old arms rose (anatomy: Cy 11 vs Cs 6).
- So the map is not the limit; the model is (the look, and old arms). Step 3 is next.
- **E1z dropped (the user, 2026-12-16)** before any figure map was drawn: its clean-based rule could hardly pass at clean 1–3/30, and joint placement is not the dominant failure.
- **E1b attention run done (2026-12-17, MODERN_BASE_EVAL "E1y-attn — E1b").** With the map present, R reads the source under grey more than with no map (E1b 1.74 → 2.04 per area), and nothing shifts to the source outside R. In the 3 near-copy cases, the old-arm cells' lean on the source beneath them appears or grows when the map is added. That is consistent with the copy hypothesis, but n = 3 vs 2, and the base and E1r models show the same gap where no copy was measured.
- **E1k pre-registered (2026-12-17, MODERN_BASE_EVAL "E1k").** Inference test of the copy hypothesis: cut the old arm's source tokens off from every other token (Xo) against an open control (O), with all of R cut (XR) as a secondary. KILL drops the copy hypothesis; step 3 then teaches removal without hiding the source.
- **E1k scored KILL (2026-12-18).** Isolating the old arm's source cells does not remove kept arms (b=4, c=2, p=.344; weak: the unreviewed first pass reads SUPPORTED, b=5, c=0). Hiding all of R does (10 → 4 kept), but identity, residue and map colour fail their guards. Inference-time masking is dropped; step 3 (teach removal in the data) is next.
- **[Render comparison completed](runs/e1/attn/render_results.md) (2026-12-23, descriptive).** E1b increased local source attention under grey by +0.028938 on four scenes. The planned reading is UNCLEAR. All three LoRAs reduced image error on vacated arm regions compared with OB. Keep the mask checks and fresh-photo baseline before the training decision in `map_design.md`.
6. **The bridge flow stays parked.** It doesn't beat conditioning for creating new content inside R, and our pipeline is already a "bridge" outside R. Its only remaining value is reversibility (parsing), which a VLM plus segmentation may cover more cheaply.

**E1q (pre-registered 2026-12-15, MODERN_BASE_EVAL "E1q"; superseded 2026-12-16 by the draft-level plan above: the hand redraw and the checker loop are dropped, and Claude draws the maps):** Inference only.
- The 30 maps are redrawn to a written standard: arm silhouettes, real-size objects, and `old` covering whole moving arms.
- The C LoRA runs with a VLM check-and-redraw loop (≤ 8 images per case; the checker is gated on the 120 already-judged outputs).
- Arms C0 / Aq / Cq / Cv, 120 panels. PASS 24/7 on Cv. Both factors (maps, loop) are tested separately.
- If E1q PASSes, route 3 is deferred for hold edits. If it reads SUPPORTED, the supported factor goes into route 3's test arms. If KILL, route 3 goes ahead as below.

### Route 3 — real targets, sources built in reverse (written 2026-12-15; frozen as a pre-registration only after E1q is read)

**Why.** Every image-side failure since E1b points the same way:
- the LoRA learns the render look of its targets (thin or flat arms, plate-flat objects), and
- neither gating (E1d) nor a dropped look adapter (E1r) separates that look from the edit.

The fix that stays is to make the targets real images, so the look the model learns is the look we want.

**Construction (data source a, first choice): reverse editing.**
1. **Targets:** real photos in which a person holds an object in the hand.
   - Start from COCO and Open Images. Their instance masks give the object for free, and COCO's keypoints give the wrists.
   - Keep a photo when the held object is within 0.5 H of a wrist, and it is one of: umbrella, cup, wine glass, bottle, book, sports ball, cell phone, kite/flag-like, teddy bear, frisbee, handbag, …
   - Person ≥ 15% of the image height. At most 2 per image. Never any E1 test image.
2. **Masks on the target:**
   - `obj` = the instance mask.
   - `new` = the holding arm and hand. Use a human parser (e.g. Sapiens or SCHP) restricted to the arm whose wrist is nearest the object.
3. **Source:** an editor removes the object and puts that arm at rest (hanging at the side, or the hand empty on the lap). Candidates, picked by the data gate:
   - klein inpaint over R with "the arm hangs relaxed at the side, hand empty";
   - an object-removal model followed by the same inpaint.

   The editor's artifacts land in the source, never in the target. This is the point of building in reverse.
4. **Labels:**
   - `old` = the rest arm in the source, parsed by the same human parser.
   - R = (`obj` ∪ `new` ∪ `old`), dilated as in §3.4.
   - Map = `layout_map` from those layers.
5. **Map gap:** test maps are hand-drawn and training maps are clean segmentations. Two mitigations, both part of the recipe:
   - test maps are drawn to the E1q standard (silhouettes, real size), which is close to a segmentation;
   - training maps get a random degradation 50% of the time: dilate or erode 1–3% of the diagonal, round the hand to a blob, and replace the arm with a stroke of its own width.
6. **Domains:** these are photos only. Paintings and anime (12 of the 30 test cases) are out of domain. They are reported per domain. If photos pass and the others fail, a stylised-target set (e.g. WikiArt figures with held objects) is a separate step.

**Data source b (fallback if a's data gate fails): video frame pairs** (VINCIE, arXiv 2506.10941; UniReal, arXiv 2412.07774).
- Pick pairs of frames where a person goes from not holding to holding (pick-up or raise actions), from a static camera, with background SSIM ≥ 0.9 outside R after alignment.
- Gains: natural pose changes with no editor.
- Costs: camera and light drift, motion blur, few clean pairs, and licence checks for each dataset.

**Gates and size.**
- **Stage 0, the data gate:**
  1. Build 50 pairs.
  2. The user views them as source | map | target.
  3. A pair passes when the source has no object, no leftover hand on the object, no extra arm, and a plausible rest arm.
  4. Need ≥ 40/50. Otherwise fix the construction, or switch to source b. Nothing is trained on a failed gate.
- **Size:** 3,000 pairs (E1b used 2,000 renders), plus 50 held-out validation pairs from disjoint images.
- **Training:** C's recipe unchanged (klein-base-4B, LoRA rank 16, refs = [source, map], ×3 loss weight in R, 3,000 steps, final checkpoint only). About 26 h.
- **Sanity:** as E1b: 8 validation pairs, map colours or unchanged R in ≥ 4/8 → a bug to fix.

**Test (to freeze after E1q).** One blind sitting on the 30 E1 cases with the E1q-standard maps.
- Arms: R3 (the new LoRA), C, and the E1q arm that was supported, if any. R3 also gets the E1q loop if the loop was supported.
- PASS: R3 has edit-right ≥ 24/30 and within-R ≤ 7/30.
- SUPPORTED: R3 beats C on `clean` (b − c ≥ 4, p ≤ .05) with within-R ≤ C + 3.
- Paint guard against C0's map colour.
- **KILL:** hold edits with a 4B klein LoRA are closed. The next question is a zero-shot evaluation of a larger open editor on the same 30 cases (Qwen-Image-Edit or BAGEL; Step1X-Edit as an alternative), pre-registered separately.

**Cost.**
- Data: about 3,000 edits plus parsing, ≈ 100 GPU-h at 2 min per edit (that can be halved by editing at 512 px).
- Training: 26 h.
- Plus one sitting.

**Open choices for the user:** which human parser and which object-removal model are on disk, and whether the remaining domains (paintings, anime) are worth a stylised-target set.

**E1d: KILL (scored 2026-12-13).** D ≈ C on every column, and D edit-right 20/30 (22 first pass) < 24. The paint is gone (map colour 2/30 vs base 8/30), but the objects render flat or thin (clean 3/30 vs base 12/30; first pass 11 vs 16). The map/inpaint-LoRA line ends here. A domain-adapter LoRA for the render look is pre-registered as **E1r** (2026-12-13, MODERN_BASE_EVAL "E1r"): a stage-1 adapter on the render targets as text-to-image, then C's run with it frozen; the adapter is dropped at test. E5s is unaffected. Pre-registered 2026-12-12 (user request; reopens the image side for one run): E1b's LoRA, gated to the
map tokens and trained with the map isolated (`mapiso`), against E1b's C on `clean` (C's failure was the render
look). One ~25 h training run on the user's GPU after a smoke (peak memory, s/step); then a 90-panel blind sitting
A / C / D. Rule and commands in MODERN_BASE_EVAL "E1d".

**E3o done 2026-12-12: PASS (MX); SX leaks the grey halo instead (post hoc). Line closed; MODERN_BASE_EVAL "E3o — result".** Was: **E3o pre-registered 2026-12-12 (user request; reopens the closed mask line for two arms only).** SX: the source
cannot read the output; MX: the map cannot read the output; everything else open, 60 cases_n, vs F. Which
single read carries QT's paint rise? Automatic blue mass, rises only; neither rises = KILL. Whatever the result,
the line ends. The user renders SX and MX (commands in MODERN_BASE_EVAL "E3o").

**Next (2026-12-08, the user's plan, to be built in a new session): E4j — can an LLM / VLM move
joints and bones?** Test it on renders, not real images: the skeleton comes from the renderer
(standing in for the reversed detail flow + attribution graph), so no pose estimator is used.
- Data: add a joint dump to `bench/e1b_gen.py` (every person's shoulder / elbow / wrist / hand,
  3D and projected 2D, before and after, bone lengths, camera); render ~40 held-out scenes
  (the bpy wheel works in the cloud container).
- Input: graph with source joints + a natural instruction (no target pose); VLM variant also
  gets the render. Output: new joint positions / bone directions for the arm it moves; a fixed
  step keeps bone lengths.
- Score (automatic, vs the rendered "after" joints): wrist error / arm length, elbow angle,
  right vs wrong arm. **Must beat a canonical-pose baseline** (the generator's 5 poses + jitter:
  instruction keyword → canonical direction), not only a threshold. Rule to be written before
  any answer. Models as E4: Sonnet, DeepSeek, Qwen3.8-27B, Qwen2.5-VL-7B.
- Replaces the click-based `--placement` subset of E4 (real images, VLM wrist pixel), which is
  dropped.

**Updated 2026-12-05 after E1b trained: KILL.** The map-conditioned LoRA did not beat
E1b-zero (within-R b = 7 vs c = 3, p = 0.172; MODERN_BASE_EVAL.md "E1b trained — result"):
it stopped the map being pasted but drew objects in the render look. By the rule, the image
side is closed and the demo's image model is the zero-shot pipeline (E1b-zero: recipe R +
layout map, distilled klein-4B). Remaining tests are on the graph / LLM side. Proposed (awaiting the user): **E4** (the LLM
writes the graph ops and plans R for the arm-T instructions), then E3 on real images with
E1b-zero as the renderer.

**Updated 2026-12-02 after E1 and E1b-zero** (MODERN_BASE_EVAL.md): a right region alone gets
11/30; adding a zero-shot layout map gets 18/30 (b = 10 vs c = 3, p = 0.046), with missing and
unheld objects mostly gone. What is left is mostly the map being copied as paint (7 of the 12
failures inside R; colours visible in 11/30), and a few real drawing failures (about 5/30). That is what a map-conditioned LoRA trained on rendered pairs should
fix, so **E0 (render smoke) is next**, then E1b trained on the same 30 cases with the same
sitting design. Kill rule for the trained step (to be written into its pre-registration): if the
trained map does not beat E1b-zero on within-R failures (b − c ≥ 4, p ≤ 0.05), the image-side
route is closed and the demo is the zero-shot pipeline.

(Superseded plan, kept for the record:)


E1 (revised 2026-12-01; E0 moved behind it):
1. Check `Flux2KleinInpaintPipeline` runs on one case in the venv to be used (exists in diffusers
   0.43.0, source read; arguments above).
2. Read BrushEdit (and similar MLLM-mask-then-inpaint work) for §7 and for the E1-abl. baseline.
3. Write E1's dated section in `MODERN_BASE_EVAL.md`: case list (no re-pose / re-pose), how R
   is drawn by the §3.4 recipe, the instance-mask and bbox ablation regions, prompts, pass and
   stop numbers, the user as blind judge.
4. Then run (the user), build blind panels, judge.

E0 (Blender 5.2 + MPFB2, one scene, IDs / depth / joints / graph JSON, one attach pair) is
built only if E1 sends us to E1b.

# Research checklist

One line per test: status, result, where the rule and the result are written. Rules are fixed
before each run (MODERN_BASE_EVAL.md); this file only tracks them. Update it whenever a test
is pre-registered, run, judged or voided.

Status: `[x]` done · `[~]` done, result voided or partial · `[ ]` open · `[-]` not run (by rule)

## Established before the two-stage plan (MODERN_BASE_EVAL.md, earlier sections)
- [x] Aiming: Sa2VA finds the referent 137/151 (RefEdit-Bench), 64/70 (arm T). Solved by segment-then-paste.
- [x] Arm T, klein crop-box (user-judged): attach 29/45 edit-right; attach vs control 8 vs 0 → attachment is the residual.
- [x] Arm T, Qwen-Image-Edit plain (Claude-judged, user-checked): 22/45; fails mostly on identity.
- [x] Region rules (paste, crop-box, attribution, erase-then-redraw) cannot fix attachment.
- [x] Stick-figure / pose reference zero-shot: 0/8 vs 0/8 (structure given zero-shot is ignored).
- [x] Hand-visibility test: not supported (9/15 vs 9/15).
- [-] Drag (DragDiffusion): skipped, would not run.

## Two-stage part-graph plan (NEXT_STAGE.md)
- [x] **E1** region + zero-shot inpaint, 30 hold cases (2026-12-02): **inconclusive** — recipe
      11/30 edit-right, 13/30 within-R. Recipe region: 0 identity failures (vs 9 inst, 15 bbox).
- [~] **E1-abl.** recipe vs inst / bbox: inconclusive. **vs VLM box: VOID** (Qwen2.5-VL
      answered x1,y1,x2,y2; BrushEdit parser reads x,y,w,h → oversized boxes).
- [-] **E1g** grey reference: not run — only 5 of 19 failures were repaints (rule: ≥ 8).
- [x] **E1b-zero** layout map via `image_reference` (2026-12-02): **helps, not a pass** —
      18/30 edit-right, 12/30 within-R, b = 10 vs c = 3 (p = 0.046). 7 of the 12 failures are
      the map copied as paint. → E0 + LoRA.
- [x] **E0** render smoke (2026-12-02): `bench/e0_render.py` + `bench/e0_check.py`. MPFB2 works
      on Blender 5.2.2; user's run (`runs/e0`) passes all checks. Viewing found the pole beside
      the fist, not in it (the `hold` check only tests contact) → fixed (hand rolled, pole along
      the knuckle line) + new `grip` check; pair check split into geometry (100% in R) and
      shading (cast shadows outside R, ~900 px → R must include shadows). Re-rendered by the
      user with the fix: **all 13 checks pass, viewed — E0 PASSES.** No depth image;
      synthetic clothes.
- [x] **Dataset generator** `bench/e1b_gen.py` (2026-12-02): random scenes (2–4 people, 9
      objects, 5 poses, 30% no-repose, random camera / light) → source, map, target, R, prompt,
      checks. Tested with the bpy wheel: 7/8 pass (failure: target hand hidden).
- [x] **E1b trained pre-registered** (MODERN_BASE_EVAL.md "E1b trained"): 2,000 pairs, base-4B
      LoRA r16, 3,000 steps, final checkpoint; 3 arms (E1b-zero / base no LoRA / base + LoRA),
      90 panels. Kill: C does not beat E1b-zero → image side closed.
- [x] **Assets decision**: **v2** = MPFB makehuman_system_assets + 13 Poly Haven HDRIs
      (`/data/scene`); generator supports it (`--assets pack --hdri-dir`); pack path untested
      here (site blocked) — the first 50 real samples are the test.
- [x] v2 gate: after three generator fixes (`b` palm grips, `c` no penetration, `d` shared
      tolerance), **v2d gate 42/50 = 84% — passed** (viewed: sheet + 12 hands). Balls mostly
      held from above; mugs ~4% of the data.
- [x] Training set generated (2026-12-04): **2,042 / 2,400 pass** (mugs 108 ≈ 5%, others 220–271;
      repose 1,424 / 618). Validation set (60 scenes, `--start 100000`): pending.
- [x] LoRA trainer `bench/e1b_train.py` (cache / train / sample) + test arms B, C and the 90-panel
      sitting in `bench/e1_inpaint.py`; CPU-checked on a tiny transformer, not run on the real model.
- [x] klein-base-4B in cache; settings smoke for arms B / C passed (28 steps, g 4.0), frozen.
- [x] Trainer smoke (real model): end to end; peak 12.7 GB at 1024²; ~30 s/step → ~25 h for 3,000.
- [x] Trained 3,000 steps (25 h); validation sanity check **passed**: map colours 0/8, R unchanged 0/8.
- [x] **E1b trained** blind sitting (2026-12-05; Claude tagged, user checked 8/90): **KILL** —
      C (base + LoRA) 22/30 edit-right, 8/30 within-R vs A (E1b-zero) 18/30, 12/30; b = 7 vs c = 3,
      p = 0.172. B (base, no LoRA) 6/30, 24/30. Map colour A 9, B 20, C 3. C's objects mostly
      render-look (`degraded` 18/22; clean A 13 vs C 4): the error moved from map-pasting to render look.
      Image side closed; demo = E1b-zero + the graph / LLM side.
- [x] **Arm-fit tagging** of arm A (2026-12-07; Claude, user checked 7/30): fit problems **8 of 24**
      judgeable (join 4, size 4, pose 3), 6 na → ≥ 6 → E1w pre-registered.
- [x] **E1w** generate wide (person ∪ R, same map), keep narrow (R) (2026-12-08; Claude tagged,
      user checked 5/60): **drop** — arm fits W 15 vs A 16 (b = 1, c = 2, p = 0.875), within-R
      15 vs 15; 21/30 pairs near-identical. Next: map encoding.
- [x] **E1m** map encoding (2026-12-08): **closed** — outline map 7/30 edit-right, 23/30 within-R;
      grey ref + map 8/30, 22/30; vs E1b-zero 17/30, 13/30 (b = 1 vs c = 11 / 10). Outlines get
      traced as lines; greying the reference makes map paste worse. Demo keeps E1b-zero.
- [-] **E2** copy check: not run — the LoRA is not used (E1b trained killed).
- [x] **E3r** (replaces E3 on real images, the user 2026-12-08): full pipeline on renders. Sonnet plan →
      builder R + map → E1b-zero, vs oracle plan, klein plain, Qwen plain; 130-panel blind sitting.
      Built and cloud-smoked (builder IoU 1.0 on all 3 smoke scenes); rule in MODERN_BASE_EVAL "E3r".
      Waiting on: scenes (user's machine), builder check, Sonnet answers, GPU runs.
      Sonnet plans 30/30 right person/arm/object (2026-12-08); early stop passed. Amendment 2
      (2026-12-09): arm PL = P's map + E1b LoRA (arm C settings), secondary PL vs P; sitting 160 panels.
      **Result (2026-12-09):** O 7/30 → image side is the bottleneck (E1b-zero pastes the map on renders,
      residue 35/60 on P+O). P = O = 7/30 (no plan cost visible through E1b-zero). klein 13, qwen 11. Secondary: **PL (LoRA) 21/30,
      beats P 15 vs 1 (p = 0.0005)**; beats qwen (p = 0.013), not klein (p = 0.096). In-domain caveat. Two PL panels
      (0151, 0061) misread; the user agreed after unblinding. Corrected, PL also beats klein (p = 0.021):
      **PL passes only with the in-domain LoRA** (unblinded correction; the ledger as scored says p = 0.096).
- [x] **E3r amendment 3** (2026-12-09): arm OL = oracle map + LoRA, sitting 2 (OL + PL re-shown + 10 truth,
      70 panels). **Result: the plan costs little under the LoRA.** OL 27/30, PL 25/30, OL vs PL 4 / 2 (p = 0.69);
      truth 8/10. Note: re-rating unstable (PL 21 → 25; 6 PL calls changed, mostly across the degraded line).
      Three rater inconsistencies (e3_012, e3_029, e3_039), confirmed by the user after unblinding:
      corrected PL 28 / OL 27 (1 / 2), truth 9/10, same reading. OL vs klein 14/0, vs qwen
      17/1 (across sittings, not ruled; inflated by the re-rate). OL log checked: settings = PL's, LoRA sha fa7c9bcb0ac5, map O, script 93de9dd.
- [x] **E3g** (2026-12-10, the user): full renderer part graph instead of joints as Sonnet's planner input,
      same 30 E3r cases, rule in MODERN_BASE_EVAL "E3g". **FAIL: person 28/30 (bar 29)**, arm side and object 30
      (side on the wrong person in 2), median wrist 0.303 L (joints 0.301). Both misses (e3_004 reversal, e3_005
      off-by-one) are left/right ordering picks; phrases unambiguous in the renders. Cause open (hypothesis: no
      `image_x` in the graph prompt, or prompt length, or image-x vs body-x confusion). Images clause not triggered (2/30 changed, no wrist move > 0.5 L). Joints prompt
      stays. This set can only show "does not hurt"; a harder set is the real test.
- [x] **E3q** (2026-12-11, the user): cut source ↔ map attention inside zero-shot Klein (arms F open / Q cut /
      Q2 refs isolated, oracle map, arm O's settings). Rule and result in MODERN_BASE_EVAL "E3q".
      **INCONCLUSIVE:**
      - Q no drop: paint 15 vs F 19, b=4 c=0 p=0.125. Same images minus small patches, below the bar.
      - Q2 broken: edit-right 0 vs 7, b=7 c=0. Its paint rose to 29/30.
      Truth 8/10. The user changed 11/100 first-pass calls (no paint call). Not killed; any follow-up is the
      user's call and needs its own kill criterion.
- [x] **E3q2** (2026-12-11, the user; rule written before any image) — **KILL (mask variants)**: QT more paint
      (27/30 vs F 19/30, b=1 c=9 p=.022), QE broken (edit-right 0/30 vs F 7/30, p=.016; paint 30/30). Truth 9/10;
      user changed 8/100 first-pass calls. Cutting the references' reads of the output raises paint; the outside
      cut, not the circled block, broke Q2. Result in MODERN_BASE_EVAL "E3q2 — result".: sitting 4 = F re-judged, QT (Q2 with the
      text kept: `isotext`), QE (source / map queries cannot read text or output: `refs`). Per arm vs F: broken >
      less paint > more paint > no change; PASS if either is less paint. Sitting 4 is the last mask variant
      whatever the label. Rule and commands in MODERN_BASE_EVAL "E3q2 / E3q-n". Code self-tested (CPU).
- [x] **E3q-n** (2026-12-11): **PASS** — Q vs F on 60 new cases, ruled on the new pairs alone: paint 30/60 vs
      38/60 (b=8 c=0 p=.0078); Q not broken (edit-right 21 vs 12; no_object+degraded 5 vs 3). Truth 10/10; user
      changed 35/130 panels, no paint call; the unchecked first pass gives the same reading. With E3q2 = KILL: a
      small direct-path effect, no more mask variants; using the cut is the user's call. Result in MODERN_BASE_EVAL
      "E3q-n — result".
- [x] **E3t** (user override; scored 2026-12-12): **A PASS, B PASS** — on 60 new cases, QT vs Q2 blue layout
      share b=20 c=6 p=.0094 (replication); F vs N (`notext`) b=16 c=5 p=.027. Thin margins (B fails with one
      flip). Crops of all 60 viewed: direction agrees, metric noisy both ways; N much closer to Q2 than to F (60/60). Direct text
      reads by the references decide whether map paint is a layout copy. Last text-access test. Result in
      MODERN_BASE_EVAL "E3t — result".
- [x] **E3o** (user request; scored 2026-12-12): **PASS (MX)** — map cannot read the output: blue paint vs F
      b=23 c=6 p=.0023; SX (source cannot read the output) no detected blue rise (10/6). QT control 22/3. Crops
      viewed: SX instead paints the map's grey halo (post hoc grey measure b=28 c=3; truth below F, 4/20). So the
      rule's "source's does not" is wrong for grey: the two halves of QT's output cut leak different map parts.
      Line ends. Result in MODERN_BASE_EVAL "E3o — result".
- [x] **E1d — KILL** (scored 2026-12-13: D ≈ C on every column; D edit-right 20/30 (22 on the first-pass ledger) < 24; D vs C on clean p=.875 (b=c=3 first pass); map colour A 8 → C/D 2; clean A 12 → C/D 3–4 (first pass 16 → 11); MODERN_BASE_EVAL "E1d — result"). Was: arm D = E1b's LoRA gated to the
      map tokens + `mapiso` mask (map reads only the map), trained and tested that way (EasyControl recipe).
      Blind sitting A / C / D on the 30 real cases. PASS = E1b's bar; SUPPORTED = D beats C on `clean` with
      within-R ≤ C + 3; paint guard (D's map colour ≥ A's) = KILL; else KILL. Rule in MODERN_BASE_EVAL "E1d".
- [ ] ~~**E1q**~~ (superseded 2026-12-16 by E1x → E1y; pre-registered 2026-12-15; inference only; awaiting the user's redraw of 30 layer files to the
      map standard, then code): maps redrawn to a written standard (arm silhouettes, real-size objects, `old` =
      whole moving arms) + a VLM check-and-redraw loop on the C LoRA (≤ 8 images/case; checker gated on 120
      judged outputs). Sitting C0 / Aq / Cq / Cv, 120 panels. PASS = Cv 24/7; SUPPORTED per factor (Cq vs C0,
      Cv vs Cq, ok, b−c ≥ 4); else KILL → route 3. MODERN_BASE_EVAL "E1q".
- [x] **E1x** (2026-12-16; failure causes of the 91 non-clean outputs; user-reviewed 2026-12-16): map-side 71/91 (78%) — M1 30, F 26, M2 15; model-side 20 (P 16, K 2, I 2). Base fails by paint, trained arms by tracing. Reading: E1y before training; F 29% ≥ 25% supports coarser-map training. MODERN_BASE_EVAL "E1x".
- [x] **E1y** (scored 2026-12-16, user-reviewed ledger): **KILL**. Cy 17/30 edit-right, 13 within-R, clean 2 vs Cs 1 (b=2, c=1, p=.50); map colour Cy 2 vs Cs 7 (paint guard not hit). First pass also KILL. Cy's new failure: anatomy 11 vs Cs 6, the old arm restored from the source tokens. Next per rule: step 3 (draft-reading training), then route 3. MODERN_BASE_EVAL "E1y — result".
- [ ] ~~**E1z**~~ (dropped 2026-12-16 by the user before any figure map: clean-based rule unreachable at clean 1–3/30; joints not the dominant failure). MODERN_BASE_EVAL "E1z — dropped".
- [x] **E1k** (pre-registered 2026-12-17): isolate the old arm's source tokens (Xo) vs open (O), XR secondary; primary = kept old arm (anatomy, or limb added / shared / unchanged), Xo vs O, b − c ≥ 4, p ≤ .05, guards ≤ +3. MODERN_BASE_EVAL "E1k". **KILL** (2026-12-18, reviewed ledger 37545c6): Xo vs O b=4 c=2 p=.344; XR vs O b=7 c=1 p=.035 but identity, residue and map colour guards fail. Judge-sensitive: the first pass alone reads SUPPORTED (b=5 c=0 p=.031, guards hold); the raters split on detached-moved vs added arms. MODERN_BASE_EVAL "E1k — result".
- [x] **[E3 oracle renders and attention](runs/e1/attn/render_results.md)** (2026-12-23, descriptive). All 30 scenes and 44 attention records complete. The 19 December rule gives **UNCLEAR** for E1b vs base on grey (+0.028938, four scenes). The old-arm split and pixel errors are exploratory. Post hoc, all conditions (`bench/e1y_attn_oldarm.py`): on renders the LoRAs skip the source along the old arm (0/12 read it as normal with the prompt, 4/12 without); on E1 images they mostly do not (9/13). OB, OD and OR have no blind verdicts.
- [~] **Coarse drafts** (`map_design.md` step 2): drawing rule built on the 30 E3 scenes and **frozen by the user 2026-12-22** (`bench/drafts.py`, sheets in `runs/e3/drafts/`; the old open hand is yellow when the arm stays). Training rebuild pilot **MATCH 20/20** (2026-12-23). Two fixes and a second freeze 2026-12-23 (edge-on books; smallest yellow patch 0.05 → 0.03). Second-freeze [rerun](runs/drafts_pilot/audit.json) **MATCH 20/20**. [Fresh inputs](runs/fresh/drafts/README.md) selected, 60 moves and 20 controls. 36 original IDs are on hold. M061–M086 and S021–S030 replace them. All 80 drawn, checked by Codex and frozen 2026-12-23. MODERN_BASE_EVAL "Coarse drafts".
- [x] **[Prompt wording](runs/prompt_test/RESULTS.md)** (2026-12-23, 50/50). E **KILL**, 7/19 vs 7/19, two repairs and two regressions, p = 0.6875. Fresh prompts use E1 style. R 0/18 vs 0/18, confirmed by Claude's own look: wording does not matter on renders.
- [x] **Fresh baseline and Xo** (pre-registered 2026-12-23): C vs Xo (old arm hidden) on 60 moves + 20 controls, one blind sitting of 160 panels; C sets the training gate, Xo may replace yellow. Rule reviewed by Codex on the user's behalf. E1 wording. **Frozen 2026-12-23.** 160/160 outputs and blind panels verified. Rated by Claude, reviewed blind by Codex. **Xo: PASS, NOT ADOPTED**: old arms 20 → 3 of 60 (18 repairs, 1 regression), but identity errors 9 → 40, degraded 28 → 41, clean 13 → 5. **Training gate: open for yellow only** (20 old arms, gate 19; tracing 13). First pass reads the same. Next step waits for the user. MODERN_BASE_EVAL “Fresh baseline and Xo: result”.
- [x] **E1k looked at again** (2026-12-23, post hoc): the KILL stands, but hiding the old arm's source cells did remove the old arm (copied 7/19 → 0/19); its label also counted badly attached new arms. Confirmed on fresh photos (line above): old arms 20 → 3, at the cost of the person's look.
- [x] **Skeleton and grip test** (scored 2026-12-24, no training). Grip G vs C **NO PASS** (2 vs 0 of 16). Shoulder S vs W **NO PASS** (8 : 3, 4 same, p = .11; the first pass read PASS, 12 : 1). Descriptive **G2, object painted in front of the hand: holds 11 of 16 vs 0**; needs a registered test on new photos. [Picture](runs/pose_test/grips.jpg). MODERN_BASE_EVAL “Skeleton and grip test: result”.
- [x] **Wider crop for Xo** (scored 2026-12-24, no training): **NO PASS**. Wrong look 31 → 22 of 43 (10 repaired, 1 broken, p = .006), a real but too small gain; no more crop variants. [Picture](runs/crop_test/looks.jpg). MODERN_BASE_EVAL “Wider crop for Xo: result”.
- [x] **Hiding the old arm only early or only late** (the user's idea, scored 2026-12-24, no training): **NO PASS**. Seen first = like C (old arm stays 20 of 20), hidden first = like Xo (20 of 20 the same). The first steps decide. [Picture](runs/switch_test/order.jpg). MODERN_BASE_EVAL “Hiding the old arm only early or only late: result”.
- [x] **Step split** (the user's reading, scored 2026-12-25, no training): **both parts PASS**. Old arm hidden in steps 1–5 only (LE5): arm gone and right look 11 of 20 vs 5 (p = .035, one rating from failing). LoRA off after step 10 (L10): computer-made objects 18 → 4 of 20 (p < .001, firm), no map colour. Next: both together. Pictures: [arm](runs/split_test/arm.jpg), [object](runs/split_test/object.jpg). MODERN_BASE_EVAL “Step split: result”.
- [x] **Combined step test** (scored 2026-12-26). **PASS** on 60 development photos. C → B right 7 → 36 (30 wins, one loss), old arms 20 → 2, computer-made objects 48 → 11, clean 6 → 18. Pose and grasp 39 → 42, [0/16 for both on books, balls, trophies and helmet](runs/combo_test/grips.jpg). Use B on new photos and in the 3D hand test. MODERN_BASE_EVAL “Combined step test result”.
- [x] **3D hand maps** (2026-12-27): built for the 16 large objects, corrected three times and approved by the user ([sheet](runs/hand_map/hand_maps.pdf)). The CPU verification found two different forearms in the code; with one forearm angles and maps hold (MODERN_BASE_EVAL “One forearm”).
- [x] **Hand map test** (scored 2026-12-27, no training): **G2 is enough**. Good hands of 16: blob 0, G2 10, posed 3D hand 10; holds 0, 14, 15; fists 7, 0, 0. G2 beats the blob (p = .001); the 3D hand is not better than G2 and has more computer-made objects (9 vs 5). Its four wrong hands are the four chest books, whose map bent the wrist sideways. Next: G2 on new photos; check the training renders for wrong hands. [Picture](runs/hand_test/hands.jpg). MODERN_BASE_EVAL “Hand map test: result”.
- [ ] **Todo, later (the user, 2026-12-27): multi-target editing**, once editing one target is finished. Several people or objects changed in one picture.
- [ ] **Open question (the user, 2026-12-27): does the graph matter?** On photos the specs were made by hand so far. Proposed test: spec by hand vs VLM alone vs VLM with a graph. MODERN_BASE_EVAL “Does the graph matter”.
- [ ] **Route 3** (written 2026-12-15 in NEXT_STAGE; frozen only after E1q is read): real photo targets, sources
      built in reverse (object removed, arm put at rest by an editor); maps from segmentation + degradation;
      data gate 40/50 before training; C's recipe on 3,000 pairs; video frame pairs as the fallback source.
- [x] **E1r** (user request 2026-12-13; stage 1 ADAPTER OK 8/8; stage 2 trained 2026-12-15; scored 2026-12-15: **KILL** — E ties C: edit-right 20 vs 20, within-R 10 vs 10, clean 7 vs 5 (p .36); paint guard clear, E map colour 4 vs A 8; first pass also KILL): a throwaway render-look adapter (AnimateDiff's
      domain adapter). Stage 1: a LoRA on E1b's target crops as text-to-image (1,000 steps). Blind positive control:
      the adapter's tile is closer to the render target than the base's in ≥ 7/8 paired rows, else ADAPTER FAILED, with one retry at 3,000.
      Stage 2: arm E = C trained with the adapter frozen, which is dropped at test. Rule = E1d's with E for D: PASS 24/7;
      paint guard vs A; SUPPORTED = E beats C on clean, within-R ≤ C + 3; else KILL, leaving only route 3 (real targets
      built in reverse). MODERN_BASE_EVAL "E1r".
- [x] **E4** coarse editor, text side, target given (2026-12-08; Claude judged, user checked half
      and set the rules): **passes** — Sonnet 67/70, Qwen3.8-27B 56/70 (at the line), Qwen2.5-VL-7B
      31/70 (fails); DeepSeek 63/70 (post hoc). Click-based placement subset dropped → E4j.
- [x] **E4j** LLM / VLM moves joints on renders. Built 2026-12-08: joint dump in `e1b_gen.py`;
      40 scenes (`bench/e4j_gen.py`, `runs/e4j/scenes`), 10 canonical + 30 scene-goal; body
      frame; harness `bench/e4j_editor.py`; rule in MODERN_BASE_EVAL "E4j", written before any
      answer. **Sonnet passes: 27/30 scene-goal** (baseline 0/30; canonical 1/10, descriptive).
      E4j passes by the rule. DeepSeek 17/30 and Qwen3.8-27B 11/30: partial (7 DeepSeek answers
      came back empty from the API). Qwen2.5-VL-7B fails (0/30; copies the format example).
      Revision r1 (IK format) for the 27B: 13/30 off, 11/30 on (15 hit the token cap) → local
      27B not enough; demo uses an API model for this step. DeepSeek not re-run (stays partial).
- [ ] **E5** reversibility (later, outside the demo).
- [x] **E5s — ROUTE S SURVIVES** (scored 2026-12-14: top-1 A 28/30, C 30/30, D 30/30, all USABLE; LoRA vs base p = .25, so no learned reading claimed; post hoc: margin A 2% vs C/D 12%, own maps A 13/30 vs C/D 30/30, but a before/after pixel-diff IoU also gets 30/30, so only a necessary condition; MODERN_BASE_EVAL "E5s — result"). Was: route S of NEXT_STAGE §3.3a — does a model's own denoising
      loss pick the true map among 4 candidates (truth, other arm, arm swung ±40°), on the 30 E3 renders? Models A (base),
      C (E1b), D (E1d). USABLE = top-1 ≥ 18/30 with p ≤ .05 vs 1/4; KILL = neither C nor D above chance (≥ 13/30).
      Gate before any bridge flow (route B). Rule in MODERN_BASE_EVAL "E5s"; harness `bench/e5s.py`.

## Open checks and debts
- [ ] Redo the VLM-box arm with the corner format parsed correctly (only if the BrushEdit
      comparison is needed for the write-up; the "graph region vs box region" question is open).
- [ ] Pixel-side pose checker (third-arm detector): score it on the judged arm-T outputs
      (`anatomy` vs `clean`) per domain before trusting it.
- [ ] Tag notes in `runs/e1/tags.json` are empty: which arm moves was read from the drawings.
- [x] MPFB2 asset licence: CC0 (LICENSE.ASSETS.md in the MPFB2 repo; system-assets pack itself still to confirm).
- [ ] 24 GB enough for klein-base-4B LoRA with two references — unverified.

## Lessons recorded (habits that cost time)
- Look at a model's raw answers before building on them (VLM box format, E1).
- Every 2D "touches" check let a non-grip through (E0 pole, E1b sample 31): check grips in 3D.
- A contact check is not a grip check: look at the hands (E0).
- The inpainter's reference tokens see the unmasked source (diffusers 0.43.0).
- A zero-shot map in the source's colour space gets pasted as paint.
- Training on procedural renders fixes map-pasting but imports the render look into objects;
  in-distribution validation (0/8) did not predict the real cases.
- Zero-shot, the inpainter copies whatever the map shows (fills as paint, outlines as lines);
  how the map is drawn cannot fix that without training (E1m).
- Widening the generated region does not change what is drawn inside R when the map and
  reference are the same (E1w: 21/30 near-identical).
- Claude's first-pass judging misses kept old arms (3/90 third arms): check every edited
  person for a remaining old arm before `clean`.

## Source arm under occlusion
- [x] [Exploratory pose probe](runs/pose_probe/RESULTS.md), MODERN_BASE_EVAL.md §Pose probe. Large wrist covers triggered the loss rule in all six model × source comparisons. COCO wrist hits fell from 29 to 11 and 25 to 3 of 30.

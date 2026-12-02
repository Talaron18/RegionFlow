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
- [ ] **Dataset generator** for E1b trained: many scenes / poses / props / cameras → (source,
      map, target) pairs; map colours never appear in the target. Pre-register E1b trained
      (with the kill rule below) before generating.
- [ ] **E1b trained**: map-conditioned LoRA (klein-base-4B) on rendered pairs; same 30 cases,
      same sitting design. Kill: if it does not beat E1b-zero on within-R (b − c ≥ 4,
      p ≤ 0.05), the image-side route is closed and the demo is the zero-shot pipeline.
- [ ] **E2** copy check (only if E1b trains a LoRA): does it edit, or copy the source?
- [ ] **E3** real images with hand-made G': vs baselines given the same R; vs instruction-only
      editors reported as an upper bound only.
- [ ] **E4** coarse editor: LLM writes graph ops for the 70 arm-T instructions; joint placement
      checked against hand-placed references. Only E4 tests the LLM.
- [ ] **E5** reversibility (later, outside the demo).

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
- A contact check is not a grip check: look at the hands (E0).
- The inpainter's reference tokens see the unmasked source (diffusers 0.43.0).
- A zero-shot map in the source's colour space gets pasted as paint.

# Commands to run

For the user's machine. Newest first. Claude keeps this file up to date and removes what has been run.

## Three tests (GPU) — **ready**

All need the E1b LoRA and no training. Tests 1 and 2 take about three hours together, test 3 about two more, at last night's speed (160 images in just under 4 hours). The order does not matter, and each test can be run and pushed alone. Finished images are skipped, so it is safe to run again.

```bash
git pull --no-rebase origin claude/gallant-shannon-dar8t5
```

**1. Skeleton and grip test** (78 images)

```bash
python bench/pose_test.py --generate --lora /data/lora/e1b
```
```bash
python bench/pose_test.py --panels
```

**2. Wider crop for Xo** (43 images)

```bash
python bench/crop_test.py --generate --lora /data/lora/e1b
```
```bash
python bench/crop_test.py --panels
```

**Push tests 1 and 2**

```bash
git add -f runs/pose_test runs/crop_test && git commit -m "skeleton, grip and crop panels" && git push origin HEAD:claude/gallant-shannon-dar8t5
```

**3. Old arm hidden only early or only late** (2 check images and 80 images)

```bash
python bench/switch_test.py --generate --lora /data/lora/e1b
```
```bash
python bench/switch_test.py --panels
```
```bash
git add -f runs/switch_test && git commit -m "early and late hiding panels" && git push origin HEAD:claude/gallant-shannon-dar8t5
```

- If a script stops with "changed since the freeze" or "no longer reproduces", do not freeze again. Push the message to `discuss.md`.
- **Keep it blind.** Please do not open the image folders (`W`, `S`, `C`, `G`, `G2`, `Xw`, `EL10`, `EL20`, `LE20`, `LE24`) or `key.json`, and do not run `--score`. Claude rates first, then you or Codex review.

## Finished

- Prompt wording test: done on 23 December ([results](runs/prompt_test/RESULTS.md)).
- Fresh baseline and Xo: 160 images done, rated and scored on 23 December (`MODERN_BASE_EVAL.md`, "Fresh baseline and Xo: result"; pictures: [old arms](runs/fresh/run/pairs_removed.jpg), [lost identity](runs/fresh/run/pairs_identity.jpg)).

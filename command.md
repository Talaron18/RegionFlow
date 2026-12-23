# Commands to run

For the user's machine. Newest first. Claude keeps this file up to date and removes what has been run.

## Skeleton and grip test (GPU) — **wait for the OK on the drafts**

Please look at the drafts first: [shoulders 1](runs/pose_test/review_shoulder_1.jpg), [2](runs/pose_test/review_shoulder_2.jpg), [3](runs/pose_test/review_shoulder_3.jpg), [grips 1](runs/pose_test/review_grip_1.jpg), [2](runs/pose_test/review_grip_2.jpg), [3](runs/pose_test/review_grip_3.jpg). After your OK Claude freezes and pushes them. Then run the steps below. They stop with "not frozen yet" if started too early.

It makes 1 check image and 78 images. At last night's speed (160 images in just under 4 hours) that is just under two hours. Finished images are skipped, so it is safe to run again.

```bash
git pull --no-rebase origin claude/gallant-shannon-dar8t5
```
```bash
python bench/pose_test.py --generate --lora /data/lora/e1b
```
```bash
python bench/pose_test.py --panels
```
```bash
git add -f runs/pose_test && git commit -m "skeleton and grip panels" && git push origin HEAD:claude/gallant-shannon-dar8t5
```

**Keep it blind.** Please do not open `runs/pose_test/W`, `S`, `C`, `G`, `G2` or `key.json`, and do not run `--score`. Claude rates first, then you or Codex review.

## Finished

- Prompt wording test: done on 23 December ([results](runs/prompt_test/RESULTS.md)).
- Fresh baseline and Xo: 160 images done, rated and scored on 23 December (`MODERN_BASE_EVAL.md`, "Fresh baseline and Xo: result"; pictures: [old arms](runs/fresh/run/pairs_removed.jpg), [lost identity](runs/fresh/run/pairs_identity.jpg)).

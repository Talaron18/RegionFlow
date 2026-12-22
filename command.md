# Commands to run

For the user's machine. Newest first. Claude keeps this file up to date and removes what has been run.

## Fresh baseline and Xo (GPU) — **not yet**

Waits for three replacement photos and the freeze ([discuss.md](discuss.md)). Claude will write here when it can start. One check and 160 images; finished images are skipped, so it is safe to run again.

```bash
git pull --no-rebase origin claude/gallant-shannon-dar8t5
```
```bash
python bench/fresh_run.py --generate --lora /data/lora/e1b
```
```bash
python bench/fresh_run.py --panels
```
```bash
git add -f runs/fresh/run && git commit -m "fresh baseline and Xo panels" && git push origin HEAD:claude/gallant-shannon-dar8t5
```

**Keep it blind.** Please do not open the images in `runs/fresh/run/C` and `runs/fresh/run/Xo`, or `key.json`, and do not run `--score`. Claude rates the panels first, then Codex reviews.

## Finished

- Prompt wording test: done on 23 December ([results](runs/prompt_test/RESULTS.md)).

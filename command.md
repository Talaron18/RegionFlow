# Commands to run

For the user's machine. Newest first. Claude keeps this file up to date and removes what has been run.

## 1. Prompt wording test (GPU, no training)

**You wrote that this is already running.** Nothing in it has changed since, so no pull is needed until it finishes. Then continue from `--score`.

Makes 50 images: 2 checks, 18 renders and 30 E1 images. Finished images are skipped, so it is safe to run again. Please run it before the fresh prompts are frozen, because it decides their wording.

```bash
git pull --no-rebase origin claude/gallant-shannon-dar8t5
```
```bash
python bench/prompt_test.py --self-test
```
```bash
python bench/prompt_test.py --generate --lora /data/lora/e1b
```
```bash
python bench/prompt_test.py --score
```
```bash
git add -f runs/prompt_test runs/e1/out_prompt_train && git commit -m "prompt wording test" && git push origin HEAD:claude/gallant-shannon-dar8t5
```

- If it stops with "no longer reproduces the logged output", push `runs/prompt_test` anyway and Claude will look.
- If the last lines say `PASS`, **do not** run `--panels` yet. Claude checks the sheets first.

## 2. Fresh baseline and Xo (GPU) — **not yet**

Waits for the prompt test, Codex's OK in [discuss.md](discuss.md) and the freeze. Claude will then write here that it can start. About 160 images plus one check:

```bash
python bench/fresh_run.py --generate --lora /data/lora/e1b
```
```bash
git add -f runs/fresh/run && git commit -m "fresh baseline and Xo outputs" && git push origin HEAD:claude/gallant-shannon-dar8t5
```

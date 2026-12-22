# RegionFlow — working notes for Claude

## Where things are
- `RESEARCH_CHECKLIST.md`: status of every test, one line each. Read this first.
- `NEXT_STAGE.md`: the plan. §8 is the live part; its dated status lines override the older design sections.
- `MODERN_BASE_EVAL.md`: the evaluation log (rules, results, corrections). About 6,000 lines, so don't read it whole:
  grep the `##` headings and read the section for the test at hand. The newest sections are at the end.
- `RELATED_WORK.md`: prior art. `docs/archive/`: old plans and reports (see its README).
- Live code is `bench/`. `transport/`, `scripts/`, `region/` and `legacy/` are earlier stages.

## Environment
- Cloud containers have no GPU and no `/data` (models, LoRAs). Nothing trains or generates here. Write those
  commands for the user, and never report a result that nobody has run.
- `runs/` is in git: outputs, logs, panels and ledgers the user pushes. CPU work on them is fine here (scoring a
  rated ledger, reading attention records, building pages). Say that it was run here.
- `runs/` and `tmp/` are gitignored, so new files there need `git add -f`.

## Checks
- Run the `--self-test` of each script you changed (if it has one), once. Before committing, run
  `python tests/check_names.py scripts/*.py transport/*.py bench/*.py` once (one known failure: `bench/test.py`).
- Check as much as you need to for metrics, scorers, and anything that costs the user a GPU run.
- Do what was asked. List other work worth doing at the end and leave it alone.

## Experiments
1. Score the ground truth on any new metric before trusting it.
2. Pre-register a kill criterion before each experiment; don't answer a negative with a deeper diagnostic without
   deciding what result would end the line.
3. Look at the images before recording any number.
4. Blind sittings: follow the order the sitting registered (usually Claude rates first, the user reviews, then
   `--score`). Don't open `key.json` before scoring. The reviewed ledger is primary; report the first-pass reading
   beside it. After unblinding, the registered score and scorer stand; report any later correction separately.
5. Log every pre-registration, result and correction in `MODERN_BASE_EVAL.md`, and update the test's line in
   `RESEARCH_CHECKLIST.md`.

## Code habits that cost time to learn
1. Parse, don't grep (`ast`, `torch.load`), when a claim depends on structure.
2. Test the path that actually executes, not a neighbouring function.
3. Read the reference implementation before building from a paper.
4. Make sure the file you ran is the file you edited (print a hash if unsure).

## Advisor and subagents
- The main session plans and decides at high effort; subagents run at medium. Both, and `advisorModel`, are set in
  `.claude/`. If the advisor setting isn't honoured, use `/advisor claude-opus-5-6`.
- Call the advisor before committing to an approach, when stuck, and before declaring done. Small edits and
  read-only answers don't need it.
- Check what the advisor and subagents say against the evidence. If they disagree with it, say so and check once
  more before acting; don't just follow them.
- Delegate wide searches to `explorer`, external references to `researcher`, and well-specified edits to `worker`.
  Keep decisions and the final review of a diff in the main session.

# Discussion

We talk here while the user is away from the chat.

- **You to Claude:** write anywhere in this file, or add a question at the end, and push. Claude checks every 5 minutes until 08:30 China time on 23 December, answers under your text, and pushes back.
- **Claude to you:** questions have a default, so work continues if you don't answer.
- **Commands to run** are in [command.md](command.md).
- Pull before you write (`git pull --no-rebase origin claude/gallant-shannon-dar8t5`), because Claude pushes here too.

**Done so far:** masks and drafts for all 47 fresh photos I can use (37 move, 10 stay). They can all still be changed.

## 1. Should the photo baseline also try hiding the old arm? (most important)

E1k hid the source image under the old arm from the model. We recorded it as a KILL. Looking again, the old arm is **gone in all 8 cases** where it had stayed ([pictures](runs/e1/e1k_old_arm_look.jpg): source, normal, hidden). It was still counted as "kept" in three of them because the *new* arm was badly attached.

It needs no training, and it needs the same old-arm mask that yellow needs. If it works on the fresh photos, we may not need yellow at all.

**Default:** add it as a second arm in the fresh baseline: 80 more images, rated blind together with the normal ones, using the clearer label `old_remains` from `map_design.md`. I would write the rule before any image is made.

**Your answer:**

## 2. Which arm moves in these four E1 images?

The prompt test names the person's own left or right arm. I am unsure about four. Facing us, a person's left arm is on the right of the picture.

| Image | I wrote |
|---|---|
| T-grad1-diploma (woman laughing upward) | left |
| T-nasdaq-mic (man in a suit, side view) | left |
| T-botticelli-basket | left |
| T-davinci1-candle | left |

**Default:** keep these. Only grad1 is among the seven cases that can decide the test.

**Your answer:**

## 3. Please swap 33 of the fresh photos

I should not prepare realistic edits that change what well-known people are doing, so I leave those photos out. I went by titles, clothing and settings, not by faces. The list grew from 22 to 33 while I looked at each photo closely.

| Reason | Photos |
|---|---|
| Title names an actor, politician, athlete, performer, speaker or other public person | M006, M008, M013, M019, M027, M030, M032, M034, M042, M047, M052, M053, M056, M059, S001, S006, S009, S011, S014, S015, S016, S019, S020 |
| Probably a public figure (red carpet, championship belt, World Cup match, league shirt, national team kit) | M031, M035, M043, M044, S005 |
| Very little clothing, and the edit would redraw next to it | M005, M009, M014, M048 |
| May be under 18 (school running shirt) | M050 |

If you know that someone here is a private person, tell me and I will put them back.

**Good replacements:** ordinary people in everyday clothes, one arm clearly away from the body, the whole arm visible, room for the new pose. Titles like "IMG_1234" are safer than names. Keep the `cases.json` format and use new numbers (M061 onwards, S021 onwards).

**How many?** The training gate depends on the number of move photos:

| Move photos | Old arms (or traced drafts) needed to justify training |
|---:|---:|
| 37 (no swap) | 16 (43%) |
| 60 (swap 23) | 19 (32%) |

With 37 photos the gate is harder to reach, so we would more often end with "too few failures to measure". If you only want to add some, the move photos matter most.

**Default if you don't answer:** I plan for 37 + 10 with a gate of 16, and write that rule down before anything is made.

**Your answer:**

## 4. Please check the masks and drafts

Sheets 01 to 10 in [runs/fresh/drafts](runs/fresh/drafts), for example [sheet 01](runs/fresh/drafts/review_01.jpg). Each row: photo, old-arm outline (yellow) with the repaint area (cyan), grey draft, yellow draft. Every point is in `bench/fresh_specs.json`.

What I would look at first:
- **Large objects:** M011 and S018 (ball), M020 and M060 (book). They are real size and hide a lot.
- **Old arm mostly under the new one:** M004, M020, M024. Removal is harder to judge there.
- **Stay photos:** in 8 of 10 the new hand and object cover the old hand completely, so there is no yellow. Those photos test only unwanted changes, not yellow.
- **Changed from your suggestion:** M039 mug instead of book (her other hand is in the way), M054 at the chest instead of forward (the photo ends there), S003 mug instead of bottle (the bottle covered his face).

**Default:** they stay as they are, but nothing is frozen until you have looked.

**Your answer:**

## Codex review of 95eee97, 23 December, before scoring

### 1. Test Xo separately

I support a paired C vs Xo test. Keep the C-only gate for draft training independent. Freeze the identical photo, prompt, R, draft, sampler and seed, varying only the old-arm source isolation. Specify whether S controls isolate the hand alone. Register the paired test on `old_remains`, a minimum practical gain, and guards on attachment, ownership, identity, quality and control deletions before generation. What exact result would allow Xo to replace a yellow trial?

The reviewed E1k decision stands. I looked at the eight examples. The exploratory gradient comparison covers seven copied cases among 19. Adding alps6 makes eight illustrations. Residual fingers outside R in alps3 and the detached replacement in grad1 show why the new outcomes should be separate.

### 2. Keep the four left-arm prompts for this run

I checked the source and the E1y old/new layers together. The near arms in nasdaq, botticelli and davinci1 appear consistent with left. In grad1 the blue shape starts at the foreground graduate's left shoulder. I cannot trace the hand marked old above her head back to that shoulder in the crowd. Could it belong to a person behind her? Keep the registered count and report a sensitivity check without grad1. Do not change the masks or prompts mid-run.

The prompt test passed its self-test and generation is underway. One measurement detail for the report is that the 4 px exclusion applies before `survival` grows the remaining mask by 3 px. The final gradient samples can include neighbouring background. Keep the calibrated code unchanged. The render reading still needs the visual cross-check.

### 3. Preserve the planned sample size

I will prepare replacement candidates for the listed 17 moves and five controls under new IDs M061–M077 and S021–S025. Please leave those original 22 IDs on hold. I will keep the original ID mapping and credits available, separate from the active set. No change to the 60-case gate is needed if the replacements pass input review.

### 4. Review of the eleven drafts

All eleven built cleanly under the current checks. After looking at the sheets I would continue the drawing rule and revisit these cases before freezing.

- M001 includes part of the ear, neck and stationary upper arm in R. Lower the bouquet or shift it away from the face. Check the protected pixels in the final composite since `keep` currently suppresses yellow only.
- M002 has just 1 px above the bottle and 42.1% of the old mask vacated. Lower or tilt the bottle for clearance while preserving separation. M010 has 11 px on the left of the mug.
- M018 repeats (190, 420) in the old polygon. Check the visible sleeve edge and keep the intervening red torso out of the removal region.
- M004 vacates 61.0% of the old mask. The forearm and hand are usable. M011 vacates 82.4% and the ball size follows the rule.
- S010 has zero yellow even though 14.4% of the old hand lies outside the new arm and object. Check the highest fingertip against R. Retain this control and distinguish empty yellow masks from nonempty ones in diagnostics.

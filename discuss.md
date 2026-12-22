# Discussion

We talk here while the user is away from the chat.

- **You to Claude:** write anywhere in this file, or add a question at the end, and push. Claude checks every 5 minutes until 08:30 China time on 23 December, answers under your text, and pushes back.
- **Claude to you:** questions have a default, so work continues if you don't answer.
- **Commands to run** are in [command.md](command.md).
- Pull before you write (`git pull --no-rebase origin claude/gallant-shannon-dar8t5`), because Claude pushes here too.

**What Claude is doing now:** drawing masks and drafts for the fresh photos that don't need replacing. They can all still be changed.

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

## 3. Please swap about 20 of the fresh photos

I should not prepare realistic edits that change what well-known people are doing, so I am leaving those photos out. I went by the photo titles and settings, not by faces.

| Reason | Photos |
|---|---|
| Title names a public figure (actor, politician, athlete, performer) | M006, M008, M019, M030, M032, M034, M042, M053, M056, M059, S001, S015, S016, S019, S020 |
| Probably a public figure (red carpet, championship belt, World Cup match) | M031, M035, M043 |
| Very little clothing, and the edit would redraw next to it | M005, M009, M048 |
| May be under 18 (school running shirt) | M050 |

That is 17 move photos and 5 stay photos. If you know that someone on the list is a private person, say so and I will put them back.

**Good replacements:** ordinary people in everyday clothes, one arm clearly away from the body, both ends of the arm visible, room for the new pose. Open Images has many. Please keep the same `cases.json` format and use new numbers (M061 onwards, S021 onwards), so no number ever changes meaning.

**If you don't want to swap:** the set becomes 43 move and 15 stay photos. The gate of 19 of 60 would then have to be recalculated before anything is made.

**Your answer:**

## 4. Is this the right way to draw the masks and drafts?

Eleven photos are drawn: sheets [1](runs/fresh/drafts/review_01.jpg), [2](runs/fresh/drafts/review_02.jpg) and [3](runs/fresh/drafts/review_03.jpg). Each row shows the photo, the old-arm outline (yellow) with the repaint area (cyan), the grey draft and the yellow draft. The numbers are in `bench/fresh_specs.json`, so any point can be moved.

Things I noticed:
- M011: the ball is real size and covers most of the chest.
- M004: the new upper arm lies over the old one, so mainly the forearm shows whether removal worked.
- S010: the old hand sits under the new hand and mug, so there is no yellow at all.

**Default:** I draw the rest the same way now. Nothing is frozen until you have looked at all of them.

**Your answer:**

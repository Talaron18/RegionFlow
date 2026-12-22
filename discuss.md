# Questions for the user

Claude writes questions here. Each has a default, so work can go on if you don't answer. Write your answer under **Your answer** and push.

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

## 3. Fresh photos: are named public people fine?

Some photo titles name well-known people, for example M006, M019, M034, S001, S015 and S016. The licence allows editing. If these pictures will appear in slides or a paper, made-up arm poses of real, named people may be awkward.

**Default:** keep all 80 for the measurement, and use none of the named people in slides or publications.

**Your answer:**

## 4. Are the first five masks and drafts right?

Five of the 80 fresh photos are drawn as a sample: [review sheet](runs/fresh/drafts/review_01.jpg). Each row shows the photo, the old-arm outline (yellow) with the repaint area (cyan), the grey draft and the yellow draft. The numbers are in `bench/fresh_specs.json`, so any point can be moved.

**Default:** I continue with the other 75 in the same way and mark the ones I am unsure about. Nothing is frozen until you have looked.

**Your answer:**

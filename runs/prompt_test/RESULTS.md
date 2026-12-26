# Prompt wording test · 23 December 2026

**Keep E1-style wording for the fresh run.** The training template did not reduce the copied count on the E1 development set. The registered part E decision is **KILL**. No prompt panels are called for. This test cannot rule out a smaller benefit.

| Paired test | First wording | Second wording | Copied only in first | Copied only in second |
|---|---|---|---:|---:|
| R · visible E3 moves | Training 0/18 | E1 style 0/18 | 0 | 0 |
| E · eligible E1 edits | E1 7/19 | Training 7/19 | 2 | 2 |
| E · exploratory, omit grad1 | E1 6/18 | Training 6/18 | 2 | 2 |

## Reading the pairs

**R.** I inspected all 18 pairs alongside the source and target before reading scores. I saw zero copied old arms under either wording. In e3_026 the original lowered arm disappears twice. In e3_039 the lower crossing forearm disappears while the person's hand in front stays. The largest scores were 0.563 and 0.592, both in e3_045. With zero net change the automatic reading is “wording does not matter on renders” for this test. Claude's separate visual check also found 0 on both sides. A discrepancy of three or more makes the reading unclear. Neither wording can improve on the observed zero count in this sample.

**E.** Five copied cases persist, two change in each direction and ten stay below threshold. The exact one-sided probability of at least two repairs among four discordant pairs is 11/16 = 0.6875. Omitting grad1, where the raised hand may belong to another person, leaves the same four discordant pairs. This sensitivity check does not replace the registered count. Of 30 E1 inputs, four have no measured old area, monet1 has 34 pixels against the minimum of 60, three are two-arm edits and three more have off-target masks. The set includes photos, illustrations and paintings.

[Four changes at full crop detail](changed_pairs.jpg) · [Machine scores](score.json) · [Generation log](generate.jsonl)

| Case | E1 → training | What the images show |
|---|---|---|
| alps3 | 0.882 → 0.149 | The watch and forearm on the lap disappear. Fingers outside the repaint area remain. A lower copying score does not establish complete removal. |
| spb3 | 0.929 → 0.282 | The patch below the bent elbow changes. A second arm is visible behind it, which complicates a visual decision. |
| tsurugi | 0.413 → 0.876 | The trekking pole returns. The training sentence omits the explicit removal instruction. This score includes the pole. |
| nemzeti | 0.074 → 0.927 | The measured sliver has 184 pixels before growth and 411 after. Both crops show a grip on the flagpole. A second complete arm is difficult to infer from that sliver. |

These are unblinded observations. The old arm in kon1 remains visible on the lap with both prompts. Copying is measured by source gradient correlation at a threshold of 0.60. The 4 px exclusion precedes 3 px mask growth. A redrawn limb can evade detection, and unchanged background or a prop can count toward copying. The changed prompt is a bundle including side, clothing, background and removal language. The results weaken the explanation that wording alone causes the render-to-E1 gap. They do not isolate any one prompt component or measure the benefit of yellow.

## Verification and sheets

All 50 outputs were checked against their source, region, crop, settings and script identifier. Both reference reproductions were pixel-identical. All pixels outside the edit regions matched the sources. The five E sheets and three R sheets were inspected. The fresh images were excluded throughout.

- R sheets [1](sheet_R_1.png) · [2](sheet_R_2.png) · [3](sheet_R_3.png)
- E sheets [1](sheet_E_1.png) · [2](sheet_E_2.png) · [3](sheet_E_3.png) · [4](sheet_E_4.png) · [5](sheet_E_5.png)

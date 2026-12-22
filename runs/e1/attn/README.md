# How to read the attention panels (`panel_<case>.png`)

[E3 render results and matched examples](render_results.md)

## The question the panels answer

The model builds the new image out of small square patches (16×16 pixels). At every step, each patch "looks at" all the other inputs and mixes in information from them. The inputs are:

- the **prompt words**;
- the **source photo**;
- the **map**, when one is given;
- the image being made.

*Attention* is how a patch shares out its looking: it always adds up to 100% over everything it can see.

Each heat tile answers one question about **every patch of the image being made**:

> What share of this patch's looking goes to X?

The result is averaged over all 28 steps and all 25 layers.

## Layout

There is one **row per condition**:

| row | what the model gets |
|---|---|
| prompt | the recipe prompt only, no map |
| map | the map, with only the generic map description as the prompt (no instruction) |
| both | prompt + map: the E1y setting |

And one **column per question**:

| column | what a BRIGHT patch means |
|---|---|
| INPUT | what the model was given: the map, or the source when there is no map |
| OUTPUT | what the selected model generated |
| looks at: PROMPT words | this patch pays a lot of attention to the instruction and map-description words |
| looks at: MAP | it pays a lot of attention to the map image, at any place in the map |
| looks at: SOURCE photo | it pays a lot of attention to the source image. A dark patch receives less source attention. Neither brightness nor darkness establishes pixel copying. The compositor restores the source outside R. |
| looks at: OBJECT word | it pays a lot of attention to the object noun ("flag", "lantern"…). A bright blob means "this is where the text puts the object". |
| MAP cells the region reads | **Reversed view.** This one is drawn over the MAP. It shows which parts of the map the patches inside the green line look at, on average. Bright edges mean the model reads the outlines of the shapes. |

**The green line** is the repaint region R. Only patches inside it end up in the result; the source is pasted back everywhere else. So **look inside the green line**.

**Colour scale** (bar at the bottom): dark purple means little, yellow-white means a lot.
- Each column has its own scale, shared by its three rows. You can compare the rows within a column, for example whether the map gets read less once the prompt is added.
- You cannot compare brightness across columns.
- The top 1% of values is clipped to white.

## Worked example: alps4-flag

- **Row "prompt"** (no map): the OBJECT-word tile has one bright spot at the top right. The text puts the flag there, and the output's flag is there. SOURCE is dark along the new arm: the model invents the arm instead of copying the photo.
- **Row "map"** (no instruction): MAP is bright along the *outlines* of the flag and the arm. The model traces the map's shapes, and the output is a flat red flag and a blue arm: it pasted the map.
- **Row "both"**:
  - The OBJECT word lights up exactly on the red flag shape. Text and map agree, and the output has a real cloth flag.
  - Nothing in the text lights up the blue arm. The words "hand" and "arm" have no place in the image, in every case.
  - The arm is therefore guided by the map alone, and the output keeps a blue blob at the hand. This is the "map paint" failure.

## Numbers

`summary.json` and the tables in MODERN_BASE_EVAL ("E1y-attn") give the same quantities as shares averaged over the patches inside R. Things to know about them:

- About 50% of every patch's attention goes to the image being made, and about 25% goes to the prompt's padding, an empty filler that soaks up attention.
- Shares of 2–5% are normal for the prompt and the map.
- Attention shows where the model *looks*, not what *causes* the result. Treat these as clues and check them against the outputs.

## Comparing experiments: `compare.html`
`python bench/e1y_attn.py --compare runs/e1/attn` writes `runs/e1/attn/compare.html` (self-contained). One section per
case; rows = every run dir × condition; each heat column shares one colour scale across all rows of that case (99th
percentile pooled), so brightness compares across experiments. The section's line "shared colour-scale tops" gives the
value that reaches yellow. Under each case, and at the top as a mean over cases: the summary.json numbers. Re-run it
after adding a run dir (e.g. the E1b probe) and the new run joins every section.

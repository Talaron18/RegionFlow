# E1x review files

Each line of `review.jsonl` describes one failed output. `case` names the sheet in `sheets/`, and `label` is the panel letter on that sheet. `primary` is the cause whose fix would most likely have made the output clean. `secondary` is an optional second cause.

| code | name | meaning |
|---|---|---|
| M1 | map wrong | The map's content is wrong for the instruction or the scene: `old` misses the arm that must move, the object has the wrong shape or size for its kind, or the arm can't reach or belongs to the wrong person. |
| M2 | map unclear | A person looking at the map can't tell what pose or object is meant: no shoulder, a dot for the hand, overlapping strokes. |
| F | followed too literally | The map is roughly right, but the output copies its crude shape: a stroke-thin arm, a flat object cut to the blob's outline. |
| I | map ignored | The map is readable, but the output doesn't follow it. |
| K | model can't draw it | The map is adequate and was followed, but the rendering failed (fingers, grip, texture). |
| P | map paint | The map's flat colours appear in the output. |
| G | region | The region is too small (object cut at its edge), or there is a seam. |

Map-side causes are M1, M2 and F. Model-side causes are I, K and P.

To review, change `primary` and `secondary` where you disagree. Don't open `key.json` (label → model) until you're done.

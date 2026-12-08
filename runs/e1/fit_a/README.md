# Arm-fit tagging sheet (arm A = E1b-zero, the current pipeline; 30 hold cases)

Each `fit_NN.jpg`: left = source with R outlined in yellow, right = the output, cropped to the
target person + R. Fill `fit_ledger.json`: for each panel set `fit` to a list of labels
(one or more), and add notes if useful.

| label | meaning |
|---|---|
| `ok` | the drawn arm / hand fits this person |
| `size` | too big / small / long / short for this body (hand or arm scale) |
| `style` | does not match the picture's look (photo hand in a painting, cartoon, render look, skin tone, lighting) |
| `pose` | unnatural angle or twist: wrist, elbow, shoulder, fingers |
| `join` | does not connect properly to the shoulder / sleeve / body |
| `na` | cannot judge: no new arm or hand drawn, or map paint hides it |

Judge only whether the arm and hand fit the person. The object and map paint are already scored
in the E1b sitting.

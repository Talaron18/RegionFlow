# E1y legibility rating: instructions for the rater

The folder holds 60 maps, `map_00.png` … `map_59.png`, shown in a fixed random order.

The colours mean:
- **grey**: the region that will be repainted;
- **blue**: an arm;
- **red**: an object.

For each map, fill in its row in `answers.json`:

- `who`: which person is doing the action. Any description works, e.g. "front centre soldier", "girl on the right".
- `hand`: which hand holds the object, as the **person's own** left or right, not the side of the picture. Write "both" if both hands hold it, and "?" if you can't tell.
- `object`: what is being held. Write "?" if you can't tell.

Rules:
- Answer each map **from the map alone**, in order, and don't go back to change earlier answers.
- Some scenes appear twice. Answer the second one from what you see in it.
- **Do not open `key.json`.**
- Push `answers.json` when you are done. Claude then marks the answers blind to which drawing style each map uses, and runs the gate.

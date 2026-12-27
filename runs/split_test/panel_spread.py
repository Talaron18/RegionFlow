"""Exploratory variation among three anonymous outputs per photo.

Run from the checkout root with python runs/split_test/panel_spread.py.
Uses only the panel JPEGs, ledger metadata and original inputs. No keys
or condition directories. Pixel distances do not measure visual quality.
"""
import argparse
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "bench"))
import split_test as split  # noqa: E402

BLIND = split.OUT / "blind"


def dimensions(part, items):
    """Reconstruct anonymous (panel, crop, zoom) widths as in pose_test.rowim."""
    sizes = []
    for case, spec, (x0, y0, x1, y1) in items:
        with Image.open(case["image"]) as src:
            full = 2 * (int(src.width * 480 / src.height) + 6)
        crop = int((x1 - x0) * 640 / (y1 - y0))
        zoom = 0
        if part == "lora":
            _, (l, t, r, b) = split.layer((case, spec))
            zoom = int((r - l) * 640 / (b - t))
        bottom = 2 * (crop + 6) + (zoom + 6 if zoom else 0)
        sizes.append((max(900, full, bottom), crop, zoom))
    return Counter(sizes)


def tiles(images, sizes):
    """Resolve repeated widths by the six white columns between tiles."""
    a = np.stack(images)
    width = a.shape[2]
    candidates = [(x, z) for w, x, z in sizes if w == width]

    def gap_error(pair):
        x, _ = pair
        return sum(255 - a[:, :, k:k+6].mean() for k in (x, 2*x+6))

    x, z = min(candidates, key=gap_error)
    # Allow one JPEG block at the boundary of the identical source tiles.
    src = a[:, :, :x-16]
    assert np.all(src == src[0]) and gap_error((x, z)) < 12
    sizes[width, x, z] -= 1
    yield "crop", a[:, :, x+6:2*x+6]
    if z:
        yield "zoom", a[:, :, 2*x+12:2*x+12+z]


def distances(tile):
    return sorted(float(np.abs(a.astype(np.int16) - b).mean()) for a, b in combinations(tile, 2))


def self_test():
    # Shared source, padded row and two possible crop widths.
    a = np.full((3, 32, 900, 3), 255, dtype=np.uint8)
    a[:, :, :200] = 50
    a[:, :, 206:406] = np.array([230, 200, 220])[:, None, None, None]
    a[:, :, 412:712] = 80
    sizes = Counter([(900, 200, 300), (900, 220, 300)])
    out = dict(tiles(a, sizes))
    assert out["crop"].shape[2] == 200 and out["zoom"].shape[2] == 300
    assert distances(out["crop"]) == [10, 20, 30]
    assert distances(out["zoom"]) == [0, 0, 0]
    assert sizes[900, 200, 300] == 0
    print("panel_spread self-test OK")


def main():
    ledger = json.loads((BLIND / "ledger.json").read_text())
    inputs, _ = split.load()
    for part, items in inputs.items():
        sizes = dimensions(part, items)
        groups = defaultdict(list)
        for row in ledger[part]:
            if row["task"] == "person holding an object":
                continue  # calibration panels
            with Image.open(BLIND / (row["panel"] + ".jpg")) as im:
                assert im.height == 1160
                # Exclude eight rows at either edge of the 640 px crop row.
                image = np.array(im)[528:1152]
            groups[image[:, :128].tobytes()].append(image)
        assert len(groups) == 20 and all(len(g) == 3 for g in groups.values())
        result = defaultdict(list)
        for images in groups.values():
            for label, tile in tiles(images, sizes):
                result[label].append(distances(tile))
        assert not any(sizes.values())
        for label, values in result.items():
            q = np.percentile(values, [25, 50, 75], axis=0)
            print(part, label, "rows Q1/median/Q3, columns nearest/middle/farthest")
            print(q.round(3))
            print("identical pairs", int((np.array(values) == 0).sum()))
        if "zoom" in result:
            delta = np.array(result["zoom"])[:, 1] - np.array(result["crop"])[:, 1]
            print("larger median distance on zoom", int((delta > 0).sum()), "of", len(delta))
            print("median paired difference", round(float(np.median(delta)), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    if parser.parse_args().self_test:
        self_test()
    else:
        main()

"""Exploratory arm localisation on E3, COCO val2017 and PoPArt val."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
E3 = ROOT / "runs/e3"
JOINTS = ("shoulder", "elbow", "wrist")


def scale(points):
    return float(np.linalg.norm(points[5:7] - points[11:13], axis=1).mean())


def external(cache, domain):
    filename = "person_keypoints_val2017.json" if domain == "coco" else "popart.json"
    data = json.loads((cache / filename).read_text())
    images = {im["id"]: im for im in data["images"]}
    counts = Counter(a["image_id"] for a in data["annotations"])
    selected = []
    for a in sorted(data["annotations"], key=lambda a: a["image_id"]):
        i = a["image_id"]
        side = i % 2
        idx = [5 + side, 7 + side, 9 + side]
        if "keypoints" not in a:
            continue
        kp = np.array(a["keypoints"]).reshape(-1, 3)
        xy = kp[:, :2]
        if (counts[i] != 1 or a["iscrowd"] or a["bbox"][3] < 180
                or not (kp[idx + [5, 6, 11, 12], 2] == 2).all() or scale(xy) < 55):
            continue
        im = images[i]
        selected.append(dict(case=f"{domain}_{i}", side=side, box=a["bbox"],
                             xy=xy[idx], torso=scale(xy), file=im["file_name"],
                             size=(im["width"], im["height"]), visible=True))
    return selected[:30]


def render(case):
    import cv2

    folder = E3 / "scenes" / case
    scene = json.loads((folder / "scene.json").read_text())
    person = scene["persons"][scene["target"]]
    arm = scene["arm"]
    keys = [j + "_" + arm for j in JOINTS]
    joints = person["joints_2d_before"]
    xy = np.array([joints[k] for k in keys])
    xyz = np.array([person["joints_before"][k] for k in keys])
    torso = np.mean([np.linalg.norm(np.subtract(joints["shoulder_" + s], joints["hip_" + s]))
                     for s in "LR"])
    parts = json.loads((folder / "graph_before.json").read_text())["parts"]
    ids = np.asarray(Image.open(folder / "graph_before_id.png").convert("RGB"))
    all_people, target, elbow, wrist = np.zeros((4, *ids.shape[:2]), bool)
    for part in parts:
        if part["kind"] not in ("body", "cloth"):
            continue
        color = np.array(part["colour"], dtype=np.int32)
        pixels = cv2.inRange(ids, color - 3, color + 3).astype(bool)
        all_people |= pixels
        if part["instance"] != person["inst"]:
            continue
        target |= pixels
        if part["side"] == arm:
            if part["part"] in ("upper_arm", "forearm"):
                elbow |= pixels
            if part["part"] in ("forearm", "hand"):
                wrist |= pixels

    visible = all(mask[y-2:y+3, x-2:x+3].sum() >= 13
                  for mask, (x, y) in zip((elbow, wrist), np.rint(xy[1:]).astype(int)))
    return dict(case=case, side="LR".index(arm), xy=xy, torso=float(torso),
                xyz=xyz, visible=visible, box=cv2.boundingRect(target.astype("uint8")),
                file=folder / "source.png", size=ids.shape[1::-1], masks=(all_people, wrist))


def crop_box(box, size):
    x, y, w, h = box
    return (max(0, int(x - w/8)), max(0, int(y - h/8)),
            min(size[0], int(np.ceil(x + 9*w/8))), min(size[1], int(np.ceil(y + 9*h/8))))


def patch(point, size, sign, shape):
    start = np.rint(point + size * np.array([sign * .15, 0]) - size/2).astype(int)
    return tuple(map(int, np.r_[np.maximum(start, 0), np.minimum(start + size, shape)]))


def empty_patch(mask, rect):
    import cv2

    x, y, r, b = rect
    w, h = r - x, b - y
    a = cv2.integral(mask.astype("uint8"))
    sums = a[h:, w:] - a[h:, :-w] - a[:-h, w:] + a[:-h, :-w]
    if sums.min() == 0:
        y, x = map(int, np.unravel_index(sums.argmin(), sums.shape))
        return x, y, x + w, y + h
    return None


def angle(points):
    u, v = points[[0, 2]] - points[1]
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v)), u @ v)))


def examples(cache):
    for domain in ["e3", "coco", "art"]:
        cases = (map(render, json.loads((E3 / "cases.json").read_text())["ids"])
                 if domain == "e3" else external(cache, domain))
        for i, c in enumerate(cases):
            path = c["file"] if domain == "e3" else cache / domain / c["file"]
            im = Image.open(path).convert("RGB")
            assert im.size == c["size"], (path, im.size, c["size"])
            box = crop_box(c["box"], im.size)
            im = im.crop(box)
            xy = c["xy"] - box[:2]
            assert (xy >= 0).all() and (xy < im.size).all(), (path, xy, im.size)
            rects = {"clean": None}
            for label, joint, fraction in [("wrist", 2, .4), ("large", 2, .85), ("elbow", 1, .4)]:
                rects[label] = patch(xy[joint], round(fraction*c["torso"]), (-1)**i, im.size)
            if domain == "e3":
                x, y, r, b = box
                people, distal = (m[y:b, x:r] for m in c["masks"])
                control = empty_patch(people, rects["wrist"])
                if control:
                    rects["control"] = control
            common = dict(case=c["case"], group=domain if c["visible"] else "hidden",
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          side="LR"[c["side"]], crop=list(box), torso=c["torso"],
                          truth=xy.tolist(), angle_gt=angle(c["xyz"]) if domain == "e3" else None)
            for label, rect in rects.items():
                image = im.copy()
                covered = None
                if rect:
                    image.paste((128, 128, 128), rect)
                    if domain == "e3" and distal.any():
                        x, y, r, b = rect
                        covered = float(distal[y:b, x:r].sum() / distal.sum())
                yield dict(**common, condition=label, rect=rect, covered=covered), image


def score(xy, gt, torso):
    if xy is None:
        return [False]*3
    return (np.linalg.norm(np.subtract(xy, gt), axis=1) <= .2*torso).tolist()


def self_test():
    gt = np.array([[0, 0], [1, 0], [1, 1]])
    assert all(score(gt, gt, 10)) and not any(score(None, gt, 10))
    assert score(gt + [[0, 0], [0, 2], [0, 2.01]], gt, 10) == [True, True, False]
    xyz = np.c_[gt, np.zeros(3)]
    assert angle(xyz) == 90 and angle(3*xyz + 5) == 90
    assert angle(np.array([[0, 0, 0], [0, 1, 0], [0, 2, 0]])) == 180
    assert crop_box((10, 20, 40, 80), (52, 120)) == (5, 10, 52, 110)
    assert patch(np.array([1, 5]), 4, 1, (10, 10)) == (0, 3, 4, 7)
    mask = np.ones((6, 8), bool)
    assert empty_patch(mask, (0, 0, 2, 2)) is None
    mask[1:3, 2:4] = False
    assert empty_patch(mask, (0, 0, 2, 2)) == (2, 1, 4, 3)
    print("pose_probe self-test passed")


def check(cache):
    counts = Counter()
    for meta, im in examples(cache):
        gt = np.asarray(meta["truth"])
        xy = gt / im.size * im.size
        assert np.allclose(xy, gt) and all(score(xy, gt, meta["torso"]))
        if meta["condition"] in ("wrist", "large", "elbow"):
            x, y, r, b = meta["rect"]
            u, v = gt[1 if meta["condition"] == "elbow" else 2]
            assert x <= u < r and y <= v < b
        if meta["condition"] == "control":
            assert not meta["covered"]
        counts[meta["group"], meta["condition"]] += 1
        if meta["group"] == "hidden" and meta["condition"] == "clean":
            print(meta["case"])
    assert [counts[g, "clean"] for g in ("e3", "hidden", "coco", "art")] == [27, 3, 30, 30]
    print(counts)


def vitpose(cache):
    import torch
    from transformers import AutoImageProcessor, VitPoseForPoseEstimation

    folder = cache / "vitpose-plus-base"
    proc = AutoImageProcessor.from_pretrained(str(folder), local_files_only=True)
    model = VitPoseForPoseEstimation.from_pretrained(str(folder), local_files_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.eval().to(device)
    print("ViTPose++", device, flush=True)

    @torch.inference_mode()
    def estimate(im, side):
        boxes = [[[0, 0, *im.size]]]
        inputs = proc(images=im, boxes=boxes, return_tensors="pt").to(device)
        outputs = model(**inputs, dataset_index=torch.tensor([0], device=device))
        pred = proc.post_process_pose_estimation(outputs, boxes=boxes)[0][0]
        idx = [5+side, 7+side, 9+side]
        return pred["keypoints"][idx].tolist(), pred["scores"][idx].tolist(), None

    return estimate


def mediapipe(cache):
    import mediapipe as mp

    opts = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(cache / "pose_landmarker_full.task")),
        num_poses=1)
    model = mp.tasks.vision.PoseLandmarker.create_from_options(opts)

    def estimate(im, side):
        pred = model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(im)))
        if not pred.pose_landmarks:
            return None, None, None
        idx = [11+side, 13+side, 15+side]
        lm = [pred.pose_landmarks[0][i] for i in idx]
        world = [pred.pose_world_landmarks[0][i] for i in idx]
        return ([[p.x * im.width, p.y * im.height] for p in lm], [p.visibility for p in lm],
                angle(np.array([[p.x, p.y, p.z] for p in world])))

    estimate.close = model.close
    return estimate


def run(cache, out):
    out.mkdir(exist_ok=True, parents=True)
    for model in (vitpose, mediapipe):
        path = out / (model.__name__ + ".jsonl")
        done = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        estimate = None
        with ExitStack() as stack, path.open("a") as f:
            for i, (meta, im) in enumerate(examples(cache)):
                if i < len(done):
                    assert all(done[i][k] == v for k, v in json.loads(json.dumps(meta)).items())
                    continue
                if estimate is None:
                    estimate = model(cache)
                    if model is mediapipe:
                        stack.callback(estimate.close)
                xy, conf, a = estimate(im, "LR".index(meta["side"]))
                row = dict(**meta, prediction=xy, scores=conf, angle=a,
                           hits=score(xy, meta["truth"], meta["torso"]))
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                if i % 50 == 0:
                    print(model.__name__, i, meta["case"], flush=True)


def records(out, name):
    rows = [json.loads(s) for s in (out / (name + ".jsonl")).read_text().splitlines()]
    index = {}
    for row in rows:
        key = row["case"], row["condition"]
        assert key not in index
        assert row["hits"] == score(row["prediction"], row["truth"], row["torso"])
        index[key] = row
    assert len(index) == 390
    return index


def summary(out):
    import csv

    header = ("model group condition n shoulder elbow wrist lost gained missed paired3d "
              "clean_median_deg median_deg median_distal_covered elbow_clear_n "
              "clear_clean_wrist clear_wrist score_ge_08 high_wrong")
    with (out / "summary.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        for name in ("vitpose", "mediapipe"):
            rows = records(out, name)
            for group in ("e3", "hidden", "coco", "art"):
                for condition in ("clean", "wrist", "large", "elbow", "control"):
                    now = [r for r in rows.values()
                           if r["group"] == group and r["condition"] == condition]
                    if not now:
                        continue
                    clean = [rows[r["case"], "clean"] for r in now]
                    prev = np.array([r["hits"][2] for r in clean])
                    hits = np.array([r["hits"] for r in now])
                    lost = (prev & ~hits[:, 2]).sum()
                    gained = (~prev & hits[:, 2]).sum()
                    missed = sum(r["prediction"] is None for r in now)
                    pairs = [(a, b) for a, b in zip(clean, now)
                             if None not in (a["angle_gt"], a["angle"], b["angle"])]
                    errors = [round(float(np.median([abs(r["angle"] - r["angle_gt"])
                                                     for r in subset])), 2)
                              for subset in zip(*pairs)] if pairs else ["", ""]
                    areas = [r["covered"] for r in now if r["covered"] is not None]
                    area = round(float(np.median(areas)), 4) if areas else ""
                    # Post hoc sensitivity to simultaneous coverage of the elbow centre.
                    clear = []
                    if condition in ("wrist", "large"):
                        for a, b in zip(clean, now):
                            x, y, right, bottom = b["rect"]
                            u, v = b["truth"][1]
                            if not (x <= u < right and y <= v < bottom):
                                clear.append((a["hits"][2], b["hits"][2]))
                    subset = [len(clear), *map(sum, zip(*clear))] if clear else [""]*3
                    high = [r for r in now if r["scores"] and r["scores"][2] >= .8]
                    writer.writerow([name, group, condition, len(now), *hits.sum(axis=0),
                                     lost, gained, missed, len(pairs), *errors, area, *subset,
                                     len(high), sum(not r["hits"][2] for r in high)])


def panel(cache, out, ids, dest):
    models = [records(out, name) for name in ("vitpose", "mediapipe")]
    cols = ["clean", "wrist", "large", "elbow", "control"]
    if not all(case.startswith("e3_") for case in ids):
        cols.pop()
    w, h = 216, 282
    canvas = Image.new("RGB", (len(cols)*w, 30+len(ids)*h), "#151b24")
    pen = ImageDraw.Draw(canvas)
    for i, (title, color) in enumerate(zip(["Truth", "ViTPose++", "MediaPipe"],
                                            ["white", "cyan", "orange"])):
        pen.text((12+i*130, 7), title, fill=color)
    for meta, im in examples(cache):
        case, label = meta["case"], meta["condition"]
        if case not in ids or label not in cols:
            continue
        x, y = cols.index(label)*w, 30+ids.index(case)*h
        key = case, label
        rows = [model[key] for model in models]
        for row in rows:
            assert all(row[k] == v for k, v in json.loads(json.dumps(meta)).items())
        im_size = im.size
        im.thumbnail((w-4, h-22))
        orig = np.array([x+(w-im.width)//2, y+19])
        canvas.paste(im, tuple(orig))
        pen.text((x+6, y+1), case+" "+label + (" (MP miss)" if not rows[1]["prediction"] else ""))
        for points, color, radius in zip([meta["truth"], *(r["prediction"] for r in rows)],
                                         ["white", "cyan", "orange"], [6, 4, 2]):
            if not points:
                continue
            pts = list(map(tuple, np.rint(np.array(points) * im.size / im_size + orig).astype(int)))
            pen.line(pts, fill=color, width=1)
            for a, b in pts:
                pen.ellipse((a-radius, b-radius, a+radius, b+radius), outline=color, width=2)
    canvas.save(dest, quality=94, subsampling=0)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("/data/cache/rf_pose"))
    p.add_argument("--out", type=Path, default=ROOT / "runs/pose_probe")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--files", choices=["art", "coco"], help="Print selected filenames")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--summary", action="store_true")
    mode.add_argument("--panel", nargs="+", metavar="CASE")
    p.add_argument("--dest", type=Path)
    args = p.parse_args()
    if args.self_test:
        self_test()
    elif args.files:
        for c in external(args.cache, args.files):
            print(c["file"])
    elif args.check:
        check(args.cache)
    elif args.run:
        run(args.cache, args.out)
    elif args.summary:
        summary(args.out)
    elif args.panel:
        if not args.dest:
            p.error("--panel needs --dest")
        panel(args.cache, args.out, args.panel, args.dest)


if __name__ == "__main__":
    main()

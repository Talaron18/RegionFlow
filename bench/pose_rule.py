"""Skeleton and grip rules for drafts (MODERN_BASE_EVAL "Skeleton and grip test"). They change the SPEC of a draft (where
the shoulder, elbow and object go); the frozen drawing rule (bench/drafts.py) still draws it.

Shoulder: people lift the shoulder with the arm. LIFT = how far, in upper-arm lengths, at an upper-arm elevation of
  0 (hanging) .. 180 degrees (straight up). Mean of two measurements on COCO train2017 people (--fit):
  one arm up against the person's other, hanging arm (includes trunk lean), and both arms up against both hanging,
  from the ear height (no lean, few people). They differ by about 2x; the spread is reported, not hidden.
Arm: a bent arm keeps its hand and object, and two-bone inverse kinematics finds the elbow (bone lengths and side stay).
  A nearly straight arm (reach >= STRAIGHT of its length) moves as a whole with the shoulder, object included; holding
  its hand still would bend the elbow sharply.
Object: the hand holds an edge, a handle or a bar, or lies under a ball, instead of the middle of a large object.

    python bench/pose_rule.py --fit person_keypoints_train2017.json     # COCO annotations; prints the curves
    python bench/pose_rule.py --joints pose_landmarker_heavy.task       # needs mediapipe; writes bench/pose_joints.json
    python bench/pose_rule.py --self-test
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import drafts as D  # noqa: E402

JOINTS = Path("bench/pose_joints.json")
ELEV = (0, 30, 45, 75, 105, 150, 180)
LIFT_ONE = (0, 0, 0.055, 0.148, 0.26, 0.33, 0.33)
LIFT_BOTH = (0, 0, 0.049, 0.073, 0.133, 0.139, 0.139)
LIFT = tuple((a + b) / 2 for a, b in zip(LIFT_ONE, LIFT_BOTH))
STRAIGHT = 0.90
LARGE = ("book", "ball", "trophy", "helmet")


def lift(deg, curve=LIFT):
    return float(np.interp(deg, ELEV, curve))


def elevation(v, up):
    """Degrees between an upper arm and hanging straight down along the trunk."""
    v, up = np.asarray(v, float), np.asarray(up, float)
    return math.degrees(math.acos(max(-1.0, min(1.0, float(-(v @ up) / (np.linalg.norm(v) * np.linalg.norm(up)))))))


def trunk_up(j):
    u = sum(np.array(j[k][:2]) for k in ("l_shoulder", "r_shoulder")) - sum(np.array(j[k][:2]) for k in ("l_hip", "r_hip"))
    return u / np.linalg.norm(u)


def solve_elbow(S, W, l1, l2, old):
    """Elbow for shoulder S and wrist W with bone lengths l1, l2, on the same side of S-W as `old`. Out of reach: both
    bones are scaled alike."""
    S, W, old = (np.asarray(p, float) for p in (S, W, old))
    d = max(1e-6, float(np.linalg.norm(W - S)))
    lo, hi = abs(l1 - l2) * 1.001, (l1 + l2) * 0.999
    k = d / hi if d > hi else d / lo if 0 < d < lo else 1.0
    l1, l2 = l1 * k, l2 * k
    a = (l1 * l1 - l2 * l2 + d * d) / (2 * d)
    h = math.sqrt(max(0.0, l1 * l1 - a * a))
    e = (W - S) / d
    n = np.array([-e[1], e[0]])
    side = 1.0 if (old - S) @ n >= 0 else -1.0
    return S + e * a + n * h * side


def move_shoulder(spec, j):
    """(new spec, facts). j: measured joints of the SOURCE photo (pose_joints.json)."""
    s = copy.deepcopy(spec)
    a, up = s["arm"], trunk_up(j["kp"])
    S, L, W = (np.array(p, float) for p in a["pts"])
    old, new = j["elevation"], elevation(L - S, up)
    shift = lift(new) - lift(old)
    S2 = S + up * a["unit"] * shift
    l1, l2 = float(np.linalg.norm(L - S)), float(np.linalg.norm(W - L))
    whole = float(np.linalg.norm(W - S)) >= STRAIGHT * (l1 + l2)
    if whole:
        L2, W = L + S2 - S, W + S2 - S
        a["hand"], s["obj"]["at"] = ([round(float(v), 1) for v in np.array(q, float) + S2 - S] for q in (a["hand"], s["obj"]["at"]))
    else:
        L2 = solve_elbow(S2, W, l1, l2, L)
    a["pts"] = [[round(float(v), 1) for v in p] for p in (S2, L2, W)]
    off = float(np.linalg.norm(np.array(j["kp"][f"{j['side']}_shoulder"][:2]) - S) / a["unit"])
    return s, {"old_elevation": round(old), "new_elevation": round(new), "shift": round(shift, 3), "arm": "whole" if whole else "elbow", "hand_vs_measured": round(off, 2),
               "shift_one_arm": round(lift(new, LIFT_ONE) - lift(old, LIFT_ONE), 3),
               "shift_both_arms": round(lift(new, LIFT_BOTH) - lift(old, LIFT_BOTH), 3)}


def hand_middle(spec):
    a = spec["arm"]
    return (np.array(a["pts"][2], float) + np.array(a["hand"], float)) / 2


def grip_edge(spec, pose):
    """The same arm; a large object is moved so that the middle of the hand lies on an edge, handle or bar.
      book  : bent at the chest -> its near side edge; held out -> its lower edge; lowered -> its upper edge
      ball  : the hand under it (lowered: the hand on top would drop it, so beside it)
      trophy: the near handle (held by the stem it would rise into the face)       helmet: the face-mask bars, the shell hanging below"""
    s = copy.deepcopy(spec)
    a, o = s["arm"], s["obj"]
    if o["kind"] not in LARGE:
        raise ValueError(o["kind"])
    c, unit = hand_middle(s), a["unit"]
    size = D.REAL_SIZE[o["kind"]][0] * unit / D.UPPER_ARM_M
    low, chest = pose.startswith("lowered"), pose.startswith("bent")
    side = 1.0 if a["hand"][0] >= a["pts"][2][0] else -1.0          # where the hand points, left or right
    if o["kind"] == "book":
        o["angle"] = 0
        off = (side * 0.36 * size, 0.0) if chest else (0.0, 0.5 * size) if low else (0.0, -0.5 * size)
        o["flip"] = bool(chest and side < 0)                         # the closed spine towards the hand's side
    elif o["kind"] == "ball":
        off = (side * 0.5 * size, 0.0) if low else (side * 0.12 * size, -0.48 * size)
    elif o["kind"] == "trophy":
        off = (side * 0.57 * size, 0.15 * size)
    else:
        o["angle"], off = -90, (-0.2 * size, 0.66 * size)
    o["at"] = [round(float(c[0] + off[0]), 1), round(float(c[1] + off[1]), 1)]
    return s


# ---------------------------------------------------------------- measurements
def fit(path):
    A = [a for a in json.loads(Path(path).read_text())["annotations"]
         if not a["iscrowd"] and a["num_keypoints"] >= 8 and a["area"] > 96 * 96]
    K = np.array([a["keypoints"] for a in A], float).reshape(-1, 17, 3)

    def frame(need):
        k = K[(K[:, need, 2] == 2).all(1)]
        P = k[..., :2]
        ms, mh = (P[:, 5] + P[:, 6]) / 2, (P[:, 11] + P[:, 12]) / 2
        T, w = np.linalg.norm(ms - mh, axis=1), np.linalg.norm(P[:, 5] - P[:, 6], axis=1)
        T = np.maximum(T, 1e-6)
        up = (ms - mh) / T[:, None]
        g = (T > 40) & (w / T > 0.5) & (w / T < 1.1) & (up[:, 1] < -0.85)    # upright, roughly facing or facing away
        P, T, up, ms = P[g], T[g], up[g], ms[g]
        el = {}
        for n, (s, e) in {"l": (5, 7), "r": (6, 8)}.items():
            v = P[:, e] - P[:, s]
            el[n] = np.degrees(np.arccos(np.clip(-(v * up).sum(1) / np.maximum(1e-6, np.linalg.norm(v, axis=1)), -1, 1)))
        return P, T, up, ms, el

    P, T, up, ms, el = frame([5, 6, 7, 8, 11, 12])
    ua = np.median(np.concatenate([(np.linalg.norm(P[:, e] - P[:, s], axis=1) / T)[el[n] < 30]
                                   for n, (s, e) in {"l": (5, 7), "r": (6, 8)}.items()]))
    h = {n: ((P[:, s] - ms) * up).sum(1) / T for n, s in {"l": 5, "r": 6}.items()}
    x = np.concatenate([el["l"][el["r"] < 30], el["r"][el["l"] < 30]])
    y = np.concatenate([(h["l"] - h["r"])[el["r"] < 30], (h["r"] - h["l"])[el["l"] < 30]]) / ua
    print(f"one arm up, other hanging ({len(x)} arms); upper arm = {ua:.3f} trunk lengths")
    for lo in range(0, 180, 20):
        m = (x >= lo) & (x < lo + 20)
        if m.sum() > 9:
            q = np.percentile(y[m], [25, 50, 75])
            print(f"  {lo:3d}-{lo + 20:3d} deg  n={m.sum():5d}  lift {q[1]:+.3f}  (middle half {q[0]:+.2f} .. {q[2]:+.2f})")
    P, T, up, ms, el = frame([3, 4, 5, 6, 7, 8, 11, 12])
    ear = (((P[:, 3] + P[:, 4]) / 2 - ms) * up).sum(1) / T
    lo_, hi_ = np.minimum(el["l"], el["r"]), np.maximum(el["l"], el["r"])
    r0 = np.median(ear[hi_ < 30])
    print(f"both arms up, from the ear height (both hanging: n={(hi_ < 30).sum()}, ear {r0:.3f} trunk lengths)")
    for p, q in ((30, 60), (60, 90), (90, 120), (120, 180)):
        m = (lo_ >= p) & (hi_ < q)
        if m.sum() > 9:
            r = np.median(ear[m])
            print(f"  {p:3d}-{q:3d} deg  n={m.sum():5d}  lift {(r0 - r) / (1 + r) / ua:+.3f}")
    print("used:", dict(zip(ELEV, [round(v, 3) for v in LIFT])))


NAMES = {"nose": 0, "l_ear": 7, "r_ear": 8, "l_shoulder": 11, "r_shoulder": 12, "l_elbow": 13, "r_elbow": 14, "l_wrist": 15,
         "r_wrist": 16, "l_hip": 23, "r_hip": 24}


def joints(task):
    """Joints of the target person in the 60 source photos with MediaPipe (heavy). The person and side are those whose
    shoulder and wrist lie nearest to the draft's shoulder and the marked old hand. Elevation is taken in 3D."""
    import mediapipe as mp  # noqa: PLC0415
    from mediapipe.tasks.python import BaseOptions, vision  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    from fresh_run import load  # noqa: PLC0415
    det = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=task), num_poses=4, min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3))
    cases, specs = load()
    out = {}
    for c in [c for c in cases if c["group"] == "move"]:
        im = Image.open(c["image"]).convert("RGB")
        W, H = im.size
        sh, unit, best = specs[c["id"]]["arm"]["pts"][0], specs[c["id"]]["arm"]["unit"], None
        for k in (None, 3.2, 4.5, 7):
            x0, y0, x1, y1 = (0, 0, W, H) if k is None else (
                max(0, int(sh[0] - k * unit)), max(0, int(sh[1] - k * unit)),
                min(W, int(sh[0] + k * unit)), min(H, int(sh[1] + 1.3 * k * unit)))
            crop = np.ascontiguousarray(np.asarray(im)[y0:y1, x0:x1])
            r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
            for L, V in zip(r.pose_landmarks, r.pose_world_landmarks):
                kp = {n: [L[j].x * (x1 - x0) + x0, L[j].y * (y1 - y0) + y0, L[j].visibility] for n, j in NAMES.items()}
                w3 = {n: np.array([V[j].x, V[j].y, V[j].z]) for n, j in NAMES.items()}
                for s in "lr":
                    e = (math.dist(kp[f"{s}_shoulder"][:2], sh) + math.dist(kp[f"{s}_wrist"][:2], c["old_hand_xy"])) / unit
                    if best is None or e < best["error"]:
                        up = w3["l_shoulder"] + w3["r_shoulder"] - w3["l_hip"] - w3["r_hip"]
                        best = {"side": s, "error": round(e, 3), "kp": {n: [round(float(q), 2) for q in v] for n, v in kp.items()},
                                "elevation": round(elevation(w3[f"{s}_elbow"] - w3[f"{s}_shoulder"], up), 1)}
        out[c["id"]] = best
        print(c["id"], best and (best["side"], best["error"], best["elevation"]))
    JOINTS.write_text(json.dumps(out, indent=0))


def self_test():
    assert lift(0) == lift(30) == 0 and all(b >= a for a, b in zip(LIFT, LIFT[1:]))
    assert abs(elevation((0, 1), (0, -1))) < 1e-6 and abs(elevation((1, 0), (0, -1)) - 90) < 1e-6
    e = solve_elbow((0, 0), (0, 10), 7, 6, (5, 5))
    assert abs(np.hypot(*e) - 7) < 1e-6 and abs(math.dist(e, (0, 10)) - 6) < 1e-6 and e[0] > 0
    e = solve_elbow((0, 0), (0, 30), 7, 6, (5, 5))                      # out of reach: straight, scaled
    assert abs(e[1] - 30 * 7 / 13) < 0.2
    kp = {"l_shoulder": [80, 100, 1], "r_shoulder": [40, 100, 1], "l_hip": [75, 200, 1], "r_hip": [45, 200, 1]}
    sp = {"arm": {"pts": [[80, 100], [110, 140], [80, 180]], "hand": [80, 215], "unit": 50}, "obj": {"kind": "mug", "at": [80, 215], "angle": 0}}
    s, f = move_shoulder(sp, {"kp": kp, "side": "l", "elevation": 160.0})
    assert s["arm"]["pts"][0][1] > 100 and s["arm"]["pts"][2] == [80, 180] and sp["arm"]["pts"][0] == [80, 100] and f["shift"] < -0.2
    s, f = move_shoulder(sp, {"kp": kp, "side": "l", "elevation": 36.87})
    assert f["shift"] == 0 and math.dist(s["arm"]["pts"][1], [110, 140]) < 0.2 and f["arm"] == "elbow"   # nothing to change
    sp["arm"]["pts"] = [[80, 100], [82, 150], [80, 200]]
    s, f = move_shoulder(sp, {"kp": kp, "side": "l", "elevation": 160.0})
    d = s["arm"]["pts"][0][1] - 100
    assert f["arm"] == "whole" and d > 5 and abs(s["arm"]["hand"][1] - 215 - d) < 0.2 and abs(s["obj"]["at"][1] - 215 - d) < 0.2
    from e1y_maps import raster  # noqa: PLC0415,F401
    for kind in LARGE:
        for pose in ("bent in front of the chest", "held out forward", "lowered at the side, slightly forward"):
            q = {"arm": {"pts": [[300, 200], [340, 300], [420, 320]], "hand": [454, 322], "unit": 100}, "obj": {"kind": kind, "at": [437, 321], "angle": 0}}
            g = grip_edge(q, pose)
            _, ob = D.draft(g, (800, 800))
            c = hand_middle(g).astype(int)
            near = ob[c[1] - 9:c[1] + 10, c[0] - 9:c[0] + 10]
            assert near.any() and not near.all(), (kind, pose, "the hand is not on an edge")
            assert g["arm"] == q["arm"]
    print("pose_rule self-test OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit")
    ap.add_argument("--joints")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test()
    elif a.fit:
        fit(a.fit)
    elif a.joints:
        joints(a.joints)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()

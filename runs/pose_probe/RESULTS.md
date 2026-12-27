# Can a pose estimator recover a covered wrist?

**23 December 2026 · Exploratory, frozen weights, 90 source images, 780 model calls.** Both estimators lost at least five net wrist hits under large covers in **each** primary cohort. That triggers the [rule set before inference](../../MODERN_BASE_EVAL.md#pose-probe--23-december-2026--exploratory-rule-before-inference). Use the original image for visible joints. Treat hidden wrists as uncertain during planning.

## Wrist hits

Each entry counts images within 20% of the projected torso length. Missed detections count as failures. The same arm is tested across columns. “Small” and “large” cover the wrist with squares of side 40% and 85% of torso length. “Elbow” moves the small intervention to the elbow. “Background” uses an area-matched patch away from all people.

| Model and source | N | Clean | Small | Large | Elbow | Background |
|---|---:|---:|---:|---:|---:|---:|
| ViTPose++ · E3 visible | 27 | 27 | 21 | 11 | 27 | 27 |
| ViTPose++ · COCO photos | 30 | 29 | 22 | 11 | 28 | — |
| ViTPose++ · PoPArt paintings | 30 | 24 | 13 | 9 | 23 | — |
| MediaPipe Full · E3 visible | 27 | 27 | 15 | 6 | 23 | 27 |
| MediaPipe Full · COCO photos | 30 | 25 | 7 | 3 | 13 | — |
| MediaPipe Full · PoPArt paintings | 30 | 9 | 2 | 1 | 8 | — |

No clean wrist miss became a hit under either wrist cover in these six rows. The E3 squares covered a median 46.9% and 88.7% of visible forearm plus hand pixels. The background control cost zero wrist hits. Among the three E3 sources failing the initial visibility check (006, 016, 031), clean wrist hits were 3/3 and 2/3 respectively. These three do not establish robustness to natural occlusion.

**Detection and localisation differ.** On unaltered paintings MediaPipe returned no person in 18/30 and located the wrist in 9 of the 12 detections. ViTPose++ received the whole padded crop as a known person box and always returned coordinates. It missed six wrists. On COCO the corresponding MediaPipe counts were one missing person and 25 hits in 29 detections. This comparison includes different detection pipelines. It cannot isolate style from case mix, training exposure or annotation differences.

**Good 2D points can hide poor depth.** On clean visible E3, MediaPipe hit all three 2D landmarks in 27/27. Median absolute error in the 3D shoulder–elbow–wrist angle was 15.32°. With the large cover, two detections were lost. On the remaining 25 matched cases the median went from 15.32° to 18.98°. This is one internal angle. The shoulder elevation used in the draft planner is a different quantity.

### Follow-up checks on saved predictions

- The large patch sometimes hides both joints. Restricting to cases where the elbow centre stayed outside it, ViTPose++ wrist hits still fell from 16 to 9 of 16 on E3, 13 to 5 of 14 on COCO and 13 to 7 of 15 on PoPArt. The patch can still cover nearby arm pixels.
- On COCO under the large cover, ViTPose++ was wrong on 3 of the 4 wrists with score ≥0.8. MediaPipe was wrong on all 3 wrists with visibility ≥0.8. These small, post hoc subsets warn against automatic acceptance. The two scores have different meanings.
- In the overlays, E3 002 loses the raised wrist under the large patch while the background patch leaves it intact. In 013 the orange prediction moves toward the second person's head. On the locally inspected art 060 the person is missed by MediaPipe even before covering the wrist. On COCO 10764 the two arms overlap in projection and the clean estimates disagree.

![White truth, cyan ViTPose++, orange MediaPipe. Two visible and two naturally occluded E3 sources.](overlays.jpg)

**Scope.** The blocks give a location cue and remove visual evidence artificially. These are selected validation images with annotated person boxes. The test says little about unseen artists, real object occlusion or hidden clothing. No SMPL-X fit, target pose, editor, training or RL was evaluated. The [pending shoulder experiment](../../bench/pose_rule.py) already measures joints on the original, searches multiple crops and people, and uses draft hints. Its documented Heavy setup differs from Full here. Keep those drafts unchanged.

## Reproduce and inspect

[Summary CSV](summary.csv) includes shoulder and elbow counts, lost and gained wrist hits, missed poses and matched median angle errors. Columns from `elbow_clear_n` onward are post hoc. [ViTPose++](vitpose.jsonl) and [MediaPipe](mediapipe.jsonl) rows include image SHA-256, case, side, crop, square, truth, prediction and scores. Points are shoulder, elbow, wrist in crop pixels. Crop corners use original pixels. The right and bottom bounds are exclusive.

Used Python 3.11, NumPy, Pillow, OpenCV, Torch 2.6.0+cu124, Transformers 5.16.1 on RTX 3090 Ti, and MediaPipe 0.10.33 on CPU with EGL and GLES2. Set up the following under `/data/cache/rf_pose` or pass `--cache`. External images and weights stay outside Git.

- [COCO validation annotations](https://huggingface.co/datasets/merve/coco/blob/main/annotations/person_keypoints_val2017.json) as `person_keypoints_val2017.json`. Put the selected val2017 JPEGs in `coco/` from `https://s3.amazonaws.com/images.cocodataset.org/val2017/`.
- [PoPArt](https://zenodo.org/records/7516230) validation annotations from `annotations/person_keypoints_val.json` as `popart.json`, selected `images/val/` files in `art/`. Use `--files coco` or `--files art` after installing the annotations to list filenames.
- [ViTPose++ base](https://huggingface.co/usyd-community/vitpose-plus-base/tree/92be54d7a29e42fad47b6e2ca01dd9e685a61e0d) config, preprocessor config and safetensors in `vitpose-plus-base/`. [MediaPipe Full v1](https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task) as `pose_landmarker_full.task`.

```bash
python bench/pose_probe.py --self-test
python bench/pose_probe.py --check
python bench/pose_probe.py --run --out tmp/probe_replication
python bench/pose_probe.py --summary --out tmp/probe_replication
python bench/pose_probe.py --panel e3_002 e3_013 e3_016 e3_031 --dest tmp/check.jpg --out tmp/probe_replication
```

The default output path holds the completed run. Use a new directory for replication. Summary regeneration only needs the two JSONL files and Python dependencies. The first MediaPipe run failed to load shared libraries before predicting. After supplying compatible libraries, it emitted an ROI warning and a teardown exception after saving all 390 rows. Both model logs were checked against every input and re-scored. Explicit model closure was added and tested separately. No predictions were rerolled.

# Fresh arm-edit photos

**80 evaluation inputs selected on 23 December 2026.** Use the original JPEGs for masks and drafts. The cyan rings on the review sheets point to the source hand. They appear only on the sheets.

| Group | Files | Review sheets | Intended edit |
|---|---|---|---|
| Move | [M001–M060](move/) | [1–20](sheet_1.jpg) · [21–40](sheet_2.jpg) · [41–60](sheet_3.jpg) | Move the marked arm so its old position can be inspected. Put a one-handed object in the new grip. |
| Stay | [S001–S020](stay/) | [1–20](sheet_4.jpg) | Keep the shoulder, elbow and wrist in place. Allow the fingers to close around the object. |

## Annotation handoff

Use [cases.json](cases.json) for the case order, paths, dimensions, person descriptions and hand locations. Paths start at the repository root. Each `old_hand_xy` is a manually checked point near the palm in source pixels, measured from the top left with x increasing rightward and y downward. Left and right in the text refer to the viewer. Trace the arm back to the shoulder to establish ownership. The point alone does not define a mask or an anatomical side. M052 is a greyscale JPEG. Decode all sources as RGB.

The pose and object suggestions describe feasible one-hand edits for planning. They are provisional. Confirm visible separation, room for the object and protected foreground during draft preparation. Check fingers, cuffs and cast shadows at full resolution. In the stay group limit removal to the old hand where needed. Follow [the mask and draft rules](../../../map_design.md). Freeze the input list, reviewed masks, drafts, prompts and sampling settings together before generation. No model outputs were used for selection.

## Sampling and exclusions

The pool came from Open Images validation and test photos with visible arm and hand annotations. Selection used the source images, including a close look at each selected hand. This is a targeted sample with many sports and speaking scenes. It does not estimate failure rates for arbitrary photos. The 60 proposed moves include 33 toward the chest, 11 low at the side, 9 forward and 7 raised. The 20 controls are separate.

**Reserve these 80 images for evaluation.** Exclude the Open Images IDs, Flickr sources, file hashes and derivatives from training, including Route 3, and from smoke tests. The manifest supplies the IDs and SHA-256 values. The 80 IDs and original photo URLs are unique. No file or decoded RGB duplicate appeared within the set or against 153 reference files covering the E1 source pool, smoke images and saved smoke sources, and 90 E3 sources. A 64-bit perceptual hash of luminance (32×32 resize, 8×8 low-frequency DCT, median threshold) had minimum Hamming distance 18 within the set and 16 against the references. This check cannot rule out every crop or related photograph.

## Image credits

[Per-photo credits and source links](credits.csv) give the original author, title, Flickr page, licence and download URL for each ID. These 24 validation and 56 test files are unchanged JPEGs from the [Open Images distribution](https://storage.googleapis.com/openimages/web/download_v7.html). Its metadata lists [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) for each selected photo. Individual Flickr pages were not independently rechecked. Retain the per-photo credits. The review sheets resize the photos and add rings and captions. The repository's software licence does not cover the photos.

Candidate selection used the [Open Images bounding boxes](https://storage.googleapis.com/openimages/web/download_v5.html) and image metadata from Google, with annotations under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Hand points and edit suggestions were added here.

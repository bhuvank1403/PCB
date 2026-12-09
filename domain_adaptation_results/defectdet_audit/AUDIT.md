# DefectDet dataset audit

9 December 2026 · Release v1 · CC BY 4.0

**DefectDet is a direct visual match for the planned inspection of unpopulated green solder-masked PCBs.** The recovered photographs show green-coated surfaces with lighter traces visible through the mask, silkscreen, drilled holes and exposed metallic pads. This is a post-mask, pre-assembly appearance. The exact pad finish and process sequence are undocumented. Four released labels align with M2. The engineered defect geometry, unresolved board lineage, and absence of verified good boards limit this release to exploratory target-domain assessment. The release describes physically fabricated defects introduced through edits to SVG and Gerber designs. [Publisher's data record](https://data.mendeley.com/datasets/t9d9zs3bmb/1)

## Archive and audit coverage

The supplied ZIP measured **1,680,025,801 bytes**, matching the publisher's size. Its SHA-256 was **b969c3c9ef0f66a41c0c5bc6093aef90a89865ddce4b4b6d297aca7916ac7174**. The publisher lists **250fc8f60e8ee40ae20bfcb00ff2b16366b395fe2fc9aac29e79a10793080b31**. All 272 entries were checked. Two PNG entries failed decompression and 43 lacked a valid local header. Byte probes confirmed zero-filled regions at several bad header offsets. The publisher's download endpoint returned HTTP 403, so coverage remains partial. [Publisher file metadata](https://data.mendeley.com/public-api/datasets/t9d9zs3bmb/files?folder_id=root&version=1) · [Failed member list](local_archive_failures.json)

Recovered **223 of 268 photographs (83.2%)** and the full COCO JSON into [DefectDet.partial](../../datasets_real_world/defectdet/DefectDet.partial/). Extraction accepted only expected paths, rejected duplicate case-insensitive names, symlinks and encrypted entries, and streamed each file to a new staging directory with ZIP CRC and length validation. Only passing members were published. The original ZIP was preserved. All 223 recovered PNGs decoded. The 45 missing photographs account for 221 annotation boxes. Full-release class statistics below come from the complete JSON. Pixel measurements, duplicate results, and visual review cover recovered photographs only.

## Images and annotations

| Scope | Images | Distinct dimensions | Width min / median / max | Height min / median / max |
| --- | ---: | ---: | --- | --- |
| COCO declared | 268 | 258 | 1,332 / 2,002 / 2,369 px | 1,038 / 2,024 / 2,394 px |
| PNG decoded | 223 | 216 | 1,332 / 2,002 / 2,369 px | 1,038 / 2,020 / 2,394 px |

All decoded dimensions agreed with the JSON. Orientation tags were absent or normal. The decoded PNGs include 112 RGB and 111 RGBA files. The release contains one COCO export with axis-aligned XYWH pixel boxes. All 1,292 annotation IDs and 268 image IDs were unique. Every box referred to a known image and declared category, had a positive finite size and fit within its declared raster. Box areas matched width times height within 0.01 px². There were no repeated exact same-class boxes per image, crowd annotations or segmentation masks. Box counts per image ranged from 3 to 7, with a median of 5 and mean of 4.82. There are no zero-annotation frames or documented known-good boards. [Image inventory](image_inventory.csv) · [Audit metrics](audit_metrics.json)

| COCO label | Release boxes / images | Recovered boxes / images | Box short edge min / median / max (px, full release) | M2 compatibility |
| --- | ---: | ---: | --- | --- |
| 1 MP · Missing pad | 233 / 229 | 190 / 187 | 33.56 / 88.30 / 136.76 | No equivalent |
| 2 OC · Open circuit | 271 / 266 | 226 / 221 | 28.76 / 53.67 / 136.66 | 0 · open |
| 3 SC · Short circuit | 267 / 265 | 223 / 221 | 1.65 / 58.78 / 115.76 | 1 · short |
| 4 SP · Spur | 262 / 260 | 216 / 215 | 28.33 / 56.09 / 101.11 | 3 · spur |
| 5 SPC · Spurious copper | 259 / 259 | 216 / 216 | 21.36 / 48.33 / 247.26 | 4 · copper |
| **Total boxes** | **1,292** | **1,071** | | |

Missing pad depicts absent or incomplete pad metal around an intended drilled location. M2 pin-hole (5) refers to a hole in the conductor. DefectDet also lacks an M2 mousebite (2) label. Matching classes account for 1,059 release boxes and 881 recovered boxes. Short-edge values are annotation dimensions and can include background. COCO annotation #860 on img176.png (81_2_TOP_D.png) is a short box measuring 3.03 ? 1.65 px. This is a geometry outlier that merits individual review before scoring. [Outlier crop](short_box_outlier.png) [M2 class mapping](../../domain_adaptation/class_mapping.json)

The close-ups show distinct mask-covered trace gaps, bridges, trace-edge protrusions and isolated copper shapes. Some boxes include nearby normal metal or silkscreen and some labeled traces have low contrast. The close-ups show released ground truth with surrounding context. Electrical continuity and annotation completeness were outside the scope of the visual review.

## Duplicate and design audit

Across the recovered photographs, SHA-256 found zero byte-identical PNG groups and zero identical decoded RGB groups at native dimensions. A 64-bit grayscale difference-hash screen compared whole frames after resizing, allowing 0°, 90°, 180° and 270° rotations on the second image. At Hamming distance ≤4 it flagged 41 candidate pairs, all within a filename prefix. Lighting, framing, scaling and local geometry can affect this screen. A flagged pair indicates similar imagery and does not establish a repeated exposure or shared physical board. [Candidate pairs](near_duplicate_candidates.csv)

COCO original names follow a numeric prefix, a second numeric token (1 or 2), TOP/BOTTOM and a letter suffix. There are **14 candidate filename-prefix groups** (11, 17, 19, 21, 22, 30, 32, 47, 48, 49, 81, 94, 100, 106), 28 prefix/token combinations, and 55 represented prefix/token/side combinations. The metadata declares 136 top and 132 bottom images. Each defect class occurs under all 14 prefixes. Visual review shows recurrence of pad arrays and trace routes within prefixes across letter suffixes and, after rotation, across the two numeric tokens. Some prefixes share the same general circuit footprint (for example 19 and 30). Keep both sides and all token/suffix combinations under the same prefix pending lineage review. The filename fields do not verify the number of physical boards, which sides pair on individual units, or how many independent PCB designs the release contains. [Group inventory](candidate_design_groups.csv) · [Design review 1](design_review_1.jpg) · [Design review 2](design_review_2.jpg)

A SIFT registration screen used one available image for each of the 55 prefix/token/side combinations. Same-side pairs qualified with at least 20 homography inliers, at least 35% inliers among ratio-filtered matches, and an inlier convex hull covering at least 12% of the first frame. There were 38 qualifying pairs, including 22 across prefixes. The strongest cross-prefix match was 100_1_BOTTOM_A versus 106_1_BOTTOM_B with 66 inliers and a hull covering 14.3% of the first image. That limited coverage and the repeated pad and silk patterns make this a candidate for shared layout ancestry, with whole-design equivalence unresolved. Cross-prefix independence remains unverified. [Registration candidates](layout_registration_candidates.csv)

## Fit for the intended inspection application

The full-board framing and green mask directly address the gap identified in the [baseline report](../../DOMAIN_ADAPTATION_BASELINE_REPORT.md) and the [real-world dataset audit](../../REAL_WORLD_DATASET_AUDIT.md). The photos include realistic nuisance features for optical inspection, such as specular pad highlights, vias, silk markings and low-contrast trace boundaries. The four mapped classes are suitable to examine in an exploratory frozen M2 replay once the image coverage and group definitions support that work. Production qualification under the [training plan](../../REAL_WORLD_TRAINING_PLAN.md) still needs known-good boards, independently tracked layouts and units, naturally occurring manufacturing defects, and calibrated images from the intended camera and lighting. These photographs establish visibility for the illustrated surface signatures. They cannot establish detection of defects fully obscured by mask or within the PCB stack.

## Visual previews

These previews use source image colors. The two whole-frame sheets show the same 12 photos from distinct candidate prefixes, alternating sides where available. The close-up sheet shows three ground-truth examples per defect class, each with its unmarked crop alongside the same crop with the released box. Both whole-frame sheets are 3,640 × 2,870 px. The close-ups are 3,190 × 2,610 px. [Original frames](originals.jpg) · [Annotated frames](annotated.jpg) · [Class close-ups](defect_closeups.jpg) · [Frame selection](preview_images.csv) · [Crop coordinates](preview_crops.csv)

The existing root Git ignore rule covers the ZIP and extracted dataset. Git reported zero tracked paths under the dataset directory. The audit used the archive, its recovered members and project documentation. No training, inference, weight changes, dashboard changes, commits or pushes were performed.

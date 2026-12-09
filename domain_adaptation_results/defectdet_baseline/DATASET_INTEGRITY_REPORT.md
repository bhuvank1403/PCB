# DefectDet dataset integrity

The official v1 release describes manufactured double-layer boards with defects deliberately introduced in the board designs. The earlier local visual audit confirmed green solder mask, white silkscreen, unpopulated footprints, and exposed metallic pads. [Publisher release](https://data.mendeley.com/datasets/t9d9zs3bmb/1) · [Visual audit](../defectdet_audit/AUDIT.md)

## Archive verification and recovery

The original 1,680,025,801-byte ZIP and its recovered dataset were preserved. The supplied ZIP SHA-256 was `b969c3c9ef0f66a41c0c5bc6093aef90a89865ddce4b4b6d297aca7916ac7174`. The publisher's hash is `250fc8f60e8ee40ae20bfcb00ff2b16366b395fe2fc9aac29e79a10793080b31`. The official download URL was retried with the same HTTPS endpoint and a separate destination. The server returned HTTP 403. No replacement archive was used. [Publisher file metadata](https://data.mendeley.com/public-api/datasets/t9d9zs3bmb/files?folder_id=root&version=1)

All 268 PNG members were checked by reading the ZIP entry to EOF. All 223 recoverable members passed CRC and were byte-for-byte equal to their existing extracted copies. Each was fully decoded with Pillow and OpenCV and matched the COCO dimensions. Of the 45 missing members, two failed decompression and 43 lacked a valid local ZIP header. The extracted COCO JSON also matched the CRC-checked ZIP entry byte for byte. The two dataset paths remain covered by the existing root Git ignore rule. [Integrity metadata](integrity.json) · [Missing manifest](missing_manifest.json)

## Annotation join and missingness

All 268 COCO image IDs and filenames were unique and corresponded to ZIP image entries. All 1,292 box IDs were unique. Each box had a valid image and class reference, finite coordinates, positive dimensions and lay within its declared raster. The image manifest includes ZIP CRC results, image hashes, original names, dimensions, and per-class box counts. The valid JSON manifest includes target coordinates and the frozen model class mapping. [Image inventory](image_manifest.csv) · [Valid manifest](valid_manifest.json)

| COCO class | Full release | Recovered | Missing with image | Share of class missing |
| --- | ---: | ---: | ---: | ---: |
| Missing pad | 233 | 190 | 43 | 18.5% |
| Open circuit | 271 | 226 | 45 | 16.6% |
| Short circuit | 267 | 223 | 44 | 16.5% |
| Spur | 262 | 216 | 46 | 17.6% |
| Spurious copper | 259 | 216 | 43 | 16.6% |
| **Total** | **1,292** | **1,071** | **221** | **17.1%** |

The evaluation subset has **881 compatible boxes** and **190 missing-pad boxes**. Missing images account for **178 compatible boxes**. All 14 filename prefixes and all five defect classes still appear in the recovered set. By side, 21 of 136 top images and 24 of 132 bottom images are missing. Prefix 21 accounts for the most missing frames (9 of 36), and prefix 48 has the largest missing fraction (6 of 16). Prefix 100 is complete. Thirteen prefixes have at least one missing frame. The similar class-loss percentages do not establish random missingness. Differing recovery fractions can affect the mix of layouts, views, sizes, and lighting. [Counts by candidate prefix, side and class](coverage_by_group.csv)

The 223 valid images are a single exploratory development cohort. The earlier audit identified related layouts within prefixes and image-registration candidates across prefixes. The number of independent designs and physical units remains unresolved. The release has no confirmed defect-free images, so good-board false-alarm rates cannot be measured. [Prior layout registration](../defectdet_audit/layout_registration_candidates.csv)

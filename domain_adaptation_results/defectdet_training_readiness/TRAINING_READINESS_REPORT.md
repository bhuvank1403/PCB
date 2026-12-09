# DefectDet training readiness

Both proposed YOLO11n runs are ready for a controlled development comparison once training is authorized. The frozen M2 target failure reproduced in the independent checks. The prepared holdout is suitable for a limited, previously explored group-disjoint comparison after the configurations are locked. It contains only 24 images across two candidate groups and cannot stand in for a production acceptance set. [Evaluator verification](INDEPENDENT_EVALUATOR_VERIFICATION.md) · [Dataset preparation](DEFECTDET_DATASET_PREPARATION.md)

## Matched R1 and R2 proposals

| Proposal | Initialization | Target class logits | State tensors inherited |
| --- | --- | --- | --- |
| R1 | Local COCO-pretrained `yolo11n.pt`, 80 source classes | 5 at each of 3 scales | 493 / 499 |
| R2 | Local M2 DeepPCB checkpoint, 6 source classes | 5 at each of 3 scales | 493 / 499 |

The two proposed YAMLs differ only in model path and run name. Both use RGB, 960 px input, the same development list, 50 fixed epochs, the same optimization and augmentation settings, seed 42, and an isolated output destination. Batch 4 on CUDA is a proposal. GPU availability was confirmed, and training memory and throughput were outside this dry run. Use the fixed final-epoch checkpoint for the first comparison. Any in-sample validation emitted by the framework is diagnostic. Keep the sealed holdout out of threshold selection, checkpoint selection, and repeated parameter tuning. A true tuning split needs further provenance or additional independently identified designs. [R1 YAML](R1_coco_yolo11n.yaml) · [R2 YAML](R2_deep_pcb_m2.yaml)

The installed Ultralytics 8.4.177 `DetectionTrainer.get_model` constructed both candidates in memory. Both resulting networks had identical tensor shapes and 2,605,855 parameters. Transfer retained the compatible backbone, neck, regression and hidden classification tensors. The loader retained the source hidden classifier width of 80 in both runs. Every terminal classifier weight had shape `[5, 80, 1, 1]`, and its bias had five entries. With `cls_remap: false`, the six terminal weight/bias tensors remained at their freshly initialized values and matched exactly between proposals. Both models produced finite `[1, 9, 8400]` decoded output on a 640 px smoke-test input. The class order is open circuit, short circuit, spur, spurious copper, missing pad. Both checkpoint files retained their original hashes. [In-memory head verification and hashes](head_initialization.json) · [Verification script](verify_heads.py)

## Resolution and native tiles

Whole-frame figures use the ideal isotropic letterbox scale and measure the shorter projected box edge. The tile figures retain native pixels and include boxes with complete tile containment. The 1.65 px native short-circuit annotation remains in development and projects to less than one pixel even at 960. Record its annotation adjudication before drawing conclusions from the smallest bin.

| Input | Boxes represented | 10th percentile short edge | Median short edge | Short edge <16 px |
| --- | ---: | ---: | ---: | ---: |
| Whole-frame 640 | 1,071 | 12.31 px | 18.53 px | 368 |
| Whole-frame 800 | 1,071 | 15.39 px | 23.17 px | 129 |
| Whole-frame 960 | 1,071 | 18.46 px | 27.80 px | 52 |
| Native 800 px tile, stride 600 | 1,068 fully contained | 37.71 px | 58.17 px | 1 |

Start the matched R1/R2 comparison at **960 px whole-frame RGB**. It retains whole-board context and reduces boxes below 16 px from 368 at 640 to 52. For a later matched tile experiment, use **800 px native tiles at stride 500**, with flush terminal tiles, and compare against the 960 px board baseline. In the measured grid, stride 500 fully contained all 1,071 boxes, gave 1,061 at least 16 px of extra margin, and averaged 14.05 tiles/image. Stride 600 cut three spurious-copper boxes across every eligible tile. Stride 400 added one box with 16 px of margin at a cost of 4.30 extra tiles/image versus stride 500.

Generate training tiles only from development parents. Carry over all visible labels when possible and handle tiles with clipped labels explicitly so visible defect fragments are not treated as unlabeled background. Keep tile sampling balanced by parent image and evaluate prediction merging in original-board coordinates against the sealed board-level manifest. Profile the tiled path on intended hardware. [Per-class and split size summaries](defect_size_summary.csv) · [Tile grid comparison](tile_grid_comparison.csv) · [Preferred tile manifest](planned_native_tiles_stride500.csv)

## Future inference engine compatibility

A five-class channel-major ONNX export has 9 output channels (4 box coordinates and 5 class scores). The current production decoder requires 10 channels and uses the six legacy M2 labels. Existing deployments should continue to load the legacy six-class metadata and preserve their geometry, thresholds, ROI behavior, detection class IDs and rendering.

In a future isolated change, resolve a validated ordered class map from explicit configuration or trusted export metadata. Validate that its length matches `channels - 4` for the supported channel-major raw output. Retain the current six-class M2 mapping as the fallback for legacy 10-channel exports without new metadata. Require an explicit mapping for the five-class model, with missing pad at ID 4. Reject missing, ambiguous or mismatched metadata and unsupported output layouts at initialization. Thread the chosen class map through prediction decoding, rendering and inspection records, with model identity so historical class IDs remain interpretable. Agree on dashboard handling before switching the production model. Verify six-class results against the existing M2 golden fixtures, then add a five-class export/native parity fixture and five-class end-to-end drawing and persistence checks. The current production engine and dashboard were preserved.

This phase ran inference, metric verification, dataset conversion, and in-memory head construction. No optimizer steps or training runs were performed.

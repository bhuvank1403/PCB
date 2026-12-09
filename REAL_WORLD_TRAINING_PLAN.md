# Real-world training plan

## Establish the target-domain dataset

Acquire DefectDet and verify the actual surface, masking stage, board count and design families first. Acquire PCB-Defect v2 plus either factory etch benchmark for transfer diagnostics. The target dataset should contain green solder-masked, manufactured, unpopulated boards imaged at the intended working distance. Include a mix of layouts and manufacturing lots, repeated units within designs, hard negatives around exposed pads/vias and silkscreen, and deliberately varied acceptable lighting. Keep permanent design, lot, board, side and capture-session identifiers. Save raw frames, optics/lighting metadata, microns per pixel and documented surface finish. Capture matched pre-mask samples when available to study visibility.

Label visible opens and bridges, mouse bites, spurs, isolated copper and true pinholes when physically applicable. Record unknown or occluded areas separately. Document normal vias, exposed plated pads, optical mask texture and bright specular edges as hard negatives. Use independent reviewer adjudication and electrical continuity, microscopy or process records where appropriate to verify physical defect type. Optical images can score a visible surface signature. Completely hidden defects under opaque solder mask or within PCB layers require a separate inspection modality.

Split by design first and group lot, unit, side, repeated views, crops and augmentations with their parent. Reserve the test designs before browsing preprocessing results. Capture explicitly verified good boards for board-level false-alarm estimates. Report defect-size strata in native pixels and calibrated microns, per-class independent design support and uncertainty clustered by design. Select sample counts from expected confidence intervals for open/short recall and false rejection per good board.

## Compare adaptation options once the frozen baseline is measured

| Option | Expected benefit and trade-off | Gate |
| --- | --- | --- |
| A. Frozen M2 with preprocessing | Same ONNX model and memory footprint for inference. Normalization can improve contrast, but binary segmentation can erase traces, edges and defects. Tilings multiply model calls and require deduplication. | Keep only if locked target-board replay meets critical recall and good-board false-alarm limits with the production latency budget. |
| B. Transfer learning on real PCB photos | Same YOLO11n input and export architecture can preserve nominal model size and compute. Target examples could improve design and colour generalization, with a risk of overfitting to board identities or lighting. | Use target board groups and the same frozen baseline protocol. Compare raw image training and a minimal validated preprocessing policy. |
| C. Mixed-domain training | May stabilize rare shared classes and retain DeepPCB performance. An imbalanced sampler or incompatible annotation scope can teach stage shortcuts and increase false alarms. | Sample by domain and design, use verified shared labels, and score each domain and target design separately. |
| D. Stage-specific models | Separates different visible defects and backgrounds. Holding multiple models resident raises RAM, and a deployment must know which stage applies. | Compare against a single shared YOLO11n at matched input sizes. Route using configured manufacturing stage and profile loading and resident memory on ARM. |
| E. Additional collection and annotation | Directly addresses unverified mask, lighting and negative coverage. Adds collection cost and may reveal classes with insufficient optical evidence. | Pursue first. Use this evidence to decide which of A–D warrants development. |

## Edge validation

Keep the original FP32 800 baseline and test ROI-first versus full-frame and native 800 px tiles with measured overlap across the smallest defects. Benchmark the complete capture-to-result path on Raspberry Pi with actual optics, recording median and P95, board throughput, sampled/peak RAM, thermal throttling and power. Set acceptance thresholds from line speed and defect escape tolerance before the final test. Keep raw thresholds and the current dashboard operating point available for reproducibility. Evaluate INT8 only after a target-domain FP32 candidate meets accuracy requirements and assess changes in class-wise recall and thresholds separately.

No transfer learning decision can be justified from the source-domain control alone. If the target holdout fails the frozen preprocessing baseline, same-architecture target fine-tuning is the first model experiment to compare against it. No training was executed during Phase 2.

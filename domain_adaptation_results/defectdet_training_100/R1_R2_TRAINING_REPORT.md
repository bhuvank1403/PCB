# R1 and R2 DefectDet training

The 199 development images form one connected component of 12 candidate prefixes. Splitting them for validation would put linked layouts on both sides. The protocol therefore fixed both runs at 100 epochs and selected the final epoch checkpoint. The isolated dataset tree contains 199 development images and 957 labels, with zero overlapping holdout IDs or image hashes. Both YAML train and diagnostic entries resolve to the same sealed development list. Runtime checks verify both loaders before the first optimization step. The 24-image holdout was excluded from training, diagnostics, selection, and tuning. [Preflight evidence](preflight.json)

Both runs used 960 px RGB, batch 4, seed 42, AMP, four training workers, CUDA GPU 0, AdamW, and identical augmentation and optimization settings. The source checkpoints remained unchanged. Ultralytics early stopping was disabled with infinite patience. The wrapper left the final `last.pt` resumable and skipped the library's usual second validation pass on `best.pt`. Only `last.pt` at epoch 100 is designated for the future comparison. [R1 recipe](R1_100.yaml) · [R2 recipe](R2_100.yaml)

## Completion and resources

| Run | Initialization | Epochs logged | Status | Duration | Peak Torch allocated / reserved |
| --- | --- | ---: | --- | ---: | ---: |
| R1 | COCO-pretrained YOLO11n | 100/100 | Completed | 16.67 min | 1291 / 2236 MiB |
| R2 | DeepPCB-trained M2 | 100/100 | Completed | 11.60 min | 1291 / 2236 MiB |

Durations sum measured trainer attempts, including the last development diagnostic when complete. GPU peaks are CUDA allocator measurements. Device-wide use was separately sampled at the end of each epoch. R1 began on battery and switched to AC during training. R2 began on AC. Durations describe these runs without controlling for the power transition.

- **R1** [Console log](R1_console_20261209_225916.log) · [GPU epoch samples](R1_gpu_epochs_20261209_225927.csv) · [Active configuration](R1_active_verification.json) · [Actual training args](R1_actual_args.yaml) · [Losses and metrics CSV](R1_actual_results.csv) · [Ultralytics plots](R1_actual_results.png)
  - Final checkpoint `datasets_real_world/defectdet/training_100/runs/R1/weights/last.pt`. SHA-256 `fd74c6def6e058f342ffef9a959a1917a4282f24ee0ccc8f550940107d4f07ee`.
- **R2** [Console log](R2_console_20261209_231609.log) · [GPU epoch samples](R2_gpu_epochs_20261209_231616.csv) · [Active configuration](R2_active_verification.json) · [Actual training args](R2_actual_args.yaml) · [Losses and metrics CSV](R2_actual_results.csv) · [Ultralytics plots](R2_actual_results.png)
  - Final checkpoint `datasets_real_world/defectdet/training_100/runs/R2/weights/last.pt`. SHA-256 `7d13c84ad7fe8ca926eb93e328ee8be22b1dcc9561ea16187d9d99c76eadcffd`.

The verified heads have five outputs per scale, ordered open circuit, short circuit, spur, spurious copper, and missing pad.

## Final development diagnostics

These scores reuse fitting images. Interpret them as in-sample fit checks. The holdout has not been evaluated, and these scores do not establish generalization or a preferred model. The zero diagnostic cells before the final epoch are framework placeholders.

| Run | Precision | Recall | mAP50 | mAP50–95 |
| --- | ---: | ---: | ---: | ---: |
| R1 | 0.9922 | 0.9963 | 0.9948 | 0.9034 |
| R2 | 0.9976 | 0.9955 | 0.9950 | 0.8819 |

[Matched training loss curves](matched_training_losses.png)

The dataset and binary checkpoints are covered by the existing `/datasets_real_world/` Git ignore rule. The production engine and dashboard were preserved. No commit or push was performed.

[Final checkpoint verification](final_checkpoint_verification.json)

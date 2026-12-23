# Algorithms and implementation

## Learned detector and training

The project adapted Ultralytics YOLO11n. The trained graph contains the CNN. Python orchestrates inference and postprocessing. Training recipes live in train_group_disjoint_baseline.py and domain_adaptation_results/defectdet_training_100/R1_100.yaml and R2_100.yaml.

* A convolution computes Y[o,i,j] = b[o] + sum over c,u,v of W[o,c,u,v] X[c,si+u,sj+v] for stride s and padded X. Shared kernels learn local edges and trace patterns. Stacking normalized convolutions and SiLU activations increases receptive field. Downsampling can lose narrow gaps.
* The YOLO11n backbone uses strided convolutions, C3k2 blocks, SPPF pooling and C2PSA attention. The neck upsamples and concatenates deep and shallow maps, then downsamples and fuses again. The Detect head predicts on strides 8, 16 and 32. At 800 this gives 100^2 + 50^2 + 25^2 = 13,125 locations.
* Separate branches predict class logits and edge distances. For each side d = sum k softmax(z)[k] in grid units. Decode around the grid center, scale by stride, and export center x,y,width,height plus sigmoid class scores. Training uses box overlap loss, distribution focal loss and binary cross entropy. The runtime takes the maximum class score without a separate objectness multiplier. Scores are uncalibrated.
* Transfer learning initializes compatible weights from a prior model and adapts the target head. R1 started from generic YOLO11n and R2 from M2. Both trained 100 epochs at 960 on 199 development images. AdamW updates m and v as exponential averages of g and g^2. With bias correction, w_next = (1 - eta * lambda)w - eta * m_hat/(sqrt(v_hat)+epsilon) for decayed weights. Optimization can overfit related designs. Deployment performs no gradient updates.

## Active inspection

~~~text
validate bytes, dimensions and ordered metadata once
crop ROI and assess native pixels
if enforced M2 rejection then request reacquisition
letterbox, run CPU graph, keep best scores > 0.25
sort descending, retain best, suppress same-class overlaps, repeat
undo padding and gains, clip locally, add crop origin
assign state, draw on original, persist names, boxes and model identity
on inference failure return ERROR
~~~

* pcb_roi.py slices I[y0:y1,x0:x1] after resolving normalized or pixel coordinates. Outside defects cannot be observed.
* pcb_quality.py measures Var(Laplacian(I)), Tenengrad mean(Gx^2+Gy^2) using Sobel filters, grayscale mean, standard deviation and P95 minus P5 range, percentages <=10 and >=245, and median absolute residual from a 3x3 median filter. Noise can mimic sharpness and the residual can vanish. Rules compare metrics to configured bounds. R2 uses unvalidated advisory warnings only.
* pcb_inference_engine.py uses r=min(S/W,S/H), W'=round(rW), H'=round(rH). Resize linearly and pad with 114 to square. Convert BGR to RGB, transpose to NCHW and divide FP32 values by 255. ONNX Runtime executes the static FP32 graph with CPUExecutionProvider and batch one. Output is [1,4+C,N]. For each corner x=x0+clip((x'-left)/(W'/W),0,W), likewise y with top and H'/H. Separate gains account for rounding.
* Intersection over union is |A intersection B|/(|A|+|B|-|A intersection B|). Class-aware greedy NMS suppresses IoU > 0.70 with the selected box, up to 300 outputs. Worst-case pairwise work is quadratic before the cap. Nearby same-class defects may merge. pcb_inspection.py assigns review bands and draws the restored boxes.

## Evaluation and excluded experiments

domain_adaptation/metrics.py matches predictions to unused same-class truth at a specified IoU. P=TP/(TP+FP), R=TP/(TP+FN), F1=2PR/(P+R), F2=5PR/(4P+R). F2 emphasizes misses. AP averages interpolated precision over 101 recall points after ranking by score. mAP50 averages classes at IoU 0.50. mAP50-95 also averages ten thresholds spaced by 0.05. These object metrics cannot establish board-level false alarm rates.

* align_pcb.py and adaptive_alignment.py explored ECC registration. Optimize warp parameters to maximize centered normalized correlation of template and warped image. It needs a reference and good initialization. The alignment comparison in EXPERIMENTS.md reports AP95 falling from 80.55% to 72.84% with 214.65 ms extra latency.
* domain_adaptation/preprocess.py explored Otsu t=argmax w0 w1 (mu0-mu1)^2 and adaptive binary threshold I > GaussianMean31(I)-5. CLAHE clips tile histograms at the configured limit 2, redistributes excess and interpolates local cumulative mappings across an 8x8 grid. These transforms can remove color or amplify noise. DOMAIN_ADAPTATION_BASELINE_REPORT.md records development Otsu F2 of .846 versus .039 inverted and adaptive .746 versus .061. CLAHE plus Otsu did not improve fixed counts. No demonstrated benefit justified changing R2 RGB inputs.
* quantize_onnx_int8.py explored QDQ with q=clip(round(x/s)+z) and reconstructed x approximately s(q-z). Calibration and kernel support matter. M2 files shrank about 69-70% but laptop latency rose 76.77-80.19% and RSS increased. No R2 INT8 or ARM conclusion follows.

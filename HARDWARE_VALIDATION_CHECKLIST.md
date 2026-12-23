# Hardware validation checklist

All physical checks are BLOCKED pending equipment. Run the camera only during an identified physical acquisition test. Log the operator, date, board ID, fixture, camera and lens identifiers, illumination, software revision and model SHA-256.

- [ ] Install 64-bit Raspberry Pi OS on a Raspberry Pi 4B with 4GB RAM. Record OS, kernel, Python, CPU governor, cooling configuration and ONNX Runtime version.
- [ ] Transfer the runtime, quality configuration and model. Verify SHA-256 on the Pi, install runtime dependencies, and run the verification and loopback launch commands.
- [ ] Mount the camera perpendicular to the board. Lock the mount, stabilize the fixture and measure field of view with a scale target in the board plane. Record pixels per millimeter and check the smallest defect spans enough sensor and model pixels in the intended ROI.
- [ ] Capture a calibration chart and known boards across the field. Check focus, lens distortion, illumination uniformity, glare, clipping and shadows. Tune exposure and gain with the production light, then fix exposure and focus where the driver supports them. Check returned resolution and record camera backend behavior.
- [ ] Enable explicit capture in the deployment JSON. Verify source label `physical_camera`, timestamps, capture timing, requested versus returned dimensions, driver setting warnings, failed-frame handling and cleanup after unplug and reconnect.
- [ ] Record representative physical clean boards and examples of all six defects with independent adjudication using inspection microscopy and electrical tests when applicable. Group samples by physical board and lot before splitting calibration from held-out evaluation. Keep duplicate views and repeat captures within their board group.
- [ ] Freeze model, ROI, detector thresholds and quality policy before held-out evaluation. Report per-class precision/recall, board-level false flags and misses, review/reacquire rates, and the effect of board, lot, pose, light and acquisition conditions. Include counts and per-board results.
- [ ] Calibrate quality rules on physical acquisitions with repeat captures under controlled blur, noise, exposure and pose changes. Measure clean acceptance and unreliable-image recall on separate boards. Keep advisory mode until the physical evidence supports any enforcement decision.
- [ ] Run the deterministic ARM replay protocol and an independent sustained camera run. Record stage latency, p95, throughput, RSS, temperature, throttling and power using actual instrumentation. Compare reported frame count with successful captures and persisted inspections.
- [ ] Repeat after reboot and inspect storage growth, checkpoint behavior, disk-full recovery and operator response to `ERROR` and `REACQUIRE_REQUIRED`.


## R2 800 release evidence - BLOCKED

- [ ] Verify the R2 hash and five labels on ARM64. Measure cold start, warmed latency distributions, image storage, RSS, temperature and throttling under sustained load.
- [ ] Record scale, lighting, focus, motion, exposure and ROI limits on independently sourced boards.
- [ ] Separate design families before calibration. Freeze thresholds before independent evaluation. Measure short-circuit misses, per-class recall and false alarms on verified good boards.
- [ ] Keep electrical testing separate. NO_DEFECT_DETECTED provides no manufacturing or electrical certification.

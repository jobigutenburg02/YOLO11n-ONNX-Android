# Android performance validation

Use this procedure when collecting or updating Android inference measurements.

## Record the environment

Record the phone model, SoC, RAM, Android version, app revision, model SHA-256, ONNX Runtime version, input size, camera resolution, and whether the phone is charging. Note ambient conditions and any visible thermal throttling. Keep the device unplugged during the run when practical and close other high-load apps.

## Measure model pipeline latency

The app records up to 1,000 recent inference timing samples in memory and can export them as CSV. Samples persist across camera stops and rotations until cleared or a new model is installed. Clear samples after warm-up before collecting each run.

1. Install the APK and import the model bundle. Record the model SHA-256 from its label contract.
2. Start the camera and allow at least 30 seconds for warm-up.
3. Tap **Clear samples**, then collect at least 100 analyzed frames.
4. Tap **Export timing CSV** and save the file. The CSV includes total detector time and preprocessing, ONNX inference, and postprocessing stages.
5. Report sample count, median, p90, p95 and range for each timing column. Repeat the run at least three times and keep each CSV with the results.

These timings describe the detector call. They exclude RGBA-to-bitmap conversion, frame delivery, UI rendering, and dropped frames, so they do not establish camera FPS. The recorder retains the latest 1,000 samples; export before that limit if you need the full run.

## Measure camera throughput separately

For throughput, measure elapsed wall-clock time and count completed detections over a fixed interval after warm-up. Report the interval, frame count, average detector calls per second, and device conditions. `STRATEGY_KEEP_ONLY_LATEST` intentionally drops stale frames under load, so distinguish analyzed FPS from the camera's requested frame rate.

The live **det/s** field divides completed intervals by elapsed time over a window of at least one second. A frame with zero objects still counts as a completed inference. The status text refreshes at most four times per second. For preview FPS, capture the preview surface separately with Perfetto or a frame timestamp trace. Do not derive preview FPS from the timing CSV or count repeated UI draws.

For a sustained comparison, repeat the same scene for at least ten minutes per version. Keep first and last minute samples separate. Record memory, thermal state, frame age and skipped analysis frames. Compare slow motion and fast pans, check the overlay at all four rotations, and test stop, restart, permission denial, recovery and return from the file picker.

## Compare changes

Use the same phone, model bundle, camera settings, app state, warm-up, and sampling duration for before/after comparisons. Do not compare a Fashion-MNIST notebook benchmark with Android YOLO measurements; they use different models, runtimes, hardware, and workloads.

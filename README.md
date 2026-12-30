# YOLO11n-ONNX-Android

[![Android CI](https://github.com/jobigutenburg02/YOLO11n-ONNX-Android/actions/workflows/build-yolo-android.yml/badge.svg?branch=main)](https://github.com/jobigutenburg02/YOLO11n-ONNX-Android/actions/workflows/build-yolo-android.yml)

[![Latest Release](https://img.shields.io/github/v/release/jobigutenburg02/YOLO11n-ONNX-Android?label=Android%20APK)](https://github.com/jobigutenburg02/YOLO11n-ONNX-Android/releases/latest)

## Overview

This project explores deploying deep learning models beyond the training environment, with a focus on **ONNX model conversion, inference optimization, and edge deployment on Android**.

The repository progresses from PyTorch image classification and ONNX benchmarking to a native Android application that runs **YOLO11n object detection locally using ONNX Runtime Mobile and CameraX**.

The Android application performs image preprocessing, model inference, detection postprocessing, and bounding-box visualization directly on the device. It also includes model integrity validation, automated CI builds, and real-device latency measurements.

**Key outcome:** A working Android object detection application backed by a documented ONNX deployment pipeline and reproducible build workflow.

## Notebooks

| Notebook | Topics |
|---|---|
| [01 — Why model conversion?](01_why_model_conversion.ipynb) | Portability, interoperability, deployment requirements, and conversion limitations |
| [02 — PyTorch image classifier](02_pytorch_image_classifier.ipynb) | Fashion-MNIST, model training, evaluation, and checkpoint export |
| [03 — ONNX conversion](03_model_conversion_onnx.ipynb) | Exporting a model, inspecting the graph, inference, and numerical validation |
| [04 — Inference benchmarking](04_benchmarking_inference.ipynb) | Comparing CPU inference latency and throughput across batch sizes |
| [05 — YOLO on Android](05_yolo_android_colab.ipynb) | Exporting pretrained YOLO11n to ONNX and preparing a model bundle for Android |

The first four notebooks introduce conversion and benchmarking with Fashion-MNIST. The fifth notebook is an edge-deployment extension using an object-detection model.

## Android edge deployment

The [android-app/](android-app/) directory contains a Kotlin camera application that runs ONNX Runtime Mobile inference locally on an Android device.

- **Camera pipeline:** CameraX Preview and latest-frame ImageAnalysis.
- **Model:** YOLO11n exported to ONNX, with a matching COCO label contract.
- **Preprocessing and decoding:** RGB input, letterboxing, detection decoding, and class-aware non-maximum suppression.
- **Runtime:** ONNX Runtime Mobile; camera frames are processed on-device.
- **Build and tests:** [GitHub Actions workflow](.github/workflows/build-yolo-android.yml) runs JVM unit tests, an Android emulator smoke test, and builds the debug APK. On version tags, it publishes the tested APK as a GitHub Release asset.

See the [Android application README](android-app/README.md) for the model input/output contract, Colab-to-device steps, local build instructions, troubleshooting, and licensing notes.

**Performance note:** The Fashion-MNIST benchmark in Notebook 04 measures classifier inference on its test environment. It is not a measurement of YOLO camera FPS or end-to-end Android latency. Actual camera throughput depends on the Android device and operating conditions.

See the [Android performance validation procedure](docs/performance-validation.md) before collecting or comparing device measurements. The app can export its latest 1,000 detector timing samples as CSV; those samples exclude camera frame conversion and rendering.

### Technical Highlights

The application combines the workshop implementation with this fork’s extensions. See [Attribution and licensing](#attribution-and-licensing) for the contribution breakdown.

- **End-to-end ONNX deployment:** Notebook 05 exports a pretrained YOLO11n model for the native Android application.
- **Custom image preprocessing:** RGB conversion, aspect-ratio-preserving letterboxing, and input tensor preparation for a fixed 320 × 320 model input.
- **Detection postprocessing:** Raw output decoding, confidence filtering, and class-aware Non-Maximum Suppression (NMS).
- **Model integrity checks:** The importer validates the label contract and checks the ONNX file against its SHA-256 fingerprint.
- **Live camera integration:** CameraX Preview runs independently of latest-frame analysis. A shared viewport maps detections to the preview. The live rate counts completed detector calls per second.
- **Automated quality checks:** Configured GitHub Actions to run Kotlin unit tests, launch the app in an Android emulator, and build the debug APK.
- **Device-level profiling:** Instrumented preprocessing, ONNX inference, and postprocessing to measure pipeline latency on a physical Android device.
- **Timing export:** Added bounded capture and CSV export for up to 1,000 recent detector timing samples.

### Project Structure

```text
.
├── 01_why_model_conversion.ipynb
├── 02_pytorch_image_classifier.ipynb
├── 03_model_conversion_onnx.ipynb
├── 04_benchmarking_inference.ipynb
├── 05_yolo_android_colab.ipynb
├── android-app/
│   ├── app/
│   │   └── src/
│   │       ├── main/
│   │       ├── test/
│   │       └── androidTest/
│   └── README.md
├── docs/
│   ├── architecture.md
│   └── performance-validation.md
├── screenshots/
│   └── yolo-android-demo.jpg
└── .github/
    └── workflows/
        └── build-yolo-android.yml
```

The repository is organized into five learning notebooks, a native Android inference application, architecture documentation, demo screenshots, and an automated GitHub Actions workflow.

### Android App Demo

[**Download ABI-specific debug APKs — v1.0.3**](https://github.com/jobigutenburg02/YOLO11n-ONNX-Android/releases/tag/yolo-android-v1.0.3) · [Latest release](https://github.com/jobigutenburg02/YOLO11n-ONNX-Android/releases/latest)

[System architecture diagram](docs/architecture.md)

![YOLO Android real-time object detection demo](screenshots/yolo-android-demo.jpg)

### Real-device validation

The following historical results predate the independent preview and buffer reuse changes. The Android application was installed and tested on an **OPPO Reno7 Z 5G (Snapdragon 695, 8 GB RAM)**.

- **Model:** YOLO11n ONNX, 320 × 320 input
- **Runtime:** ONNX Runtime Mobile, CPU inference
- **Camera:** Live CameraX image analysis
- **Result:** Model bundle loaded successfully and object detections with bounding boxes and class labels were displayed.

#### Inference timing

One exploratory 100-frame detector timing capture was collected on the device after warm-up. This is not the repeated-run validation procedure below; p90 is not reported:

| Measurement | Result |
|---|---:|
| Sample count | 100 frames |
| Median detector time | approximately 54.9 ms |
| Typical range | approximately 52–58 ms |
| Observed minimum | 52.389 ms |
| Observed maximum | 89.608 ms |

Typical stage timings were approximately:

| Stage | Time |
|---|---:|
| Preprocessing | 4.7–4.9 ms |
| ONNX inference | 48–49 ms |
| Postprocessing | 1.5–1.6 ms |
| Total detector time | 54.9 ms median |

**Observation:** ONNX inference accounts for about 89% of typical detector time. Samples 50–52 were brief spikes at 89.6, 71.0, and 62.6 ms; the first sample was 69.1 ms.

These are detector-call timings from one capture. They exclude camera-frame conversion and rendering, so they do not represent camera FPS. Results are specific to this device and test conditions; they are not a cross-device performance guarantee. See the [performance validation procedure](docs/performance-validation.md) before comparing runs.

## Run the notebooks on Google Colab

The notebooks come from the DeployAI Winter School 2026 workshop. Use this fork to follow the export workflow and test the Android changes.

1. Open [Google Colab](https://colab.research.google.com/).
2. Select **File → Open notebook → GitHub**.
3. Enter my forked repository URL:
   https://github.com/jobigutenburg02/YOLO11n-ONNX-Android
4. Choose a notebook and save a copy to Drive if you want to retain edits.
5. Select **Runtime → Change runtime type → CPU / no accelerator**.
6. Run cells from top to bottom.

Internet access is required for package installation, dataset downloads, and pretrained-model downloads. Colab runtime availability and duration are subject to Google's limits.

## Carrying files between notebooks

Colab sessions do not necessarily share files or runtime state. Follow the download and upload cells in each notebook and retain the expected filenames.

| Notebook | Input | Downloaded output |
|---|---|---|
| 01 | None | None |
| 02 | None | fashion_classifier.pt |
| 03 | Checkpoint from Notebook 02 | fashion_model_bundle.zip |
| 04 | Bundle from Notebook 03 | benchmark_results.zip |
| 05 | Pretrained YOLO11n checkpoint downloaded by the notebook | yolo11n_android_bundle.zip |

Colab runtime storage is temporary. Download artifacts before disconnecting and only load checkpoints or bundles from trusted sources.

## Key concepts

- ONNX is a model exchange format; ONNX Runtime is an inference engine.
- Export success does not by itself prove numerical or task-level correctness.
- Preprocessing, tensor shapes, output interpretation, and class-label order are part of the model contract.
- Conversion does not guarantee faster execution or lower memory use.
- Benchmark results depend on hardware, software versions, batch size, and measurement settings.
- Model file size is not the same as runtime memory usage.

## Dataset

The classifier notebooks use [Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist), a dataset of 28 × 28 grayscale clothing images across ten classes.

## Attribution and licensing

This repository is maintained by [jobigutenburg02](https://github.com/jobigutenburg02) and is a fork of the [DeployAI Winter School 2026 workshop repository](https://github.com/tesla-is/Deploy-AI-SAIDE-IIT-Ropar). The workshop supplied the notebooks, including [Notebook 05](https://github.com/jobigutenburg02/YOLO11n-ONNX-Android/commit/e39817d), the [original Android application](https://github.com/jobigutenburg02/YOLO11n-ONNX-Android/commit/34a012f) and the initial build workflow. This fork adds per-stage timing, CSV export, testable bundle validation, regression and launch tests, release automation improvements, and device profiling documentation. The current source also separates preview from analysis and reuses image and tensor buffers. The detector uses pretrained YOLO11n weights; this project does not train or fine-tune YOLO11n.

License scope is split by directory: the repository-level [LICENSE](LICENSE) is GPL-3.0, while [`android-app/LICENSE`](android-app/LICENSE) is AGPL-3.0 for the Android application. The pretrained Ultralytics model and Ultralytics software have separate licensing terms; review the upstream [Ultralytics licence](https://www.ultralytics.com/license) before redistribution or use beyond the stated educational/open-source scope. The [Android application README](android-app/README.md#licensing-and-attribution) preserves its contributor credit and explains its app-specific notices.

> Correctness is a requirement. Performance is an experiment.

# YOLO11n on Android: From Colab to Camera

Copyright (C) 2026 Rahul Pathak and project contributors.

This Android application is the deployment extension in the [YOLO11n-ONNX-Android fork](https://github.com/jobigutenburg02/YOLO11n-ONNX-Android), maintained by [jobigutenburg02](https://github.com/jobigutenburg02), of the [DeployAI Winter School workshop repository](https://github.com/tesla-is/Deploy-AI-SAIDE-IIT-Ropar). The workshop introduced the YOLO export notebook, Kotlin detector, camera app and build workflow. This fork extends them with timing and CSV export, bundle and startup tests, release workflow fixes, an independent preview and reusable buffers. The app uses pretrained YOLO11n weights and does not fine-tune the detector.

A classroom demonstration of model interoperability with a pretrained Ultralytics YOLO11n object detector.

Students export the model to ONNX in Google Colab, compare detections with the original PyTorch model, download a model bundle, and load it into an Android camera application powered by ONNX Runtime. Inference is performed locally on the Android device; no image frames are uploaded to a server.

## What is included

- [`05_yolo_android_colab.ipynb`](../05_yolo_android_colab.ipynb) - demonstrate a pretrained detector, export it to ONNX, verify model outputs, and download `yolo11n_android_bundle.zip`.
- `app/` - Kotlin Android camera app using CameraX and ONNX Runtime Mobile.
- `.github/workflows/build-yolo-android.yml` - run JVM unit tests and an Android emulator smoke test, build ABI-specific debug APKs, and publish them as workflow artifacts and release assets for version tags.

## Classroom workflow

1. Open `05_yolo_android_colab.ipynb` in Google Colab and use the CPU runtime. The notebook downloads the public pretrained checkpoint, runs object detection on a selected image, exports the ONNX model, and checks its predictions.
2. Download `yolo11n_android_bundle.zip` from Colab. It contains the ONNX model and its matching COCO class-label contract.
3. Download [YOLO ONNX Camera v1.0.3](https://github.com/jobigutenburg02/YOLO11n-ONNX-Android/releases/tag/yolo-android-v1.0.3), or build the current branch with **Build YOLO ONNX Android APK** in the repository's Actions tab.
4. Download the APK for the device ABI from the release page or workflow artifact: `arm64-v8a` for most current phones, `armeabi-v7a` for 32-bit ARM devices, or `x86_64` for emulators and compatible devices.
5. Install the APK on an Android 8.0 (API 26) or newer phone. Android may ask you to allow installation from the browser or file manager that opened the APK.
6. Open **YOLO ONNX Camera**, choose **Load model bundle**, and select `yolo11n_android_bundle.zip`. Choose **Start camera** and allow camera access when prompted.

The bundle is separate from the APK so students can run the demo without distributing pretrained weights inside the application binary. After the bundle is imported, the app performs inference offline. Camera frames remain on the device. The app also records up to 1,000 recent detector timing samples and exports them to CSV.

## Model and device contract

The Colab notebook and Android application share a documented model contract:

- Model: Ultralytics YOLO11n, pretrained on the COCO classes.
- Export: ONNX, batch 1, fixed 320 x 320 input, FP32, raw detections (no embedded NMS).
- Input: RGB float values in `[0, 1]`, NCHW `[1, 3, 320, 320]`, letterboxed with padding value 114.
- Output: 80 COCO class scores per candidate plus an `xywh` box, decoded with class-aware non-maximum suppression in the app using the confidence, IoU, and maximum-detection values recorded in the matching bundle.

The Android implementation validates the ONNX tensor shapes and FP32 types, checks the label contract and model SHA-256, and verifies the output feature count before enabling inference. Exporter or model-output incompatibilities produce a visible load error rather than silently changing the output interpretation.

The current source uses a separate camera preview and keeps only the latest analysis frame. The **det/s** indicator counts completed detector calls, including frames with zero objects. The timing fields show milliseconds. Preview motion can lead the boxes on a moving scene. Rotation and resume start a fresh rate window. Loading a new model clears timing samples.

Only import trusted bundles. The SHA-256 value checks the model against the supplied labels, but anyone who replaces both can supply a matching hash.

## Running and building

The Colab notebook and Android app are independent: you do not need Android Studio to run the notebook, and students do not need Android Studio to install a released APK.

To build locally, open this `android-app/` directory in Android Studio with JDK 17 and Android SDK 36. For a terminal build, install Gradle 8.13 and set `ANDROID_HOME` to the SDK directory. From `android-app/`, run `gradle testDebugUnitTest lintDebug assembleDebug`. Find the APKs under `app/build/outputs/apk/debug/`. With an emulator or phone attached, run `gradle connectedDebugAndroidTest`. The build downloads dependencies from Google's Maven and Maven Central repositories. The APK output is split by CPU ABI so each download contains only the matching ONNX Runtime native libraries; the model bundle remains separate.

**GitHub Actions build:** open **Actions → Build YOLO ONNX Android APK → Run workflow**. The workflow runs JVM unit tests, an emulator smoke test, and builds `armeabi-v7a`, `arm64-v8a`, and `x86_64` debug APKs. The camera bitmap test checks RGBA channel order, row padding and right-angle rotations. The smoke test checks that the activity launches, the model-import prompt appears, and camera start stays disabled before a model is loaded; it does not run model inference or measure camera performance. Download the `yolo-onnx-camera-debug-apks` artifact and install the APK matching the device ABI. Artifacts expire according to GitHub's retention policy.

The attached APKs are debug-signed demo builds for classroom use. They are not a production signing or Google Play release package.

**Versioned APK release:** push a tag matching `yolo-android-v*`, for example `yolo-android-v1.0.3`. After the workflow succeeds, it creates the corresponding GitHub Release and attaches the tested ABI-specific APKs. The published baseline is [v1.0.3](https://github.com/jobigutenburg02/YOLO11n-ONNX-Android/releases/tag/yolo-android-v1.0.3).

## Licensing and attribution

This demonstration's source code is distributed under **GNU AGPL-3.0**; see [`LICENSE`](LICENSE). The app includes an in-app attribution and licence notice with a link to this public source repository.

The pretrained Ultralytics model and Ultralytics software have their own licensing terms. The notebook downloads the official `yolo11n.pt` checkpoint at runtime; it is not included in this repository. Read the upstream [Ultralytics licence](https://www.ultralytics.com/license) and [repository](https://github.com/ultralytics/ultralytics) before redistributing models or using them outside the stated educational/open-source scope.

This project also uses ONNX Runtime Android (MIT) and AndroidX CameraX (Apache-2.0). Their original notices remain with their respective upstream projects and packages.

## Troubleshooting

- **Colab export or installation fails:** use a fresh CPU runtime, rerun cells from the top, and ensure the runtime can access package/model downloads.
- **App cannot find the model:** in the app, select the complete `yolo11n_android_bundle.zip` downloaded from the Colab notebook. The bundle should contain both `yolo11n.onnx` and `yolo11n_labels.json`.
- **Model is rejected:** use the bundle generated by this notebook version. The app deliberately checks input/output tensor shapes before inference.
- **Camera does not start:** grant camera permission in Android settings, close other camera apps, and try a device running Android 8.0 or later.
- **Camera looks slow:** the app keeps only the latest camera frame while inference is running. Performance varies with the phone's CPU and thermal limits.

## Integrating with the workshop repository

To reuse the Android app in another workshop repository, copy this entire `android-app/` directory and the root `.github/workflows/build-yolo-android.yml` into that repository. Add links to this README and the Colab notebook while retaining the workshop's existing documentation.

## References

- [Ultralytics ONNX export](https://docs.ultralytics.com/integrations/onnx/)
- [ONNX Runtime Mobile](https://onnxruntime.ai/docs/get-started/with-mobile.html)
- [CameraX image analysis](https://developer.android.com/media/camera/camerax/analyze)
- [Workshop GitHub repository](https://github.com/tesla-is/Deploy-AI-SAIDE-IIT-Ropar)

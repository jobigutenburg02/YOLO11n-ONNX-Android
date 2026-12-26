
# YOLO11n Android — System Architecture

This diagram shows the on-device object detection pipeline, from camera input to rendered detections.

```mermaid
flowchart TD
    A["Android Camera"] --> B["CameraX ImageAnalysis"]
    B --> C["RGBA Frame to Upright Bitmap"]
    C --> D["Preprocessing"]
    D --> D1["Resize and Letterbox"]
    D1 --> D2["RGB Normalization"]
    D2 --> E["ONNX Input Tensor"]

    E --> F["ONNX Runtime Mobile"]
    F --> G["YOLO11n ONNX Model"]
    G --> H["Raw Detection Tensor"]

    H --> I["Output Decoding"]
    I --> J["Confidence Filtering"]
    J --> K["Class-aware Non-Maximum Suppression"]
    K --> L["Detection Results"]
    L --> M["DetectionOverlayView"]
    M --> N["Bounding Boxes and Class Labels"]

    O["Imported Model Bundle"] --> P["SHA-256 and Label Contract Validation"]
    P --> G
```

## Runtime details

- **Camera:** CameraX image analysis with latest-frame backpressure.
- **Preprocessing:** Upright bitmap conversion, 320 × 320 letterboxing, RGB normalization.
- **Inference:** YOLO11n using ONNX Runtime Mobile on the CPU.
- **Postprocessing:** Raw output decoding, confidence filtering, and class-aware NMS.
- **Output:** Bounding boxes and class labels rendered over the camera image.
- **Privacy:** Image inference is performed locally on the Android device.

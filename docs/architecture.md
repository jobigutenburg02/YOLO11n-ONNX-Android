
# YOLO11n Android — System Architecture

This diagram shows the on-device object detection pipeline, from camera input to rendered detections.

```mermaid
flowchart TD
    A["Android Camera"] --> B["CameraX ImageAnalysis"]
    A --> Q["CameraX Preview"]
    Q --> R["PreviewView"]
    B --> C["Reusable upright bitmap"]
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
    L --> T["Map latest boxes through shared viewport"]
    T --> M["DetectionOverlayView"]
    R --> N
    M --> N["Bounding Boxes and Class Labels"]

    O["Imported Model Bundle"] --> P["SHA-256 and Label Contract Validation"]
    P --> G
```

## Runtime details

- **Camera:** CameraX image analysis with latest-frame backpressure.
- **Preprocessing:** RGBA unpacking, rotation, filtered 320 × 320 letterboxing and RGB normalization into a reusable FP32 input.
- **Inference:** YOLO11n using ONNX Runtime Mobile on the CPU.
- **Postprocessing:** A reusable output tensor feeds confidence filtering and class-aware NMS.
- **Output:** Preview runs independently. The overlay maps upright coordinates through CameraX transforms, coalesces pending results and clears on stop.
- **Privacy:** Image inference is performed locally on the Android device.

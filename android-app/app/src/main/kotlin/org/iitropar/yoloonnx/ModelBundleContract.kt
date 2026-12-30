package org.iitropar.yoloonnx

internal data class ModelBundleContract(
    val classNames: List<String>,
    val modelSha256: String,
    val confidenceThreshold: Float,
    val iouThreshold: Float,
    val maxDetections: Int,
) {
    companion object {
        fun parse(fields: Map<String, Any?>): ModelBundleContract {
            require(fields["architecture"] == EXPECTED_ARCHITECTURE) {
                "This app expects a YOLO11n COCO model bundle."
            }
            require(fields["imgsz"].asWholeNumber() == OnnxYoloDetector.INPUT_SIZE) {
                "This app expects a model exported at ${OnnxYoloDetector.INPUT_SIZE} x " +
                    "${OnnxYoloDetector.INPUT_SIZE}."
            }
            require(fields["output_layout"] == EXPECTED_OUTPUT_LAYOUT) {
                "This app expects raw YOLO detection output with embedded NMS disabled."
            }

            val names = fields["names"] as? Map<*, *>
                ?: error("The class-label file does not contain a names object.")
            val classNames = (0 until YoloPostprocessor.COCO_CLASS_COUNT).map { index ->
                val name = names[index.toString()] as? String
                    ?: error("The class-label file is missing or has an invalid COCO class $index.")
                require(name.isNotBlank()) {
                    "The class-label file is missing or has an invalid COCO class $index."
                }
                name
            }
            val modelSha256 = fields["onnx_sha256"] as? String
                ?: error("The class-label file does not contain a valid ONNX SHA-256 fingerprint.")
            require(modelSha256.matches(Regex("[0-9a-f]{64}"))) {
                "The class-label file does not contain a valid ONNX SHA-256 fingerprint."
            }

            val confidenceThreshold = fields["confidence_threshold"].asFiniteFloat()
            val iouThreshold = fields["iou_threshold"].asFiniteFloat()
            require(confidenceThreshold in 0f..1f && iouThreshold in 0f..1f) {
                "The model contract contains invalid confidence or IoU thresholds."
            }
            val maxDetections = fields["max_detections"].asWholeNumber()
            require(maxDetections in 1..MAX_DETECTIONS) {
                "The model contract requests an unsupported maximum detection count."
            }

            return ModelBundleContract(
                classNames = classNames,
                modelSha256 = modelSha256,
                confidenceThreshold = confidenceThreshold,
                iouThreshold = iouThreshold,
                maxDetections = maxDetections,
            )
        }

        private fun Any?.asWholeNumber(): Int {
            val number = this as? Number ?: return Int.MIN_VALUE
            val double = number.toDouble()
            if (!double.isFinite() || double % 1.0 != 0.0 ||
                double < Int.MIN_VALUE || double > Int.MAX_VALUE
            ) {
                return Int.MIN_VALUE
            }
            return double.toInt()
        }

        private fun Any?.asFiniteFloat(): Float {
            val number = this as? Number ?: return Float.NaN
            val value = number.toFloat()
            return if (value.isFinite()) value else Float.NaN
        }

        private const val EXPECTED_ARCHITECTURE = "YOLO11n"
        private const val EXPECTED_OUTPUT_LAYOUT = "BNC-or-BCN-raw-no-NMS"
        private const val MAX_DETECTIONS = 100
    }
}

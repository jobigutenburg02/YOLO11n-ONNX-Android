package org.iitropar.yoloonnx

import org.junit.Assert.assertEquals
import org.junit.Assert.assertThrows
import org.junit.Test

class ModelBundleContractTest {
    @Test
    fun parsesTheSupportedContract() {
        val parsed = ModelBundleContract.parse(validContract())

        assertEquals(80, parsed.classNames.size)
        assertEquals("class-0", parsed.classNames.first())
        assertEquals("class-79", parsed.classNames.last())
        assertEquals("a".repeat(64), parsed.modelSha256)
        assertEquals(0.25f, parsed.confidenceThreshold, 0.0001f)
        assertEquals(0.45f, parsed.iouThreshold, 0.0001f)
        assertEquals(20, parsed.maxDetections)
    }

    @Test
    fun rejectsAContractWithAMissingClass() {
        val fields = validContract().toMutableMap()
        fields["names"] = validNames().toMutableMap().apply { remove("17") }

        assertThrows(IllegalStateException::class.java) {
            ModelBundleContract.parse(fields)
        }
    }

    @Test
    fun rejectsUnsupportedShapeMetadataAndInvalidThresholds() {
        val wrongSize = validContract().toMutableMap().apply { put("imgsz", 640) }
        val invalidThreshold = validContract().toMutableMap().apply {
            put("confidence_threshold", Double.NaN)
        }

        assertThrows(IllegalArgumentException::class.java) {
            ModelBundleContract.parse(wrongSize)
        }
        assertThrows(IllegalArgumentException::class.java) {
            ModelBundleContract.parse(invalidThreshold)
        }
    }

    @Test
    fun rejectsInvalidFingerprintAndDetectionLimit() {
        val invalidHash = validContract().toMutableMap().apply { put("onnx_sha256", "bad") }
        val invalidLimit = validContract().toMutableMap().apply { put("max_detections", 101) }

        assertThrows(IllegalArgumentException::class.java) {
            ModelBundleContract.parse(invalidHash)
        }
        assertThrows(IllegalArgumentException::class.java) {
            ModelBundleContract.parse(invalidLimit)
        }
    }

    private fun validContract(): Map<String, Any?> = mapOf(
        "architecture" to "YOLO11n",
        "imgsz" to 320,
        "output_layout" to "BNC-or-BCN-raw-no-NMS",
        "names" to validNames(),
        "onnx_sha256" to "a".repeat(64),
        "confidence_threshold" to 0.25,
        "iou_threshold" to 0.45,
        "max_detections" to 20,
    )

    private fun validNames(): Map<String, String> =
        (0 until 80).associate { it.toString() to "class-$it" }
}

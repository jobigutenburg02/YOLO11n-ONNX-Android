package org.iitropar.yoloonnx

/** Per camera binding. Only completed detections advance this clock. */
internal class DetectionRate {
    private var windowStart = -1L
    private var intervals = 0
    private var rate: Double? = null

    fun completed(nowMs: Long): Double? {
        if (windowStart < 0) {
            windowStart = nowMs
            return null
        }
        intervals++
        val elapsed = nowMs - windowStart
        if (elapsed >= 1_000) {
            rate = intervals * 1_000.0 / elapsed
            windowStart = nowMs
            intervals = 0
        }
        return rate
    }
}

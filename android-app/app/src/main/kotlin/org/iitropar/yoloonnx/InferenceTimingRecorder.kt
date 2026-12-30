package org.iitropar.yoloonnx

import java.util.Locale

internal class InferenceTimingRecorder(private val capacity: Int = DEFAULT_CAPACITY) {
    private val samples = ArrayDeque<InferenceTiming>()

    init {
        require(capacity > 0)
    }

    @Synchronized
    fun record(timing: InferenceTiming) {
        if (samples.size == capacity) samples.removeFirst()
        samples.addLast(timing)
    }

    @Synchronized
    fun sampleCount(): Int = samples.size

    @Synchronized
    fun clear() {
        samples.clear()
    }

    fun toCsv(): String = formatCsv(synchronized(this) { samples.toList() })

    private fun formatCsv(snapshot: List<InferenceTiming>): String = buildString {
        appendLine("sample,total_ms,preprocessing_ms,inference_ms,postprocessing_ms")
        snapshot.forEachIndexed { index, timing ->
            appendLine(
                String.format(
                    Locale.US,
                    "%d,%.3f,%.3f,%.3f,%.3f",
                    index + 1,
                    timing.totalMs,
                    timing.preprocessingMs,
                    timing.inferenceMs,
                    timing.postprocessingMs,
                ),
            )
        }
    }

    companion object {
        const val DEFAULT_CAPACITY = 1_000
    }
}

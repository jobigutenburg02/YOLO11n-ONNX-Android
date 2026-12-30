package org.iitropar.yoloonnx

import org.junit.Assert.assertEquals
import org.junit.Test

class InferenceTimingRecorderTest {
    @Test
    fun exportsRecordedSamplesAsCsv() {
        val recorder = InferenceTimingRecorder(capacity = 2)
        recorder.record(timing(total = 12.5, preprocessing = 1.0, inference = 10.0, postprocessing = 1.5))

        assertEquals(1, recorder.sampleCount())
        assertEquals(
            "sample,total_ms,preprocessing_ms,inference_ms,postprocessing_ms\n" +
                "1,12.500,1.000,10.000,1.500\n",
            recorder.toCsv(),
        )
    }

    @Test
    fun retainsOnlyTheMostRecentSamplesWithinItsCapacity() {
        val recorder = InferenceTimingRecorder(capacity = 2)
        recorder.record(timing(total = 10.0, preprocessing = 1.0, inference = 8.0, postprocessing = 1.0))
        recorder.record(timing(total = 20.0, preprocessing = 2.0, inference = 16.0, postprocessing = 2.0))
        recorder.record(timing(total = 30.0, preprocessing = 3.0, inference = 24.0, postprocessing = 3.0))

        assertEquals(2, recorder.sampleCount())
        assertEquals(
            "sample,total_ms,preprocessing_ms,inference_ms,postprocessing_ms\n" +
                "1,20.000,2.000,16.000,2.000\n" +
                "2,30.000,3.000,24.000,3.000\n",
            recorder.toCsv(),
        )
    }

    @Test
    fun clearRemovesPreviouslyRecordedSamples() {
        val recorder = InferenceTimingRecorder()
        recorder.record(timing(total = 10.0, preprocessing = 1.0, inference = 8.0, postprocessing = 1.0))

        recorder.clear()

        assertEquals(0, recorder.sampleCount())
        assertEquals(
            "sample,total_ms,preprocessing_ms,inference_ms,postprocessing_ms\n",
            recorder.toCsv(),
        )
    }

    private fun timing(
        total: Double,
        preprocessing: Double,
        inference: Double,
        postprocessing: Double,
    ) = InferenceTiming(preprocessing, inference, postprocessing, total)
}

package org.iitropar.yoloonnx

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

class DetectionRateTest {
    @Test
    fun countsIntervalsBetweenCompletionsAndUsesElapsedTime() {
        val clock = DetectionRate()
        assertNull(clock.completed(0))
        assertNull(clock.completed(500))
        assertEquals(1.6, clock.completed(1250)!!, 0.0001)
        assertEquals(1.6, clock.completed(1750)!!, 0.0001)
        assertEquals(2.0, clock.completed(2250)!!, 0.0001)
    }

    @Test
    fun includesStallsAndStartsFreshForANewBinding() {
        val clock = DetectionRate()
        clock.completed(100)
        assertEquals(0.25, clock.completed(4100)!!, 0.0001)
        assertNull(DetectionRate().completed(4200))
    }
}

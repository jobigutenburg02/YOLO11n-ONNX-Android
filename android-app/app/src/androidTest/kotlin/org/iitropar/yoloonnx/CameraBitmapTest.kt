package org.iitropar.yoloonnx

import android.graphics.Color
import androidx.test.ext.junit.runners.AndroidJUnit4
import java.nio.ByteBuffer
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertSame
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class CameraBitmapTest {
    @Test
    fun matchesRgbaWithRowPaddingAndAllQuarterTurns() {
        val colors = intArrayOf(Color.RED, Color.GREEN, Color.BLUE, Color.WHITE, Color.BLACK, Color.CYAN)
        val orders = listOf(
            intArrayOf(0, 1, 2, 3, 4, 5), intArrayOf(3, 0, 4, 1, 5, 2),
            intArrayOf(5, 4, 3, 2, 1, 0), intArrayOf(2, 5, 1, 4, 0, 3),
        )
        val scratch = CameraBitmap()
        try {
            for (stride in listOf(12, 20, 15)) {
                val buffer = ByteBuffer.allocateDirect(stride + 12)
                colors.forEachIndexed { i, color ->
                    buffer.position(i / 3 * stride + i % 3 * 4)
                    buffer.put(Color.red(color).toByte()).put(Color.green(color).toByte())
                        .put(Color.blue(color).toByte()).put(255.toByte())
                }
                buffer.rewind()
                orders.forEachIndexed { index, order ->
                    val bitmap = scratch.read(buffer, 3, 2, stride, 4, index * 90)
                    assertEquals(if (index % 2 == 0) 3 else 2, bitmap.width)
                    val actual = IntArray(6)
                    bitmap.getPixels(actual, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
                    assertArrayEquals(IntArray(6) { colors[order[it]] }, actual)
                    assertSame(bitmap, scratch.read(buffer, 3, 2, stride, 4, index * 90))
                    assertEquals(0, buffer.position())
                }
            }
        } finally {
            scratch.clear()
        }
    }
}

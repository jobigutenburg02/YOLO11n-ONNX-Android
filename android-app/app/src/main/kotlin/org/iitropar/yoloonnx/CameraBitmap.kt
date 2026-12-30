package org.iitropar.yoloonnx

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import androidx.camera.core.ImageProxy
import java.nio.ByteBuffer
import java.nio.ByteOrder

/** Analyzer-only scratch space. The preview never holds these mutable bitmaps. */
internal class CameraBitmap {
    private var raw: Bitmap? = null
    private var rotated: Bitmap? = null
    private val matrix = Matrix()
    private val canvas = Canvas()
    private var pixels = IntArray(0)

    fun read(image: ImageProxy): Bitmap {
        val plane = image.planes.first()
        return read(
            plane.buffer, image.width, image.height, plane.rowStride, plane.pixelStride,
            image.imageInfo.rotationDegrees,
        )
    }

    internal fun read(
        rgba: ByteBuffer, width: Int, height: Int, rowStride: Int, pixelStride: Int, rotation: Int,
    ): Bitmap {
        require(pixelStride == 4 && rowStride >= width * 4)
        val bitmap = raw.reuse(width, height).also { raw = it }
        // Read RGBA explicitly. Bitmap native byte order may differ across graphics backends.
        val source = rgba.duplicate().order(ByteOrder.BIG_ENDIAN)
        source.rewind()
        if (pixels.size != width * height) pixels = IntArray(width * height)
        val words = source.asIntBuffer()
        when {
            rowStride == width * 4 -> words.get(pixels)
            rowStride % 4 == 0 -> for (y in 0 until height) {
                words.position(y * (rowStride / 4))
                words.get(pixels, y * width, width)
            }
            else -> for (y in 0 until height) {
                source.position(y * rowStride)
                for (x in 0 until width) pixels[y * width + x] = source.int
            }
        }
        for (i in pixels.indices) pixels[i] = Integer.rotateRight(pixels[i], 8)
        bitmap.setPixels(pixels, 0, width, 0, 0, width, height)
        if (rotation == 0) return bitmap
        val swap = rotation == 90 || rotation == 270
        val target = rotated.reuse(if (swap) height else width, if (swap) width else height)
        rotated = target
        matrix.setRotate(rotation.toFloat(), width / 2f, height / 2f)
        matrix.postTranslate((target.width - width) / 2f, (target.height - height) / 2f)
        canvas.setBitmap(target)
        canvas.drawBitmap(bitmap, matrix, null)
        canvas.setBitmap(null)
        return target
    }

    private fun Bitmap?.reuse(width: Int, height: Int): Bitmap {
        if (this != null && this.width == width && this.height == height) return this
        this?.recycle()
        return Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
    }

    fun clear() {
        raw?.recycle()
        rotated?.recycle()
        raw = null
        rotated = null
        pixels = IntArray(0)
    }
}

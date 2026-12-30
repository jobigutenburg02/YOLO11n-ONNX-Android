package org.iitropar.yoloonnx

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.util.TypedValue
import android.view.View
import androidx.camera.view.TransformExperimental
import androidx.camera.view.transform.CoordinateTransform
import java.util.Locale

internal class DetectionOverlayView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : View(context, attrs) {
    private val boxPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(40, 220, 100)
        style = Paint.Style.STROKE
        strokeWidth = 3f * resources.displayMetrics.density
    }
    private val labelBackgroundPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(40, 220, 100)
        style = Paint.Style.FILL
    }
    private val labelPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.BLACK
        textSize = TypedValue.applyDimension(TypedValue.COMPLEX_UNIT_SP, 15f, resources.displayMetrics)
    }

    private val bounds = RectF()
    private val padding = 6f * resources.displayMetrics.density
    private val labelHeight = labelPaint.textSize + padding * 2f
    private val formatter = java.text.DecimalFormat("0.00", java.text.DecimalFormatSymbols(Locale.US))
    private var boxes = emptyList<Box>()
    private val expire = Runnable { clear() }

    @TransformExperimental
    fun update(detections: List<Detection>, names: List<String>, transform: CoordinateTransform) {
        removeCallbacks(expire)
        if (detections.isEmpty() && boxes.isEmpty()) return
        boxes = detections.map { detection ->
            bounds.set(detection.left, detection.top, detection.right, detection.bottom)
            transform.mapRect(bounds)
            val label = "${names[detection.classIndex]} ${formatter.format(detection.confidence.toDouble())}"
            Box(RectF(bounds), label, labelPaint.measureText(label) + padding * 2f)
        }
        if (boxes.isNotEmpty()) postDelayed(expire, 750)
        invalidate()
    }

    fun clear() {
        removeCallbacks(expire)
        if (boxes.isEmpty()) return
        boxes = emptyList()
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        for ((rect, label, labelWidth) in boxes) {
            canvas.drawRect(rect, boxPaint)
            val left = rect.left.coerceIn(0f, (width - labelWidth).coerceAtLeast(0f))
            val top = (rect.top - labelHeight).coerceAtLeast(0f)
            canvas.drawRect(left, top, left + labelWidth, top + labelHeight, labelBackgroundPaint)
            canvas.drawText(label, left + padding, top + labelHeight - padding, labelPaint)
        }
    }

    private data class Box(val bounds: RectF, val label: String, val width: Float)
}

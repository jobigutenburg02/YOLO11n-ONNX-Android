package org.iitropar.yoloonnx

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.io.Closeable
import java.nio.FloatBuffer
import kotlin.math.min
import kotlin.math.roundToInt

internal data class InferenceTiming(
    val preprocessingMs: Double,
    val inferenceMs: Double,
    val postprocessingMs: Double,
    val totalMs: Double,
)

internal data class InferenceResult(
    val detections: List<Detection>,
    val timing: InferenceTiming,
)

internal class OnnxYoloDetector(
    modelPath: String,
    private val classNames: List<String>,
    private val confidenceThreshold: Float,
    private val iouThreshold: Float,
    private val maxDetections: Int,
) : Closeable {
    private val environment = OrtEnvironment.getEnvironment()
    // Owned by the single analyzer. Neither the tensors nor their backing memory escape.
    private val pixels = IntArray(PLANE)
    private val rgb = FloatArray(3 * PLANE)
    private val inputBuffer = directFloats(rgb.size)
    private val outputBuffer = directFloats(FEATURE_COUNT * CANDIDATES)
    private val rows = Array(FEATURE_COUNT) { FloatArray(CANDIDATES) }
    private val letterbox = Bitmap.createBitmap(INPUT_SIZE, INPUT_SIZE, Bitmap.Config.ARGB_8888)
    private val canvas = Canvas(letterbox)
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val destination = Rect()
    private val session: OrtSession
    private val input: OnnxTensor
    private val output: OnnxTensor
    private val inputs: Map<String, OnnxTensor>
    private val outputs: Map<String, OnnxTensor>
    private val outputLayout: OutputLayout

    init {
        session = OrtSession.SessionOptions().use { options ->
            options.setIntraOpNumThreads(2)
            options.setInterOpNumThreads(1)
            environment.createSession(modelPath, options)
        }
        try {
            outputLayout = validateModel()
            input = OnnxTensor.createTensor(
                environment, inputBuffer, longArrayOf(1, 3, INPUT_SIZE.toLong(), INPUT_SIZE.toLong()),
            )
            try {
                val shape = (session.outputInfo.values.first().info as TensorInfo).shape
                output = OnnxTensor.createTensor(environment, outputBuffer, shape)
            } catch (failure: Throwable) {
                input.close()
                throw failure
            }
        } catch (failure: Throwable) {
            session.close()
            letterbox.recycle()
            throw failure
        }
        inputs = mapOf(session.inputNames.first() to input)
        outputs = mapOf(session.outputNames.first() to output)
    }

    private fun validateModel(): OutputLayout {
        require(classNames.size == YoloPostprocessor.COCO_CLASS_COUNT) {
            "The model bundle must contain exactly 80 COCO class names."
        }
        require(session.inputNames.size == 1 && session.outputNames.size == 1) {
            "Expected one model input and one model output."
        }
        val inputName = session.inputNames.first()
        val outputName = session.outputNames.first()

        val inputInfo = session.inputInfo[inputName]?.info as? TensorInfo
            ?: error("The ONNX model input must be a tensor.")
        require(inputInfo.type == OnnxJavaType.FLOAT) {
            "Expected an FP32 model input; received ${inputInfo.type}."
        }
        val inputShape = inputInfo.shape
        require(
            inputShape.contentEquals(longArrayOf(1, 3, INPUT_SIZE.toLong(), INPUT_SIZE.toLong()))
        ) {
            "Expected an FP32 model input shaped [1, 3, $INPUT_SIZE, $INPUT_SIZE]; " +
                "received ${inputShape.contentToString()}."
        }

        val outputInfo = session.outputInfo[outputName]?.info as? TensorInfo
            ?: error("The ONNX model output must be a tensor.")
        require(outputInfo.type == OnnxJavaType.FLOAT) {
            "Expected an FP32 model output; received ${outputInfo.type}."
        }
        val outputShape = outputInfo.shape
        require(outputShape.size == 3 && outputShape[0] == 1L) {
            "Expected a batch-1 raw YOLO detection tensor; received ${outputShape.contentToString()}."
        }
        return when {
            outputShape[1] == FEATURE_COUNT.toLong() && outputShape[2] == CANDIDATES.toLong() ->
                OutputLayout.FEATURES_FIRST
            outputShape[2] == FEATURE_COUNT.toLong() && outputShape[1] == CANDIDATES.toLong() ->
                OutputLayout.CANDIDATES_FIRST
            else -> error(
                "Expected an output with 2100 candidates and 84 features (4 box values and 80 COCO scores); " +
                    "received ${outputShape.contentToString()}."
            )
        }
    }

    fun detect(bitmap: Bitmap): InferenceResult {
        val start = System.nanoTime()
        val geometry = LetterboxGeometry.create(bitmap.width, bitmap.height)
        prepareInput(bitmap, geometry)
        val prepared = System.nanoTime()
        // Pinned outputs belong to the caller. Closing the Result leaves them reusable.
        session.run(inputs, outputs).use { }
        val inferred = System.nanoTime()
        outputBuffer.rewind()
        if (outputLayout == OutputLayout.FEATURES_FIRST) {
            for (row in rows) outputBuffer.get(row)
        } else {
            for (candidate in 0 until CANDIDATES) {
                for (row in rows) row[candidate] = outputBuffer.get()
            }
        }
        val detections = YoloPostprocessor.decode(
            rows, INPUT_SIZE, geometry.paddingLeft, geometry.paddingTop, geometry.scale,
            bitmap.width, bitmap.height, confidenceThreshold, iouThreshold, maxDetections,
        )
        val end = System.nanoTime()
        return InferenceResult(
            detections,
            InferenceTiming(
                (prepared - start) / 1e6, (inferred - prepared) / 1e6,
                (end - inferred) / 1e6, (end - start) / 1e6,
            ),
        )
    }

    private fun prepareInput(bitmap: Bitmap, geometry: LetterboxGeometry) {
        destination.set(
            geometry.paddingLeft, geometry.paddingTop,
            geometry.paddingLeft + geometry.resizedWidth,
            geometry.paddingTop + geometry.resizedHeight,
        )
        canvas.drawColor(Color.rgb(PADDING_VALUE, PADDING_VALUE, PADDING_VALUE))
        canvas.drawBitmap(bitmap, null, destination, paint)
        letterbox.getPixels(pixels, 0, INPUT_SIZE, 0, 0, INPUT_SIZE, INPUT_SIZE)
        for (i in pixels.indices) {
            val pixel = pixels[i]
            rgb[i] = Color.red(pixel) / 255f
            rgb[PLANE + i] = Color.green(pixel) / 255f
            rgb[2 * PLANE + i] = Color.blue(pixel) / 255f
        }
        inputBuffer.rewind()
        inputBuffer.put(rgb)
        inputBuffer.rewind()
    }

    override fun close() {
        try {
            output.close()
        } finally {
            try {
                input.close()
            } finally {
                session.close()
                letterbox.recycle()
            }
        }
    }

    private data class LetterboxGeometry(
        val scale: Float,
        val resizedWidth: Int,
        val resizedHeight: Int,
        val paddingLeft: Int,
        val paddingTop: Int,
    ) {
        companion object {
            fun create(width: Int, height: Int): LetterboxGeometry {
                require(width > 0 && height > 0)
                val scale = min(INPUT_SIZE / width.toFloat(), INPUT_SIZE / height.toFloat())
                val resizedWidth = (width * scale).roundToInt().coerceIn(1, INPUT_SIZE)
                val resizedHeight = (height * scale).roundToInt().coerceIn(1, INPUT_SIZE)
                return LetterboxGeometry(
                    scale = scale,
                    resizedWidth = resizedWidth,
                    resizedHeight = resizedHeight,
                    paddingLeft = (INPUT_SIZE - resizedWidth) / 2,
                    paddingTop = (INPUT_SIZE - resizedHeight) / 2,
                )
            }
        }
    }

    private enum class OutputLayout {
        FEATURES_FIRST,
        CANDIDATES_FIRST,
    }

    companion object {
        const val INPUT_SIZE = 320
        private const val PLANE = INPUT_SIZE * INPUT_SIZE
        private const val CANDIDATES = 2100 // 40² + 20² + 10², as exported by Notebook 05.
        private fun directFloats(count: Int): FloatBuffer =
            ByteBuffer.allocateDirect(count * Float.SIZE_BYTES).order(ByteOrder.nativeOrder()).asFloatBuffer()

        private const val FEATURE_COUNT = 84
        private const val PADDING_VALUE = 114
    }
}

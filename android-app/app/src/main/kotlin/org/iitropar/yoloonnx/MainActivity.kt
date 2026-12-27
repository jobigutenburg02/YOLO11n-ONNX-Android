package org.iitropar.yoloonnx

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.Bundle
import android.os.SystemClock
import android.util.Size
import android.view.Gravity
import android.view.ViewGroup
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.ComponentActivity
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import org.json.JSONObject
import java.io.File
import java.io.InputStream
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : ComponentActivity() {
    private val cameraExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private val modelExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private lateinit var statusView: TextView
    private lateinit var cameraButton: Button
    private lateinit var exportTimingButton: Button
    private lateinit var clearTimingButton: Button
    private lateinit var overlayView: DetectionOverlayView
    private val timingRecorder = InferenceTimingRecorder()

    private var cameraProvider: ProcessCameraProvider? = null
    private var imageAnalysis: ImageAnalysis? = null
    private var detector: OnnxYoloDetector? = null
    private var classNames: List<String> = emptyList()
    private var cameraRunning = false
    private var loadingModel = false
    @Volatile
    private var destroyed = false
    private var activeModelFile: File? = null
    private val detectorLock = Any()

    private val modelPicker =
        registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri ->
            if (uri != null) loadModelBundle(uri)
        }

    private val timingExporter =
        registerForActivityResult(ActivityResultContracts.CreateDocument("text/csv")) { uri ->
            if (uri != null) exportTimingCsv(uri)
        }

    private val cameraPermission =
        registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
            if (granted) startCamera()
            else setStatus("Camera permission is needed for live detection.")
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        WindowCompat.enableEdgeToEdge(window)
        buildInterface()
    }

    private fun buildInterface() {
        val density = resources.displayMetrics.density
        val horizontalPadding = (16 * density).toInt()
        val topPadding = (12 * density).toInt()
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(horizontalPadding, topPadding, horizontalPadding, 0)
            setBackgroundColor(android.graphics.Color.rgb(18, 22, 30))
        }
        ViewCompat.setOnApplyWindowInsetsListener(root) { view, windowInsets ->
            val safeInsets = windowInsets.getInsets(
                WindowInsetsCompat.Type.systemBars() or WindowInsetsCompat.Type.displayCutout(),
            )
            view.setPadding(
                horizontalPadding + safeInsets.left,
                topPadding + safeInsets.top,
                horizontalPadding + safeInsets.right,
                safeInsets.bottom,
            )
            windowInsets
        }

        val title = TextView(this).apply {
            text = "YOLO11n on ONNX Runtime"
            textSize = 22f
            setTextColor(android.graphics.Color.WHITE)
        }
        root.addView(title)

        val controls = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val importButton = Button(this).apply {
            text = "Load model bundle"
            setOnClickListener {
                modelPicker.launch(arrayOf("application/zip", "application/octet-stream", "*/*"))
            }
        }
        controls.addView(importButton, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))

        cameraButton = Button(this).apply {
            text = "Start camera"
            isEnabled = false
            setOnClickListener {
                if (cameraRunning) stopCamera() else requestCameraAndStart()
            }
        }
        controls.addView(cameraButton, LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f))
        root.addView(controls)

        statusView = TextView(this).apply {
            text = "Select yolo11n_android_bundle.zip from the Colab export notebook."
            textSize = 14f
            setTextColor(android.graphics.Color.WHITE)
            setPadding(0, (6 * density).toInt(), 0, (8 * density).toInt())
        }
        root.addView(statusView)

        val timingControls = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        exportTimingButton = Button(this).apply {
            text = "Export timing CSV"
            isEnabled = false
            setOnClickListener { timingExporter.launch("yolo-inference-timings.csv") }
        }
        timingControls.addView(
            exportTimingButton,
            LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f),
        )
        clearTimingButton = Button(this).apply {
            text = "Clear samples"
            isEnabled = false
            setOnClickListener {
                timingRecorder.clear()
                updateTimingControls()
            }
        }
        timingControls.addView(
            clearTimingButton,
            LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f),
        )
        root.addView(timingControls)

        overlayView = DetectionOverlayView(this)
        root.addView(
            overlayView,
            LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f),
        )

        val legal = TextView(this).apply {
            text = "Ultralytics YOLO11n • AGPL-3.0 • View license and source"
            textSize = 12f
            setTextColor(android.graphics.Color.LTGRAY)
            gravity = Gravity.CENTER
            setPadding(0, (10 * density).toInt(), 0, (10 * density).toInt())
            setOnClickListener { showLicenseNotice() }
        }
        root.addView(legal)

        setContentView(root)
        WindowCompat.getInsetsController(window, root).apply {
            isAppearanceLightStatusBars = false
            isAppearanceLightNavigationBars = false
        }
        ViewCompat.requestApplyInsets(root)
    }

    private fun showLicenseNotice() {
        android.app.AlertDialog.Builder(this)
            .setTitle("Open-source notices")
            .setMessage(
                "This demonstration is provided without warranty under GNU AGPL-3.0. " +
                    "The complete corresponding source code and license are available at:\n\n" +
                    "$SOURCE_URL\n\n" +
                    "The pretrained Ultralytics YOLO11n model has separate upstream terms. " +
                    "ONNX Runtime is MIT-licensed; AndroidX CameraX is Apache-2.0."
            )
            .setPositiveButton("OK", null)
            .show()
    }

    private fun loadModelBundle(uri: android.net.Uri) {
        if (loadingModel) return
        loadingModel = true
        cameraButton.isEnabled = false
        stopCamera()
        setStatus("Importing and checking the model bundle…")

        modelExecutor.execute {
            var imported: ImportedModelBundle? = null
            var newDetector: OnnxYoloDetector? = null
            var installed = false
            try {
                imported = contentResolver.openInputStream(uri)?.use { input ->
                    readModelBundle(input)
                } ?: error("The selected model bundle could not be opened.")

                val model = requireNotNull(imported)
                newDetector = OnnxYoloDetector(
                    model.modelFile.absolutePath,
                    model.contract.classNames,
                    model.contract.confidenceThreshold,
                    model.contract.iouThreshold,
                    model.contract.maxDetections,
                )
                synchronized(detectorLock) {
                    if (destroyed) {
                        newDetector?.close()
                        model.modelFile.delete()
                        return@synchronized
                    }
                    val oldDetector = detector
                    val oldModelFile = activeModelFile
                    detector = newDetector
                    activeModelFile = model.modelFile
                    classNames = model.contract.classNames
                    installed = true
                    oldDetector?.close()
                    oldModelFile?.delete()
                }

                runOnUiThread {
                    if (destroyed) return@runOnUiThread
                    loadingModel = false
                    cameraButton.isEnabled = detector != null
                    setStatus("Model ready: YOLO11n • 320 × 320 • 80 COCO classes • offline CPU inference")
                }
            } catch (error: Exception) {
                if (!installed) {
                    newDetector?.close()
                    imported?.modelFile?.delete()
                }
                runOnUiThread {
                    if (destroyed) return@runOnUiThread
                    loadingModel = false
                    cameraButton.isEnabled = detector != null
                    setStatus("Model load failed: ${error.message ?: error.javaClass.simpleName}")
                }
            }
        }
    }

    private fun readModelBundle(input: InputStream): ImportedModelBundle =
        ModelBundleImporter(cacheDir, ::parseLabels).import(input)

    private fun parseLabels(json: String): ModelBundleContract {
        require(json.length <= MAX_LABEL_BYTES) { "The class-label file is too large." }
        val root = JSONObject(json)
        val namesObject = root.optJSONObject("names")
        val names = namesObject?.let { objectValue ->
            buildMap<String, Any?> {
                val keys = objectValue.keys()
                while (keys.hasNext()) {
                    val key = keys.next()
                    put(key, objectValue.opt(key))
                }
            }
        }
        return ModelBundleContract.parse(
            mapOf(
                "architecture" to root.opt("architecture"),
                "imgsz" to root.opt("imgsz"),
                "output_layout" to root.opt("output_layout"),
                "names" to names,
                "onnx_sha256" to root.opt("onnx_sha256"),
                "confidence_threshold" to root.opt("confidence_threshold"),
                "iou_threshold" to root.opt("iou_threshold"),
                "max_detections" to root.opt("max_detections"),
            ),
        )
    }

    private fun requestCameraAndStart() {
        if (detector == null || loadingModel) {
            setStatus("Load a valid model bundle before starting the camera.")
            return
        }
        when {
            ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) ==
                PackageManager.PERMISSION_GRANTED -> startCamera()
            else -> cameraPermission.launch(Manifest.permission.CAMERA)
        }
    }

    private fun startCamera() {
        if (cameraRunning || detector == null) return
        setStatus("Starting camera…")
        val providerFuture = ProcessCameraProvider.getInstance(this)
        providerFuture.addListener({
            try {
                val provider = providerFuture.get()
                val analysis = ImageAnalysis.Builder()
                    .setTargetResolution(Size(640, 480))
                    .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                    .build()
                analysis.setAnalyzer(cameraExecutor) { image ->
                    analyzeFrame(image)
                }

                provider.unbindAll()
                provider.bindToLifecycle(
                    this,
                    CameraSelector.DEFAULT_BACK_CAMERA,
                    analysis,
                )
                cameraProvider = provider
                imageAnalysis = analysis
                cameraRunning = true
                cameraButton.text = "Stop camera"
                setStatus("Camera active. Inference runs locally on this device.")
            } catch (error: Exception) {
                cameraRunning = false
                cameraButton.text = "Start camera"
                setStatus("Could not start camera: ${error.message ?: error.javaClass.simpleName}")
            }
        }, ContextCompat.getMainExecutor(this))
    }

    private fun stopCamera() {
        imageAnalysis?.clearAnalyzer()
        cameraProvider?.unbindAll()
        imageAnalysis = null
        cameraRunning = false
        if (::cameraButton.isInitialized) {
            cameraButton.text = "Start camera"
            cameraButton.isEnabled = detector != null && !loadingModel
        }
    }

    private fun analyzeFrame(image: ImageProxy) {
        var bitmap: Bitmap? = null
        try {
            bitmap = image.toUprightBitmap()
            val frameBitmap = requireNotNull(bitmap)
            val startedAt = SystemClock.elapsedRealtimeNanos()
            val result = synchronized(detectorLock) {
                detector?.let { activeDetector ->
                    FrameResult(activeDetector.detect(frameBitmap), classNames)
                }
            }
            if (result == null) {
                return
            }
            val detections = result.inference.detections
            val names = result.classNames
            val timing = result.inference.timing
            timingRecorder.record(timing)
            val elapsedMs = (SystemClock.elapsedRealtimeNanos() - startedAt) / 1_000_000f
            val completedBitmap = requireNotNull(bitmap)

            runOnUiThread {
                if (!isFinishing && !isDestroyed) {
                    overlayView.update(completedBitmap, detections, names)
                    updateTimingControls()
                    statusView.text = if (timing != null) {
                        String.format(
                            java.util.Locale.US,
                            "Objects: %d • Total: %.1f ms\nPre: %.1f ms • ONNX: %.1f ms • Post: %.1f ms",
                            detections.size,
                            timing.totalMs,
                            timing.preprocessingMs,
                            timing.inferenceMs,
                            timing.postprocessingMs,
                        )
                    } else {
                        String.format(
                            java.util.Locale.US,
                            "Objects: %d • Frame processing: %.1f ms • Device: CPU",
                            detections.size,
                            elapsedMs,
                        )
                    }
                } else {
                    completedBitmap.recycle()
                }
            }
            // The UI callback now owns this bitmap and will display or recycle it.
            bitmap = null
        } catch (error: Exception) {
            runOnUiThread {
                if (!isFinishing && !isDestroyed) {
                    setStatus("Frame inference failed: ${error.message ?: error.javaClass.simpleName}")
                }
            }
        } finally {
            bitmap?.takeUnless { it.isRecycled }?.recycle()
            image.close()
        }
    }

    private fun ImageProxy.toUprightBitmap(): Bitmap {
        require(planes.isNotEmpty()) { "Camera did not provide an RGBA image plane." }
        val plane = planes[0]
        val buffer = plane.buffer.duplicate()
        val pixels = IntArray(width * height)
        for (y in 0 until height) {
            for (x in 0 until width) {
                val index = y * plane.rowStride + x * plane.pixelStride
                val red = buffer.get(index).toInt() and 0xFF
                val green = buffer.get(index + 1).toInt() and 0xFF
                val blue = buffer.get(index + 2).toInt() and 0xFF
                val alpha = buffer.get(index + 3).toInt() and 0xFF
                pixels[y * width + x] =
                    (alpha shl 24) or (red shl 16) or (green shl 8) or blue
            }
        }

        val cameraBitmap = Bitmap.createBitmap(
            pixels,
            0,
            width,
            width,
            height,
            Bitmap.Config.ARGB_8888,
        )
        val rotation = imageInfo.rotationDegrees
        if (rotation == 0) return cameraBitmap

        val matrix = Matrix().apply { postRotate(rotation.toFloat()) }
        val upright = Bitmap.createBitmap(
            cameraBitmap,
            0,
            0,
            cameraBitmap.width,
            cameraBitmap.height,
            matrix,
            true,
        )
        if (upright !== cameraBitmap) cameraBitmap.recycle()
        return upright
    }

    private fun setStatus(message: String) {
        if (::statusView.isInitialized) statusView.text = message
    }

    private fun updateTimingControls() {
        val hasSamples = timingRecorder.sampleCount() > 0
        exportTimingButton.isEnabled = hasSamples
        clearTimingButton.isEnabled = hasSamples
    }

    private fun exportTimingCsv(uri: android.net.Uri) {
        modelExecutor.execute {
            try {
                val csv = timingRecorder.toCsv()
                val output = contentResolver.openOutputStream(uri)
                    ?: error("Could not open the selected destination for writing.")
                output.bufferedWriter(Charsets.UTF_8).use { it.write(csv) }
                runOnUiThread {
                    if (!destroyed) Toast.makeText(this, "Timing CSV saved", Toast.LENGTH_SHORT).show()
                }
            } catch (error: Exception) {
                runOnUiThread {
                    if (!destroyed) {
                        Toast.makeText(
                            this,
                            "Could not export timings: ${error.message ?: error.javaClass.simpleName}",
                            Toast.LENGTH_LONG,
                        ).show()
                    }
                }
            }
        }
    }

    override fun onDestroy() {
        destroyed = true
        stopCamera()
        if (::overlayView.isInitialized) overlayView.clear()
        synchronized(detectorLock) {
            detector?.close()
            detector = null
            activeModelFile?.delete()
            activeModelFile = null
        }
        cameraExecutor.shutdown()
        modelExecutor.shutdown()
        super.onDestroy()
    }

    private data class FrameResult(
        val inference: InferenceResult,
        val classNames: List<String>,
    )

    companion object {
        private const val SOURCE_URL =
            "https://github.com/jobigutenburg02/YOLO11n-ONNX-Android/tree/main/android-app"
        private const val MAX_LABEL_BYTES = 1024L * 1024L
    }
}

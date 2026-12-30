package org.iitropar.yoloonnx

import android.Manifest
import android.content.pm.PackageManager
import android.hardware.display.DisplayManager
import android.os.Bundle
import android.os.SystemClock
import android.util.Size
import android.view.Gravity
import android.view.ViewGroup
import android.widget.Button
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.core.Preview
import androidx.camera.core.UseCaseGroup
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.camera.view.TransformExperimental
import androidx.camera.view.transform.CoordinateTransform
import androidx.camera.view.transform.ImageProxyTransformFactory
import androidx.camera.view.transform.OutputTransform
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.doOnLayout
import java.io.File
import java.io.InputStream
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicReference
import org.json.JSONObject

@androidx.annotation.OptIn(TransformExperimental::class)
class MainActivity : ComponentActivity() {
    private val cameraExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private val exportExecutor: ExecutorService = Executors.newSingleThreadExecutor()
    private lateinit var statusView: TextView
    private lateinit var cameraButton: Button
    private lateinit var exportTimingButton: Button
    private lateinit var clearTimingButton: Button
    private lateinit var overlayView: DetectionOverlayView
    private val timingRecorder = InferenceTimingRecorder()

    private var cameraProvider: ProcessCameraProvider? = null
    private var imageAnalysis: ImageAnalysis? = null
    private lateinit var previewView: PreviewView
    private lateinit var importButton: Button
    private val cameraBitmap = CameraBitmap()
    private val transformFactory = ImageProxyTransformFactory().apply { isUsingRotationDegrees = true }
    private val pending = AtomicReference<FrameResult?>()
    @Volatile private var generation = 0L
    private var resumed = false
    private var rotation = -1
    private var lastStatusMs = 0L
    private var preview: Preview? = null
    @Volatile private var detector: OnnxYoloDetector? = null
    private var classNames: List<String> = emptyList()
    private var cameraRunning = false
    private var loadingModel = false
    @Volatile
    private var destroyed = false
    private var activeModelFile: File? = null
    private val displayListener = object : DisplayManager.DisplayListener {
        override fun onDisplayAdded(id: Int) = Unit
        override fun onDisplayRemoved(id: Int) = Unit
        override fun onDisplayChanged(id: Int) {
            val display = previewView.display ?: return
            if (display.displayId == id && cameraRunning && rotation != display.rotation) {
                releaseCamera()
                bindCamera()
            }
        }
    }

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
            else setStatus("Camera access denied. Tap Start camera to retry or enable it in Settings.")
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
        importButton = Button(this).apply {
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

        previewView = PreviewView(this).apply {
            scaleType = PreviewView.ScaleType.FIT_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
            setBackgroundColor(android.graphics.Color.BLACK)
        }
        overlayView = DetectionOverlayView(this)
        val cameraArea = FrameLayout(this).apply {
            addView(previewView)
            addView(overlayView)
        }
        root.addView(
            cameraArea,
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
        importButton.isEnabled = false
        cameraButton.isEnabled = false
        stopCamera()
        setStatus("Importing and checking the model bundle…")

        cameraExecutor.execute {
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
                // Import, inference and teardown run in order on the same worker.
                if (destroyed) {
                    newDetector.close()
                    model.modelFile.delete()
                    return@execute
                }
                val oldDetector = detector
                val oldModelFile = activeModelFile
                detector = newDetector
                activeModelFile = model.modelFile
                classNames = model.contract.classNames
                installed = true
                oldDetector?.close()
                oldModelFile?.delete()
                timingRecorder.clear()

                runOnUiThread {
                    if (destroyed) return@runOnUiThread
                    loadingModel = false
                    importButton.isEnabled = true
                    updateTimingControls()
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
                    importButton.isEnabled = true
                    updateTimingControls()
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
        if (cameraRunning || detector == null || loadingModel || destroyed) return
        cameraRunning = true
        cameraButton.text = "Stop camera"
        if (resumed) bindCamera()
    }

    private fun bindCamera() {
        val token = ++generation
        lastStatusMs = 0
        setStatus("Starting camera…")
        previewView.doOnLayout {
            if (generation != token) return@doOnLayout
            val targetRotation = previewView.display.rotation
            rotation = targetRotation
            val future = try {
                ProcessCameraProvider.getInstance(this)
            } catch (error: Exception) {
                stopCamera()
                setStatus("Camera service unavailable: ${error.message ?: error.javaClass.simpleName}")
                return@doOnLayout
            }
            future.addListener({
                if (generation != token) return@addListener
                try {
                    val provider = future.get()
                    val viewPort = requireNotNull(previewView.viewPort) { "Preview is unavailable." }
                    val live = Preview.Builder().setTargetRotation(targetRotation).build()
                    live.setSurfaceProvider(previewView.surfaceProvider)
                    val resolution = ResolutionStrategy(
                        Size(640, 480), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER,
                    )
                    val analysis = ImageAnalysis.Builder()
                        .setTargetRotation(targetRotation)
                        .setResolutionSelector(
                            ResolutionSelector.Builder().setResolutionStrategy(resolution).build(),
                        )
                        .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                        .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                        .build()
                    cameraProvider = provider
                    preview = live
                    imageAnalysis = analysis
                    val throughput = DetectionRate()
                    analysis.setAnalyzer(cameraExecutor) { image -> analyzeFrame(image, token, throughput) }
                    val group = UseCaseGroup.Builder().setViewPort(viewPort)
                        .addUseCase(live).addUseCase(analysis).build()
                    provider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA, group)
                    setStatus("Camera active. Inference runs locally on this device.")
                } catch (error: Exception) {
                    stopCamera()
                    setStatus("Could not start camera: ${error.message ?: error.javaClass.simpleName}")
                }
            }, ContextCompat.getMainExecutor(this))
        }
    }

    private fun releaseCamera() {
        ++generation
        pending.set(null)
        imageAnalysis?.clearAnalyzer()
        val bound = listOfNotNull(imageAnalysis, preview)
        if (bound.isNotEmpty()) cameraProvider?.unbind(*bound.toTypedArray())
        imageAnalysis = null
        preview = null
        cameraProvider = null
        overlayView.clear()
        cameraExecutor.execute { cameraBitmap.clear() }
    }

    private fun stopCamera() {
        cameraRunning = false
        releaseCamera()
        cameraButton.text = "Start camera"
        cameraButton.isEnabled = detector != null && !loadingModel
        if (!loadingModel) setStatus("Camera stopped.")
    }

    private fun analyzeFrame(image: ImageProxy, token: Long, throughput: DetectionRate) {
        try {
            if (token != generation) return
            val active = detector ?: return
            val source = transformFactory.getOutputTransform(image)
            val result = active.detect(cameraBitmap.read(image))
            if (token != generation) return
            val now = SystemClock.elapsedRealtime()
            timingRecorder.record(result.timing)
            val frame = FrameResult(token, result, classNames, source, throughput.completed(now), now)
            // Only one UI callback may be waiting, even when the main thread is busy.
            if (pending.getAndSet(frame) == null) runOnUiThread { displayLatest() }
        } catch (error: Exception) {
            runOnUiThread {
                if (generation == token) {
                    stopCamera()
                    setStatus("Frame inference failed: ${error.message ?: error.javaClass.simpleName}")
                }
            }
        } finally {
            image.close()
        }
    }

    private fun displayLatest() {
        val frame = pending.getAndSet(null) ?: return
        if (frame.token != generation || SystemClock.elapsedRealtime() - frame.completedMs > 500) return
        val (detections, timing) = frame.inference
        val target = previewView.outputTransform
        if (target == null) overlayView.clear()
        else overlayView.update(detections, frame.classNames, CoordinateTransform(frame.source, target))
        if (frame.completedMs - lastStatusMs < 250) return
        lastStatusMs = frame.completedMs
        updateTimingControls()
        val rate = frame.fps?.let { String.format(java.util.Locale.US, "%.1f", it) } ?: "…"
        setStatus(
            String.format(
                java.util.Locale.US,
                "%d objects • %s det/s • Total %.1f ms\nPre %.1f • ONNX %.1f • Post %.1f ms",
                detections.size, rate, timing.totalMs,
                timing.preprocessingMs, timing.inferenceMs, timing.postprocessingMs,
            ),
        )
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
        exportExecutor.execute {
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

    override fun onResume() {
        super.onResume()
        resumed = true
        getSystemService(DisplayManager::class.java).registerDisplayListener(displayListener, null)
        if (cameraRunning) {
            if (checkSelfPermission(Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
                bindCamera()
            } else {
                stopCamera()
                setStatus("Camera access is required. Tap Start camera to retry.")
            }
        }
    }

    override fun onPause() {
        resumed = false
        getSystemService(DisplayManager::class.java).unregisterDisplayListener(displayListener)
        releaseCamera()
        super.onPause()
    }

    override fun onDestroy() {
        destroyed = true
        releaseCamera()
        cameraExecutor.execute {
            try {
                detector?.close()
            } finally {
                detector = null
                activeModelFile?.delete()
                activeModelFile = null
            }
        }
        cameraExecutor.shutdown()
        exportExecutor.shutdown()
        super.onDestroy()
    }

    private data class FrameResult(
        val token: Long,
        val inference: InferenceResult,
        val classNames: List<String>,
        val source: OutputTransform,
        val fps: Double?,
        val completedMs: Long,
    )

    companion object {
        private const val SOURCE_URL =
            "https://github.com/jobigutenburg02/YOLO11n-ONNX-Android/tree/main/android-app"
        private const val MAX_LABEL_BYTES = 1024L * 1024L
    }
}

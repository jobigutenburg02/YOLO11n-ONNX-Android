package org.iitropar.yoloonnx

import java.io.ByteArrayOutputStream
import java.io.File
import java.io.InputStream
import java.io.OutputStream
import java.security.MessageDigest
import java.util.zip.ZipInputStream

internal data class ImportedModelBundle(
    val modelFile: File,
    val contract: ModelBundleContract,
)

internal class ModelBundleImporter(
    private val cacheDirectory: File,
    private val parseContract: (String) -> ModelBundleContract,
    private val modelFileName: String = "yolo11n.onnx",
    private val labelsFileName: String = "yolo11n_labels.json",
    private val minimumModelBytes: Long = 100_000L,
    private val maximumModelBytes: Long = 100L * 1024L * 1024L,
    private val maximumLabelsBytes: Long = 1024L * 1024L,
    private val copyBufferSize: Int = 16 * 1024,
) {
    fun import(input: InputStream): ImportedModelBundle {
        require(cacheDirectory.isDirectory || cacheDirectory.mkdirs()) {
            "Could not create private model storage."
        }
        val modelFile = File(cacheDirectory, "yolo11n-${System.nanoTime()}.onnx")
        val temporaryModel = File(cacheDirectory, "${modelFile.name}.pending")
        var contract: ModelBundleContract? = null
        var foundModel = false
        var foundLabels = false
        var totalBytes = 0L
        var entries = 0

        try {
            ZipInputStream(input.buffered()).use { archive ->
                while (true) {
                    val entry = archive.nextEntry ?: break
                    require(++entries <= 64) { "Too many entries in the model bundle." }
                    if (entry.isDirectory) {
                        // closeEntry() drains the expanded payload, bypassing the file limits.
                        require(archive.read() == -1) { "Directory entries must be empty." }
                        archive.closeEntry()
                        continue
                    }

                    when (entry.name) {
                        modelFileName -> {
                            require(!foundModel) { "The bundle contains a duplicate model entry." }
                            totalBytes += copyWithLimit(archive, temporaryModel.outputStream(), maximumModelBytes)
                            foundModel = true
                        }

                        labelsFileName -> {
                            require(!foundLabels) { "The bundle contains duplicate labels." }
                            val content = ByteArrayOutputStream()
                            totalBytes += copyWithLimit(archive, content, maximumLabelsBytes)
                            contract = parseContract(content.toString(Charsets.UTF_8.name()))
                            foundLabels = true
                        }

                        else -> error("Unexpected file in model bundle: ${entry.name}")
                    }
                    require(totalBytes <= maximumModelBytes + maximumLabelsBytes) {
                        "The model bundle is too large."
                    }
                    archive.closeEntry()
                }
            }

            require(foundModel && temporaryModel.isFile && temporaryModel.length() >= minimumModelBytes) {
                "The ZIP must contain a valid $modelFileName model."
            }
            val verifiedContract = contract
                ?: error("The ZIP must contain $labelsFileName with the 80 COCO class names.")
            val actualHash = temporaryModel.sha256()
            require(actualHash == verifiedContract.modelSha256) {
                "The ONNX model fingerprint does not match its class-label contract."
            }
            check(temporaryModel.renameTo(modelFile)) {
                "Could not save the selected ONNX model in the app's private storage."
            }
            return ImportedModelBundle(modelFile, verifiedContract)
        } finally {
            temporaryModel.delete()
        }
    }

    private fun copyWithLimit(input: InputStream, output: OutputStream, maximumBytes: Long): Long {
        output.use { destination ->
            val buffer = ByteArray(copyBufferSize)
            var total = 0L
            while (true) {
                val count = input.read(buffer)
                if (count < 0) break
                total += count
                require(total <= maximumBytes) { "A file in the bundle exceeds its size limit." }
                destination.write(buffer, 0, count)
            }
            return total
        }
    }

    private fun File.sha256(): String {
        val digest = MessageDigest.getInstance("SHA-256")
        inputStream().buffered().use { stream ->
            val buffer = ByteArray(copyBufferSize)
            while (true) {
                val count = stream.read(buffer)
                if (count < 0) break
                digest.update(buffer, 0, count)
            }
        }
        return digest.digest().joinToString("") { "%02x".format(it.toInt() and 0xFF) }
    }
}

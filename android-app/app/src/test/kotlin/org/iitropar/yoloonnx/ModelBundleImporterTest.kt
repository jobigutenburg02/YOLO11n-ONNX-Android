package org.iitropar.yoloonnx

import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.nio.file.Files
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import org.junit.After
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Before
import org.junit.Test

class ModelBundleImporterTest {
    private lateinit var cacheDirectory: java.io.File

    @Before
    fun setUp() {
        cacheDirectory = Files.createTempDirectory("model-bundle-test").toFile()
    }

    @After
    fun tearDown() {
        cacheDirectory.deleteRecursively()
    }

    @Test
    fun importsOnlyTheExpectedFilesAndVerifiesTheModelFingerprint() {
        val model = ByteArray(100_100) { (it % 251).toByte() }
        val archive = bundle(model, model.sha256())

        val imported = importer().import(ByteArrayInputStream(archive))

        assertTrue(imported.modelFile.isFile)
        assertTrue(imported.modelFile.readBytes().contentEquals(model))
        assertEquals(model.sha256(), imported.contract.modelSha256)
        assertEquals(listOf(imported.modelFile), cacheDirectory.listFiles()!!.toList())
    }

    @Test
    fun rejectsAMissingModelAndLeavesNoTemporaryFiles() {
        val archive = zip("yolo11n_labels.json" to "a".repeat(64).toByteArray())

        assertThrows(RuntimeException::class.java) {
            importer().import(ByteArrayInputStream(archive))
        }
        assertTrue(cacheDirectory.listFiles()!!.isEmpty())
    }

    @Test
    fun rejectsAMissingLabelsEntryAndLeavesNoTemporaryFiles() {
        val archive = zip("yolo11n.onnx" to ByteArray(100_100) { 3 })

        assertThrows(IllegalStateException::class.java) {
            importer().import(ByteArrayInputStream(archive))
        }
        assertTrue(cacheDirectory.listFiles()!!.isEmpty())
    }

    @Test
    fun rejectsUnexpectedArchiveEntries() {
        val model = ByteArray(100_100) { 1 }
        val archive = zip(
            "yolo11n.onnx" to model,
            "yolo11n_labels.json" to model.sha256().toByteArray(),
            "extra.txt" to byteArrayOf(1),
        )

        assertThrows(IllegalStateException::class.java) {
            importer().import(ByteArrayInputStream(archive))
        }
        assertTrue(cacheDirectory.listFiles()!!.isEmpty())
    }

    @Test
    fun rejectsModelFingerprintMismatchAndRemovesThePendingModel() {
        val model = ByteArray(100_100) { (it % 241).toByte() }
        val archive = bundle(model, "b".repeat(64))

        assertThrows(IllegalArgumentException::class.java) {
            importer().import(ByteArrayInputStream(archive))
        }
        assertTrue(cacheDirectory.listFiles()!!.isEmpty())
    }

    @Test
    fun rejectsAnExpandedModelEntryOverTheConfiguredSizeLimit() {
        val model = ByteArray(100_001) { 7 }
        val archive = bundle(model, model.sha256())

        assertThrows(IllegalArgumentException::class.java) {
            importer(maximumModelBytes = 100_000L).import(ByteArrayInputStream(archive))
        }
        assertFalse(cacheDirectory.listFiles()!!.any { it.extension == "onnx" })
    }

    @Test
    fun rejectsAnOversizedLabelsEntry() {
        val model = ByteArray(100_100) { (it % 239).toByte() }
        val archive = zip(
            "yolo11n.onnx" to model,
            "yolo11n_labels.json" to "a".repeat(65).toByteArray(),
        )

        assertThrows(IllegalArgumentException::class.java) {
            importer(maximumLabelsBytes = 64L).import(ByteArrayInputStream(archive))
        }
        assertTrue(cacheDirectory.listFiles()!!.isEmpty())
    }

    @Test
    fun rejectsDirectoryPayloadsWithoutDrainingThem() {
        val archive = zip("hidden/" to ByteArray(50_000))
        val error = assertThrows(IllegalArgumentException::class.java) {
            importer().import(ByteArrayInputStream(archive))
        }
        assertTrue(error.message.orEmpty().contains("Directory"))
        assertTrue(cacheDirectory.listFiles()!!.isEmpty())
    }

    @Test
    fun boundsEmptyDirectoryCount() {
        val archive = zip(*Array(65) { "$it/" to byteArrayOf() })
        val error = assertThrows(IllegalArgumentException::class.java) {
            importer().import(ByteArrayInputStream(archive))
        }
        assertTrue(error.message.orEmpty().contains("Too many"))
    }

    private fun importer(
        maximumModelBytes: Long = 1024L * 1024L,
        maximumLabelsBytes: Long = 1024L,
    ) =
        ModelBundleImporter(
            cacheDirectory = cacheDirectory,
            parseContract = { fingerprint -> contract(fingerprint) },
            minimumModelBytes = 100_000L,
            maximumModelBytes = maximumModelBytes,
            maximumLabelsBytes = maximumLabelsBytes,
        )

    private fun bundle(model: ByteArray, fingerprint: String) = zip(
        "yolo11n.onnx" to model,
        "yolo11n_labels.json" to fingerprint.toByteArray(),
    )

    private fun zip(vararg entries: Pair<String, ByteArray>): ByteArray {
        val output = ByteArrayOutputStream()
        ZipOutputStream(output).use { archive ->
            entries.forEach { (name, bytes) ->
                archive.putNextEntry(ZipEntry(name))
                archive.write(bytes)
                archive.closeEntry()
            }
        }
        return output.toByteArray()
    }

    private fun contract(fingerprint: String) = ModelBundleContract(
        classNames = (0 until 80).map { "class-$it" },
        modelSha256 = fingerprint,
        confidenceThreshold = 0.25f,
        iouThreshold = 0.45f,
        maxDetections = 20,
    )

    private fun ByteArray.sha256(): String {
        val digest = java.security.MessageDigest.getInstance("SHA-256")
        return digest.digest(this).joinToString("") { "%02x".format(it.toInt() and 0xFF) }
    }
}

package org.iitropar.yoloonnx

import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.TextView
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class MainActivitySmokeTest {
    @Test
    fun launchesWithModelImportRequiredBeforeCameraCanStart() {
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { activity ->
                val root = activity.findViewById<ViewGroup>(android.R.id.content)
                val buttons = descendants(root).filterIsInstance<Button>()

                val importButton = buttons.firstOrNull { it.text == "Load model bundle" }
                val cameraButton = buttons.firstOrNull { it.text == "Start camera" }
                val status = descendants(root)
                    .filterIsInstance<TextView>()
                    .firstOrNull { it.text.toString().contains("Select yolo11n_android_bundle.zip") }

                assertNotNull("Model import button is missing", importButton)
                assertNotNull("Camera start button is missing", cameraButton)
                assertTrue("Model import should be available immediately", importButton!!.isEnabled)
                assertFalse("Camera must remain disabled before a model is loaded", cameraButton!!.isEnabled)
                assertNotNull("Initial model import instructions are missing", status)
            }
        }
    }

    private fun descendants(parent: ViewGroup): List<View> = buildList {
        for (index in 0 until parent.childCount) {
            val child = parent.getChildAt(index)
            add(child)
            if (child is ViewGroup) addAll(descendants(child))
        }
    }
}

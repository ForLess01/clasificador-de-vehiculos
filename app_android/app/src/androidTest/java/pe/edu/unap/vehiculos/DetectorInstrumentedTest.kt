package pe.edu.unap.vehiculos

import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertTrue
import org.junit.Test
import pe.edu.unap.vehiculos.domain.CocoType
import pe.edu.unap.vehiculos.domain.Hierarchy
import pe.edu.unap.vehiculos.domain.Stats
import pe.edu.unap.vehiculos.domain.Verdict
import pe.edu.unap.vehiculos.ml.ImageLoader
import pe.edu.unap.vehiculos.ml.ModelOption
import pe.edu.unap.vehiculos.ml.VehicleClassifier
import pe.edu.unap.vehiculos.ml.VehicleDetector
import pe.edu.unap.vehiculos.ml.VehiclePipeline

/**
 * Detector on a bundled real photo: "Taxis a la Plaza de Armas d'Ica" by Pitxiquin, CC BY-SA 4.0,
 * https://commons.wikimedia.org/wiki/File:Taxis_a_la_Plaza_de_Armas_d%27Ica.jpg (unmodified, test asset only).
 */
class DetectorInstrumentedTest {
    private val target get() = InstrumentationRegistry.getInstrumentation().targetContext
    private val testContext get() = InstrumentationRegistry.getInstrumentation().context
    private fun photo() = ImageLoader.decode(testContext.assets.open("real/taxis_ica.jpg").use { it.readBytes() })

    @Test
    fun detectorLoadsAndFindsACarInARealPhoto() {
        VehicleDetector.load(target).use { detector ->
            val dets = detector.detect(photo())
            dets.forEach { Log.i("VEHTEST", "det ${it.type} ${it.score} ${it.box}") }
            assertTrue("no confident car in $dets", dets.any { it.type == CocoType.CAR && it.score >= 0.5f })
        }
    }

    @Test
    fun pipelineReportsTheMainVehicleAsALightVehicle() {
        VehicleDetector.load(target).use { detector ->
            VehicleClassifier.load(target, ModelOption.DEFAULT).use { clf ->
                val scene = VehiclePipeline.analyze(photo(), detector, clf)
                scene.vehicles.forEach { Log.i("VEHTEST", "vehicle ${it.coco} ${it.verdict} ${it.source}") }
                assertTrue(scene.vehicles.isNotEmpty())
                val main = scene.vehicles.first().verdict
                assertTrue("main vehicle $main", main is Verdict.Full && main.categoryIndex == 1)
            }
        }
    }

    /** Detector latency on the photo: 5 warm-up runs, median of the next 20 (logcat tag VEHBENCH). */
    @Test
    fun detectorLatencyBenchmark() {
        VehicleDetector.load(target).use { detector ->
            val bmp = photo()
            // Same size as an upright 4:3 analysis frame from CameraX.
            val frame = android.graphics.Bitmap.createScaledBitmap(bmp, 480, 640, true)
            repeat(5) { detector.detect(frame) }
            val times = List(20) {
                val t0 = System.nanoTime(); detector.detect(frame); (System.nanoTime() - t0) / 1e6
            }
            Log.i("VEHBENCH", "DETECTOR ${VehicleDetector.TITLE} 480x640 median_ms=${Stats.median(times)} min_ms=${times.min()} max_ms=${times.max()}")
            assertTrue(Hierarchy.SCORE_MIN > 0f)
        }
    }
}

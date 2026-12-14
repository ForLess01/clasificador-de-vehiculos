package pe.edu.unap.vehiculos

import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import org.json.JSONObject
import org.junit.Assume.assumeTrue
import org.junit.Test
import pe.edu.unap.vehiculos.domain.VehicleLabels
import pe.edu.unap.vehiculos.domain.Verdict
import pe.edu.unap.vehiculos.ml.ImageLoader
import pe.edu.unap.vehiculos.ml.ModelOption
import pe.edu.unap.vehiculos.ml.VehicleClassifier
import pe.edu.unap.vehiculos.ml.VehicleDetector
import pe.edu.unap.vehiculos.ml.VehiclePipeline
import java.io.File

/**
 * Runs the app pipeline (detector + hierarchical decision) on the real-photo evaluation set, if it was
 * copied to <app files>/evaluacion (fuentes.json + imagenes/, e.g. with `run-as ... tar x`). Skipped otherwise. Results go to
 * logcat (tag VEHEVAL) so they can be compared with scripts/app/evaluar_fotos_reales.py, condition D.
 */
class RealPhotosInstrumentedTest {
    private val target get() = InstrumentationRegistry.getInstrumentation().targetContext

    @Test
    fun pipelineAccuracyOnRealPhotos() {
        val dir = File(target.filesDir, "evaluacion")
        assumeTrue("evaluation set not pushed", File(dir, "fuentes.json").exists())
        val fuentes = JSONObject(File(dir, "fuentes.json").readText())
        VehicleDetector.load(target).use { detector ->
            for (option in ModelOption.entries) {
                VehicleClassifier.load(target, option).use { clf ->
                    var n = 0; var okClass = 0; var okCat = 0; var cars = 0; var okCars = 0
                    val detMs = mutableListOf<Double>()
                    for (name in fuentes.keys()) {
                        val meta = fuentes.getJSONObject(name)
                        if (meta.getString("split") != "evaluacion") continue
                        val real = VehicleLabels.classIds.indexOf(meta.getString("clase"))
                        val scene = VehiclePipeline.analyze(ImageLoader.decode(File(dir, "imagenes/$name").readBytes()), detector, clf)
                        detMs += scene.detectorMs
                        val v = scene.vehicles.firstOrNull()?.verdict
                        val cls = (v as? Verdict.Full)?.typeIndex
                        val cat = when (v) { is Verdict.Full -> v.categoryIndex; is Verdict.CategoryOnly -> v.categoryIndex; else -> null }
                        n++
                        if (cls == real) okClass++
                        if (cat == VehicleLabels.classToCategory[real]) okCat++
                        if (real == 0) { cars++; if (cls == 0) okCars++ }
                        Log.d("VEHEVAL", "${option.name} $name real=${meta.getString("clase")} got=${cls?.let { VehicleLabels.classIds[it] }} cat=$cat")
                    }
                    Log.i(
                        "VEHEVAL",
                        "${option.name} n=$n class_ok=$okClass category_ok=$okCat cars=$okCars/$cars " +
                            "detector_median_ms=${pe.edu.unap.vehiculos.domain.Stats.median(detMs)}",
                    )
                }
            }
        }
    }
}

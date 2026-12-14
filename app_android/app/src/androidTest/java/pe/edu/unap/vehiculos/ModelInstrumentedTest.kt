package pe.edu.unap.vehiculos

import android.util.Log
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import pe.edu.unap.vehiculos.domain.Stats
import pe.edu.unap.vehiculos.ml.ModelOption
import pe.edu.unap.vehiculos.ml.ReferenceVectors
import pe.edu.unap.vehiculos.ml.SelfTest
import pe.edu.unap.vehiculos.ml.VehicleClassifier

class ModelInstrumentedTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext

    @Test
    fun allBinVectorsMatchReferenceJsonForBothModels() {
        for (option in ModelOption.entries) {
            VehicleClassifier.load(context, option).use { clf ->
                val cases = ReferenceVectors.load(context, option)
                assertEquals(9, cases.size)
                for (case in cases) {
                    val out = clf.infer(ReferenceVectors.readInput(context, case))
                    val d1 = Stats.maxAbsDiff(out.probsClase, case.probsClase)
                    val d2 = Stats.maxAbsDiff(out.probsCategoria, case.probsCategoria)
                    Log.i("VEHTEST", "${option.name} ${case.classId} bin diff clase=$d1 cat=$d2")
                    assertTrue("${option.name}/${case.classId} clase diff $d1", d1 <= 1e-3f)
                    assertTrue("${option.name}/${case.classId} categoria diff $d2", d2 <= 1e-3f)
                }
            }
        }
    }

    @Test
    fun imagePathKeepsTopClassForBothModels() {
        for (option in ModelOption.entries) {
            VehicleClassifier.load(context, option).use { clf ->
                val report = SelfTest.run(context, clf)
                for (c in report.cases) {
                    Log.i("VEHTEST", "${option.name} ${c.classId} img diff=${c.imageMaxDiff} top=${c.imageTopClass} match=${c.topMatch}")
                }
                assertTrue("${option.name} top class mismatch", report.topMatchAll)
                assertTrue("${option.name} bin", report.binPassAll)
            }
        }
    }

    /** Median latency: 10 warm-up runs discarded, median of the next 50. Printed to logcat (tag VEHBENCH). */
    @Test
    fun latencyBenchmark() {
        for (option in ModelOption.entries) {
            VehicleClassifier.load(context, option).use { clf ->
                val case = ReferenceVectors.load(context, option)[3]
                val input = ReferenceVectors.readInput(context, case)
                repeat(10) { clf.infer(input) }
                val times = List(50) { clf.infer(input).latencyMs }
                Log.i("VEHBENCH", "${option.name} median_ms=${Stats.median(times)} min_ms=${times.min()} max_ms=${times.max()}")
            }
        }
    }
}

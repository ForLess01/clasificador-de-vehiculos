package pe.edu.unap.vehiculos

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import pe.edu.unap.vehiculos.domain.Decision
import pe.edu.unap.vehiculos.domain.Preprocessing
import pe.edu.unap.vehiculos.domain.Stats
import pe.edu.unap.vehiculos.domain.VehicleLabels
import pe.edu.unap.vehiculos.domain.Verdict
import org.junit.Test

class DomainTest {

    private fun probs(vararg pairs: Pair<Int, Float>): FloatArray {
        val p = FloatArray(9)
        pairs.forEach { (i, v) -> p[i] = v }
        return p
    }

    private fun cats(clase: FloatArray) = Decision.aggregateCategories(clase)

    // ---- Category aggregation ----

    @Test
    fun categoryIsSumOfItsClasses() {
        val p = floatArrayOf(0.1f, 0.2f, 0.05f, 0.15f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f)
        val c = Decision.aggregateCategories(p)
        // order: menor, liviano, pesado, fondo
        assertEquals(0.2f, c[0], 1e-6f)
        assertEquals(0.35f, c[1], 1e-6f)
        assertEquals(0.35f, c[2], 1e-6f)
        assertEquals(0.1f, c[3], 1e-6f)
    }

    @Test
    fun classToCategoryMappingMatchesContract() {
        assertEquals(listOf(1, 1, 1, 2, 2, 2, 0, 0, 3), VehicleLabels.classToCategory)
        assertEquals("Sin vehículo", VehicleLabels.classNames[8])
        assertEquals("Camioneta pickup", VehicleLabels.classNames[1])
        assertEquals(9, VehicleLabels.classNames.size)
        assertEquals(4, VehicleLabels.categoryNames.size)
    }

    // ---- Decision rules ----

    @Test
    fun backgroundWinsMeansNoVehicle() {
        val p = probs(8 to 0.7f, 3 to 0.3f)
        assertEquals(Verdict.NoVehicle, Decision.decide(p, cats(p)))
    }

    @Test
    fun topBelowHalfMeansNoVehicle() {
        val p = probs(0 to 0.45f, 1 to 0.3f, 2 to 0.25f)
        assertEquals(Verdict.NoVehicle, Decision.decide(p, cats(p)))
    }

    @Test
    fun confidentTopShowsTypeAndCategory() {
        val p = probs(3 to 0.91f, 4 to 0.05f, 0 to 0.04f)
        val v = Decision.decide(p, cats(p))
        assertTrue(v is Verdict.Full)
        v as Verdict.Full
        assertEquals(3, v.typeIndex)
        assertEquals(2, v.categoryIndex)
        assertEquals(0.91f, v.typeConfidence, 1e-6f)
        assertEquals(0.96f, v.categoryConfidence, 1e-6f)
    }

    @Test
    fun lowTypeConfidenceButStrongCategoryShowsOnlyCategory() {
        // top type 0.55 (< 0.6) but light category = 0.55 + 0.3 + 0.1 = 0.95 (> 0.8)
        val p = probs(0 to 0.55f, 1 to 0.3f, 2 to 0.1f, 8 to 0.05f)
        val v = Decision.decide(p, cats(p))
        assertTrue(v is Verdict.CategoryOnly)
        v as Verdict.CategoryOnly
        assertEquals(1, v.categoryIndex)
        assertEquals(0.95f, v.categoryConfidence, 1e-6f)
    }

    @Test
    fun lowTypeConfidenceAndWeakCategoryStillShowsType() {
        // top type 0.55, light category 0.55 + 0.1 = 0.65 (< 0.8)
        val p = probs(0 to 0.55f, 1 to 0.1f, 3 to 0.2f, 6 to 0.15f)
        val v = Decision.decide(p, cats(p))
        assertTrue(v is Verdict.Full)
    }

    @Test
    fun exactlyAtThresholdsKeepsType() {
        val p = probs(3 to 0.6f, 4 to 0.4f)
        val v = Decision.decide(p, cats(p))
        assertTrue(v is Verdict.Full)
    }

    // ---- Preprocessing ----

    @Test
    fun nchwPlanesAreRgbScaledTo01() {
        // 2x2 image, ARGB ints
        val px = intArrayOf(
            0xFFFF0000.toInt(), 0xFF00FF00.toInt(),
            0xFF0000FF.toInt(), 0xFF808080.toInt(),
        )
        val out = Preprocessing.toNchw(px, 2, 2)
        assertEquals(12, out.size)
        // R plane
        assertArrayEquals(floatArrayOf(1f, 0f, 0f, 128f / 255f), out.copyOfRange(0, 4), 1e-6f)
        // G plane
        assertArrayEquals(floatArrayOf(0f, 1f, 0f, 128f / 255f), out.copyOfRange(4, 8), 1e-6f)
        // B plane
        assertArrayEquals(floatArrayOf(0f, 0f, 1f, 128f / 255f), out.copyOfRange(8, 12), 1e-6f)
    }

    @Test
    fun nchwIgnoresAlphaAndStaysInRange() {
        val px = intArrayOf(0x00FFFFFF, 0x80000000.toInt(), 0x7F123456, 0xFFFFFFFF.toInt())
        val out = Preprocessing.toNchw(px, 2, 2)
        assertTrue(out.all { it in 0f..1f })
        assertEquals(1f, out[0], 1e-6f)
        assertEquals(0x12 / 255f, out[2], 1e-6f)
    }

    @Test
    fun inputSizeIs224() {
        assertEquals(224, Preprocessing.SIZE)
        assertEquals(3 * 224 * 224, Preprocessing.INPUT_LENGTH)
    }

    @Test
    fun littleEndianFloatsDecode() {
        val bytes = byteArrayOf(0, 0, 0x80.toByte(), 0x3F, 0, 0, 0, 0x40)
        assertArrayEquals(floatArrayOf(1f, 2f), Preprocessing.floatsFromLittleEndian(bytes), 0f)
    }

    // ---- Stats ----

    @Test
    fun maxAbsDiffAndMedian() {
        assertEquals(0.3f, Stats.maxAbsDiff(floatArrayOf(0.1f, 0.5f), floatArrayOf(0.2f, 0.2f)), 1e-6f)
        assertEquals(3.0, Stats.median(listOf(5.0, 1.0, 3.0)), 1e-9)
        assertEquals(2.5, Stats.median(listOf(1.0, 2.0, 3.0, 4.0)), 1e-9)
    }

    @Test
    fun argmaxPicksFirstHighest() {
        assertEquals(2, Stats.argmax(floatArrayOf(0.1f, 0.3f, 0.6f)))
    }

    // ---- Regression: the full-image rule used by the self-test is unchanged by the detector pipeline ----

    @Test
    fun fullImageDecisionKeepsItsV1Behaviour() {
        assertEquals(0.5f, Decision.MIN_TOP_PROBABILITY, 0f)
        assertEquals(0.6f, Decision.TYPE_CONFIDENCE, 0f)
        assertEquals(0.8f, Decision.CATEGORY_CONFIDENCE, 0f)
        // A full photo that collapses onto articulated_truck is still reported as such by Decision.decide.
        val p = probs(5 to 0.7f, 2 to 0.2f, 0 to 0.1f)
        val v = Decision.decide(p, cats(p)) as Verdict.Full
        assertEquals(5, v.typeIndex)
        assertEquals(2, v.categoryIndex)
    }
}

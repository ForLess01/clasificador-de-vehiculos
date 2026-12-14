package pe.edu.unap.vehiculos

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import pe.edu.unap.vehiculos.domain.Box
import pe.edu.unap.vehiculos.domain.CocoType
import pe.edu.unap.vehiculos.domain.DecisionParams
import pe.edu.unap.vehiculos.domain.DecisionSource
import pe.edu.unap.vehiculos.domain.Hierarchy
import pe.edu.unap.vehiculos.domain.RawDetection
import pe.edu.unap.vehiculos.domain.TunedParams
import pe.edu.unap.vehiculos.domain.Verdict

class HierarchyTest {

    private fun probs(vararg pairs: Pair<Int, Float>): FloatArray {
        val p = FloatArray(9)
        pairs.forEach { (i, v) -> p[i] = v }
        return p
    }

    private val noFallback = DecisionParams(tau = mapOf(CocoType.CAR to 0f, CocoType.TRUCK to 0f))

    // ---- Groups ----

    @Test
    fun groupsMatchCocoToMioTcdCompatibility() {
        assertEquals(listOf(0, 1, 2), Hierarchy.groups[CocoType.CAR])
        assertEquals(listOf(1, 2, 4, 5), Hierarchy.groups[CocoType.TRUCK])
        assertEquals(listOf(3), Hierarchy.groups[CocoType.BUS])
        assertEquals(listOf(6), Hierarchy.groups[CocoType.MOTORCYCLE])
        assertEquals(listOf(7), Hierarchy.groups[CocoType.BICYCLE])
    }

    @Test
    fun cocoLabelsParseAndUnknownLabelsAreIgnored() {
        assertEquals(CocoType.CAR, CocoType.fromLabel("car"))
        assertEquals(CocoType.TRUCK, CocoType.fromLabel("truck"))
        assertNull(CocoType.fromLabel("person"))
    }

    // ---- Car group ----

    @Test
    fun carGroupCanOnlyAnswerCarPickupOrVanEvenIfClassifierPrefersTruck() {
        // Classifier collapses onto articulated_truck (5) on a real photo, but the box is a COCO car.
        val p = probs(5 to 0.7f, 2 to 0.2f, 0 to 0.05f, 1 to 0.05f)
        val (v, src) = Hierarchy.decide(CocoType.CAR, 0.9f, p, noFallback)
        v as Verdict.Full
        assertEquals(2, v.typeIndex)
        assertEquals(1, v.categoryIndex)
        assertEquals(DecisionSource.CLASSIFIER, src)
    }

    @Test
    fun renormalizationDividesByTheGroupMass() {
        // car 0.3, pickup 0.1, van 0.1 -> group mass 0.5 -> car 0.6, pickup 0.2, van 0.2
        val p = probs(0 to 0.3f, 1 to 0.1f, 2 to 0.1f, 3 to 0.5f)
        val q = Hierarchy.renormalize(p, Hierarchy.groups.getValue(CocoType.CAR))
        assertEquals(0.6f, q[0], 1e-6f)
        assertEquals(0.2f, q[1], 1e-6f)
        assertEquals(0.2f, q[2], 1e-6f)
        val (v, _) = Hierarchy.decide(CocoType.CAR, 0.9f, p, noFallback)
        v as Verdict.Full
        assertEquals(0, v.typeIndex)
        assertEquals(0.6f, v.typeConfidence, 1e-6f)
        // All three car-group classes are "liviano": the category mass is the whole group.
        assertEquals(1f, v.categoryConfidence, 1e-6f)
    }

    @Test
    fun renormalizationOfAZeroMassGroupIsUniform() {
        val q = Hierarchy.renormalize(probs(3 to 1f), listOf(0, 1, 2))
        q.forEach { assertEquals(1f / 3f, it, 1e-6f) }
    }

    @Test
    fun carBelowThresholdFallsBackToTheDetectorsCar() {
        // van wins the group with 0.5 < tau 0.6 -> fall back to "car" with the detector score.
        val p = probs(2 to 0.5f, 0 to 0.3f, 1 to 0.2f)
        val (v, src) = Hierarchy.decide(CocoType.CAR, 0.82f, p, DecisionParams(tau = mapOf(CocoType.CAR to 0.6f, CocoType.TRUCK to 0f)))
        v as Verdict.Full
        assertEquals(0, v.typeIndex)
        assertEquals(1, v.categoryIndex)
        assertEquals(0.82f, v.typeConfidence, 1e-6f)
        assertEquals(DecisionSource.DETECTOR_FALLBACK, src)
    }

    @Test
    fun carAtExactlyTheThresholdKeepsTheClassifier() {
        val p = probs(2 to 0.6f, 0 to 0.4f)
        val (v, src) = Hierarchy.decide(CocoType.CAR, 0.8f, p, DecisionParams(tau = mapOf(CocoType.CAR to 0.6f, CocoType.TRUCK to 0f)))
        assertEquals(2, (v as Verdict.Full).typeIndex)
        assertEquals(DecisionSource.CLASSIFIER, src)
    }

    // ---- Truck group ----

    @Test
    fun truckGroupRefinesToHeavyClassesWithCategoryMass() {
        // pickup 0.1, van 0.1, single unit 0.2, articulated 0.6 (car 0.5 is outside the group)
        val p = probs(0 to 0.5f, 1 to 0.05f, 2 to 0.05f, 4 to 0.1f, 5 to 0.3f)
        val (v, src) = Hierarchy.decide(CocoType.TRUCK, 0.7f, p, noFallback)
        v as Verdict.Full
        assertEquals(5, v.typeIndex)
        assertEquals(0.6f, v.typeConfidence, 1e-5f)
        assertEquals(2, v.categoryIndex)
        assertEquals(0.8f, v.categoryConfidence, 1e-5f)
        assertEquals(DecisionSource.CLASSIFIER, src)
    }

    @Test
    fun truckBelowThresholdFallsBackToCategoryOnly() {
        // pickup 0.35 + van 0.25 = liviano 0.6; single unit 0.2 + articulated 0.2 = pesado 0.4
        val p = probs(1 to 0.35f, 2 to 0.25f, 4 to 0.2f, 5 to 0.2f)
        val (v, src) = Hierarchy.decide(CocoType.TRUCK, 0.7f, p, DecisionParams(tau = mapOf(CocoType.CAR to 0f, CocoType.TRUCK to 0.5f)))
        v as Verdict.CategoryOnly
        assertEquals(1, v.categoryIndex)
        assertEquals(0.6f, v.categoryConfidence, 1e-5f)
        assertEquals(DecisionSource.CATEGORY_FALLBACK, src)
    }

    // ---- Single-class groups ----

    @Test
    fun busMotorcycleAndBicycleComeFromTheDetectorWithoutClassifier() {
        for ((type, cls, cat) in listOf(Triple(CocoType.BUS, 3, 2), Triple(CocoType.MOTORCYCLE, 6, 0), Triple(CocoType.BICYCLE, 7, 0))) {
            val (v, src) = Hierarchy.decide(type, 0.66f, null, DecisionParams.NEUTRAL)
            v as Verdict.Full
            assertEquals(cls, v.typeIndex)
            assertEquals(cat, v.categoryIndex)
            assertEquals(0.66f, v.typeConfidence, 1e-6f)
            assertEquals(DecisionSource.DETECTOR, src)
            assertFalse(Hierarchy.needsClassifier(type, DecisionParams.NEUTRAL))
        }
        assertTrue(Hierarchy.needsClassifier(CocoType.CAR, DecisionParams.NEUTRAL))
        assertTrue(Hierarchy.needsClassifier(CocoType.TRUCK, DecisionParams.NEUTRAL))
    }

    // ---- Whole-image analysis ----

    @Test
    fun noDetectionMeansNoVehiclesAndNoClassifierCall() {
        var calls = 0
        val out = Hierarchy.analyze(emptyList(), params = DecisionParams.NEUTRAL) { calls++; FloatArray(9) }
        assertTrue(out.isEmpty())
        assertEquals(0, calls)
    }

    @Test
    fun lowScoreDetectionsAreDroppedAndTheRestSortedByArea() {
        val small = RawDetection(Box(0f, 0f, 10f, 10f), CocoType.BUS, 0.9f)
        val big = RawDetection(Box(0f, 0f, 100f, 50f), CocoType.CAR, 0.8f)
        val weak = RawDetection(Box(0f, 0f, 200f, 200f), CocoType.CAR, Hierarchy.SCORE_MIN - 0.01f)
        var calls = 0
        val out = Hierarchy.analyze(listOf(small, big, weak), params = noFallback) { calls++; probs(0 to 1f) }
        assertEquals(listOf(big.box, small.box), out.map { it.box })
        assertEquals(1, calls) // only the car needs the classifier
        assertEquals(0, (out[0].verdict as Verdict.Full).typeIndex)
    }

    @Test
    fun analyzeCapsTheNumberOfVehicles() {
        val dets = List(5) { RawDetection(Box(0f, 0f, 10f + it, 10f), CocoType.BUS, 0.9f) }
        assertEquals(2, Hierarchy.analyze(dets, maxVehicles = 2, params = DecisionParams.NEUTRAL) { FloatArray(9) }.size)
    }

    // ---- Crop ----

    @Test
    fun cropAddsMarginAndClampsToTheImage() {
        val c = Hierarchy.cropBox(Box(10f, 20f, 110f, 70f), 115, 200, margin = 0.1f)
        assertEquals(Box(0f, 15f, 115f, 75f), c)
    }

    // ---- Prior correction (label shift) and tuned parameters ----

    @Test
    fun priorWeightsMultiplyBeforeRenormalizing() {
        // pickup 0.05, van 0.15, single unit 0.2, articulated 0.6; weights 32, 4, 2, 1
        // -> 1.6, 0.6, 0.4, 0.6 (sum 3.2) -> pickup 0.5
        val p = probs(1 to 0.05f, 2 to 0.15f, 4 to 0.2f, 5 to 0.6f)
        val params = DecisionParams(
            tau = mapOf(CocoType.TRUCK to 0f),
            weights = mapOf(CocoType.TRUCK to floatArrayOf(32f, 4f, 2f, 1f)),
        )
        val (v, src) = Hierarchy.decide(CocoType.TRUCK, 0.7f, p, params)
        v as Verdict.Full
        assertEquals(1, v.typeIndex)
        assertEquals(0.5f, v.typeConfidence, 1e-5f)
        assertEquals(1, v.categoryIndex)
        // liviano mass = pickup 0.5 + van 0.1875
        assertEquals(0.6875f, v.categoryConfidence, 1e-5f)
        assertEquals(DecisionSource.CLASSIFIER, src)
    }

    @Test
    fun thresholdAboveOneTurnsTheClassifierOffForThatGroup() {
        val params = DecisionParams(tau = mapOf(CocoType.CAR to 1.01f, CocoType.TRUCK to 0f))
        assertFalse(Hierarchy.needsClassifier(CocoType.CAR, params))
        assertTrue(Hierarchy.needsClassifier(CocoType.TRUCK, params))
        var calls = 0
        val out = Hierarchy.analyze(listOf(RawDetection(Box(0f, 0f, 50f, 50f), CocoType.CAR, 0.8f)), params = params) {
            calls++; probs(2 to 1f)
        }
        assertEquals(0, calls)
        val v = out.single().verdict as Verdict.Full
        assertEquals(0, v.typeIndex)
        assertEquals(0.8f, v.typeConfidence, 1e-6f)
        assertEquals(DecisionSource.DETECTOR, out.single().source)
    }

    @Test
    fun tunedParametersMatchTheOfflineEvaluation() {
        // outputs/app/evaluacion_fotos_reales/resultados.json, detector efficientdet_lite0, condition D.
        val e = TunedParams.EFFICIENTNET
        assertEquals(1.01f, e.tau.getValue(CocoType.CAR), 0f)
        assertEquals(0f, e.tau.getValue(CocoType.TRUCK), 0f)
        assertEquals(listOf(32f, 4f, 2f, 1f), e.weights.getValue(CocoType.TRUCK).toList())
        val m = TunedParams.MOBILENET
        assertEquals(0.8f, m.tau.getValue(CocoType.CAR), 0f)
        assertEquals(0f, m.tau.getValue(CocoType.TRUCK), 0f)
        assertEquals(listOf(16f, 1f, 1f, 1f), m.weights.getValue(CocoType.TRUCK).toList())
    }
}

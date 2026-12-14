package pe.edu.unap.vehiculos

import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import pe.edu.unap.vehiculos.domain.Box
import pe.edu.unap.vehiculos.domain.BoxTracker
import pe.edu.unap.vehiculos.domain.CocoType
import pe.edu.unap.vehiculos.domain.Geometry
import pe.edu.unap.vehiculos.domain.Preprocessing
import pe.edu.unap.vehiculos.domain.RawDetection

class GeometryTest {

    private fun assertBox(expected: Box, actual: Box, eps: Float = 1e-3f) {
        assertEquals(expected.left, actual.left, eps)
        assertEquals(expected.top, actual.top, eps)
        assertEquals(expected.right, actual.right, eps)
        assertEquals(expected.bottom, actual.bottom, eps)
    }

    // ---- Rotation of the analysis buffer ----

    @Test
    fun uprightSizeSwapsSidesFor90And270() {
        assertEquals(480 to 640, Geometry.uprightSize(640, 480, 90))
        assertEquals(480 to 640, Geometry.uprightSize(640, 480, 270))
        assertEquals(640 to 480, Geometry.uprightSize(640, 480, 180))
        assertEquals(640 to 480, Geometry.uprightSize(640, 480, 0))
    }

    @Test
    fun rotateBoxClockwiseMatchesBitmapRotation() {
        // Buffer 640x480, a box near the top-left corner of the sensor buffer.
        val b = Box(10f, 20f, 110f, 70f)
        // 90 deg clockwise: (x, y) -> (h - y, x); upright size 480x640
        assertBox(Box(410f, 10f, 460f, 110f), Geometry.rotate(b, 640, 480, 90))
        // 180 deg: (x, y) -> (w - x, h - y)
        assertBox(Box(530f, 410f, 630f, 460f), Geometry.rotate(b, 640, 480, 180))
        // 270 deg: (x, y) -> (y, w - x)
        assertBox(Box(20f, 530f, 70f, 630f), Geometry.rotate(b, 640, 480, 270))
        assertBox(b, Geometry.rotate(b, 640, 480, 0))
    }

    // ---- PreviewView FILL_CENTER ----

    @Test
    fun fillCenterScalesToCoverAndCropsTheOverflowingAxis() {
        // Upright frame 480x640 (3:4) shown in a 1080x2000 view: scale = max(1080/480, 2000/640) = 3.125
        // scaled frame 1500x2000 -> 210 px cropped on each side horizontally.
        val mapped = Geometry.fillCenter(Box(0f, 0f, 480f, 640f), 480, 640, 1080f, 2000f)
        assertBox(Box(-210f, 0f, 1290f, 2000f), mapped)
        val center = Geometry.fillCenter(Box(240f, 320f, 240f, 320f), 480, 640, 1080f, 2000f)
        assertBox(Box(540f, 1000f, 540f, 1000f), center)
    }

    @Test
    fun fillCenterWithWiderViewCropsVertically() {
        // 480x640 into 1200x1200: scale = 2.5 -> 1200x1600, 200 px cropped top and bottom.
        assertBox(Box(250f, -150f, 500f, 50f), Geometry.fillCenter(Box(100f, 20f, 200f, 100f), 480, 640, 1200f, 1200f))
    }

    @Test
    fun mirroredPreviewFlipsHorizontally() {
        val m = Geometry.fillCenter(Box(0f, 0f, 48f, 64f), 480, 640, 480f, 640f, mirrored = true)
        assertBox(Box(432f, 0f, 480f, 64f), m)
    }

    @Test
    fun fitCenterLetterboxesThePhoto() {
        // 400x200 photo in a 300x300 view: scale 0.75 -> 300x150, 75 px bands top and bottom.
        assertBox(Box(0f, 75f, 300f, 225f), Geometry.fitCenter(Box(0f, 0f, 400f, 200f), 400, 200, 300f, 300f))
    }

    // ---- Antialiased downscale plan ----

    @Test
    fun downscalePlanHalvesWhileTheSideStaysAtLeastTwiceTheTarget() {
        assertEquals(listOf(2000 to 1500, 1000 to 750, 500 to 375, 250 to 375), Preprocessing.halvingPlan(4000, 3000, 224))
        // 448 is exactly 2x: one halving to 224 is allowed, 447 is not.
        assertEquals(listOf(224 to 224), Preprocessing.halvingPlan(448, 448, 224))
        assertEquals(emptyList<Pair<Int, Int>>(), Preprocessing.halvingPlan(447, 447, 224))
    }

    @Test
    fun smallImagesAreNotHalvedSoTheReferenceJpegsKeepTheirPath() {
        // The MIO-TCD reference crops are small and are upscaled: no halving at all.
        assertTrue(Preprocessing.halvingPlan(120, 90, 224).isEmpty())
    }

    @Test
    fun halvingIsPerAxis() {
        // Wide panorama: only the width is halved.
        assertEquals(listOf(1000 to 300, 500 to 300, 250 to 300), Preprocessing.halvingPlan(2000, 300, 224))
    }

    // ---- Tracker ----

    @Test
    fun trackerKeepsIdentityAndSmoothsTheBox() {
        val t = BoxTracker(smoothing = 0.5f)
        val a = t.update(listOf(RawDetection(Box(0f, 0f, 100f, 100f), CocoType.CAR, 0.9f)))
        val b = t.update(listOf(RawDetection(Box(10f, 0f, 110f, 100f), CocoType.CAR, 0.9f)))
        assertEquals(a.single().id, b.single().id)
        assertBox(Box(5f, 0f, 105f, 100f), b.single().box)
    }

    @Test
    fun trackerSurvivesShortGapsThenDrops() {
        val t = BoxTracker(maxMissed = 2)
        t.update(listOf(RawDetection(Box(0f, 0f, 100f, 100f), CocoType.CAR, 0.9f)))
        assertEquals(1, t.update(emptyList()).size)
        assertEquals(1, t.update(emptyList()).size)
        assertTrue(t.update(emptyList()).isEmpty())
    }

    @Test
    fun trackerOpensANewTrackForADisjointBox() {
        val t = BoxTracker()
        val a = t.update(listOf(RawDetection(Box(0f, 0f, 100f, 100f), CocoType.CAR, 0.9f))).single()
        val out = t.update(listOf(
            RawDetection(Box(2f, 0f, 102f, 100f), CocoType.CAR, 0.9f),
            RawDetection(Box(300f, 300f, 400f, 400f), CocoType.BUS, 0.8f),
        ))
        assertEquals(2, out.size)
        assertTrue(out.any { it.id == a.id })
    }

    @Test
    fun iouOfIdenticalAndDisjointBoxes() {
        assertEquals(1f, Box(0f, 0f, 10f, 10f).iou(Box(0f, 0f, 10f, 10f)), 1e-6f)
        assertEquals(0f, Box(0f, 0f, 10f, 10f).iou(Box(20f, 20f, 30f, 30f)), 1e-6f)
        assertEquals(1f / 3f, Box(0f, 0f, 10f, 10f).iou(Box(5f, 0f, 15f, 10f)), 1e-6f)
    }

    // ---- Label placement over the boxes ----

    @Test
    fun labelGoesAboveTheBoxAndIsClampedInsideTheView() {
        val out = Geometry.placeLabels(listOf(Box(-50f, 100f, 200f, 300f)), listOf(120f to 30f), 1080f, 2000f, gap = 4f)
        assertEquals(0f to 66f, out.single())
    }

    @Test
    fun collidingLabelsTryInsideThenBelowTheBox() {
        val boxes = listOf(Box(100f, 100f, 400f, 400f), Box(110f, 105f, 420f, 300f), Box(105f, 102f, 410f, 380f))
        val sizes = List(3) { 200f to 30f }
        val out = Geometry.placeLabels(boxes, sizes, 1080f, 2000f, gap = 4f)
        assertEquals(100f to 66f, out[0]) // above the first box
        assertEquals(114f to 109f, out[1]) // above collides -> inside the second box
        // above and inside collide with the first two labels -> below the third box
        assertEquals(105f to 384f, out[2])
    }

    @Test
    fun labelAtTheTopEdgeFallsInsideTheBox() {
        val out = Geometry.placeLabels(listOf(Box(10f, 5f, 300f, 200f)), listOf(100f to 30f), 1080f, 2000f, gap = 4f)
        assertEquals(14f to 9f, out.single())
    }

    @Test
    fun labelWithNoFreeSpotIsSkipped() {
        // Same box twice in a view as small as the label: every candidate of the second label collides.
        val box = Box(0f, 0f, 100f, 30f)
        val out = Geometry.placeLabels(listOf(box, box), listOf(100f to 30f, 100f to 30f), 100f, 30f, gap = 0f)
        assertEquals(0f to 0f, out[0])
        assertEquals(null, out[1])
    }
}

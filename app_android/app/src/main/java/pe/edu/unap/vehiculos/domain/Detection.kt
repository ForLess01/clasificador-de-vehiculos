package pe.edu.unap.vehiculos.domain

import kotlin.math.max
import kotlin.math.min

/** Axis-aligned box in pixels of a reference image: left, top, right, bottom. */
data class Box(val left: Float, val top: Float, val right: Float, val bottom: Float) {
    val width get() = right - left
    val height get() = bottom - top
    val area get() = max(0f, width) * max(0f, height)

    fun iou(other: Box): Float {
        val iw = min(right, other.right) - max(left, other.left)
        val ih = min(bottom, other.bottom) - max(top, other.top)
        if (iw <= 0f || ih <= 0f) return 0f
        val inter = iw * ih
        return inter / (area + other.area - inter)
    }

    fun lerp(to: Box, t: Float) = Box(
        left + (to.left - left) * t, top + (to.top - top) * t,
        right + (to.right - right) * t, bottom + (to.bottom - bottom) * t,
    )
}

/** Vehicle labels of the COCO detector (EfficientDet-Lite) that the app uses. */
enum class CocoType(val label: String) {
    CAR("car"), TRUCK("truck"), BUS("bus"), MOTORCYCLE("motorcycle"), BICYCLE("bicycle");

    companion object {
        fun fromLabel(label: String): CocoType? = entries.firstOrNull { it.label == label }
        val labels = entries.map { it.label }
    }
}

data class RawDetection(val box: Box, val type: CocoType, val score: Float)

/** Who decided the final type: the MIO-TCD classifier, the detector alone, or a fallback. */
enum class DecisionSource { CLASSIFIER, DETECTOR, DETECTOR_FALLBACK, CATEGORY_FALLBACK }

data class VehicleResult(
    val box: Box,
    val coco: CocoType,
    val detectorScore: Float,
    val verdict: Verdict,
    val source: DecisionSource,
    /** Classifier output on the crop (null when the detector alone decides). */
    val probsClase: FloatArray? = null,
)

/**
 * Parameters of the hierarchical decision for one classifier, tuned offline on the "ajuste" split.
 * [tau]: minimum refined probability to accept the classifier inside a group (> 1 turns the classifier
 * off for that group). [weights]: label-shift prior correction, one weight per class of the group,
 * applied before renormalizing (p'(c|x) proportional to w_c p(c|x)).
 */
class DecisionParams(
    val tau: Map<CocoType, Float> = emptyMap(),
    val weights: Map<CocoType, FloatArray> = emptyMap(),
) {
    companion object {
        val NEUTRAL = DecisionParams()
    }
}

/**
 * Values from scripts/app/evaluar_fotos_reales.py (detector EfficientDet-Lite0, condition D), see
 * outputs/app/evaluacion_fotos_reales/resumen.md. Truck weights are in group order: pickup, van,
 * single unit truck, articulated truck.
 */
object TunedParams {
    val EFFICIENTNET = DecisionParams(
        tau = mapOf(CocoType.CAR to 1.01f, CocoType.TRUCK to 0f),
        weights = mapOf(CocoType.TRUCK to floatArrayOf(32f, 4f, 2f, 1f)),
    )
    val MOBILENET = DecisionParams(
        tau = mapOf(CocoType.CAR to 0.8f, CocoType.TRUCK to 0f),
        weights = mapOf(CocoType.TRUCK to floatArrayOf(16f, 1f, 1f, 1f)),
    )
}

/**
 * Hierarchical decision: the detector gives the box and a coarse COCO type, and the MIO-TCD classifier,
 * run on the crop, refines the type only among the compatible classes (renormalized inside the group).
 */
object Hierarchy {
    val groups: Map<CocoType, List<Int>> = mapOf(
        CocoType.CAR to listOf(0, 1, 2),
        CocoType.TRUCK to listOf(1, 2, 4, 5),
        CocoType.BUS to listOf(3),
        CocoType.MOTORCYCLE to listOf(6),
        CocoType.BICYCLE to listOf(7),
    )

    /** Class used when the refined probability is not confident; null means category-only. */
    val fallbackClass: Map<CocoType, Int?> = mapOf(
        CocoType.CAR to 0, CocoType.TRUCK to null, CocoType.BUS to 3, CocoType.MOTORCYCLE to 6, CocoType.BICYCLE to 7,
    )

    /** Minimum detector score to keep a box (fixed a priori). */
    const val SCORE_MIN = 0.30f

    /** Fraction of the box side added on each side before cropping. */
    const val CROP_MARGIN = 0.08f
    const val MAX_VEHICLES = 8

    /** The classifier runs only for groups with several classes whose threshold can be reached. */
    fun needsClassifier(type: CocoType, params: DecisionParams) =
        groups.getValue(type).size > 1 && (params.tau[type] ?: 0f) <= 1f

    fun renormalize(probsClase: FloatArray, group: List<Int>, weights: FloatArray? = null): FloatArray {
        val raw = FloatArray(group.size) { probsClase[group[it]] * (weights?.get(it) ?: 1f) }
        val mass = raw.sum()
        return if (mass > 0f) FloatArray(group.size) { raw[it] / mass }
        else FloatArray(group.size) { 1f / group.size }
    }

    fun decide(
        type: CocoType,
        detectorScore: Float,
        probsClase: FloatArray?,
        params: DecisionParams,
    ): Pair<Verdict, DecisionSource> {
        val group = groups.getValue(type)
        val cat = VehicleLabels.classToCategory
        if (group.size == 1 || probsClase == null || !needsClassifier(type, params)) {
            val c = if (group.size == 1) group[0] else fallbackClass[type]
            return if (c != null) Verdict.Full(c, detectorScore, cat[c], detectorScore) to DecisionSource.DETECTOR
            else Verdict.CategoryOnly(cat[group[0]], detectorScore) to DecisionSource.DETECTOR
        }
        val q = renormalize(probsClase, group, params.weights[type])
        val categoryMass = FloatArray(4)
        group.forEachIndexed { i, c -> categoryMass[cat[c]] += q[i] }
        val best = Stats.argmax(q)
        if (q[best] >= (params.tau[type] ?: 0f)) {
            val c = group[best]
            return Verdict.Full(c, q[best], cat[c], categoryMass[cat[c]]) to DecisionSource.CLASSIFIER
        }
        val fb = fallbackClass[type]
        if (fb != null) return Verdict.Full(fb, detectorScore, cat[fb], detectorScore) to DecisionSource.DETECTOR_FALLBACK
        val c = Stats.argmax(categoryMass)
        return Verdict.CategoryOnly(c, categoryMass[c]) to DecisionSource.CATEGORY_FALLBACK
    }

    /**
     * Keeps boxes with score >= [SCORE_MIN], largest first, at most [maxVehicles], and decides each one.
     * [classify] receives a detection whose group has several classes and returns its probs_clase.
     */
    fun analyze(
        detections: List<RawDetection>,
        maxVehicles: Int = MAX_VEHICLES,
        params: DecisionParams,
        classify: (RawDetection) -> FloatArray,
    ): List<VehicleResult> = detections
        .filter { it.score >= SCORE_MIN }
        .sortedByDescending { it.box.area }
        .take(maxVehicles)
        .map { d ->
            val probs = if (needsClassifier(d.type, params)) classify(d) else null
            val (verdict, source) = decide(d.type, d.score, probs, params)
            VehicleResult(d.box, d.type, d.score, verdict, source, probs)
        }

    /** Box plus [margin] on each side, clamped to a [width] x [height] image. */
    fun cropBox(box: Box, width: Int, height: Int, margin: Float = CROP_MARGIN): Box {
        val mx = margin * box.width
        val my = margin * box.height
        return Box(
            max(0f, box.left - mx), max(0f, box.top - my),
            min(width.toFloat(), box.right + mx), min(height.toFloat(), box.bottom + my),
        )
    }
}

/** Coordinate mapping from the analyzed frame to the screen. */
object Geometry {
    fun uprightSize(width: Int, height: Int, rotationDegrees: Int): Pair<Int, Int> =
        if (rotationDegrees % 180 == 0) width to height else height to width

    /** Box in a [width] x [height] buffer to the buffer rotated clockwise by [rotationDegrees]. */
    fun rotate(box: Box, width: Int, height: Int, rotationDegrees: Int): Box = when (((rotationDegrees % 360) + 360) % 360) {
        90 -> Box(height - box.bottom, box.left, height - box.top, box.right)
        180 -> Box(width - box.right, height - box.bottom, width - box.left, height - box.top)
        270 -> Box(box.top, width - box.right, box.bottom, width - box.left)
        else -> box
    }

    /** PreviewView FILL_CENTER: the upright frame is scaled to cover the view and centered. */
    fun fillCenter(box: Box, imageW: Int, imageH: Int, viewW: Float, viewH: Float, mirrored: Boolean = false): Box =
        scaleCentered(box, imageW, imageH, viewW, viewH, max(viewW / imageW, viewH / imageH), mirrored)

    /** FIT_CENTER (ContentScale.Fit): the whole image is visible, letterboxed. */
    fun fitCenter(box: Box, imageW: Int, imageH: Int, viewW: Float, viewH: Float): Box =
        scaleCentered(box, imageW, imageH, viewW, viewH, min(viewW / imageW, viewH / imageH), false)

    /**
     * Places one label per box (boxes in priority order): above the box, else inside its top edge,
     * else below it; x is clamped into the view. A label that would overlap an already placed one in
     * every position is skipped (null): its box is still drawn.
     */
    fun placeLabels(
        boxes: List<Box>,
        sizes: List<Pair<Float, Float>>,
        viewW: Float,
        viewH: Float,
        gap: Float,
    ): List<Pair<Float, Float>?> {
        val placed = mutableListOf<Box>()
        return boxes.mapIndexed { i, b ->
            val (w, h) = sizes[i]
            val candidates = listOf(
                b.left to b.top - h - gap,
                b.left + gap to b.top + gap,
                b.left to b.bottom + gap,
            )
            candidates.asSequence()
                .map { (x, y) -> x.coerceIn(0f, max(0f, viewW - w)) to y }
                .filter { (_, y) -> y >= 0f && y + h <= viewH }
                .map { (x, y) -> Box(x, y, x + w, y + h) }
                .firstOrNull { r -> placed.none { it.iou(r) > 0f } }
                ?.also { placed += it }
                ?.let { it.left to it.top }
        }
    }

    private fun scaleCentered(box: Box, imageW: Int, imageH: Int, viewW: Float, viewH: Float, s: Float, mirrored: Boolean): Box {
        val dx = (viewW - imageW * s) / 2f
        val dy = (viewH - imageH * s) / 2f
        val b = Box(box.left * s + dx, box.top * s + dy, box.right * s + dx, box.bottom * s + dy)
        return if (mirrored) Box(viewW - b.right, b.top, viewW - b.left, b.bottom) else b
    }
}

/** One tracked vehicle in the live camera. Probabilities are averaged over its classifications. */
class Track(val id: Int, var box: Box, var type: CocoType, var score: Float) {
    var missed = 0
    var hits = 1
    var probs: FloatArray? = null
    var framesSinceClassified = Int.MAX_VALUE
    val typeVotes = FloatArray(CocoType.entries.size)

    fun addProbs(p: FloatArray, weight: Float = 0.5f) {
        val old = probs
        probs = if (old == null) p.copyOf() else FloatArray(p.size) { old[it] + (p[it] - old[it]) * weight }
        framesSinceClassified = 0
    }
}

/** Greedy IoU tracker with exponential smoothing of boxes, for stable live overlays. */
class BoxTracker(
    private val smoothing: Float = 0.6f,
    private val maxMissed: Int = 3,
    private val minIou: Float = 0.3f,
) {
    private val tracks = mutableListOf<Track>()
    private var nextId = 1

    fun update(detections: List<RawDetection>): List<Track> {
        val free = tracks.toMutableSet()
        for (d in detections.sortedByDescending { it.score }) {
            val match = free.maxByOrNull { it.box.iou(d.box) }?.takeIf { it.box.iou(d.box) >= minIou }
            if (match != null) {
                free -= match
                match.box = match.box.lerp(d.box, smoothing)
                match.score += (d.score - match.score) * smoothing
                match.missed = 0
                match.hits++
                vote(match, d)
            } else {
                tracks += Track(nextId++, d.box, d.type, d.score).also { vote(it, d) }
            }
        }
        free.forEach { it.missed++ }
        tracks.removeAll { it.missed > maxMissed }
        tracks.forEach { if (it.framesSinceClassified != Int.MAX_VALUE) it.framesSinceClassified++ }
        return tracks.toList()
    }

    fun clear() = tracks.clear()

    private fun vote(t: Track, d: RawDetection) {
        for (i in t.typeVotes.indices) t.typeVotes[i] *= 0.7f
        t.typeVotes[d.type.ordinal] += d.score
        val winner = CocoType.entries[Stats.argmax(t.typeVotes)]
        if (winner != t.type) {
            t.type = winner
            t.probs = null
            t.framesSinceClassified = Int.MAX_VALUE
        }
    }
}

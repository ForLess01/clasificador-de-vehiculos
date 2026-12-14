package pe.edu.unap.vehiculos.domain

import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.abs

/** Class and category tables, in the exact output order of the ONNX models (MODELO_PARA_APK.md). */
object VehicleLabels {
    val classIds = listOf(
        "car", "pickup_truck", "work_van", "bus", "single_unit_truck",
        "articulated_truck", "motorcycle", "bicycle", "background",
    )
    val classNames = listOf(
        "Auto", "Camioneta pickup", "Van / combi", "Bus", "Camión",
        "Tráiler", "Moto", "Bicicleta", "Sin vehículo",
    )

    /** probs_categoria order: 0 = menor, 1 = liviano, 2 = pesado, 3 = fondo. */
    val categoryNames = listOf("Vehículo menor", "Vehículo liviano", "Vehículo pesado", "Sin vehículo")

    /** Category index (in probs_categoria order) of each class. */
    val classToCategory = listOf(1, 1, 1, 2, 2, 2, 0, 0, 3)

    const val BACKGROUND_CLASS = 8
    const val BACKGROUND_CATEGORY = 3
}

sealed interface Verdict {
    data object NoVehicle : Verdict
    data class Full(
        val typeIndex: Int,
        val typeConfidence: Float,
        val categoryIndex: Int,
        val categoryConfidence: Float,
    ) : Verdict

    data class CategoryOnly(val categoryIndex: Int, val categoryConfidence: Float) : Verdict
}

/** Decision rules from docs section 4. */
object Decision {
    const val MIN_TOP_PROBABILITY = 0.5f
    const val TYPE_CONFIDENCE = 0.6f
    const val CATEGORY_CONFIDENCE = 0.8f

    /** Category probability = sum of the probabilities of its classes. */
    fun aggregateCategories(probsClase: FloatArray): FloatArray {
        val out = FloatArray(4)
        for (i in probsClase.indices) out[VehicleLabels.classToCategory[i]] += probsClase[i]
        return out
    }

    fun decide(probsClase: FloatArray, probsCategoria: FloatArray): Verdict {
        val top = Stats.argmax(probsClase)
        val topP = probsClase[top]
        if (top == VehicleLabels.BACKGROUND_CLASS || topP < MIN_TOP_PROBABILITY) return Verdict.NoVehicle

        val category = VehicleLabels.classToCategory[top]
        val categoryP = probsCategoria[category]
        return if (topP < TYPE_CONFIDENCE && categoryP > CATEGORY_CONFIDENCE) {
            Verdict.CategoryOnly(category, categoryP)
        } else {
            Verdict.Full(top, topP, category, categoryP)
        }
    }
}

object Preprocessing {
    const val SIZE = 224
    const val INPUT_LENGTH = 3 * SIZE * SIZE

    /**
     * ARGB pixels (row-major, already resized to width x height) to a flat NCHW float array:
     * the whole R plane, then G, then B, each value divided by 255. Alpha is ignored.
     */
    fun toNchw(pixels: IntArray, width: Int = SIZE, height: Int = SIZE): FloatArray {
        val plane = width * height
        require(pixels.size == plane) { "Expected $plane pixels, got ${pixels.size}" }
        val out = FloatArray(3 * plane)
        for (i in 0 until plane) {
            val p = pixels[i]
            out[i] = ((p shr 16) and 0xFF) / 255f
            out[plane + i] = ((p shr 8) and 0xFF) / 255f
            out[2 * plane + i] = (p and 0xFF) / 255f
        }
        return out
    }

    /**
     * Antialiased downscale plan: halve each side independently while it is at least twice [target].
     * Each 2x bilinear step averages 2x2 pixels, so the final bilinear resize to [target] no longer
     * skips pixels (Bitmap.createScaledBitmap does not antialias large reductions; Pillow does).
     * Images already smaller than 2x [target] (like the MIO-TCD reference crops) get no step.
     */
    fun halvingPlan(width: Int, height: Int, target: Int = SIZE): List<Pair<Int, Int>> {
        val plan = mutableListOf<Pair<Int, Int>>()
        var w = width
        var h = height
        while (true) {
            val nw = if (w >= 2 * target) w / 2 else w
            val nh = if (h >= 2 * target) h / 2 else h
            if (nw == w && nh == h) return plan
            w = nw
            h = nh
            plan += w to h
        }
    }

    fun floatsFromLittleEndian(bytes: ByteArray): FloatArray {
        val fb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        return FloatArray(fb.remaining()).also { fb.get(it) }
    }
}

object Stats {
    fun maxAbsDiff(a: FloatArray, b: FloatArray): Float {
        require(a.size == b.size) { "Size mismatch ${a.size} vs ${b.size}" }
        var m = 0f
        for (i in a.indices) m = maxOf(m, abs(a[i] - b[i]))
        return m
    }

    fun argmax(a: FloatArray): Int {
        var best = 0
        for (i in 1 until a.size) if (a[i] > a[best]) best = i
        return best
    }

    fun median(values: List<Double>): Double {
        val s = values.sorted()
        val n = s.size
        return if (n % 2 == 1) s[n / 2] else (s[n / 2 - 1] + s[n / 2]) / 2.0
    }
}

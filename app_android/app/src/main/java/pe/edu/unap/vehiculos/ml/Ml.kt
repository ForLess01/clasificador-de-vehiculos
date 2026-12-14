package pe.edu.unap.vehiculos.ml

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Matrix
import android.net.Uri
import androidx.exifinterface.media.ExifInterface
import org.json.JSONObject
import pe.edu.unap.vehiculos.domain.Decision
import pe.edu.unap.vehiculos.domain.DecisionParams
import pe.edu.unap.vehiculos.domain.TunedParams
import pe.edu.unap.vehiculos.domain.Preprocessing
import pe.edu.unap.vehiculos.domain.Stats
import pe.edu.unap.vehiculos.domain.Verdict
import java.io.ByteArrayInputStream
import java.io.InputStream
import java.nio.FloatBuffer

enum class ModelOption(
    val title: String,
    val subtitle: String,
    val assetName: String,
    val f1Classes: Double,
    val f1Categories: Double,
    val accuracy: Double,
    val sizeMb: Double,
    /** Hierarchical decision parameters tuned for this classifier on real photos. */
    val params: DecisionParams,
) {
    EFFICIENTNET(
        "EfficientNet-B0", "Mejor F1", "vehiculos_efficientnetb0",
        0.919, 0.977, 0.960, 16.1, TunedParams.EFFICIENTNET,
    ),
    MOBILENET(
        "MobileNetV3", "Más ligero", "vehiculos_mobilenetv3",
        0.888, 0.971, 0.950, 16.9, TunedParams.MOBILENET,
    ),
    ;

    companion object {
        /** Default chosen from the real-photo evaluation (outputs/app/evaluacion_fotos_reales). */
        val DEFAULT = EFFICIENTNET
    }
}

/** Raw model outputs plus the decision for one image. */
class Classification(
    val probsClase: FloatArray,
    val probsCategoria: FloatArray,
    val verdict: Verdict,
    val latencyMs: Double,
)

class VehicleClassifier private constructor(
    val option: ModelOption,
    private val env: OrtEnvironment,
    private val session: OrtSession,
) : AutoCloseable {

    /** Runs the model on a preprocessed NCHW input. Latency covers session.run + reading outputs. */
    fun infer(input: FloatArray): Classification {
        require(input.size == Preprocessing.INPUT_LENGTH) { "Bad input length ${input.size}" }
        val shape = longArrayOf(1, 3, Preprocessing.SIZE.toLong(), Preprocessing.SIZE.toLong())
        OnnxTensor.createTensor(env, FloatBuffer.wrap(input), shape).use { tensor ->
            val t0 = System.nanoTime()
            session.run(mapOf(INPUT_NAME to tensor)).use { result ->
                @Suppress("UNCHECKED_CAST")
                val clase = (result.get(OUT_CLASS).get().value as Array<FloatArray>)[0]
                @Suppress("UNCHECKED_CAST")
                val cat = (result.get(OUT_CATEGORY).get().value as Array<FloatArray>)[0]
                val ms = (System.nanoTime() - t0) / 1e6
                return Classification(clase.copyOf(), cat.copyOf(), Decision.decide(clase, cat), ms)
            }
        }
    }

    fun classify(bitmap: Bitmap): Classification = infer(ImagePreprocessor.toInput(bitmap))

    override fun close() {
        session.close()
    }

    companion object {
        const val INPUT_NAME = "imagen"
        const val OUT_CLASS = "probs_clase"
        const val OUT_CATEGORY = "probs_categoria"

        fun load(context: Context, option: ModelOption): VehicleClassifier {
            val bytes = context.assets.open("models/${option.assetName}.onnx").use { it.readBytes() }
            val env = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply { setIntraOpNumThreads(4) }
            return VehicleClassifier(option, env, env.createSession(bytes, opts))
        }
    }
}

object ImagePreprocessor {
    /**
     * Same pipeline as the training evaluation: RGB, resize DIRECTLY to 224x224 with bilinear
     * filtering (no center crop, no letterbox), value / 255, NCHW.
     *
     * Large images are first halved step by step (each 2x bilinear step averages 2x2 pixels) so the
     * reduction is antialiased like Pillow's BILINEAR; small images (the reference crops) are
     * resized directly, exactly as before.
     */
    fun toInput(bitmap: Bitmap): FloatArray {
        val size = Preprocessing.SIZE
        val src = if (bitmap.config == Bitmap.Config.ARGB_8888) bitmap else bitmap.copy(Bitmap.Config.ARGB_8888, false)
        var current = src
        for ((w, h) in Preprocessing.halvingPlan(src.width, src.height, size)) {
            val next = Bitmap.createScaledBitmap(current, w, h, true)
            if (current !== src && current !== next) current.recycle()
            current = next
        }
        val scaled = Bitmap.createScaledBitmap(current, size, size, true)
        if (current !== src && current !== scaled) current.recycle()
        val pixels = IntArray(size * size)
        scaled.getPixels(pixels, 0, size, 0, 0, size, size)
        if (scaled !== src && scaled !== bitmap) scaled.recycle()
        return Preprocessing.toNchw(pixels, size, size)
    }
}

object ImageLoader {
    private const val MAX_SIDE = 2048

    fun fromUri(context: Context, uri: Uri): Bitmap {
        val bytes = context.contentResolver.openInputStream(uri)!!.use { it.readBytes() }
        return decode(bytes)
    }

    fun fromAsset(context: Context, path: String): Bitmap =
        decode(context.assets.open(path).use { it.readBytes() })

    /** Decodes with EXIF orientation applied. Large photos are subsampled by powers of two. */
    fun decode(bytes: ByteArray): Bitmap {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        BitmapFactory.decodeByteArray(bytes, 0, bytes.size, bounds)
        var sample = 1
        while (maxOf(bounds.outWidth, bounds.outHeight) / (sample * 2) >= MAX_SIDE) sample *= 2
        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        val raw = BitmapFactory.decodeByteArray(bytes, 0, bytes.size, opts)
            ?: error("No se pudo decodificar la imagen")
        val orientation = ExifInterface(ByteArrayInputStream(bytes))
            .getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL)
        val m = Matrix()
        when (orientation) {
            ExifInterface.ORIENTATION_ROTATE_90 -> m.postRotate(90f)
            ExifInterface.ORIENTATION_ROTATE_180 -> m.postRotate(180f)
            ExifInterface.ORIENTATION_ROTATE_270 -> m.postRotate(270f)
            ExifInterface.ORIENTATION_FLIP_HORIZONTAL -> m.postScale(-1f, 1f)
            ExifInterface.ORIENTATION_FLIP_VERTICAL -> m.postScale(1f, -1f)
            ExifInterface.ORIENTATION_TRANSPOSE -> { m.postRotate(90f); m.postScale(-1f, 1f) }
            ExifInterface.ORIENTATION_TRANSVERSE -> { m.postRotate(270f); m.postScale(-1f, 1f) }
            else -> return raw
        }
        return Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, m, true)
    }
}

/** One bundled reference case from vectores_prueba. */
class ReferenceCase(
    val classId: String,
    val imageAsset: String,
    val inputAsset: String,
    val probsClase: FloatArray,
    val probsCategoria: FloatArray,
)

object ReferenceVectors {
    private const val BASE = "vectores"

    fun load(context: Context, option: ModelOption): List<ReferenceCase> {
        val text = context.assets.open("$BASE/${option.assetName}.json").bufferedReader().use { it.readText() }
        val cases = JSONObject(text).getJSONArray("casos")
        return List(cases.length()) { i ->
            val c = cases.getJSONObject(i)
            ReferenceCase(
                classId = c.getString("clase_real"),
                imageAsset = "$BASE/${c.getString("imagen")}",
                inputAsset = "$BASE/${c.getString("entrada")}",
                probsClase = c.getJSONArray("probs_clase").toFloatArray(),
                probsCategoria = c.getJSONArray("probs_categoria").toFloatArray(),
            )
        }
    }

    fun readInput(context: Context, case: ReferenceCase): FloatArray =
        Preprocessing.floatsFromLittleEndian(context.assets.open(case.inputAsset).use(InputStream::readBytes))

    private fun org.json.JSONArray.toFloatArray() = FloatArray(length()) { getDouble(it).toFloat() }
}

class CaseReport(
    val classId: String,
    val binMaxDiff: Float,
    val binPass: Boolean,
    val imageMaxDiff: Float,
    val imageTopClass: String,
    val topMatch: Boolean,
)

class SelfTestReport(val option: ModelOption, val cases: List<CaseReport>) {
    val binPassAll get() = cases.all { it.binPass }
    val topMatchAll get() = cases.all { it.topMatch }
    val pass get() = binPassAll && topMatchAll
}

object SelfTest {
    const val TOLERANCE = 1e-3f

    fun run(context: Context, classifier: VehicleClassifier): SelfTestReport {
        val ids = pe.edu.unap.vehiculos.domain.VehicleLabels.classIds
        val reports = ReferenceVectors.load(context, classifier.option).map { case ->
            val bin = classifier.infer(ReferenceVectors.readInput(context, case))
            val binDiff = maxOf(
                Stats.maxAbsDiff(bin.probsClase, case.probsClase),
                Stats.maxAbsDiff(bin.probsCategoria, case.probsCategoria),
            )
            val img = classifier.classify(ImageLoader.fromAsset(context, case.imageAsset))
            val imgDiff = maxOf(
                Stats.maxAbsDiff(img.probsClase, case.probsClase),
                Stats.maxAbsDiff(img.probsCategoria, case.probsCategoria),
            )
            val expectedTop = Stats.argmax(case.probsClase)
            val gotTop = Stats.argmax(img.probsClase)
            CaseReport(case.classId, binDiff, binDiff <= TOLERANCE, imgDiff, ids[gotTop], gotTop == expectedTop)
        }
        return SelfTestReport(classifier.option, reports)
    }
}

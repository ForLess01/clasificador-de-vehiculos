package pe.edu.unap.vehiculos.ml

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import com.google.mediapipe.framework.image.BitmapImageBuilder
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.core.Delegate
import com.google.mediapipe.tasks.vision.core.RunningMode
import com.google.mediapipe.tasks.vision.objectdetector.ObjectDetector
import pe.edu.unap.vehiculos.domain.Box
import pe.edu.unap.vehiculos.domain.CocoType
import pe.edu.unap.vehiculos.domain.Hierarchy
import pe.edu.unap.vehiculos.domain.RawDetection
import pe.edu.unap.vehiculos.domain.VehicleResult
import kotlin.math.max
import kotlin.math.roundToInt

/**
 * COCO vehicle detector: MediaPipe Tasks ObjectDetector with EfficientDet-Lite0 (Apache 2.0),
 * restricted to car, truck, bus, motorcycle and bicycle. Boxes are in pixels of the input bitmap.
 */
class VehicleDetector private constructor(private val detector: ObjectDetector) : AutoCloseable {

    @Synchronized
    fun detect(bitmap: Bitmap): List<RawDetection> {
        val result = detector.detect(BitmapImageBuilder(bitmap).build())
        return result.detections().mapNotNull { d ->
            val c = d.categories().maxByOrNull { it.score() } ?: return@mapNotNull null
            val type = CocoType.fromLabel(c.categoryName()) ?: return@mapNotNull null
            val bb = d.boundingBox()
            RawDetection(Box(bb.left, bb.top, bb.right, bb.bottom), type, c.score())
        }
    }

    @Synchronized
    override fun close() = detector.close()

    companion object {
        const val ASSET = "models/efficientdet_lite0.tflite"
        const val TITLE = "EfficientDet-Lite0"

        fun load(context: Context): VehicleDetector {
            val base = BaseOptions.builder().setModelAssetPath(ASSET).setDelegate(Delegate.CPU).build()
            val options = ObjectDetector.ObjectDetectorOptions.builder()
                .setBaseOptions(base)
                .setRunningMode(RunningMode.IMAGE)
                .setScoreThreshold(0.2f)
                .setMaxResults(10)
                .setCategoryAllowlist(CocoType.labels)
                .build()
            return VehicleDetector(ObjectDetector.createFromOptions(context, options))
        }
    }
}

/** Every vehicle found in one image, with the time spent in each model. */
class SceneAnalysis(
    val width: Int,
    val height: Int,
    val vehicles: List<VehicleResult>,
    val detectorMs: Double,
    val classifierMs: Double,
    /** Full-image classification, only computed when nothing was detected (reference crops, close-ups). */
    val fullImage: Classification? = null,
)

object VehiclePipeline {
    fun analyze(bitmap: Bitmap, detector: VehicleDetector, classifier: VehicleClassifier): SceneAnalysis {
        val t0 = System.nanoTime()
        val detections = detector.detect(bitmap)
        val detectorMs = (System.nanoTime() - t0) / 1e6
        var classifierMs = 0.0
        val vehicles = Hierarchy.analyze(detections, params = classifier.option.params) { d ->
            val t1 = System.nanoTime()
            val probs = classifier.classify(crop(bitmap, d.box)).probsClase
            classifierMs += (System.nanoTime() - t1) / 1e6
            probs
        }
        val full = if (vehicles.isEmpty()) classifier.classify(bitmap) else null
        return SceneAnalysis(bitmap.width, bitmap.height, vehicles, detectorMs, classifierMs, full)
    }

    /** Crop of [box] plus the margin used offline (Hierarchy.CROP_MARGIN). */
    fun crop(bitmap: Bitmap, box: Box): Bitmap {
        val c = Hierarchy.cropBox(box, bitmap.width, bitmap.height)
        val x = c.left.roundToInt().coerceIn(0, bitmap.width - 1)
        val y = c.top.roundToInt().coerceIn(0, bitmap.height - 1)
        val w = max(1, c.right.roundToInt() - x).coerceAtMost(bitmap.width - x)
        val h = max(1, c.bottom.roundToInt() - y).coerceAtMost(bitmap.height - y)
        return Bitmap.createBitmap(bitmap, x, y, w, h)
    }

    fun upright(raw: Bitmap, rotationDegrees: Int): Bitmap =
        if (rotationDegrees == 0) raw
        else Bitmap.createBitmap(raw, 0, 0, raw.width, raw.height, Matrix().apply { postRotate(rotationDegrees.toFloat()) }, true)
}

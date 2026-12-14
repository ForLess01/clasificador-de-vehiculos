package pe.edu.unap.vehiculos.ui

import android.Manifest
import android.content.pm.PackageManager
import android.util.Log
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.core.animateRectAsState
import androidx.compose.animation.core.animateIntOffsetAsState
import androidx.compose.animation.core.Animatable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.text.withStyle
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Rect
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import pe.edu.unap.vehiculos.domain.BoxTracker
import pe.edu.unap.vehiculos.domain.CocoType
import pe.edu.unap.vehiculos.domain.DecisionSource
import pe.edu.unap.vehiculos.domain.Geometry
import pe.edu.unap.vehiculos.domain.Hierarchy
import pe.edu.unap.vehiculos.domain.Verdict
import pe.edu.unap.vehiculos.ml.ModelOption
import pe.edu.unap.vehiculos.ml.VehiclePipeline
import java.util.concurrent.Executors
import kotlin.math.roundToInt

/** A tracked vehicle ready to draw, in upright frame pixels. */
class LiveTrack(
    val id: Int,
    val box: pe.edu.unap.vehiculos.domain.Box,
    val verdict: Verdict,
    val source: DecisionSource,
    val coco: CocoType,
    val visible: Boolean,
)

class LiveFrame(
    val width: Int,
    val height: Int,
    val tracks: List<LiveTrack>,
    val detectorMs: Double,
    /** Average classifier time per crop (exponential average); null while no crop needed the classifier. */
    val classifierMs: Double?,
    val fps: Double,
    val model: ModelOption,
)

/** A tracked car or truck is classified again after this many frames (its probabilities are averaged). */
private const val RECLASSIFY_EVERY = 6
private const val MAX_CLASSIFY_PER_FRAME = 2
private const val TAG = "VEHLIVE"

@Composable
fun CameraScreen(vm: AppViewModel) {
    val context = LocalContext.current
    var granted by remember {
        mutableStateOf(ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED)
    }
    val launcher = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted = it }

    if (!granted) {
        Column(Modifier.fillMaxSize()) {
            ScreenHeader("En vivo", "Detección y clasificación con la cámara")
            Box(Modifier.weight(1f), contentAlignment = Alignment.Center) {
                StateMessage(
                    Symbols.Videocam, "Se necesita acceso a la cámara",
                    "La imagen se analiza solo en este dispositivo; no se guarda ni se envía a ningún servidor.",
                ) {
                    Button(onClick = { launcher.launch(Manifest.permission.CAMERA) }) { Text("Permitir cámara") }
                }
            }
        }
        return
    }
    LiveCamera(vm)
}

@Composable
private fun LiveCamera(vm: AppViewModel) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    var frame by remember { mutableStateOf<LiveFrame?>(null) }
    var error by remember { mutableStateOf<String?>(null) }
    var mirrored by remember { mutableStateOf(false) }
    val currentModel by rememberUpdatedState(vm.model)
    val executor = remember { Executors.newSingleThreadExecutor() }
    val previewView = remember {
        PreviewView(context).apply {
            scaleType = PreviewView.ScaleType.FILL_CENTER
            implementationMode = PreviewView.ImplementationMode.COMPATIBLE
        }
    }

    DisposableEffect(lifecycleOwner) {
        val providerFuture = ProcessCameraProvider.getInstance(context)
        var provider: ProcessCameraProvider? = null
        val tracker = BoxTracker()
        val main = ContextCompat.getMainExecutor(context)
        providerFuture.addListener({
            val p = providerFuture.get()
            provider = p
            val selector = ResolutionSelector.Builder()
                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY)
                .build()
            val preview = Preview.Builder().setResolutionSelector(selector).build()
                .also { it.surfaceProvider = previewView.surfaceProvider }
            val analysis = ImageAnalysis.Builder()
                .setResolutionSelector(selector)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .build()
            var lastOption: ModelOption? = null
            var lastFrameAt = 0L
            var fps = 0.0
            var perCrop = 0.0
            analysis.setAnalyzer(executor) { proxy ->
                try {
                    val option = currentModel
                    val detector = vm.detector()
                    val classifier = vm.classifier(option)
                    if (option != lastOption) { tracker.clear(); lastOption = option }
                    val upright = VehiclePipeline.upright(proxy.toBitmap(), proxy.imageInfo.rotationDegrees)
                    val t0 = System.nanoTime()
                    val detections = detector.detect(upright).filter { it.score >= Hierarchy.SCORE_MIN }
                    val detectorMs = (System.nanoTime() - t0) / 1e6
                    val tracks = tracker.update(detections)
                    var classifierMs = 0.0
                    tracks.filter { it.missed == 0 && Hierarchy.needsClassifier(it.type, option.params) && (it.probs == null || it.framesSinceClassified >= RECLASSIFY_EVERY) }
                        .sortedWith(compareBy({ it.probs != null }, { -it.box.area }))
                        .take(MAX_CLASSIFY_PER_FRAME)
                        .forEach { t ->
                            val t1 = System.nanoTime()
                            t.addProbs(classifier.classify(VehiclePipeline.crop(upright, t.box)).probsClase)
                            val ms = (System.nanoTime() - t1) / 1e6
                            classifierMs += ms
                            perCrop = if (perCrop == 0.0) ms else perCrop * 0.8 + ms * 0.2
                        }
                    val now = System.nanoTime()
                    if (lastFrameAt != 0L) {
                        val inst = 1e9 / (now - lastFrameAt)
                        fps = if (fps == 0.0) inst else fps * 0.8 + inst * 0.2
                    }
                    lastFrameAt = now
                    val drawn = tracks.map { t ->
                        val (verdict, source) = Hierarchy.decide(t.type, t.score, t.probs, option.params)
                        LiveTrack(t.id, t.box, verdict, source, t.type, visible = t.hits >= 2 || t.score >= 0.5f)
                    }
                    Log.d(TAG, "det=%.1fms cls=%.1fms tracks=%d".format(detectorMs, classifierMs, drawn.size))
                    val f = LiveFrame(upright.width, upright.height, drawn, detectorMs, perCrop.takeIf { it > 0.0 }, fps, option)
                    main.execute { frame = f }
                } catch (e: Exception) {
                    Log.e(TAG, "analysis failed", e)
                    main.execute { error = e.message ?: e.javaClass.simpleName }
                } finally {
                    proxy.close()
                }
            }
            val useBack = p.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA)
            mirrored = !useBack
            p.unbindAll()
            p.bindToLifecycle(lifecycleOwner, if (useBack) CameraSelector.DEFAULT_BACK_CAMERA else CameraSelector.DEFAULT_FRONT_CAMERA, preview, analysis)
        }, main)
        onDispose { provider?.unbindAll() }
    }
    DisposableEffect(Unit) { onDispose { executor.shutdown() } }

    Box(Modifier.fillMaxSize().background(AppColors.Night)) {
        AndroidView(factory = { previewView }, modifier = Modifier.fillMaxSize())
        BoxWithConstraints(Modifier.fillMaxSize()) {
            val f = frame
            if (f != null) {
                val w = constraints.maxWidth.toFloat()
                val h = constraints.maxHeight.toFloat()
                val visible = f.tracks.filter { it.visible }.sortedByDescending { it.box.area }
                val rects = visible.map { Geometry.fillCenter(it.box, f.width, f.height, w, h, mirrored) }
                visible.forEachIndexed { i, t -> key(t.id) { TrackBox(t, rects[i]) } }
                TrackLabels(visible, rects, w, h)
            }
        }
        // Top scrim keeps the status bar and controls legible over any scene.
        Box(
            Modifier.fillMaxWidth().height(120.dp)
                .background(Brush.verticalGradient(listOf(Color(0xB3000000), Color.Transparent))),
        )
        Row(
            Modifier.fillMaxWidth().statusBarsPadding().padding(horizontal = 16.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            LivePill()
            Spacer(Modifier.weight(1f))
            ModelMenu(vm.model, vm::selectModel, onDark = true)
        }
        StatusPanel(frame, error, Modifier.align(Alignment.BottomCenter).padding(12.dp))
    }
}

@Composable
private fun LivePill() {
    Row(
        Modifier.clip(CircleShape).background(AppColors.NightPanel).padding(horizontal = 12.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Box(Modifier.size(8.dp).clip(CircleShape).background(Color(0xFFFF5A4F)))
        Spacer(Modifier.width(8.dp))
        Text("En vivo", style = MaterialTheme.typography.labelLarge, color = Color.White)
    }
}

/** Box of one tracked vehicle; position and size animate between frames, and it fades in once. */
@Composable
private fun TrackBox(t: LiveTrack, target: pe.edu.unap.vehiculos.domain.Box) {
    val rect by animateRectAsState(Rect(target.left, target.top, target.right, target.bottom), tween(140), label = "box")
    val alpha = remember { Animatable(0f) }
    LaunchedEffect(Unit) { alpha.animateTo(1f, tween(180)) }
    val density = LocalDensity.current
    val color = AppColors.category(verdictCategory(t.verdict))
    Box(
        Modifier.offset { IntOffset(rect.left.roundToInt(), rect.top.roundToInt()) }
            .size(with(density) { rect.width.coerceAtLeast(1f).toDp() }, with(density) { rect.height.coerceAtLeast(1f).toDp() })
            .graphicsLayer { this.alpha = alpha.value }
            .border(2.5.dp, color, RoundedCornerShape(10.dp)),
    )
}

/** Labels measured first, then placed without overlaps (Geometry.placeLabels); largest boxes win. */
@Composable
private fun TrackLabels(tracks: List<LiveTrack>, rects: List<pe.edu.unap.vehiculos.domain.Box>, viewW: Float, viewH: Float) {
    val measurer = rememberTextMeasurer()
    val density = LocalDensity.current
    val titleStyle = MaterialTheme.typography.labelLarge
    val detailStyle = MaterialTheme.typography.labelMedium.merge(TabularNums)
    val texts = tracks.map { t ->
        buildAnnotatedString {
            withStyle(titleStyle.toSpanStyle()) { append(verdictTitle(t.verdict)) }
            withStyle(detailStyle.toSpanStyle().copy(color = AppColors.Night.copy(alpha = 0.8f))) {
                append("  ${verdictDetail(t.verdict)}")
            }
        }
    }
    val padX = with(density) { 8.dp.toPx() }
    val padY = with(density) { 4.dp.toPx() }
    val sizes = texts.map { txt ->
        val m = measurer.measure(txt, titleStyle, maxLines = 1)
        (m.size.width + 2 * padX) to (m.size.height + 2 * padY)
    }
    val spots = Geometry.placeLabels(rects, sizes, viewW, viewH, gap = with(density) { 4.dp.toPx() })
    tracks.forEachIndexed { i, t ->
        val spot = spots[i] ?: return@forEachIndexed
        key(t.id) {
            val pos by animateIntOffsetAsState(IntOffset(spot.first.roundToInt(), spot.second.roundToInt()), tween(140), label = "label")
            Text(
                texts[i], style = titleStyle, color = AppColors.Night, maxLines = 1,
                modifier = Modifier.offset { pos }.clip(RoundedCornerShape(8.dp))
                    .background(AppColors.category(verdictCategory(t.verdict)))
                    .padding(horizontal = 8.dp, vertical = 4.dp),
            )
        }
    }
}

@Composable
private fun StatusPanel(frame: LiveFrame?, error: String?, modifier: Modifier) {
    Column(
        modifier.fillMaxWidth().clip(RoundedCornerShape(16.dp)).background(AppColors.NightPanel).padding(14.dp),
    ) {
        val state = when {
            error != null -> 0
            frame == null -> 1
            frame.tracks.none { it.visible } -> 2
            else -> 3
        }
        AnimatedContent(state, transitionSpec = { fadeIn(tween(180)) togetherWith fadeOut(tween(120)) }, label = "status") { s ->
            when (s) {
                0 -> PanelMessage(Symbols.Error, "No se pudo analizar la cámara", error ?: "")
                1 -> Row(verticalAlignment = Alignment.CenterVertically) {
                    CircularProgressIndicator(Modifier.size(20.dp), color = Color.White, strokeWidth = 2.dp)
                    Spacer(Modifier.width(12.dp))
                    Text("Preparando la cámara y los modelos", style = MaterialTheme.typography.bodyMedium, color = Color.White)
                }
                2 -> PanelMessage(
                    Symbols.CenterFocusWeak, "Sin vehículos a la vista",
                    "Apunta la cámara a un auto, camioneta, bus, camión, moto o bicicleta.",
                )
                else -> {
                    val visible = frame?.tracks?.filter { it.visible }.orEmpty()
                    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Text(
                            if (visible.size == 1) "1 vehículo detectado" else "${visible.size} vehículos detectados",
                            style = MaterialTheme.typography.labelMedium, color = AppColors.NightMuted,
                        )
                        visible.sortedByDescending { it.box.area }.take(3).forEach { t ->
                            val cat = verdictCategory(t.verdict)
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Box(Modifier.size(10.dp).clip(RoundedCornerShape(3.dp)).background(AppColors.category(cat)))
                                Spacer(Modifier.width(10.dp))
                                Text(
                                    verdictTitle(t.verdict), Modifier.weight(1f), style = MaterialTheme.typography.titleSmall,
                                    color = Color.White, maxLines = 1, overflow = TextOverflow.Ellipsis,
                                )
                                Text(
                                    if (t.verdict is Verdict.CategoryOnly) "Tipo no confirmado" else VehicleCategoryLabel(cat), style = MaterialTheme.typography.bodySmall, color = AppColors.NightMuted,
                                )
                                Spacer(Modifier.width(10.dp))
                                Text(
                                    pct(verdictConfidence(t.verdict)), style = MaterialTheme.typography.titleSmall.merge(TabularNums),
                                    color = Color.White,
                                )
                            }
                        }
                    }
                }
            }
        }
        if (frame != null) {
            Spacer(Modifier.height(10.dp))
            @OptIn(ExperimentalLayoutApi::class)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                MetricPill(Symbols.ViewInAr, "Detector ${ms(frame.detectorMs)}", onDark = true)
                MetricPill(Symbols.Timer, frame.classifierMs?.let { "Clasificador ${ms(it)}" } ?: "Clasificador sin uso", onDark = true)
                MetricPill(Symbols.Speed, String.format(java.util.Locale.US, "%.1f fps", frame.fps), onDark = true)
            }
        }
    }
}

private fun VehicleCategoryLabel(cat: Int) = pe.edu.unap.vehiculos.domain.VehicleLabels.categoryNames[cat]

@Composable
private fun PanelMessage(icon: androidx.compose.ui.graphics.vector.ImageVector, title: String, body: String) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.size(40.dp).clip(RoundedCornerShape(12.dp)).background(Color(0x1FFFFFFF)), contentAlignment = Alignment.Center) {
            Icon(icon, null, Modifier.size(22.dp), tint = Color.White)
        }
        Spacer(Modifier.width(12.dp))
        Column {
            Text(title, style = MaterialTheme.typography.titleSmall, color = Color.White)
            Text(body, style = MaterialTheme.typography.bodySmall, color = AppColors.NightMuted)
        }
    }
}

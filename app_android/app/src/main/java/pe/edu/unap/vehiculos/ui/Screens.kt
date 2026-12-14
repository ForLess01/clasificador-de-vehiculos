package pe.edu.unap.vehiculos.ui

import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.core.Animatable
import androidx.compose.animation.core.tween
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import pe.edu.unap.vehiculos.domain.Geometry
import pe.edu.unap.vehiculos.domain.Hierarchy
import pe.edu.unap.vehiculos.domain.VehicleLabels
import pe.edu.unap.vehiculos.domain.Verdict
import pe.edu.unap.vehiculos.ml.ModelOption
import pe.edu.unap.vehiculos.ml.SceneAnalysis
import pe.edu.unap.vehiculos.ml.SelfTest
import pe.edu.unap.vehiculos.ml.VehicleDetector
import java.util.Locale
import kotlin.math.roundToInt

// ---------------------------------------------------------------- Photo

@Composable
fun PhotoScreen(vm: AppViewModel) {
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        if (uri != null) vm.loadPhoto(uri)
    }
    val pick = { picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)) }
    Column(Modifier.fillMaxSize()) {
        ScreenHeader("Foto", "Detecta y clasifica cada vehículo de una imagen") { ModelMenu(vm.model, vm::selectModel) }
        val bmp = vm.photo
        if (bmp == null) {
            Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    StateMessage(
                        Symbols.AddPhotoAlternate, "Elige una foto para analizar",
                        "Cada vehículo se marca con un recuadro y se clasifica por tipo y categoría.",
                    ) {
                        Button(onClick = pick) {
                            Icon(Symbols.PhotoLibrary, null, Modifier.size(18.dp))
                            Spacer(Modifier.width(8.dp))
                            Text("Elegir de la galería")
                        }
                    }
                    vm.photoError?.let { ErrorLine(it) }
                }
            }
            return@Column
        }
        Column(
            Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(horizontal = 16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            val scene = vm.photoScene
            AnnotatedPhoto(bmp, scene, vm.busy)
            Row(verticalAlignment = Alignment.CenterVertically) {
                if (scene != null) {
                    Text(
                        when (scene.vehicles.size) {
                            0 -> "Sin vehículos detectados"
                            1 -> "1 vehículo"
                            else -> "${scene.vehicles.size} vehículos"
                        },
                        style = MaterialTheme.typography.titleMedium, modifier = Modifier.weight(1f),
                    )
                } else {
                    Text("Analizando", style = MaterialTheme.typography.titleMedium, modifier = Modifier.weight(1f))
                }
                OutlinedButton(onClick = pick) {
                    Icon(Symbols.PhotoLibrary, null, Modifier.size(18.dp))
                    Spacer(Modifier.width(8.dp))
                    Text("Cambiar")
                }
            }
            if (scene != null) {
                Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    MetricPill(Symbols.ViewInAr, "Detector ${ms(scene.detectorMs)}")
                    if (scene.vehicles.any { it.probsClase != null } || scene.fullImage != null) MetricPill(Symbols.Timer, "Clasificador ${ms(scene.classifierMs)}")
                }
            }
            vm.photoError?.let { ErrorLine(it) }
            when {
                scene == null -> repeat(2) { SkeletonCard() }
                scene.vehicles.isEmpty() -> NoVehicleResult(scene)
                else -> scene.vehicles.forEachIndexed { i, v -> VehicleCard(i + 1, v, vm.model) }
            }
            Spacer(Modifier.height(12.dp))
        }
    }
}

/** The photo with one numbered box per detected vehicle (FIT_CENTER mapping). */
@Composable
private fun AnnotatedPhoto(bmp: android.graphics.Bitmap, scene: SceneAnalysis?, busy: Boolean) {
    val ratio = bmp.width.toFloat() / bmp.height
    Box(
        Modifier.fillMaxWidth().heightIn(max = 380.dp).clip(RoundedCornerShape(16.dp)).background(AppColors.Night),
        contentAlignment = Alignment.Center,
    ) {
        BoxWithConstraints(Modifier.aspectRatio(ratio, matchHeightConstraintsFirst = ratio < 1f)) {
            Image(bmp.asImageBitmap(), "Foto seleccionada", Modifier.fillMaxSize(), contentScale = ContentScale.Fit)
            if (scene != null) {
                val w = constraints.maxWidth.toFloat()
                val h = constraints.maxHeight.toFloat()
                val density = LocalDensity.current
                scene.vehicles.forEachIndexed { i, v ->
                    val r = Geometry.fitCenter(v.box, scene.width, scene.height, w, h)
                    val color = AppColors.category(verdictCategory(v.verdict))
                    FadeIn(i) { alphaMod ->
                        Box(
                            alphaMod.offset { IntOffset(r.left.roundToInt(), r.top.roundToInt()) }
                                .size(with(density) { r.width.toDp() }, with(density) { r.height.toDp() })
                                .border(2.dp, color, RoundedCornerShape(8.dp)),
                        )
                        Box(alphaMod.offset { IntOffset((r.left + 4.dp.toPx()).roundToInt(), (r.top + 4.dp.toPx()).roundToInt()) }) {
                            IndexBadge(i + 1, color, size = 22)
                        }
                    }
                }
            }
        }
        if (busy) LinearProgressIndicator(Modifier.fillMaxWidth().align(Alignment.BottomCenter), color = Color.White, trackColor = Color(0x33FFFFFF))
    }
}

/** Short staggered fade so boxes appear in reading order. */
@Composable
private fun FadeIn(index: Int, content: @Composable (Modifier) -> Unit) {
    val a = remember { Animatable(0f) }
    LaunchedEffect(Unit) {
        kotlinx.coroutines.delay(40L * index)
        a.animateTo(1f, tween(200))
    }
    content(Modifier.graphicsLayer { alpha = a.value })
}

@Composable
private fun NoVehicleResult(scene: SceneAnalysis) {
    Surface(
        shape = RoundedCornerShape(14.dp), color = MaterialTheme.colorScheme.surface,
        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
    ) {
        Column {
            StateMessage(
                Symbols.HideImage, "No se detectaron vehículos",
                "Prueba con una foto donde el vehículo se vea completo y con buena luz.",
                tint = MaterialTheme.colorScheme.onSurfaceVariant, container = MaterialTheme.colorScheme.surfaceVariant,
            )
            val full = scene.fullImage ?: return@Column
            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
            Column(Modifier.padding(14.dp)) {
                Text("Clasificador sobre la imagen completa", style = MaterialTheme.typography.titleSmall)
                Text(
                    "Referencia para recortes ya encuadrados, como los de MIO-TCD.",
                    style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                Spacer(Modifier.height(8.dp))
                val v = full.verdict
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(
                        if (v == Verdict.NoVehicle) "Sin vehículo" else verdictTitle(v),
                        style = MaterialTheme.typography.titleMedium, modifier = Modifier.weight(1f),
                    )
                    if (v != Verdict.NoVehicle) CategoryTag(verdictCategory(v))
                    Spacer(Modifier.width(10.dp))
                    Text(pct(full.probsClase.max()), style = MaterialTheme.typography.titleMedium.merge(TabularNums))
                }
            }
        }
    }
}

@Composable
private fun SkeletonCard() {
    val a = remember { Animatable(0.5f) }
    LaunchedEffect(Unit) {
        while (true) {
            a.animateTo(1f, tween(600)); a.animateTo(0.5f, tween(600))
        }
    }
    Column(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(14.dp)).background(MaterialTheme.colorScheme.surface)
            .border(1.dp, MaterialTheme.colorScheme.outlineVariant, RoundedCornerShape(14.dp)).padding(14.dp)
            .graphicsLayer { alpha = a.value },
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.size(28.dp).clip(RoundedCornerShape(8.dp)).background(MaterialTheme.colorScheme.surfaceVariant))
            Spacer(Modifier.width(12.dp))
            Column {
                Box(Modifier.width(140.dp).height(14.dp).clip(CircleShape).background(MaterialTheme.colorScheme.surfaceVariant))
                Spacer(Modifier.height(8.dp))
                Box(Modifier.width(90.dp).height(10.dp).clip(CircleShape).background(MaterialTheme.colorScheme.surfaceVariant))
            }
        }
    }
}

@Composable
private fun ErrorLine(text: String) {
    Row(
        Modifier.fillMaxWidth().clip(RoundedCornerShape(12.dp)).background(AppColors.FailContainer).padding(12.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(Symbols.Error, null, tint = AppColors.Fail, modifier = Modifier.size(20.dp))
        Spacer(Modifier.width(10.dp))
        Text(text, style = MaterialTheme.typography.bodyMedium, color = AppColors.Fail)
    }
}

// ---------------------------------------------------------------- Self-test

@Composable
fun SelfTestScreen(vm: AppViewModel) {
    LaunchedEffect(Unit) { if (vm.selfTest == null) vm.runSelfTest() }
    val report = vm.selfTest?.takeIf { it.option == vm.model }
    Column(Modifier.fillMaxSize()) {
        ScreenHeader("Verificación", "Autoprueba del clasificador en este dispositivo") { ModelMenu(vm.model, vm::selectModel) }
        Column(
            Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(horizontal = 16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Text(
                "Compara la salida del modelo con los 9 vectores de referencia exportados en Python (tolerancia 1e-3) " +
                    "y comprueba que el preprocesamiento de Android conserve la clase ganadora de cada recorte.",
                style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            vm.selfTestError?.let { ErrorLine(it) }
            if (report == null) {
                Box(Modifier.fillMaxWidth().clip(RoundedCornerShape(14.dp)).background(MaterialTheme.colorScheme.surfaceVariant).padding(16.dp)) {
                    Column {
                        Text("Ejecutando la autoprueba", style = MaterialTheme.typography.titleSmall)
                        Spacer(Modifier.height(10.dp))
                        LinearProgressIndicator(Modifier.fillMaxWidth())
                    }
                }
                repeat(3) { SkeletonCard() }
            } else {
                val pass = report.pass
                Row(
                    Modifier.fillMaxWidth().clip(RoundedCornerShape(16.dp))
                        .background(if (pass) AppColors.PassContainer else AppColors.FailContainer).padding(16.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Icon(
                        if (pass) Symbols.VerifiedFilled else Symbols.Error, null,
                        Modifier.size(36.dp), tint = if (pass) AppColors.Pass else AppColors.Fail,
                    )
                    Spacer(Modifier.width(14.dp))
                    Column(Modifier.weight(1f)) {
                        Text(
                            if (pass) "PASS · Verificación superada" else "FAIL · Revisar el modelo",
                            style = MaterialTheme.typography.titleMedium, color = if (pass) AppColors.Pass else AppColors.Fail,
                        )
                        Text(
                            "${report.option.title} · tensores ${report.cases.count { it.binPass }}/${report.cases.size} · " +
                                "clase ganadora ${report.cases.count { it.topMatch }}/${report.cases.size}",
                            style = MaterialTheme.typography.bodySmall.merge(TabularNums), color = AppColors.Ink,
                        )
                    }
                }
                Surface(
                    shape = RoundedCornerShape(14.dp), color = MaterialTheme.colorScheme.surface,
                    border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
                ) {
                    Column(Modifier.padding(horizontal = 14.dp, vertical = 10.dp)) {
                        Row(Modifier.fillMaxWidth().padding(vertical = 6.dp)) {
                            HeaderCell("Caso", 1.3f, TextAlign.Start)
                            HeaderCell("Δ tensor", 0.9f)
                            HeaderCell("Δ imagen", 0.9f)
                            HeaderCell("Clase", 0.5f)
                        }
                        HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
                        report.cases.forEach { c ->
                            val idx = VehicleLabels.classIds.indexOf(c.classId)
                            Row(Modifier.fillMaxWidth().padding(vertical = 7.dp), verticalAlignment = Alignment.CenterVertically) {
                                Text(VehicleLabels.classNames[idx], Modifier.weight(1.3f), style = MaterialTheme.typography.bodyMedium)
                                MonoCell(sci(c.binMaxDiff), 0.9f, if (c.binPass) MaterialTheme.colorScheme.onSurface else AppColors.Fail)
                                MonoCell(sci(c.imageMaxDiff), 0.9f, MaterialTheme.colorScheme.onSurfaceVariant)
                                Box(Modifier.weight(0.5f), contentAlignment = Alignment.CenterEnd) {
                                    Icon(
                                        if (c.topMatch) Symbols.CheckCircleFilled else Symbols.CancelFilled,
                                        if (c.topMatch) "Coincide" else "No coincide",
                                        Modifier.size(20.dp), tint = if (c.topMatch) AppColors.Pass else AppColors.Fail,
                                    )
                                }
                            }
                        }
                    }
                }
                Text(
                    "Δ tensor: diferencia máxima con el tensor .bin de referencia (debe ser ≤ " +
                        String.format(Locale.US, "%.0e", SelfTest.TOLERANCE) + "). Δ imagen: lo mismo partiendo del JPEG " +
                        "con el preprocesamiento de Android; es informativa, el criterio es que coincida la clase ganadora.",
                    style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            FilledTonalButton(onClick = { vm.runSelfTest() }, enabled = !vm.selfTestRunning, modifier = Modifier.fillMaxWidth()) {
                Icon(Symbols.Refresh, null, Modifier.size(18.dp))
                Spacer(Modifier.width(8.dp))
                Text(if (vm.selfTestRunning) "Ejecutando" else "Ejecutar de nuevo")
            }
            Spacer(Modifier.height(12.dp))
        }
    }
}

private fun sci(v: Float) = String.format(Locale.US, "%.1e", v)

@Composable
private fun RowScope.HeaderCell(text: String, weight: Float, align: TextAlign = TextAlign.End) {
    Text(
        text, Modifier.weight(weight), style = MaterialTheme.typography.labelMedium,
        color = MaterialTheme.colorScheme.onSurfaceVariant, textAlign = align,
    )
}

@Composable
private fun RowScope.MonoCell(text: String, weight: Float, color: Color) {
    Text(
        text, Modifier.weight(weight), style = MaterialTheme.typography.bodySmall, fontFamily = FontFamily.Monospace,
        color = color, textAlign = TextAlign.End,
    )
}

// ---------------------------------------------------------------- About

@Composable
fun AboutScreen() {
    Column(Modifier.fillMaxSize()) {
        ScreenHeader("Acerca de", "Modelos, reglas de decisión y licencias")
        Column(
            Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(horizontal = 16.dp),
            verticalArrangement = Arrangement.spacedBy(20.dp),
        ) {
            Text(
                "Detecta vehículos en la cámara o en una foto y clasifica su tipo y categoría. Todo se ejecuta sin conexión " +
                    "en el dispositivo: el detector con MediaPipe y el clasificador con ONNX Runtime.",
                style = MaterialTheme.typography.bodyLarge,
            )

            Section("Cómo decide") {
                Step(1, "Detección", "${VehicleDetector.TITLE} (COCO) encuentra cada vehículo y propone un tipo general: auto, camión, bus, moto o bicicleta.")
                Step(2, "Recorte", "Cada recuadro se recorta con ${(Hierarchy.CROP_MARGIN * 100).roundToInt()} % de margen y se redimensiona a 224 × 224 con suavizado.")
                Step(
                    3, "Refinamiento",
                    "Para un camión, el clasificador MIO-TCD solo elige entre Camioneta pickup, Van, Camión y Tráiler, con una " +
                        "corrección de prior ajustada en fotos reales (las cámaras de MIO-TCD ven pocas camionetas de cerca).",
                )
                Step(
                    4, "Respaldo",
                    "Con EfficientNet-B0, los autos detectados se informan como Auto: en fotos reales el clasificador confundía " +
                        "autos con vans. Bus, moto y bicicleta también los decide el detector.",
                )
                Step(
                    5, "Exactitud en fotos reales",
                    "En 144 fotos a nivel de calle no usadas para ajustar: 85 % de exactitud de clase y 43 de 45 autos correctos " +
                        "(antes, con la foto completa: 33 % y 3 de 45).",
                    last = true,
                )
            }

            Section("Clases y categorías") {
                VehicleLabels.classNames.dropLast(1).forEachIndexed { i, name ->
                    val cat = VehicleLabels.classToCategory[i]
                    ListRow(divider = i < 7) {
                        Box(Modifier.size(10.dp).clip(RoundedCornerShape(3.dp)).background(AppColors.category(cat)))
                        Spacer(Modifier.width(12.dp))
                        Text(name, Modifier.weight(1f), style = MaterialTheme.typography.bodyMedium)
                        CategoryTag(cat)
                    }
                }
            }

            Section("Clasificadores (test MIO-TCD, 73 033 imágenes)") {
                ModelOption.entries.forEachIndexed { i, m ->
                    ListRow(divider = i < ModelOption.entries.size - 1) {
                        Column(Modifier.weight(1f)) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Text(m.title, style = MaterialTheme.typography.titleSmall)
                                if (m == ModelOption.DEFAULT) {
                                    Spacer(Modifier.width(8.dp))
                                    Text(
                                        "Predeterminado", style = MaterialTheme.typography.labelSmall,
                                        color = MaterialTheme.colorScheme.onPrimaryContainer,
                                        modifier = Modifier.clip(RoundedCornerShape(6.dp)).background(MaterialTheme.colorScheme.primaryContainer)
                                            .padding(horizontal = 6.dp, vertical = 2.dp),
                                    )
                                }
                            }
                            Text(
                                String.format(
                                    Locale.US, "F1 clases %.3f · F1 categorías %.3f · exactitud %.3f · %.1f MB",
                                    m.f1Classes, m.f1Categories, m.accuracy, m.sizeMb,
                                ),
                                style = MaterialTheme.typography.bodySmall.merge(TabularNums), color = MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                    }
                }
            }

            Section("Licencias de terceros") {
                License("EfficientDet-Lite0 (MediaPipe Object Detector)", "Apache License 2.0 · Google", true)
                License("MediaPipe Tasks Vision", "Apache License 2.0 · Google", true)
                License("ONNX Runtime", "MIT License · Microsoft", true)
                License("Material Symbols, Jetpack Compose, CameraX", "Apache License 2.0 · Google", true)
                License("Conjunto de datos MIO-TCD", "Uso académico, según sus términos", false)
            }

            Text(
                "Proyecto de Aprendizaje Profundo · Universidad Nacional del Altiplano (UNAP) · Ingeniería de Sistemas. " +
                    "Detalle de licencias en THIRD_PARTY_NOTICES.md.",
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            Spacer(Modifier.height(12.dp))
        }
    }
}

@Composable
private fun Section(title: String, content: @Composable ColumnScope.() -> Unit) {
    Column {
        Text(title, style = MaterialTheme.typography.titleSmall, color = MaterialTheme.colorScheme.primary, modifier = Modifier.padding(start = 4.dp, bottom = 8.dp))
        Surface(
            shape = RoundedCornerShape(14.dp), color = MaterialTheme.colorScheme.surface,
            border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant), modifier = Modifier.fillMaxWidth(),
        ) {
            Column(Modifier.padding(horizontal = 14.dp, vertical = 4.dp), content = content)
        }
    }
}

@Composable
private fun ListRow(divider: Boolean, content: @Composable RowScope.() -> Unit) {
    Row(Modifier.fillMaxWidth().padding(vertical = 10.dp), verticalAlignment = Alignment.CenterVertically, content = content)
    if (divider) HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
}

@Composable
private fun Step(n: Int, title: String, body: String, last: Boolean = false) {
    ListRow(divider = !last) {
        Box(
            Modifier.align(Alignment.Top).size(26.dp).clip(CircleShape).background(MaterialTheme.colorScheme.primaryContainer),
            contentAlignment = Alignment.Center,
        ) {
            Text("$n", style = MaterialTheme.typography.labelLarge, color = MaterialTheme.colorScheme.onPrimaryContainer, fontWeight = FontWeight.SemiBold)
        }
        Spacer(Modifier.width(12.dp))
        Column(Modifier.weight(1f)) {
            Text(title, style = MaterialTheme.typography.titleSmall)
            Text(body, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@Composable
private fun License(name: String, license: String, divider: Boolean) {
    ListRow(divider) {
        Column(Modifier.weight(1f)) {
            Text(name, style = MaterialTheme.typography.bodyMedium)
            Text(license, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

package pe.edu.unap.vehiculos.ui

import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.animation.core.tween
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import pe.edu.unap.vehiculos.domain.DecisionSource
import pe.edu.unap.vehiculos.domain.Hierarchy
import pe.edu.unap.vehiculos.domain.VehicleLabels
import pe.edu.unap.vehiculos.domain.VehicleResult
import pe.edu.unap.vehiculos.domain.Verdict
import pe.edu.unap.vehiculos.ml.ModelOption
import java.util.Locale

fun pct(p: Float): String = String.format(Locale.US, "%.0f %%", p * 100f)
fun pct1(p: Float): String = String.format(Locale.US, "%.1f %%", p * 100f)
fun ms(v: Double): String = String.format(Locale.US, "%.0f ms", v)

/** Tabular figures so confidences and timings do not jump while they update. */
val TabularNums = TextStyle(fontFeatureSettings = "tnum")

fun verdictCategory(v: Verdict): Int = when (v) {
    Verdict.NoVehicle -> VehicleLabels.BACKGROUND_CATEGORY
    is Verdict.Full -> v.categoryIndex
    is Verdict.CategoryOnly -> v.categoryIndex
}

/** Main label: the class, or the category when only the category is reliable. */
fun verdictTitle(v: Verdict): String = when (v) {
    Verdict.NoVehicle -> "Sin vehículo"
    is Verdict.Full -> VehicleLabels.classNames[v.typeIndex]
    is Verdict.CategoryOnly -> VehicleLabels.categoryNames[v.categoryIndex]
}

fun verdictConfidence(v: Verdict): Float = when (v) {
    Verdict.NoVehicle -> 0f
    is Verdict.Full -> v.typeConfidence
    is Verdict.CategoryOnly -> v.categoryConfidence
}

fun categoryShort(index: Int): String = listOf("Menor", "Liviano", "Pesado", "Fondo")[index]

fun sourceLabel(s: DecisionSource): String = when (s) {
    DecisionSource.CLASSIFIER -> "Tipo refinado por el clasificador"
    DecisionSource.DETECTOR -> "Tipo dado por el detector"
    DecisionSource.DETECTOR_FALLBACK -> "Clasificador poco seguro: se usa el tipo del detector"
    DecisionSource.CATEGORY_FALLBACK -> "Clasificador poco seguro: solo se informa la categoría"
}

/** Large screen title with optional trailing content, drawn on the background (no colored bar). */
@Composable
fun ScreenHeader(title: String, subtitle: String, modifier: Modifier = Modifier, trailing: @Composable () -> Unit = {}) {
    Column(modifier.fillMaxWidth().statusBarsPadding().padding(start = 20.dp, end = 16.dp, top = 12.dp, bottom = 10.dp)) {
        Row(Modifier.fillMaxWidth().heightIn(min = 40.dp), verticalAlignment = Alignment.CenterVertically) {
            Text(title, style = MaterialTheme.typography.headlineSmall, color = MaterialTheme.colorScheme.onBackground, modifier = Modifier.weight(1f))
            trailing()
        }
        Text(subtitle, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

/** Compact model switcher: a pill that opens a menu. [onDark] adapts it to the camera chrome. */
@Composable
fun ModelMenu(selected: ModelOption, onSelect: (ModelOption) -> Unit, onDark: Boolean = false) {
    var open by remember { mutableStateOf(false) }
    val fg = if (onDark) Color.White else MaterialTheme.colorScheme.onSurface
    val bg = if (onDark) AppColors.NightPanel else MaterialTheme.colorScheme.surface
    val border = if (onDark) Color(0x33FFFFFF) else MaterialTheme.colorScheme.outlineVariant
    Box {
        Row(
            Modifier.clip(CircleShape).background(bg).border(1.dp, border, CircleShape)
                .clickable { open = true }.padding(start = 12.dp, end = 8.dp, top = 8.dp, bottom = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Icon(Symbols.Memory, null, Modifier.size(18.dp), tint = if (onDark) AppColors.NightMuted else MaterialTheme.colorScheme.primary)
            Spacer(Modifier.width(6.dp))
            Text(selected.title, style = MaterialTheme.typography.labelLarge, color = fg)
            Icon(Symbols.ExpandMore, "Cambiar modelo", Modifier.size(20.dp), tint = fg)
        }
        DropdownMenu(expanded = open, onDismissRequest = { open = false }, shape = RoundedCornerShape(12.dp)) {
            Text(
                "Clasificador", style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant, modifier = Modifier.padding(horizontal = 16.dp, vertical = 6.dp),
            )
            ModelOption.entries.forEach { option ->
                DropdownMenuItem(
                    text = {
                        Column {
                            Text(option.title, style = MaterialTheme.typography.titleSmall)
                            Text(option.subtitle, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                        }
                    },
                    trailingIcon = {
                        if (option == selected) Icon(Symbols.Check, "Seleccionado", tint = MaterialTheme.colorScheme.primary)
                    },
                    onClick = { open = false; onSelect(option) },
                )
            }
        }
    }
}

@Composable
fun CategoryTag(categoryIndex: Int, modifier: Modifier = Modifier) {
    Box(
        modifier.clip(RoundedCornerShape(6.dp)).background(AppColors.categorySoft(categoryIndex))
            .padding(horizontal = 8.dp, vertical = 3.dp),
    ) {
        Text(
            VehicleLabels.categoryNames[categoryIndex], style = MaterialTheme.typography.labelMedium,
            color = AppColors.categoryDeep(categoryIndex),
        )
    }
}

/** Shown instead of the category tag when only the category is reported. */
@Composable
fun UncertainTag() {
    Box(Modifier.clip(RoundedCornerShape(6.dp)).background(MaterialTheme.colorScheme.surfaceVariant).padding(horizontal = 8.dp, vertical = 3.dp)) {
        Text("Tipo no confirmado", style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant)
    }
}

/** Detail after the class name in compact labels: the category, unless the title already is the category. */
fun verdictDetail(v: Verdict): String =
    if (v is Verdict.CategoryOnly) pct(verdictConfidence(v)) else "${categoryShort(verdictCategory(v))} · ${pct(verdictConfidence(v))}"

/** Number badge shared by the photo boxes and their cards. */
@Composable
fun IndexBadge(number: Int, color: Color, size: Int = 28) {
    Box(Modifier.size(size.dp).clip(RoundedCornerShape(8.dp)).background(color), contentAlignment = Alignment.Center) {
        Text("$number", style = MaterialTheme.typography.labelLarge.merge(TabularNums), color = AppColors.Night, fontWeight = FontWeight.Bold)
    }
}

@Composable
fun ProbBar(label: String, p: Float, color: Color, highlight: Boolean) {
    val fill by animateFloatAsState(p.coerceIn(0f, 1f), tween(220), label = "bar")
    Row(Modifier.fillMaxWidth().padding(vertical = 3.dp), verticalAlignment = Alignment.CenterVertically) {
        Text(
            label, Modifier.width(128.dp), style = MaterialTheme.typography.bodySmall,
            fontWeight = if (highlight) FontWeight.SemiBold else FontWeight.Normal,
            color = if (highlight) MaterialTheme.colorScheme.onSurface else MaterialTheme.colorScheme.onSurfaceVariant,
            maxLines = 1, overflow = TextOverflow.Ellipsis,
        )
        Box(Modifier.weight(1f).height(8.dp).clip(CircleShape).background(MaterialTheme.colorScheme.surfaceVariant)) {
            Box(Modifier.fillMaxWidth(fill).height(8.dp).clip(CircleShape).background(if (highlight) color else color.copy(alpha = 0.35f)))
        }
        Text(
            pct1(p), Modifier.width(56.dp), style = MaterialTheme.typography.bodySmall.merge(TabularNums),
            fontWeight = if (highlight) FontWeight.SemiBold else FontWeight.Normal, textAlign = TextAlign.End,
        )
    }
}

@Composable
fun MetricPill(icon: ImageVector, text: String, onDark: Boolean = false) {
    Row(
        Modifier.clip(CircleShape)
            .background(if (onDark) Color(0x1FFFFFFF) else MaterialTheme.colorScheme.surfaceVariant)
            .padding(horizontal = 10.dp, vertical = 5.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Icon(icon, null, Modifier.size(14.dp), tint = if (onDark) AppColors.NightMuted else MaterialTheme.colorScheme.onSurfaceVariant)
        Spacer(Modifier.width(5.dp))
        Text(
            text, style = MaterialTheme.typography.labelMedium.merge(TabularNums),
            color = if (onDark) Color.White else MaterialTheme.colorScheme.onSurfaceVariant,
            maxLines = 1, softWrap = false,
        )
    }
}

/** Empty, error and first-run states: an icon, a title and one sentence that teaches the next step. */
@Composable
fun StateMessage(
    icon: ImageVector,
    title: String,
    body: String,
    modifier: Modifier = Modifier,
    tint: Color = MaterialTheme.colorScheme.primary,
    container: Color = MaterialTheme.colorScheme.primaryContainer,
    action: (@Composable () -> Unit)? = null,
) {
    Column(modifier.fillMaxWidth().padding(horizontal = 24.dp, vertical = 28.dp), horizontalAlignment = Alignment.CenterHorizontally) {
        Box(Modifier.size(56.dp).clip(RoundedCornerShape(16.dp)).background(container), contentAlignment = Alignment.Center) {
            Icon(icon, null, Modifier.size(28.dp), tint = tint)
        }
        Spacer(Modifier.height(14.dp))
        Text(title, style = MaterialTheme.typography.titleMedium, textAlign = TextAlign.Center)
        Spacer(Modifier.height(4.dp))
        Text(
            body, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
            textAlign = TextAlign.Center, modifier = Modifier.widthIn(max = 320.dp),
        )
        if (action != null) {
            Spacer(Modifier.height(16.dp))
            action()
        }
    }
}

/** One detected vehicle in the photo result list. */
@Composable
fun VehicleCard(number: Int, v: VehicleResult, model: ModelOption, modifier: Modifier = Modifier) {
    val cat = verdictCategory(v.verdict)
    Surface(
        modifier.fillMaxWidth(), shape = RoundedCornerShape(14.dp), color = MaterialTheme.colorScheme.surface,
        border = androidx.compose.foundation.BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
    ) {
        Column(Modifier.padding(14.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                IndexBadge(number, AppColors.category(cat))
                Spacer(Modifier.width(12.dp))
                Column(Modifier.weight(1f)) {
                    Text(verdictTitle(v.verdict), style = MaterialTheme.typography.titleMedium)
                    Spacer(Modifier.height(2.dp))
                    if (v.verdict is Verdict.CategoryOnly) UncertainTag() else CategoryTag(cat)
                }
                Column(horizontalAlignment = Alignment.End) {
                    Text(pct(verdictConfidence(v.verdict)), style = MaterialTheme.typography.titleLarge.merge(TabularNums))
                    Text("confianza", style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
            Spacer(Modifier.height(10.dp))
            Text(
                "${sourceLabel(v.source)} · detector: ${cocoName(v.coco.label)} ${pct(v.detectorScore)}",
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
            val probs = v.probsClase
            if (probs != null) {
                val group = Hierarchy.groups.getValue(v.coco)
                val q = Hierarchy.renormalize(probs, group, model.params.weights[v.coco])
                val top = pe.edu.unap.vehiculos.domain.Stats.argmax(q)
                Spacer(Modifier.height(8.dp))
                group.forEachIndexed { i, c ->
                    ProbBar(
                        VehicleLabels.classNames[c], q[i],
                        AppColors.categoryDeep(VehicleLabels.classToCategory[c]), i == top,
                    )
                }
            }
        }
    }
}

fun cocoName(label: String): String = when (label) {
    "car" -> "auto"
    "truck" -> "camión"
    "bus" -> "bus"
    "motorcycle" -> "moto"
    "bicycle" -> "bicicleta"
    else -> label
}

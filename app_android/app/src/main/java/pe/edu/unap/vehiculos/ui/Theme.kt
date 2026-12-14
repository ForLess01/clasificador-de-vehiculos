package pe.edu.unap.vehiculos.ui

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Shapes
import androidx.compose.material3.Typography
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/**
 * Color system built on the UNAP accent RGB(0, 70, 127). Restrained strategy: neutrals tinted toward the
 * brand hue, the accent only for primary actions, selection and state. Category colors are data colors
 * (boxes, chips) and come in two tones: a vivid one for the camera overlay and a deep one for text on
 * light surfaces (all text pairs >= 4.5:1).
 */
object AppColors {
    val Unap = Color(0xFF00467F)
    val UnapDeep = Color(0xFF002B50)
    val UnapContainer = Color(0xFFD9E6F5)
    val OnUnapContainer = Color(0xFF00284A)

    val Background = Color(0xFFF5F7FA)
    val Surface = Color(0xFFFFFFFF)
    val SurfaceLow = Color(0xFFEEF2F7)
    val SurfaceHigh = Color(0xFFE4EAF2)
    val Outline = Color(0xFFC3CDD9)
    val OutlineSoft = Color(0xFFDDE4EC)
    val Ink = Color(0xFF0E1A27)
    val Muted = Color(0xFF475668)

    /** Camera chrome: solid dark panels, not glass. */
    val Night = Color(0xFF0B1520)
    val NightPanel = Color(0xF0101C29)
    val NightMuted = Color(0xFFA9B6C4)

    val Pass = Color(0xFF146C3A)
    val PassContainer = Color(0xFFDDF2E4)
    val Fail = Color(0xFFB3261E)
    val FailContainer = Color(0xFFFBE3E1)

    // Category data colors: menor, liviano, pesado, fondo.
    private val vivid = listOf(Color(0xFF2BC48A), Color(0xFF4C9BFF), Color(0xFFFFA62B), Color(0xFF9AA8B6))
    private val deep = listOf(Color(0xFF0B6B47), Color(0xFF1858B8), Color(0xFF9A4A00), Color(0xFF4F5D6B))
    private val soft = listOf(Color(0xFFDCF3E9), Color(0xFFDDEAFE), Color(0xFFFDEBD3), Color(0xFFE7ECF1))

    /** Vivid tone, for boxes over the camera and photos. */
    fun category(index: Int): Color = vivid[index]

    /** Deep tone, for text and bars on light surfaces. */
    fun categoryDeep(index: Int): Color = deep[index]

    fun categorySoft(index: Int): Color = soft[index]
}

private val scheme = lightColorScheme(
    primary = AppColors.Unap,
    onPrimary = Color.White,
    primaryContainer = AppColors.UnapContainer,
    onPrimaryContainer = AppColors.OnUnapContainer,
    secondary = Color(0xFF3E5C7A),
    onSecondary = Color.White,
    secondaryContainer = AppColors.UnapContainer,
    onSecondaryContainer = AppColors.OnUnapContainer,
    background = AppColors.Background,
    onBackground = AppColors.Ink,
    surface = AppColors.Surface,
    onSurface = AppColors.Ink,
    surfaceVariant = AppColors.SurfaceLow,
    onSurfaceVariant = AppColors.Muted,
    surfaceContainerLowest = AppColors.Surface,
    surfaceContainerLow = AppColors.Background,
    surfaceContainer = AppColors.SurfaceLow,
    surfaceContainerHigh = AppColors.SurfaceHigh,
    outline = AppColors.Outline,
    outlineVariant = AppColors.OutlineSoft,
    error = AppColors.Fail,
    errorContainer = AppColors.FailContainer,
)

/** One family (system sans) in several weights; tight 1.125-1.2 scale for a product UI. */
private val typography = Typography(
    headlineMedium = TextStyle(fontSize = 26.sp, lineHeight = 32.sp, fontWeight = FontWeight.SemiBold, letterSpacing = (-0.2).sp),
    headlineSmall = TextStyle(fontSize = 22.sp, lineHeight = 28.sp, fontWeight = FontWeight.SemiBold, letterSpacing = (-0.1).sp),
    titleLarge = TextStyle(fontSize = 19.sp, lineHeight = 26.sp, fontWeight = FontWeight.SemiBold),
    titleMedium = TextStyle(fontSize = 16.sp, lineHeight = 22.sp, fontWeight = FontWeight.SemiBold),
    titleSmall = TextStyle(fontSize = 14.sp, lineHeight = 20.sp, fontWeight = FontWeight.SemiBold),
    bodyLarge = TextStyle(fontSize = 16.sp, lineHeight = 24.sp),
    bodyMedium = TextStyle(fontSize = 14.sp, lineHeight = 21.sp),
    bodySmall = TextStyle(fontSize = 12.5.sp, lineHeight = 18.sp),
    labelLarge = TextStyle(fontSize = 14.sp, lineHeight = 20.sp, fontWeight = FontWeight.Medium),
    labelMedium = TextStyle(fontSize = 12.sp, lineHeight = 16.sp, fontWeight = FontWeight.Medium),
    labelSmall = TextStyle(fontSize = 11.sp, lineHeight = 14.sp, fontWeight = FontWeight.Medium),
)

private val shapes = Shapes(
    extraSmall = RoundedCornerShape(6.dp),
    small = RoundedCornerShape(8.dp),
    medium = RoundedCornerShape(12.dp),
    large = RoundedCornerShape(16.dp),
    extraLarge = RoundedCornerShape(20.dp),
)

@Composable
fun VehiculosTheme(content: @Composable () -> Unit) {
    MaterialTheme(colorScheme = scheme, typography = typography, shapes = shapes, content = content)
}

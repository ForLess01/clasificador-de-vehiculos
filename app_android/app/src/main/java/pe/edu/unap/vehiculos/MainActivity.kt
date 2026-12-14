package pe.edu.unap.vehiculos

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.compose.animation.AnimatedContent
import androidx.compose.animation.core.tween
import androidx.compose.animation.fadeIn
import androidx.compose.animation.fadeOut
import androidx.compose.animation.togetherWith
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.MutableState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.unit.dp
import androidx.compose.runtime.SideEffect
import androidx.core.view.WindowCompat
import pe.edu.unap.vehiculos.ui.AboutScreen
import pe.edu.unap.vehiculos.ui.AppColors
import pe.edu.unap.vehiculos.ui.AppViewModel
import pe.edu.unap.vehiculos.ui.CameraScreen
import pe.edu.unap.vehiculos.ui.PhotoScreen
import pe.edu.unap.vehiculos.ui.SelfTestScreen
import pe.edu.unap.vehiculos.ui.Symbols
import pe.edu.unap.vehiculos.ui.VehiculosTheme

class MainActivity : ComponentActivity() {
    private val vm: AppViewModel by viewModels()
    private val requestedTab = mutableStateOf<Int?>(null)

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.auto(android.graphics.Color.TRANSPARENT, android.graphics.Color.TRANSPARENT),
        )
        handleIntent(intent)
        setContent { VehiculosTheme { App(vm, requestedTab) } }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        handleIntent(intent)
    }

    /** "Abrir con" / "Compartir" an image: analyze it in the Foto tab. Extra "tab" selects a tab (tests, screenshots). */
    private fun handleIntent(intent: Intent?) {
        val uri: Uri? = when (intent?.action) {
            Intent.ACTION_VIEW -> intent.data
            Intent.ACTION_SEND -> @Suppress("DEPRECATION") intent.getParcelableExtra(Intent.EXTRA_STREAM)
            else -> null
        }
        if (uri != null) {
            vm.loadPhoto(uri)
            requestedTab.value = 1
        }
        intent?.getIntExtra("tab", -1)?.takeIf { it in 0..3 }?.let { requestedTab.value = it }
    }
}

private class Destination(val label: String, val selected: ImageVector, val unselected: ImageVector)

private val destinations = listOf(
    Destination("En vivo", Symbols.VideocamFilled, Symbols.Videocam),
    Destination("Foto", Symbols.PhotoLibraryFilled, Symbols.PhotoLibrary),
    Destination("Verificación", Symbols.FactCheckFilled, Symbols.FactCheck),
    Destination("Acerca de", Symbols.InfoFilled, Symbols.Info),
)

@Composable
private fun App(vm: AppViewModel, requestedTab: MutableState<Int?>) {
    var tab by rememberSaveable { mutableIntStateOf(0) }
    requestedTab.value?.let { tab = it; requestedTab.value = null }
    val view = LocalView.current
    SideEffect {
        // Light status-bar icons over the camera, dark icons over the light screens.
        val window = (view.context as android.app.Activity).window
        WindowCompat.getInsetsController(window, view).isAppearanceLightStatusBars = tab != 0
    }

    Scaffold(
        containerColor = MaterialTheme.colorScheme.background,
        contentWindowInsets = WindowInsets(0),
        bottomBar = {
            HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
            NavigationBar(containerColor = MaterialTheme.colorScheme.surface, tonalElevation = 0.dp) {
                destinations.forEachIndexed { i, d ->
                    NavigationBarItem(
                        selected = tab == i,
                        onClick = { tab = i },
                        icon = { Icon(if (tab == i) d.selected else d.unselected, contentDescription = null) },
                        label = { Text(d.label, style = MaterialTheme.typography.labelMedium) },
                        colors = NavigationBarItemDefaults.colors(
                            selectedIconColor = MaterialTheme.colorScheme.onPrimaryContainer,
                            selectedTextColor = MaterialTheme.colorScheme.primary,
                            indicatorColor = MaterialTheme.colorScheme.primaryContainer,
                            unselectedIconColor = AppColors.Muted,
                            unselectedTextColor = AppColors.Muted,
                        ),
                    )
                }
            }
        },
    ) { padding ->
        AnimatedContent(
            targetState = tab,
            transitionSpec = { fadeIn(tween(200)) togetherWith fadeOut(tween(120)) },
            modifier = Modifier.fillMaxSize().padding(padding),
            label = "tab",
        ) { t ->
            Box(Modifier.fillMaxSize()) {
                when (t) {
                    0 -> CameraScreen(vm)
                    1 -> PhotoScreen(vm)
                    2 -> SelfTestScreen(vm)
                    else -> AboutScreen()
                }
            }
        }
    }
}

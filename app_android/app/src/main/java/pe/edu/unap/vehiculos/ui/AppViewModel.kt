package pe.edu.unap.vehiculos.ui

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import pe.edu.unap.vehiculos.ml.ImageLoader
import pe.edu.unap.vehiculos.ml.ModelOption
import pe.edu.unap.vehiculos.ml.SceneAnalysis
import pe.edu.unap.vehiculos.ml.SelfTest
import pe.edu.unap.vehiculos.ml.SelfTestReport
import pe.edu.unap.vehiculos.ml.VehicleClassifier
import pe.edu.unap.vehiculos.ml.VehicleDetector
import pe.edu.unap.vehiculos.ml.VehiclePipeline

class AppViewModel(app: Application) : AndroidViewModel(app) {

    var model by mutableStateOf(ModelOption.DEFAULT)
        private set

    private val classifiers = mutableMapOf<ModelOption, VehicleClassifier>()
    private var detectorInstance: VehicleDetector? = null

    @Synchronized
    fun classifier(option: ModelOption = model): VehicleClassifier =
        classifiers.getOrPut(option) { VehicleClassifier.load(getApplication(), option) }

    @Synchronized
    fun detector(): VehicleDetector = detectorInstance ?: VehicleDetector.load(getApplication()).also { detectorInstance = it }

    // ---- Photo screen ----
    var photo by mutableStateOf<Bitmap?>(null)
        private set
    var photoScene by mutableStateOf<SceneAnalysis?>(null)
        private set
    var photoError by mutableStateOf<String?>(null)
        private set
    var busy by mutableStateOf(false)
        private set

    // ---- Self-test ----
    var selfTest by mutableStateOf<SelfTestReport?>(null)
        private set
    var selfTestRunning by mutableStateOf(false)
        private set
    var selfTestError by mutableStateOf<String?>(null)
        private set

    fun selectModel(option: ModelOption) {
        if (option == model) return
        model = option
        if (photo != null) analyzePhoto()
        if (selfTest != null) runSelfTest()
    }

    fun loadPhoto(uri: Uri) {
        viewModelScope.launch {
            busy = true
            photoError = null
            try {
                photo = withContext(Dispatchers.IO) { ImageLoader.fromUri(getApplication(), uri) }
                photoScene = null
                analyzePhoto()
            } catch (e: Exception) {
                photoError = "No se pudo abrir la imagen. Prueba con otra foto en formato JPEG o PNG."
                busy = false
            }
        }
    }

    fun clearPhoto() {
        photo = null
        photoScene = null
        photoError = null
    }

    private fun analyzePhoto() {
        val bmp = photo ?: return
        val option = model
        viewModelScope.launch {
            busy = true
            try {
                val scene = withContext(Dispatchers.Default) { VehiclePipeline.analyze(bmp, detector(), classifier(option)) }
                if (option == model && bmp === photo) photoScene = scene
            } catch (e: Exception) {
                photoError = "El análisis falló: ${e.message ?: e.javaClass.simpleName}"
            } finally {
                busy = false
            }
        }
    }

    fun runSelfTest() {
        val option = model
        viewModelScope.launch {
            selfTestRunning = true
            selfTestError = null
            try {
                val report = withContext(Dispatchers.Default) { SelfTest.run(getApplication(), classifier(option)) }
                if (option == model) selfTest = report
            } catch (e: Exception) {
                selfTestError = "No se pudo ejecutar la verificación: ${e.message ?: e.javaClass.simpleName}"
            } finally {
                selfTestRunning = false
            }
        }
    }

    override fun onCleared() {
        synchronized(this) {
            classifiers.values.forEach { it.close() }
            classifiers.clear()
            detectorInstance?.close()
            detectorInstance = null
        }
    }
}

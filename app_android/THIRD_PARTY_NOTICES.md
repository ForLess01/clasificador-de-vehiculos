# Third-party notices

The app bundles or links the following third-party components.

| Component | Where | License | Source |
|---|---|---|---|
| EfficientDet-Lite0 object detector (COCO, float32, MediaPipe Object Detector model) | `app/src/main/assets/models/efficientdet_lite0.tflite` (unmodified) | Apache License 2.0 | https://ai.google.dev/edge/mediapipe/solutions/vision/object_detector (download: `storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/float32/latest/efficientdet_lite0.tflite`) |
| MediaPipe Tasks Vision (`com.google.mediapipe:tasks-vision:1.3.0`) | library | Apache License 2.0 | https://github.com/google-ai-edge/mediapipe |
| ONNX Runtime Android (`com.microsoft.onnxruntime:onnxruntime-android:1.32.0`) | library | MIT License | https://github.com/microsoft/onnxruntime |
| Material Symbols Rounded (path data in `ui/Symbols.kt`) | source | Apache License 2.0 | https://github.com/google/material-design-icons |
| Jetpack Compose, Material 3, CameraX, AndroidX | libraries | Apache License 2.0 | https://developer.android.com/jetpack/androidx |

The vehicle classifiers (`vehiculos_efficientnetb0.onnx`, `vehiculos_mobilenetv3.onnx`) were trained by this project on the
MIO-TCD dataset (classification challenge), used for academic purposes under its terms.

## Test asset

`app/src/androidTest/assets/real/taxis_ica.jpg` (instrumented tests only, not shipped in the app):
"Taxis a la Plaza de Armas d'Ica" by Pitxiquin, CC BY-SA 4.0,
https://commons.wikimedia.org/wiki/File:Taxis_a_la_Plaza_de_Armas_d%27Ica.jpg (unmodified).

## Apache License 2.0

The full text is available at https://www.apache.org/licenses/LICENSE-2.0. Components above licensed under it are
distributed on an "AS IS" basis, without warranties or conditions of any kind.

## MIT License (ONNX Runtime)

Copyright (c) Microsoft Corporation. Permission is hereby granted, free of charge, to any person obtaining a copy of this
software and associated documentation files, to deal in the software without restriction, subject to the conditions of the
MIT License: https://github.com/microsoft/onnxruntime/blob/main/LICENSE.

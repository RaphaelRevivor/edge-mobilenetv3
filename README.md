# edge-mobilenetv3

Edge-ready MobileNetV3 demos for iOS (Core ML) and Raspberry Pi 5 (TensorFlow Lite). Both apps run real‑time image classification on device and display a simple overlay with the top label and FPS.

## Features
- Real‑time classification on device (no network)
- MobileNetV3‑Large model baked in (iOS) / `.tflite` (Pi)
- Overlay shows: `<label> <prob%> | <FPS>`
- iOS: live preview + shutter to capture and “Retake” to resume
- Labels mapping via `labels.txt` (handles ImageNet 1000 vs 1001 entries)

## Repository Structure
- `iphone/mobilenetv3/` — SwiftUI app using Core ML + Vision
  - `ContentView.swift` — UI with preview, overlay, capture/retake
  - `CameraSession.swift` — AVCaptureSession setup + permissions
  - `Classifier.swift` — Vision request + label/FPS logic
  - `MobileNet_v3_Large.mlpackage/` — Core ML model assets
  - `Info.plist` — includes `NSCameraUsageDescription`
- `raspberry-pi/` — Raspberry Pi demo using Picamera2 + TFLite
  - `run_camera.py` — simple live camera classifier (Picamera2 only)
  - `models/MobileNet-v3-Large.tflite` — TFLite model (example path)
  - `labels.txt` — label file (e.g., ImageNet)

## iOS App
Requirements
- Xcode 15+ and iOS device (camera required; Simulator won’t work)
- The auto‑generated Core ML class in the project (e.g., `MobileNet_v3_Large`)

Run
1. Open the Xcode project in `iphone/mobilenetv3/`.
2. Select a physical device target and run.
3. Grant camera permission when prompted.

Usage
- Live overlay: `TopLabel | 30.0 FPS` at the bottom.
- Tap the shutter button to capture a still; the captured image and its result are shown with a “Retake” button to return to live view.

Labels (iOS)
- Place a `labels.txt` in the app bundle if you want human‑readable names.
- Ensure Target Membership is enabled for the file in Xcode.
- The app handles 1000 vs 1001 label lists (ImageNet often has a background at index 0).

## Raspberry Pi App
Requirements
- Raspberry Pi OS (Bullseye/Bookworm) with the libcamera stack enabled
- Camera Module 3 (IMX708) recommended

Install dependencies
```
sudo apt update
sudo apt install -y python3-picamera2 python3-opencv python3-tflite-runtime
```

Virtualenv note
- If you use a venv, ensure it can see system packages (apt installs):
  - Create with system packages: `python3 -m venv --system-site-packages .venv && source .venv/bin/activate`
  - Or set `include-system-site-packages = true` in `pyvenv.cfg` and reactivate.

Run
```
cd raspberry-pi
python3 run_camera.py --model models/MobileNet-v3-Large.tflite --labels labels.txt --size 1280x720
```
- Window shows the live camera with bottom overlay: `<label> <prob%> | <FPS>`
- Press `q` to quit.

How it works (Pi)
- Uses Picamera2 at 1280×720 RGB888 with continuous autofocus.
- Runs TFLite on each frame; applies softmax if the model outputs logits.
- Maps the top index to a label using `labels.txt` (with offset handling for 1000 vs 1001).

## Model Notes
- iOS: The Vision pipeline reads the Core ML model’s outputs. If the model produces logits (multi‑array) instead of classifier outputs, the app computes softmax + top‑1 and maps via `labels.txt`.
- Raspberry Pi: Expects a `.tflite` MobileNetV3 model with input `224×224×3` (float or quantized). The script automatically handles quantization params.

## License
MIT — see `LICENSE` for full text.

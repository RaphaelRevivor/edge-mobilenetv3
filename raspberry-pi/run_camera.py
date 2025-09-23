#!/usr/bin/env python3
import time
import argparse
from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np
import cv2
import tflite_runtime.interpreter as tflite


# ---------- Labels ----------
def load_labels(path: Path) -> Optional[List[str]]:
    if not path.exists():
        return None
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
    labels = [ln for ln in lines if ln and not ln.startswith("#")]
    return labels or None


def map_label(idx: int, labels: Optional[List[str]], logits_len: int) -> str:
    if not labels:
        return f"class-{idx}"
    n = len(labels)
    if n == logits_len:
        return labels[idx] if 0 <= idx < n else f"class-{idx}"
    if n == logits_len + 1:  # labels include background at 0
        mapped = idx + 1
        return labels[mapped] if 0 <= mapped < n else f"class-{idx}"
    if n + 1 == logits_len:  # model has background at 0
        mapped = max(0, idx - 1)
        return labels[mapped] if 0 <= mapped < n else f"class-{idx}"
    return f"class-{idx}"


# ---------- TFLite ----------
def make_interpreter(model_path: Path, threads: int = 2) -> tflite.Interpreter:
    return tflite.Interpreter(model_path.as_posix(), num_threads=threads)


def preprocess_rgb(frame_rgb: np.ndarray, size: Tuple[int, int], dtype, qparams) -> np.ndarray:
    h, w = size
    img = cv2.resize(frame_rgb, (w, h))
    if dtype == np.float32:
        x = img.astype(np.float32) / 255.0
    else:
        scale, zeropt = qparams
        if scale == 0:
            x = img.astype(dtype)
        else:
            x = np.clip(np.round(img.astype(np.float32) / (255.0 * scale) + zeropt),
                        np.iinfo(dtype).min, np.iinfo(dtype).max).astype(dtype)
    return np.expand_dims(x, axis=0)


def dequantize(pred: np.ndarray, qparams) -> np.ndarray:
    if pred.dtype == np.float32:
        return pred
    scale, zeropt = qparams
    if scale == 0:
        return pred.astype(np.float32)
    return (pred.astype(np.float32) - zeropt) * scale


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - float(np.max(z))
    e = np.exp(z)
    s = float(np.sum(e))
    return e / s if s > 0 else np.zeros_like(z)


def classify(interpreter: tflite.Interpreter, frame_rgb: np.ndarray) -> Tuple[int, float, np.ndarray]:
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    _, h, w, _ = inp["shape"]
    in_dtype = inp["dtype"]
    in_scale, in_zero = (0.0, 0)
    if "quantization" in inp:
        in_scale, in_zero = inp["quantization"]

    x = preprocess_rgb(frame_rgb, (h, w), in_dtype, (in_scale, in_zero))
    interpreter.set_tensor(inp['index'], x)
    interpreter.invoke()

    pred = interpreter.get_tensor(out['index'])[0]
    out_scale, out_zero = (0.0, 0)
    if "quantization" in out:
        out_scale, out_zero = out["quantization"]
    pred = dequantize(pred, (out_scale, out_zero))

    probs = pred
    if not (abs(float(np.sum(probs)) - 1.0) < 1e-3 and np.all(probs >= 0)):
        probs = softmax(probs)

    top_idx = int(np.argmax(probs))
    top_p = float(probs[top_idx])
    return top_idx, top_p, probs


# ---------- UI ----------
def draw_overlay(frame_bgr: np.ndarray, text: str, fps: float) -> np.ndarray:
    out = frame_bgr
    h, w = out.shape[:2]
    overlay = f"{text} | {fps:.1f} FPS"
    cv2.putText(out, overlay, (10, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, overlay, (10, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def main():
    # Picamera2-only simple app for IMX708
    parser = argparse.ArgumentParser(description="Simple MobileNetV3 camera demo (Picamera2)")
    parser.add_argument("--model", type=Path, default=Path("models/MobileNet-v3-Large.tflite"))
    parser.add_argument("--labels", type=Path, default=Path("labels.txt"))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--size", type=str, default="1280x720", help="Capture size WxH, default 1280x720")
    args = parser.parse_args()

    try:
        from picamera2 import Picamera2
        from libcamera import controls
    except Exception as e:
        raise SystemExit("Picamera2 not installed. Install with: sudo apt install -y python3-picamera2")

    # Load labels and model
    labels = load_labels(args.labels)
    interpreter = make_interpreter(args.model, args.threads)
    interpreter.allocate_tensors()

    # Setup camera
    if "x" in args.size:
        w_str, h_str = args.size.lower().split("x", 1)
        size = (int(w_str), int(h_str))
    else:
        size = (1280, 720)

    picam2 = Picamera2()
    config = picam2.create_video_configuration(main={"size": size, "format": "RGB888"})
    picam2.configure(config)
    try:
        picam2.set_controls({"AfMode": controls.AfModeEnum.Continuous})
    except Exception:
        pass
    picam2.start()

    cv2.namedWindow("MobileNetV3", cv2.WINDOW_NORMAL)
    last = time.time()
    fps = 0.0

    while True:
        frame_rgb = picam2.capture_array()  # RGB888

        # FPS
        now = time.time()
        dt = now - last
        last = now
        if dt > 0:
            fps = 1.0 / dt

        # Classify
        top_idx, top_p, probs = classify(interpreter, frame_rgb)
        label = map_label(top_idx, labels, len(probs))
        text = f"{label} {top_p*100:.0f}%"

        # Display
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        display = draw_overlay(frame_bgr, text, fps)
        cv2.imshow("MobileNetV3", display)
        if (cv2.waitKey(1) & 0xFF) == ord('q'):
            break

    picam2.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

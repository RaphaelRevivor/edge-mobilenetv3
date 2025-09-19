import numpy as np
import tflite_runtime.interpreter as tflite
from PIL import Image

interpreter = tflite.Interpreter("models/MobileNet-v3-Large.tflite")
interpreter.allocate_tensors()
inp = interpreter.get_input_details()[0]
out = interpreter.get_output_details()[0]


# Test on Raspberry Pi logo (or any local image)
# img = Image.open("Raspberry.png").convert("RGB").resize((224,224))
img = Image.open("apple.webp").convert("RGB").resize((224,224))
x = np.array(img, dtype=np.float32) / 255.0
x = np.expand_dims(x, axis=0)   # shape = (1, 224, 224, 3)
print("Expected input shape:", inp['shape'])

interpreter.set_tensor(inp['index'], x)
interpreter.invoke()
pred = interpreter.get_tensor(out['index'])[0]

print("Top-1 index:", np.argmax(pred), "  prob:", np.max(pred))

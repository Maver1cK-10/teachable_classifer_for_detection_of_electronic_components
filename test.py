from keras.models import load_model
from PIL import Image, ImageOps
import numpy as np

# Load the model
model = load_model("keras_model.h5", compile=False)

# Load the labels
class_names = open("labels.txt", "r").readlines()

# Load image
image = Image.open("sample.jpeg").convert("RGB")
image = image.resize((224, 224))  # Teachable Machine default
image_array = np.asarray(image)
normalized_image_array = (image_array.astype(np.float32) / 127.5) - 1
data = np.expand_dims(normalized_image_array, axis=0)

# Predict
prediction = model.predict(data)
index = np.argmax(prediction)
class_name = class_names[index].strip()
confidence = prediction[0][index]

print(f"Prediction: {class_name} ({confidence * 100:.2f}%)")

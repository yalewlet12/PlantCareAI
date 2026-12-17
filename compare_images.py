
import tensorflow as tf
import numpy as np
from PIL import Image
import os

MODEL_PATH = "model/PlantDisease_Classification.keras"

CLASS_NAMES = [
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot"
]

model = tf.keras.models.load_model(MODEL_PATH)

image_path = input("Enter the full image path: ").strip().strip('"')

if not os.path.isfile(image_path):
    print("Image not found!")
    raise SystemExit

# Method 1: Load original image directly
original = tf.keras.utils.load_img(
    image_path,
    target_size=(224, 224),
    color_mode="rgb"
)

original_array = tf.keras.utils.img_to_array(original)
original_array = np.expand_dims(original_array, axis=0)

# Method 2: Reproduce Flask's PIL conversion to PNG
converted_path = "uploads/comparison_test.png"
os.makedirs("uploads", exist_ok=True)

with Image.open(image_path) as img:
    img.convert("RGB").save(converted_path, format="PNG")

converted = tf.keras.utils.load_img(
    converted_path,
    target_size=(224, 224),
    color_mode="rgb"
)

converted_array = tf.keras.utils.img_to_array(converted)
converted_array = np.expand_dims(converted_array, axis=0)

# Compare predictions
pred_original = model.predict(original_array, verbose=0)[0]
pred_converted = model.predict(converted_array, verbose=0)[0]

print("\n===== ORIGINAL IMAGE =====")
for name, score in zip(CLASS_NAMES, pred_original):
    print(f"{name}: {score * 100:.4f}%")

print("\n===== FLASK-STYLE PNG IMAGE =====")
for name, score in zip(CLASS_NAMES, pred_converted):
    print(f"{name}: {score * 100:.4f}%")

print("\n===== COMPARISON COMPLETE =====")

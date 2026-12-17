
import tensorflow as tf
import numpy as np
import os

# Model location
MODEL_PATH = "model/PlantDisease_Classification.keras"

# Four trained disease classes
CLASS_NAMES = [
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot"
]

# Load trained model
print("Loading AI model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")

# Enter tomato leaf image path
image_path = input("\nEnter the full path of your tomato leaf image: ").strip().strip('"')

if not os.path.isfile(image_path):
    print("ERROR: Image file not found!")
    raise SystemExit

# Load and prepare image
image = tf.keras.utils.load_img(
    image_path,
    target_size=(224, 224),
    color_mode="rgb"
)

image_array = tf.keras.utils.img_to_array(image)
image_array = np.expand_dims(image_array, axis=0)

# Predict
predictions = model.predict(image_array, verbose=0)[0]

# Display results
print("\n========== PLANTCARE AI RESULTS ==========")

for name, score in zip(CLASS_NAMES, predictions):
    print(f"{name}: {score * 100:.4f}%")

index = np.argmax(predictions)

print("\n========== FINAL PREDICTION ==========")
print("Detected disease:", CLASS_NAMES[index])
print(f"Model confidence: {predictions[index] * 100:.2f}%")
print("==========================================")

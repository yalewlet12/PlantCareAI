
import os
import uuid
import numpy as np
import tensorflow as tf

from flask import Flask, render_template, request, jsonify
from PIL import Image, UnidentifiedImageError

# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_SIZE = (224, 224)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "model",
    "PlantDisease_Classification.keras"
)

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ==========================================
# 2. DISEASE CLASS NAMES
# ==========================================

CLASS_NAMES = [
    "Tomato_Early_blight",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot"
]


# ==========================================
# 3. LOAD TRAINED MODEL
# ==========================================

if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(
        f"Model file not found: {MODEL_PATH}"
    )

print("\nLoading PlantCare AI model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully!")
print("Model input shape:", model.input_shape)
print("Model output shape:", model.output_shape)

if model.output_shape[-1] != len(CLASS_NAMES):
    raise ValueError(
        "Model output does not match the four disease classes."
    )


# ==========================================
# 4. CHECK FILE EXTENSION
# ==========================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# ==========================================
# 5. IMAGE PREPROCESSING
# ==========================================

def prepare_image(image_path):

    image = tf.keras.utils.load_img(
        image_path,
        target_size=IMAGE_SIZE,
        color_mode="rgb"
    )

    image_array = tf.keras.utils.img_to_array(image)

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # Do not divide by 255 here.
    # The trained model already includes Rescaling(1./255).

    return image_array


# ==========================================
# 6. DISEASE PREDICTION
# ==========================================

def predict_disease(image_path):

    image_array = prepare_image(image_path)

    predictions = model.predict(
        image_array,
        verbose=0
    )

    scores = predictions[0]

    predicted_index = int(np.argmax(scores))

    predicted_disease = CLASS_NAMES[predicted_index]

    confidence = float(scores[predicted_index]) * 100

    print("\n========== MODEL DIAGNOSTICS ==========")

    for class_name, score in zip(CLASS_NAMES, scores):

        print(
            f"{class_name}: {float(score) * 100:.2f}%"
        )

    print("\nPredicted disease:", predicted_disease)

    print("Confidence:", round(confidence, 2), "%")

    print("=======================================\n")

    return predicted_disease, confidence


# ==========================================
# 7. HOME PAGE
# ==========================================

@app.route("/")
def home():

    return render_template("index.html")


# ==========================================
# 8. PREDICTION API
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    image_path = None

    try:

        uploaded_file = (
            request.files.get("file")
            or request.files.get("image")
        )

        if uploaded_file is None:

            return jsonify({
                "error": "Please select an image."
            }), 400

        if not uploaded_file.filename:

            return jsonify({
                "error": "No image selected."
            }), 400

        if not allowed_file(uploaded_file.filename):

            return jsonify({
                "error": "Only JPG, JPEG and PNG images are allowed."
            }), 400

        filename = str(uuid.uuid4()) + ".png"

        image_path = os.path.join(
            UPLOAD_FOLDER,
            filename
        )

        # Open and validate uploaded image
        image = Image.open(uploaded_file.stream)

        image.verify()

        # Reopen image after verification
        uploaded_file.stream.seek(0)

        image = Image.open(
            uploaded_file.stream
        ).convert("RGB")

        image.save(
            image_path,
            format="PNG"
        )

        # Make prediction
        disease, confidence = predict_disease(image_path)

        return jsonify({

            "disease": disease,

            "confidence": round(confidence, 2),

            "warning": (
                "This model is trained on four tomato leaf "
                "disease classes only. Predictions for other "
                "plants or unrelated images are not reliable."
            )

        })

    except (UnidentifiedImageError, OSError):

        return jsonify({
            "error": "Invalid image. Please upload a valid JPG, JPEG or PNG file."
        }), 400

    except Exception as error:

        print("\nPREDICTION ERROR:", str(error))

        return jsonify({
            "error": "Prediction failed. Please check the server console."
        }), 500

    finally:

        if image_path and os.path.exists(image_path):

            try:
                os.remove(image_path)

            except OSError:
                print("Could not remove temporary upload:", image_path)


# ==========================================
# 9. APPLICATION START
# ==========================================

if __name__ == "__main__":

    print("\n====================================")
    print("          PLANTCARE AI")
    print("====================================")

    print("Starting Flask application...")

    print("Open your browser at:")
    print("http://127.0.0.1:5000")

    print("Waiting for image uploads...\n")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )

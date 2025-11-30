import os
import traceback

from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
from werkzeug.exceptions import RequestEntityTooLarge

from PIL import Image, UnidentifiedImageError
import numpy as np

# -----------------------
# Flask basic setup!
# -----------------------
app = Flask(__name__)

# Limit upload size: here 4 MB
# If user uploads a bigger file, Flask will throw RequestEntityTooLarge (413)
app.config["MAX_CONTENT_LENGTH"] = 4 * 1024 * 1024  # 4 MB

# Allowed image extensions
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif"}

# Image size expected by the model (adapt to your model)
IMG_SIZE = (128, 128)

# Path to your trained Keras model (.h5) file
MODEL_PATH = os.path.join("model", "cats_vs_dogs_model.hdf5")

# Global variable for the model
model = None


# -----------------------
# Helpers
# -----------------------
def allowed_file(filename: str) -> bool:
    """
    Check if the file has an allowed extension.
    """
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def load_model_safe():
    """
    Try to load the Keras model.
    If it fails, keep model = None and log the error.
    """
    global model
    try:
        from tensorflow.keras.models import load_model
        model = load_model(MODEL_PATH)
        print(f"[INFO] Model loaded from {MODEL_PATH}")
    except Exception as e:
        print("[ERROR] Could not load model:", e)
        traceback.print_exc()
        model = None


def prepare_image(file_stream) -> np.ndarray:
    """
    - Open the uploaded file as an image with PIL
    - Convert to RGB
    - Resize to the model's input size
    - Convert to a normalized numpy array (shape: (1, H, W, 3))
    """
    image = Image.open(file_stream)       # may raise UnidentifiedImageError
    image = image.convert("RGB")          # ensure 3 channels
    image = image.resize(IMG_SIZE)        # resize to (150, 150) or your model size

    img_array = np.array(image, dtype="float32") / 255.0  # normalize to [0, 1]
    img_array = np.expand_dims(img_array, axis=0)         # add batch dimension

    return img_array


# -----------------------
# Error handlers
# -----------------------
@app.errorhandler(RequestEntityTooLarge)
def handle_large_file(e):
    """
    Called automatically when a file larger than MAX_CONTENT_LENGTH is uploaded.
    """
    return jsonify({"error": "File too large. Maximum size is 4MB."}), 413


# -----------------------
# Routes
# -----------------------
@app.route("/health", methods=["GET"])
def health():
    """
    Simple healthcheck endpoint to see if the API and model are ready.
    """
    status = "ok" if model is not None else "model_not_loaded"
    return jsonify({"status": status})


@app.route("/predict", methods=["POST"])
def predict():
    """
    Main prediction endpoint.

    Expects a multipart/form-data POST request with a 'file' field containing
    the image.

    Returns JSON:
    - success: { "prediction": "cat" or "dog", "confidence": float }
    - error:   { "error": "some message" }
    """

    # 1. Check that the file is in the request
    if "file" not in request.files:
        return jsonify({"error": "No file part in the request. Use field name 'file'."}), 400

    file = request.files["file"]

    # 2. Check that a file was actually selected
    if file.filename == "":
        return jsonify({"error": "No file selected."}), 400

    # 3. Check the extension
    if not allowed_file(file.filename):
        return jsonify({
            "error": "Unsupported file type. Allowed extensions: png, jpg, jpeg, gif."
        }), 400

    # 4. Check that the model is loaded
    if model is None:
        # This simulates the "prediction failure (model not loaded)" edge case
        return jsonify({"error": "Model is not loaded on the server."}), 500

    # 5. Try to open and preprocess the image
    try:
        # file.stream is a file-like object containing the uploaded data
        img_array = prepare_image(file.stream)
    except UnidentifiedImageError:
        # This means the file is not a valid image (e.g., corrupted, or actually a PDF)
        return jsonify({"error": "Uploaded file is not a valid image."}), 400
    except Exception as e:
        print("[ERROR] Image preprocessing failed:", e)
        traceback.print_exc()
        return jsonify({"error": "Could not process the image."}), 500

    # 6. Run the model prediction
    try:
        # For a binary classifier with a final sigmoid neuron
        # model.predict(...) returns something like [[0.87]]
        preds = model.predict(img_array)
        prob_dog = float(preds[0][0])  # convert np.float32 to Python float

        # Threshold at 0.5
        if prob_dog >= 0.5:
            label = "dog"
            confidence = prob_dog
        else:
            label = "cat"
            confidence = 1.0 - prob_dog

        # Even if the image is "car" or "tree", the model still outputs cat or dog.
        # The important part for your assignment is: the API MUST NOT crash.
        return jsonify({
            "prediction": label,
            "confidence": round(confidence, 4)
        }), 200

    except Exception as e:
        # Catch any unexpected errors in prediction
        print("[ERROR] Prediction failed:", e)
        traceback.print_exc()
        return jsonify({"error": "Prediction failed due to an internal error."}), 500


# -----------------------
# App entry point
# -----------------------
if __name__ == "__main__":
    # Load the model when the server starts
    load_model_safe()

    # Run the Flask development server
    # debug=True for development only (auto-reload and nicer error pages)
    app.run(host="0.0.0.0", port=5000, debug=True)

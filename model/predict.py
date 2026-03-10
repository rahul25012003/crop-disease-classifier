"""
Prediction module for crop disease classifier.
Loads the trained model and runs inference on a single leaf image.
"""

import os
import sys
import numpy as np
import tensorflow as tf
from PIL import Image

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import IMG_SIZE, MODEL_SAVE_PATH, CLASS_NAMES

# treatment recommendations for common diseases
# TODO: expand this to cover all 38 classes properly
TREATMENTS = {
    "Apple___Apple_scab": "Apply fungicide (captan or myclobutanil) during early spring. Remove fallen leaves.",
    "Apple___Black_rot": "Prune dead branches. Apply fungicide during bloom. Remove mummified fruits.",
    "Apple___Cedar_apple_rust": "Apply fungicide in spring. Remove nearby juniper hosts if possible.",
    "Corn_(maize)___Common_rust_": "Apply foliar fungicide. Plant resistant hybrids for future seasons.",
    "Corn_(maize)___Northern_Leaf_Blight": "Use resistant varieties. Apply fungicides at early tasseling.",
    "Grape___Black_rot": "Remove mummified berries. Apply fungicide before bloom. Ensure good air circulation.",
    "Potato___Early_blight": "Apply chlorothalonil or mancozeb. Rotate crops. Remove infected plant debris.",
    "Potato___Late_blight": "Apply metalaxyl-based fungicide. Destroy infected plants immediately.",
    "Tomato___Bacterial_spot": "Apply copper-based bactericide. Avoid overhead irrigation. Use disease-free seeds.",
    "Tomato___Early_blight": "Apply fungicide (chlorothalonil). Mulch around plants. Rotate crops yearly.",
    "Tomato___Late_blight": "Remove infected plants. Apply fungicide. Ensure good air circulation.",
    "Tomato___Leaf_Mold": "Improve ventilation in greenhouse. Apply fungicide. Reduce humidity.",
    "Tomato___Septoria_leaf_spot": "Remove lower infected leaves. Apply fungicide. Avoid wet foliage.",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Control whitefly vectors. Remove infected plants. Use resistant varieties.",
}

# default recommendation for classes not in dict above
DEFAULT_TREATMENT = "Consult a local agricultural extension office for specific treatment advice."
HEALTHY_MSG = "No disease detected. Plant appears healthy! Continue regular care and monitoring."


def load_model():
    """Load the trained Keras model from disk."""
    if not os.path.exists(MODEL_SAVE_PATH):
        raise FileNotFoundError(f"Model not found at {MODEL_SAVE_PATH}. Train the model first.")
    model = tf.keras.models.load_model(MODEL_SAVE_PATH)
    print(f"Model loaded from {MODEL_SAVE_PATH}")
    return model


def preprocess_image(image_path):
    """Load and preprocess a single image for prediction."""
    img = Image.open(image_path).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = np.array(img, dtype=np.float32)
    img_array = tf.keras.applications.mobilenet_v2.preprocess_input(img_array)
    return np.expand_dims(img_array, axis=0)


def predict(model, image_path, top_k=3):
    """
    Run prediction on a single image.
    Returns list of (class_name, confidence) tuples for top-k predictions.
    """
    processed = preprocess_image(image_path)
    predictions = model.predict(processed, verbose=0)[0]

    top_indices = predictions.argsort()[-top_k:][::-1]
    results = []
    for idx in top_indices:
        class_name = CLASS_NAMES[idx]
        confidence = float(predictions[idx])
        results.append((class_name, confidence))

    return results


def get_treatment(class_name):
    """Get treatment recommendation for the predicted disease."""
    if "healthy" in class_name.lower():
        return HEALTHY_MSG
    return TREATMENTS.get(class_name, DEFAULT_TREATMENT)


def format_class_name(raw_name):
    """Make the raw class name more readable.
    e.g. 'Tomato___Early_blight' -> 'Tomato - Early Blight'
    """
    parts = raw_name.split("___")
    crop = parts[0].replace("_", " ")
    disease = parts[1].replace("_", " ").title() if len(parts) > 1 else ""
    return f"{crop} - {disease}" if disease else crop


if __name__ == "__main__":
    # quick test
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to leaf image")
    args = parser.parse_args()

    model = load_model()
    results = predict(model, args.image)
    print("\nPrediction results:")
    for name, conf in results:
        display = format_class_name(name)
        treatment = get_treatment(name)
        print(f"  {display}: {conf*100:.1f}%")
        print(f"  Treatment: {treatment}\n")

# utils/prediction.py
"""
Prediction utilities for the Environmental Sound Detector.
Handles:
- Loading CNN model
- Running predictions on mel spectrograms
- Returning top-k class labels
- Optional ensemble support
"""

import numpy as np
import json
from tensorflow.keras.models import load_model


# ---------------------------------------------------------
# LOAD CLASS LABELS
# ---------------------------------------------------------
def load_class_labels(path="assets/classes.json"):
    """
    Loads labels from classes.json.
    Returns dict: { "0": "Dog Bark", ... }
    """
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        # Fallback: Default UrbanSound8K labels
        return {
            "0": "Air Conditioner",
            "1": "Car Horn",
            "2": "Children Playing",
            "3": "Dog Bark",
            "4": "Drilling",
            "5": "Engine Idling",
            "6": "Gun Shot",
            "7": "Jackhammer",
            "8": "Siren",
            "9": "Street Music"
        }


# ---------------------------------------------------------
# LOAD CNN MODEL
# ---------------------------------------------------------
def load_cnn_model(
    model_path="models/Environmental_Sound_Detection_CNN.h5"
):
    """
    Loads your trained environmental sound CNN model.
    """
    print(f"[INFO] Loading CNN model: {model_path}")
    model = load_model(model_path, compile=False)
    return model


# ---------------------------------------------------------
# CNN PREDICTION LOGIC
# ---------------------------------------------------------
def predict_cnn(model, mel):
    """
    Run model prediction on a normalized mel-spectrogram (128x173).
    Returns softmax vector (10 elements).
    """
    mel = mel[np.newaxis, ..., np.newaxis]   # shape → (1, 128, 173, 1)
    preds = model.predict(mel, verbose=0)
    return preds[0]  # (10,)


# ---------------------------------------------------------
# TOP-K PREDICTIONS
# ---------------------------------------------------------
def top_k_predictions(probs, labels, k=3):
    """
    Takes softmax vector & returns top-k labels with probabilities.
    """
    top_idx = np.argsort(probs)[::-1][:k]
    results = []

    for idx in top_idx:
        results.append({
            "label": labels.get(str(idx), f"class_{idx}"),
            "prob": float(probs[idx])
        })

    return results


# ---------------------------------------------------------
# OPTIONAL: ENSEMBLE (CNN + YAMNet)
# ---------------------------------------------------------
def ensemble(cnn_probs, yamnet_probs, w_cnn=0.5, w_yam=0.5):
    """
    Weighted averaging ensemble.
    """
    combined = (cnn_probs * w_cnn) + (yamnet_probs * w_yam)
    combined = combined / np.sum(combined)
    return combined


# ---------------------------------------------------------
# HIGH-LEVEL FUNCTION → easiest to call from Streamlit
# ---------------------------------------------------------
def predict_class(mel, model, labels, use_ensemble=False, yamnet_probs=None):
    """
    High-level wrapper used by the app.

    Returns:
    - top_label
    - top_probability
    - full_softmax_vector
    """
    cnn_probs = predict_cnn(model, mel)

    if use_ensemble and yamnet_probs is not None:
        combined = ensemble(cnn_probs, yamnet_probs)
        final_probs = combined
    else:
        final_probs = cnn_probs

    # Get best class
    idx = int(np.argmax(final_probs))
    label = labels.get(str(idx), f"class_{idx}")

    return label, float(final_probs[idx]), final_probs

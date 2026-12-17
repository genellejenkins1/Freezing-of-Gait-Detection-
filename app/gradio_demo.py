"""
gradio_demo.py — interactive FOG classifier demo (Hugging Face Spaces / local).

Upload the X, Y, and Z GAF images of one 3-second window (from one sensor) and the
trained multi-branch CNN predicts Freezing-of-Gait vs. Non-FOG, with a Grad-CAM
heatmap for the X-axis branch. Falls back to a clear message if no trained model is present.

Run locally:   python app/gradio_demo.py
Deploy:        push to a Hugging Face Space (SDK: gradio). See app/README_SPACE.md.
"""
import os
import sys
import numpy as np
import gradio as gr

# gradcam.py sits in advanced/ in the repo, or next to this file in a Space
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "advanced"))
from gradcam import gradcam

MODEL_PATH = os.getenv("FOG_MODEL", "models/fog_cnn.h5")
IMG = 192
_model = None


def load_model():
    global _model
    if _model is None:
        import tensorflow as tf
        _model = tf.keras.models.load_model(MODEL_PATH)
    return _model


def preprocess(image):
    import tensorflow as tf
    return tf.image.resize(image, (IMG, IMG)).numpy()[None] / 255.0


def predict(x_img, y_img, z_img):
    if x_img is None or y_img is None or z_img is None:
        return "Upload the X, Y, and Z GAF images of one window to classify.", None
    if not os.path.exists(MODEL_PATH):
        return ("No trained model found. Train one with notebooks/train_and_eval_colab.ipynb "
                "and place it at models/fog_cnn.h5."), None
    inputs = [preprocess(x_img), preprocess(y_img), preprocess(z_img)]
    p, cam = gradcam(load_model(), inputs, axis="x")
    label = f"FOG: {p:.1%} confidence" if p >= 0.5 else f"Non-FOG: {1-p:.1%} confidence"
    overlay = 0.6 * inputs[0][0] + 0.4 * np.stack([cam] * 3, -1)
    overlay = (overlay / overlay.max() * 255).astype("uint8")
    return label, overlay


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Image(label="X-axis GAF image"),
        gr.Image(label="Y-axis GAF image"),
        gr.Image(label="Z-axis GAF image"),
    ],
    outputs=[gr.Label(label="Prediction"), gr.Image(label="Grad-CAM (X-axis branch)")],
    title="Freezing of Gait Detector",
    description=(
        "Multi-branch CNN on Gramian Angular Field images. "
        "Upload the three axis images of one window. "
        "Research demo — not a medical device."
    ),
)

if __name__ == "__main__":
    demo.launch()

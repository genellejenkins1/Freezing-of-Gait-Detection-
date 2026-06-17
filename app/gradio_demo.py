"""
gradio_demo.py — interactive FOG classifier demo (Hugging Face Spaces / local).

Upload a Gramian Angular Field (GAF) image and the trained multi-branch CNN predicts
Freezing-of-Gait vs. Non-FOG, with a Grad-CAM heatmap of the regions that drove the
call. Falls back to a clear message if no trained model is present.

Run locally:   python app/gradio_demo.py
Deploy:        push to a Hugging Face Space (SDK: gradio). See app/README_SPACE.md.
"""
import os
import numpy as np
import gradio as gr

MODEL_PATH = os.getenv("FOG_MODEL", "models/fog_cnn.h5")
IMG = 192
_model = None


def load_model():
    global _model
    if _model is None:
        import tensorflow as tf
        _model = tf.keras.models.load_model(MODEL_PATH)
    return _model


def gradcam(model, x, last_conv="conv2d_5"):
    import tensorflow as tf
    gm = tf.keras.models.Model(model.inputs,
                               [model.get_layer(last_conv).output, model.output])
    with tf.GradientTape() as tape:
        conv, preds = gm(x)
        loss = preds[:, tf.argmax(preds[0])]
    grads = tape.gradient(loss, conv)
    w = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.reduce_sum(w * conv[0], axis=-1).numpy()
    cam = np.maximum(cam, 0); cam = cam / (cam.max() + 1e-9)
    return np.array(tf.image.resize(cam[..., None], (IMG, IMG)))[..., 0]


def predict(image):
    if image is None:
        return "Upload a GAF image to classify.", None
    if not os.path.exists(MODEL_PATH):
        return ("No trained model found. Train one with notebooks/train_and_eval_colab.ipynb "
                "and place it at models/fog_cnn.h5."), None
    import tensorflow as tf
    arr = tf.image.resize(image, (IMG, IMG)).numpy()[None] / 255.0
    model = load_model()
    p = float(model.predict(arr, verbose=0)[0][-1])
    label = f"FOG: {p:.1%} confidence" if p >= 0.5 else f"Non-FOG: {1-p:.1%} confidence"
    try:
        cam = gradcam(model, arr)
        overlay = (0.6 * arr[0] + 0.4 * np.stack([cam] * 3, -1))
        overlay = (overlay / overlay.max() * 255).astype("uint8")
    except Exception:
        overlay = None
    return label, overlay


demo = gr.Interface(
    fn=predict,
    inputs=gr.Image(label="GAF image (ankle/thigh/trunk)"),
    outputs=[gr.Label(label="Prediction"), gr.Image(label="Grad-CAM")],
    title="Freezing of Gait Detector",
    description="Multi-branch CNN on Gramian Angular Field images. Research demo — not a medical device.",
)

if __name__ == "__main__":
    demo.launch()

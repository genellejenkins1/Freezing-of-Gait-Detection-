"""
gradcam.py
----------
Grad-CAM explainability for the trained TensorFlow/Keras multi-branch FOG CNN.
Produces a heatmap over a sensor's GAF image showing which regions drove the FOG
prediction -- critical for trusting a medical model.

Demonstrates model interpretability for CNNs (TensorFlow/Keras + tf.GradientTape).

Usage:
    python advanced/gradcam.py --model models/fog_cnn.h5 \
        --image GAF_Graphs_full_fog_highlight/S01R01_Thigh_GAF_full.png \
        --last-conv conv2d_5 --out advanced/outputs
"""
import argparse, os
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--image", required=True)
    ap.add_argument("--last-conv", required=True,
                    help="name of the last Conv2D layer in the target branch")
    ap.add_argument("--out", default="advanced/outputs")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    import tensorflow as tf
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

    model = tf.keras.models.load_model(a.model)
    img = tf.keras.utils.load_img(a.image, target_size=(192, 192))
    arr = tf.keras.utils.img_to_array(img)[None] / 255.0

    grad_model = tf.keras.models.Model(
        model.inputs, [model.get_layer(a.last_conv).output, model.output])
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model(arr)
        cls = tf.argmax(preds[0])
        loss = preds[:, cls]
    grads = tape.gradient(loss, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = tf.reduce_sum(weights * conv_out[0], axis=-1).numpy()
    cam = np.maximum(cam, 0)
    cam = cam / (cam.max() + 1e-9)
    cam = np.array(tf.image.resize(cam[..., None], (192, 192)))[..., 0]

    plt.figure(figsize=(5, 5))
    plt.imshow(arr[0]); plt.imshow(cam, cmap="jet", alpha=0.45)
    plt.title(f"Grad-CAM (pred class {int(cls)})"); plt.axis("off")
    out = f"{a.out}/gradcam_overlay.png"
    plt.tight_layout(); plt.savefig(out, dpi=130)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()

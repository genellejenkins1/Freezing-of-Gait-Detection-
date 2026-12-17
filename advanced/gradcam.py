"""
gradcam.py
----------
Grad-CAM explainability for the trained TensorFlow/Keras multi-branch FOG CNN.
Takes one window's X, Y, and Z GAF images and shows which regions of one axis image
drove the prediction.

Demonstrates model interpretability for CNNs (TensorFlow/Keras + tf.GradientTape).

Usage:
    python advanced/gradcam.py --model models/fog_cnn.h5 \
        --images win_x_1.png win_y_1.png win_z_1.png --axis x --out advanced/outputs
"""
import argparse, os
import numpy as np


def last_conv_layer(model, axis):
    """Last Conv2D in the branch that starts at input_<axis>."""
    name, found = f"input_{axis}", None
    while True:
        nexts = [l for l in model.layers
                 if any(t._keras_history.operation.name == name
                        for t in (l.input if isinstance(l.input, list) else [l.input])
                        if l.name != name)]
        if len(nexts) != 1 or isinstance(nexts[0].input, list):
            return found
        name = nexts[0].name
        if type(nexts[0]).__name__ == "Conv2D":
            found = name


def gradcam(model, inputs, axis="x"):
    """inputs: [x, y, z] arrays of shape (1, 192, 192, 3). Returns (P(FOG), heatmap)."""
    import tensorflow as tf
    grad_model = tf.keras.models.Model(
        model.inputs, [model.get_layer(last_conv_layer(model, axis)).output, model.output])
    with tf.GradientTape() as tape:
        conv_out, preds = grad_model([tf.convert_to_tensor(a, tf.float32) for a in inputs])
        p_fog = preds[:, 0]
        # explain the predicted class of the single sigmoid output
        score = p_fog if float(p_fog[0]) >= 0.5 else 1.0 - p_fog
    grads = tape.gradient(score, conv_out)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))
    cam = np.maximum(tf.reduce_sum(weights * conv_out[0], axis=-1).numpy(), 0)
    cam = cam / (cam.max() + 1e-9)
    cam = np.array(tf.image.resize(cam[..., None], (192, 192)))[..., 0]
    return float(p_fog[0]), cam


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", nargs=3, required=True, metavar=("X", "Y", "Z"),
                    help="the X, Y, and Z GAF images of one window")
    ap.add_argument("--axis", choices=["x", "y", "z"], default="x",
                    help="which branch to explain")
    ap.add_argument("--out", default="advanced/outputs")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    import tensorflow as tf
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

    model = tf.keras.models.load_model(a.model)
    arrs = [tf.keras.utils.img_to_array(
                tf.keras.utils.load_img(p, target_size=(192, 192)))[None] / 255.0
            for p in a.images]
    p_fog, cam = gradcam(model, arrs, a.axis)

    plt.figure(figsize=(5, 5))
    plt.imshow(arrs['xyz'.index(a.axis)][0]); plt.imshow(cam, cmap="jet", alpha=0.45)
    plt.title(f"Grad-CAM, {a.axis.upper()} axis (P(FOG) = {p_fog:.2f})"); plt.axis("off")
    out = f"{a.out}/gradcam_overlay.png"
    plt.tight_layout(); plt.savefig(out, dpi=130)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()

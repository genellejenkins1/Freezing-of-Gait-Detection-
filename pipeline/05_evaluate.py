"""
05_evaluate.py
--------------
Evaluates multiple trained CNN models using shared validation sets. Outputs metrics
and visualizations including ROC, PR curves, confusion matrices, and bootstrapped CIs.

Usage:
    python pipeline/05_evaluate.py --model models/fog_cnn.h5 --val_dir gaf_downsampled/valid --output_dir eval_outputs
    python pipeline/05_evaluate.py --config_file eval_config.json --output_dir eval_outputs

eval_config.json: {"DownsampledModel": {"model_path": "...", "val_dir": "..."}, ...}

Author: Genelle Jenkins
Version: 1.0
"""

import os
import json
import random
import argparse
import logging
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from collections import Counter
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score, accuracy_score, f1_score
)
from sklearn.utils import resample

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.utils import Sequence

# Constants
IMG_HEIGHT, IMG_WIDTH, CHANNELS = 192, 192, 3
BATCH_SIZE = 32

# Setup logging
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')


# === Data Generator ===
class MultiBranchDataGenerator(Sequence):
    """Yields whole X/Y/Z triplets in a fixed order, so every image matches its label."""

    def __init__(self, image_dir, batch_size=BATCH_SIZE):
        super().__init__()
        self.batch_size = batch_size
        self.triplets, self.labels = [], []
        for root, _, files in sorted(os.walk(image_dir)):
            for file in sorted(files):
                for label in (0, 1):
                    suffix = f"_x_{label}.png"
                    if file.endswith(suffix):
                        base = os.path.join(root, file[: -len(suffix)])
                        paths = [f"{base}_{axis}_{label}.png" for axis in "xyz"]
                        if all(os.path.exists(p) for p in paths):
                            self.triplets.append(paths)
                            self.labels.append(label)

    def __len__(self):
        return -(-len(self.triplets) // self.batch_size)   # keep the last partial batch

    def __getitem__(self, idx):
        part = slice(idx * self.batch_size, (idx + 1) * self.batch_size)
        batch = self.triplets[part]
        inputs = {
            f"input_{axis}": tf.stack([self._load_image(t[k]) for t in batch])
            for k, axis in enumerate("xyz")
        }
        return inputs, tf.convert_to_tensor(self.labels[part], dtype=tf.float32)

    def _load_image(self, path):
        img = load_img(path, target_size=(IMG_HEIGHT, IMG_WIDTH))
        return img_to_array(img) / 255.0


# === Evaluation Utilities ===
def save_plot(fig, path): fig.savefig(path); plt.close(fig)

def plot_confusion_matrix(cm, out_dir, label):
    fig = plt.figure()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Non-FOG", "FOG"], yticklabels=["Non-FOG", "FOG"])
    plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(f"{label} Confusion Matrix")
    save_plot(fig, os.path.join(out_dir, f"{label}_ConfusionMatrix.png"))

def plot_roc(y_true, y_pred, out_dir, label):
    fpr, tpr, _ = roc_curve(y_true, y_pred)
    auc_val = auc(fpr, tpr)
    fig = plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {auc_val:.2f}")
    plt.plot([0, 1], [0, 1], 'k--')
    plt.title(f"{label} ROC Curve")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.legend()
    save_plot(fig, os.path.join(out_dir, f"{label}_ROC.png"))

def plot_precision_recall(y_true, y_pred, out_dir, label):
    precision, recall, _ = precision_recall_curve(y_true, y_pred)
    ap = average_precision_score(y_true, y_pred)
    fig = plt.figure()
    plt.plot(recall, precision, label=f"AP = {ap:.2f}")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title(f"{label} Precision-Recall Curve"); plt.legend()
    save_plot(fig, os.path.join(out_dir, f"{label}_PR_Curve.png"))

def misclassified_images(generator, y_true, y_pred, out_dir, label):
    wrong_indices = [i for i, (t, p) in enumerate(zip(y_true, np.round(y_pred))) if t != p]
    if not wrong_indices:
        return
    sample_wrong = random.sample(wrong_indices, min(9, len(wrong_indices)))
    fig = plt.figure(figsize=(10, 10))
    for i, idx in enumerate(sample_wrong):
        path = generator.triplets[idx][0]
        img = load_img(path, target_size=(IMG_HEIGHT, IMG_WIDTH))
        plt.subplot(3, 3, i + 1)
        plt.imshow(img)
        plt.title(f"True: {int(y_true[idx])}, Pred: {int(np.round(y_pred[idx]))}")
        plt.axis("off")
    plt.suptitle(f"{label} Misclassified GAF Images")
    plt.tight_layout()
    save_plot(fig, os.path.join(out_dir, f"{label}_Misclassified.png"))

def bootstrap_ci(y_true, y_pred, metric_fn, n=1000):
    scores = []
    for _ in range(n):
        idx = np.random.choice(len(y_true), len(y_true), replace=True)
        scores.append(metric_fn(np.array(y_true)[idx], np.round(np.array(y_pred)[idx])))
    return np.percentile(scores, [2.5, 97.5])


# === Evaluation Loop ===
def evaluate_models(eval_config, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    for name, paths in eval_config.items():
        label = name.replace("_", " ").title()
        val_dir = paths["val_dir"]
        model_path = paths["model_path"]
        out_dir = os.path.join(output_dir, name)
        os.makedirs(out_dir, exist_ok=True)

        logging.info(f"🔍 Evaluating: {label}")
        model = load_model(model_path, compile=False)
        generator = MultiBranchDataGenerator(val_dir)

        y_true, y_pred = [], []
        for i in range(len(generator)):
            x_batch, y_batch = generator[i]
            preds = model.predict(x_batch, verbose=0).flatten()
            y_true.extend(y_batch.numpy())
            y_pred.extend(preds)

        y_true, y_pred = np.array(y_true), np.array(y_pred)
        class_counts = Counter(y_true)
        logging.info(f"{label} class distribution: {class_counts}")

        report_txt = classification_report(y_true, np.round(y_pred), target_names=["Non-FOG", "FOG"])
        with open(os.path.join(out_dir, "classification_report.txt"), 'w') as f:
            f.write(report_txt)

        cm = confusion_matrix(y_true, np.round(y_pred))
        plot_confusion_matrix(cm, out_dir, label)
        plot_roc(y_true, y_pred, out_dir, label)
        plot_precision_recall(y_true, y_pred, out_dir, label)
        misclassified_images(generator, y_true, y_pred, out_dir, label)

        acc_ci = bootstrap_ci(y_true, y_pred, accuracy_score)
        f1_ci = bootstrap_ci(y_true, y_pred, f1_score)
        logging.info(f"{label} Accuracy CI: {acc_ci}")
        logging.info(f"{label} F1 CI: {f1_ci}")
        with open(os.path.join(out_dir, "confidence_intervals.txt"), 'w') as f:
            f.write(f"Accuracy 95% CI: {acc_ci}\nF1-score 95% CI: {f1_ci}\n")


# === Main Entry ===
def main():
    parser = argparse.ArgumentParser(description="Evaluate multiple CNN models on shared validation sets")
    parser.add_argument("--config_file", help="JSON with model paths and val dirs (several models)")
    parser.add_argument("--model", help="One trained model to evaluate")
    parser.add_argument("--val_dir", help="Validation GAF folder for --model")
    parser.add_argument("--output_dir", required=True, help="Directory to save all evaluation outputs")
    args = parser.parse_args()

    if args.config_file:
        with open(args.config_file) as f:
            eval_config = json.load(f)
    elif args.model and args.val_dir:
        eval_config = {"Model": {"model_path": args.model, "val_dir": args.val_dir}}
    else:
        parser.error("pass --config_file, or both --model and --val_dir")

    evaluate_models(eval_config, args.output_dir)

if __name__ == "__main__":
    main()

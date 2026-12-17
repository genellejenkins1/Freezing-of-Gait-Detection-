"""
04_train_cnn_wandb.py
---------------------
Trains the multi-branch GAF CNN for Freezing of Gait detection with full
Weights & Biases (W&B) experiment tracking.

Extends 04_train_cnn.py with:
  - wandb.init()           — experiment initialisation with full config logging
  - wandb.watch()          — gradient and weight histogram tracking
  - wandb.log()            — per-epoch loss, accuracy, val_loss, val_acc, F1, AUC
  - wandb.log_artifact()   — saved model (.h5) uploaded as a versioned artifact
  - wandb.sklearn.plot_*() — confusion matrix, ROC, classification report in W&B UI
  - Graceful --no-wandb    — falls back to local logging when W&B unavailable

Demonstrates: W&B integration, experiment management, hyperparameter sweeps
(see wandb_sweep.yaml), model artifact versioning, training curve comparison.

Install:
    pip install wandb
    wandb login   # requires free W&B account (wandb.ai)

Usage:
    python pipeline/04_train_cnn_wandb.py --data_dir preprocessed_numpy --save_dir models
    python pipeline/04_train_cnn_wandb.py --data_dir preprocessed_numpy --no-wandb
    wandb sweep pipeline/wandb_sweep.yaml   # hyperparameter sweep
"""

import os
import json
import glob
import argparse
import logging
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

import tensorflow as tf
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_curve, auc, f1_score)
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (Input, Conv2D, MaxPooling2D,
                                     GlobalAveragePooling2D, Dense,
                                     Dropout, BatchNormalization, concatenate)
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, Callback
from tensorflow.keras.regularizers import l2

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
log = logging.getLogger(__name__)

IMG_HEIGHT, IMG_WIDTH, CHANNELS = 192, 192, 3

# ---------------------------------------------------------------------------
# W&B setup with graceful fallback
# ---------------------------------------------------------------------------
try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    _WANDB_AVAILABLE = False
    log.warning("wandb not installed — run `pip install wandb` for experiment tracking.")


class _NoopRun:
    """Drop-in stand-in for a wandb.Run when W&B is disabled."""
    def log(self, *a, **kw): pass
    def finish(self, *a, **kw): pass
    def watch(self, *a, **kw): pass


def init_wandb(config: dict, use_wandb: bool, project: str = "fog-detection"):
    if not use_wandb or not _WANDB_AVAILABLE:
        log.info("[W&B] Disabled — using local logging only.")
        return _NoopRun()
    run = wandb.init(
        project=project,
        name=f"multi-branch-cnn-{config['balancing_strategy']}",
        config=config,
        tags=["cnn", "gaf", "parkinson", f"{config['balancing_strategy']}"],
    )
    log.info(f"[W&B] Run initialised: {run.url}")
    return run


# ---------------------------------------------------------------------------
# Model definition (matches 04_train_cnn.py)
# ---------------------------------------------------------------------------

def create_branch(input_shape, name: str, dropout: float = 0.5, reg: float = 0.001):
    inp = Input(shape=input_shape, name=name)
    x = inp
    for filters in (32, 64, 128):
        x = Conv2D(filters, (3, 3), activation='relu', padding='same',
                   kernel_regularizer=l2(reg))(x)
        x = MaxPooling2D((2, 2))(x)
        x = BatchNormalization()(x)
        x = Dropout(0.25)(x)
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu', kernel_regularizer=l2(reg))(x)
    x = Dropout(dropout)(x)
    x = Dense(64, activation='relu', kernel_regularizer=l2(reg))(x)
    return inp, x


def build_model(learning_rate: float = 1e-4, dropout: float = 0.5, reg: float = 0.001):
    inp_x, bx = create_branch((IMG_HEIGHT, IMG_WIDTH, CHANNELS), 'input_x', dropout, reg)
    inp_y, by = create_branch((IMG_HEIGHT, IMG_WIDTH, CHANNELS), 'input_y', dropout, reg)
    inp_z, bz = create_branch((IMG_HEIGHT, IMG_WIDTH, CHANNELS), 'input_z', dropout, reg)
    merged = concatenate([bx, by, bz])
    out = Dense(128, activation='relu')(merged)
    out = Dropout(dropout)(out)
    out = Dense(1, activation='sigmoid', name='fog_probability')(out)
    model = Model(inputs=[inp_x, inp_y, inp_z], outputs=out)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=['accuracy',
                 tf.keras.metrics.AUC(name='auc'),
                 tf.keras.metrics.Precision(name='precision'),
                 tf.keras.metrics.Recall(name='recall')]
    )
    return model


# ---------------------------------------------------------------------------
# W&B Keras callback — logs per-epoch metrics
# ---------------------------------------------------------------------------

class WandBMetricsCallback(Callback):
    """Logs all Keras metrics to W&B each epoch."""

    def __init__(self, run):
        super().__init__()
        self._run = run

    def on_epoch_end(self, epoch: int, logs: dict | None = None):
        if logs is None:
            return
        payload = {f"train/{k}" if "val_" not in k else f"val/{k.replace('val_', '')}": v
                   for k, v in logs.items()}
        payload["epoch"] = epoch
        # Derived: F1 approximation from precision + recall
        for split, prefix in (("train", ""), ("val", "val_")):
            p = logs.get(f"{prefix}precision", 0) or 0
            r = logs.get(f"{prefix}recall", 0) or 0
            payload[f"{split}/f1_approx"] = 2 * p * r / (p + r + 1e-9)
        self._run.log(payload)


# ---------------------------------------------------------------------------
# Dataset streaming (identical to 04_train_cnn.py)
# ---------------------------------------------------------------------------

def load_chunk(path: str):
    d = np.load(path)
    # 03d_make_npz_chunks.py already scales images to [0, 1]
    X = np.stack([d['x'], d['y'], d['z']], axis=1).astype(np.float32)
    return X, d['labels'].astype(np.float32)


def create_dataset(pattern: str, batch_size: int):
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No .npz files match: {pattern}")
    total = sum(np.load(p)['labels'].shape[0] for p in paths)

    def _gen():
        for p in paths:
            X, y = load_chunk(p)
            for i in range(len(y)):
                x_trip = X[i, 0], X[i, 1], X[i, 2]
                yield x_trip, y[i]

    ds = tf.data.Dataset.from_generator(
        _gen,
        output_signature=(
            (tf.TensorSpec((IMG_HEIGHT, IMG_WIDTH, CHANNELS), tf.float32),
             tf.TensorSpec((IMG_HEIGHT, IMG_WIDTH, CHANNELS), tf.float32),
             tf.TensorSpec((IMG_HEIGHT, IMG_WIDTH, CHANNELS), tf.float32)),
            tf.TensorSpec((), tf.float32),
        )
    )
    ds = ds.map(lambda x, y: (
        {'input_x': x[0], 'input_y': x[1], 'input_z': x[2]},
        tf.expand_dims(tf.cast(y, tf.float32), axis=-1)
    )).shuffle(1000).repeat().batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds, total


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(cfg: dict, run) -> None:
    os.makedirs(cfg['save_dir'], exist_ok=True)

    train_ds, n_train = create_dataset(
        os.path.join(cfg['data_dir'], "train_chunk_*.npz"), cfg['batch_size'])
    val_ds, n_val = create_dataset(
        os.path.join(cfg['data_dir'], "valid_chunk_*.npz"), cfg['batch_size'])

    model = build_model(cfg['learning_rate'], cfg['dropout'], cfg['l2_reg'])
    if _WANDB_AVAILABLE and isinstance(run, wandb.sdk.wandb_run.Run):
        wandb.watch(model, log='all', log_freq=50)
        log.info("[W&B] Gradient and weight tracking enabled (log_freq=50 steps).")
    model.summary(print_fn=log.info)

    callbacks = [
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=1),
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True),
        WandBMetricsCallback(run),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=cfg['epochs'],
        steps_per_epoch=n_train // cfg['batch_size'],
        validation_steps=n_val // cfg['batch_size'],
        callbacks=callbacks,
    )

    # Save model locally
    model_path = os.path.join(cfg['save_dir'], cfg['model_name'])
    model.save(model_path)
    with open(os.path.join(cfg['save_dir'], 'training_history.json'), 'w') as f:
        json.dump(history.history, f)

    # Log model as W&B artifact
    if _WANDB_AVAILABLE and isinstance(run, wandb.sdk.wandb_run.Run):
        artifact = wandb.Artifact(
            name='fog-cnn-model',
            type='model',
            description=f"Multi-branch FOG CNN ({cfg['balancing_strategy']} balancing)"
        )
        artifact.add_file(model_path)
        run.log_artifact(artifact)
        log.info(f"[W&B] Model artifact uploaded: {artifact.name}")

    # Evaluation
    preds_raw, true_labels = [], []
    for x_batch, y_batch in val_ds.take(n_val // cfg['batch_size']):
        preds_raw.extend(model.predict(x_batch, verbose=0).flatten())
        true_labels.extend(y_batch.numpy().flatten())

    preds_binary = np.round(preds_raw)
    f1 = f1_score(true_labels, preds_binary, average='binary', zero_division=0)
    fpr, tpr, _ = roc_curve(true_labels, preds_raw)
    roc_auc = auc(fpr, tpr)
    cm = confusion_matrix(true_labels, preds_binary)
    report = classification_report(true_labels, preds_binary,
                                   target_names=['Non-FOG', 'FOG'])

    log.info(f"\n{report}")
    log.info(f"ROC-AUC: {roc_auc:.3f}  |  F1: {f1:.3f}")

    # W&B final evaluation metrics
    run.log({
        "eval/roc_auc": roc_auc,
        "eval/f1_binary": f1,
        "eval/confusion_matrix": wandb.plot.confusion_matrix(
            y_true=true_labels, preds=preds_binary,
            class_names=['Non-FOG', 'FOG']
        ) if _WANDB_AVAILABLE and isinstance(run, wandb.sdk.wandb_run.Run) else None,
    })

    # Save ROC curve locally + W&B
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    ax.plot([0, 1], [0, 1], 'k--')
    ax.set(xlabel='FPR', ylabel='TPR', title='ROC Curve — FOG vs Non-FOG')
    ax.legend()
    roc_path = os.path.join(cfg['save_dir'], 'roc_curve.png')
    fig.savefig(roc_path, dpi=120)
    plt.close(fig)
    if _WANDB_AVAILABLE and isinstance(run, wandb.sdk.wandb_run.Run):
        run.log({"eval/roc_curve": wandb.Image(roc_path)})

    run.finish()
    log.info("Training complete.")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Train FOG CNN with W&B tracking")
    ap.add_argument("--data_dir", required=False, default="preprocessed_numpy")
    ap.add_argument("--save_dir", default="models")
    ap.add_argument("--model_name", default="fog_cnn_wandb.h5")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--learning_rate", type=float, default=1e-4)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--l2_reg", type=float, default=0.001)
    ap.add_argument("--balancing", default="downsampled",
                    choices=["downsampled", "upsampled", "hybrid"],
                    help="Class-balancing strategy (logged to W&B)")
    ap.add_argument("--wandb-project", default="fog-detection")
    ap.add_argument("--no-wandb", action="store_true",
                    help="Disable W&B and use local logging only")
    args = ap.parse_args()

    cfg = {
        "data_dir": args.data_dir,
        "save_dir": args.save_dir,
        "model_name": args.model_name,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "balancing_strategy": args.balancing,
        # Architecture hyperparams — logged to W&B config
        "img_size": IMG_HEIGHT,
        "channels": CHANNELS,
        "conv_filters": [32, 64, 128],
        "dropout": args.dropout,
        "l2_reg": args.l2_reg,
        "optimizer": "adam",
        "learning_rate": args.learning_rate,
        "loss": "binary_crossentropy",
    }

    use_wandb = not args.no_wandb
    run = init_wandb(cfg, use_wandb, project=args.wandb_project)

    try:
        train(cfg, run)
    except FileNotFoundError as e:
        log.error(f"{e}")
        log.error("Run the preprocessing pipeline first (01 → 03), or download the Daphnet dataset.")
        log.error("For a quick demo: python advanced/pytorch_cnn.py --smoke")
        run.finish()


if __name__ == "__main__":
    main()

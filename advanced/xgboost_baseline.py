"""
xgboost_baseline.py
-------------------
A classical-ML baseline for FOG detection on engineered time/frequency-domain
features, to benchmark against the multi-branch CNN. Strong projects justify deep
learning by showing what a good classical model achieves first.

Features per sensor axis (ankle/thigh/trunk x 3 axes): mean, std, RMS, range,
signal energy, dominant frequency, spectral entropy, and the classic Moore/Bachlin
"freeze index" (power in 3-8 Hz / power in 0.5-3 Hz).

Reads windowed arrays if present; otherwise synthesizes physiologically-flavored
windows so the pipeline runs end-to-end. Research/education only.

Usage:
    python advanced/xgboost_baseline.py --out advanced/outputs
"""
import argparse, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import signal as sps
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, f1_score, classification_report, confusion_matrix
import xgboost as xgb

FS = 64           # Daphnet sampling rate (Hz)
WIN = 128         # ~2 s windows
SENSORS = ["ankle", "thigh", "trunk"]


def synth_windows(n=1500, seed=1):
    """Synthesize tri-axial windows. FOG ~ stronger 3-8 Hz trembling component."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    t = np.arange(WIN) / FS
    for _ in range(n):
        fog = rng.random() < 0.45
        w = np.zeros((WIN, len(SENSORS) * 3))
        for s in range(len(SENSORS) * 3):
            walk = 0.5 * np.sin(2 * np.pi * rng.uniform(0.8, 2.0) * t)   # gait band
            base = walk + 0.2 * rng.standard_normal(WIN)
            if fog:
                base += rng.uniform(0.4, 0.9) * np.sin(2 * np.pi * rng.uniform(3, 8) * t)
            w[:, s] = base
        X.append(w); y.append(int(fog))
    return np.array(X), np.array(y)


def freeze_index(x):
    f, p = sps.welch(x, fs=FS, nperseg=min(len(x), 64))
    loco = p[(f >= 0.5) & (f < 3)].sum() + 1e-9
    freeze = p[(f >= 3) & (f <= 8)].sum()
    return freeze / loco


def spectral_entropy(x):
    f, p = sps.welch(x, fs=FS, nperseg=min(len(x), 64))
    p = p / (p.sum() + 1e-12)
    return -np.sum(p * np.log(p + 1e-12))


def extract(X):
    feats, names = [], []
    built = False
    for w in X:
        row = []
        for c in range(w.shape[1]):
            x = w[:, c]
            f, p = sps.welch(x, fs=FS, nperseg=min(len(x), 64))
            dom = f[np.argmax(p)]
            vals = [x.mean(), x.std(), np.sqrt((x**2).mean()), np.ptp(x),
                    (x**2).sum(), dom, spectral_entropy(x), freeze_index(x)]
            row += vals
            if not built:
                names += [f"c{c}_{n}" for n in
                          ["mean", "std", "rms", "range", "energy", "domfreq",
                           "specent", "freezeidx"]]
        built = True
        feats.append(row)
    return np.array(feats), names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="advanced/outputs")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

    X, y = synth_windows()
    F, names = extract(X)
    Xtr, Xte, ytr, yte = train_test_split(F, y, test_size=0.25, stratify=y, random_state=0)

    clf = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.08,
                            subsample=0.9, eval_metric="logloss", random_state=0)
    clf.fit(Xtr, ytr)
    proba = clf.predict_proba(Xte)[:, 1]; pred = (proba >= 0.5).astype(int)
    print(f"XGBoost baseline  ROC-AUC={roc_auc_score(yte, proba):.3f}  "
          f"F1={f1_score(yte, pred):.3f}")
    print(classification_report(yte, pred, target_names=["Non-FOG", "FOG"], zero_division=0))

    imp = sorted(zip(names, clf.feature_importances_), key=lambda x: -x[1])[:12]
    plt.figure(figsize=(7, 5))
    plt.barh([k for k, _ in imp][::-1], [v for _, v in imp][::-1], color="#f9ab00")
    plt.title("XGBoost — top engineered features (freeze index expected high)")
    plt.tight_layout(); plt.savefig(f"{a.out}/xgb_feature_importance.png", dpi=130)
    print(f"Top features: {[k for k,_ in imp[:5]]}")
    print(f"Plot -> {a.out}/xgb_feature_importance.png")


if __name__ == "__main__":
    main()

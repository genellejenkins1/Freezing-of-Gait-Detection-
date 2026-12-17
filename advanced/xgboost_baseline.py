"""
xgboost_baseline.py
-------------------
Classical-ML baselines (XGBoost and Random Forest) for FOG detection on engineered
time/frequency-domain features, to benchmark against the multi-branch CNN.

Features per axis (X / Y / Z of one sensor window): mean, std, RMS, range, signal
energy, dominant frequency, spectral entropy, and the Moore/Bachlin "freeze index"
(power in 3-8 Hz / power in 0.5-3 Hz).

With --windows_dir it uses the real Daphnet windows from 01_sliding_windows.py. FOG and
non-FOG windows are balanced 1:1, as in the CNN's downsampled set, and scored two ways:
  random split    80/20 over windows, like the CNN. Windows from the same patient and
                  moment can land on both sides, so scores are optimistic.
  patient split   5-fold, with every patient's windows kept on one side.
Each is averaged over 5 random downsamplings.

Without it, synthetic windows are used as a quick smoke test. Research/education only.

Usage:
    python advanced/xgboost_baseline.py --windows_dir windows --out results/Baselines
    python advanced/xgboost_baseline.py --out /tmp/smoke        # synthetic smoke test
"""
import argparse, glob, json, os, pickle
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import signal as sps
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
import xgboost as xgb

FS = 64           # Daphnet sampling rate (Hz)
WIN = 128         # ~2 s windows (synthetic smoke test only)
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


def load_windows(windows_dir):
    """Load complete 192-sample windows: (n, 192, 3) signals, labels, and patient ids."""
    X, y, patients = [], [], []
    for path in sorted(glob.glob(os.path.join(windows_dir, "*", "*", "*.pkl"))):
        if "incomplete" in path:
            continue
        with open(path, "rb") as f:
            X.append(pickle.load(f)[:, :3].astype(float))
        y.append(0 if "non_fog" in os.path.basename(path) else 1)
        patients.append(path.split(os.sep)[-3][:3])      # S01R02 -> S01
    return np.array(X), np.array(y), np.array(patients)


MODELS = {
    "XGBoost": lambda: xgb.XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.08, subsample=0.9,
        eval_metric="logloss", random_state=0),
    "Random Forest": lambda: RandomForestClassifier(500, random_state=0, n_jobs=-1),
}


def scores(y_true, proba):
    pred = proba >= 0.5
    return [roc_auc_score(y_true, proba), accuracy_score(y_true, pred), f1_score(y_true, pred)]


def run_real(windows_dir, out, seeds=5):
    X, y, patients = load_windows(windows_dir)
    if not len(y):
        raise SystemExit(f"No windows in {windows_dir}. Run pipeline/01_sliding_windows.py first.")
    F, names = extract(X)
    names = [n.replace("c0_", "x_").replace("c1_", "y_").replace("c2_", "z_") for n in names]
    fog = np.where(y == 1)[0]
    rows = {m: {"random_split": [], "patient_split": []} for m in MODELS}
    importance = np.zeros(len(names))
    for seed in range(seeds):
        non = np.random.default_rng(seed).choice(np.where(y == 0)[0], len(fog), replace=False)
        idx = np.r_[fog, non]
        Xb, yb, pb = F[idx], y[idx], patients[idx]
        tr, te = train_test_split(np.arange(len(idx)), test_size=0.2, stratify=yb,
                                  random_state=seed)
        for name, make in MODELS.items():
            proba = make().fit(Xb[tr], yb[tr]).predict_proba(Xb[te])[:, 1]
            rows[name]["random_split"].append(scores(yb[te], proba))
            held_out = np.zeros(len(idx))
            for a, b in GroupKFold(5).split(Xb, yb, pb):
                clf = make().fit(Xb[a], yb[a])
                held_out[b] = clf.predict_proba(Xb[b])[:, 1]
                if name == "XGBoost":
                    importance += clf.feature_importances_
            rows[name]["patient_split"].append(scores(yb, held_out))
    result = {"fog_windows": int(len(fog)), "non_fog_windows_available": int((y == 0).sum()),
              "balanced_windows": int(2 * len(fog)), "seeds": seeds, "models": {}}
    for name, splits in rows.items():
        result["models"][name] = {}
        for split, vals in splits.items():
            auc_, acc, f1 = np.mean(vals, axis=0)
            result["models"][name][split] = {
                "roc_auc": round(float(auc_), 3), "accuracy": round(float(acc), 3),
                "fog_f1": round(float(f1), 3)}
            print(f"{name:14s} {split:14s} ROC-AUC={auc_:.3f}  accuracy={acc:.3f}  FOG F1={f1:.3f}")
    with open(os.path.join(out, "baseline_metrics.json"), "w") as f:
        json.dump(result, f, indent=2)
    plot_importance(names, importance / importance.sum(), out, "XGBoost on real Daphnet windows: top features")


def plot_importance(names, values, out, title):
    top = sorted(zip(names, values), key=lambda t: -t[1])[:12]
    plt.figure(figsize=(7, 5))
    plt.barh([k for k, _ in top][::-1], [v for _, v in top][::-1], color="#f9ab00")
    plt.title(title)
    plt.tight_layout(); plt.savefig(os.path.join(out, "xgb_feature_importance.png"), dpi=130)
    print("Top features:", [k for k, _ in top[:5]])


def run_synthetic(out):
    print("SYNTHETIC smoke test: these scores say nothing about real FOG detection.")
    X, y = synth_windows()
    F, names = extract(X)
    Xtr, Xte, ytr, yte = train_test_split(F, y, test_size=0.25, stratify=y, random_state=0)
    clf = MODELS["XGBoost"]().fit(Xtr, ytr)
    pred = clf.predict(Xte)
    print(classification_report(yte, pred, target_names=["Non-FOG", "FOG"], zero_division=0))
    plot_importance(names, clf.feature_importances_, out, "XGBoost smoke test (SYNTHETIC data)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows_dir", help="Output of 01_sliding_windows.py (real data)")
    ap.add_argument("--out", default="advanced/outputs")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.windows_dir:
        run_real(a.windows_dir, a.out)
    else:
        run_synthetic(a.out)


if __name__ == "__main__":
    main()

# Freezing of Gait Detection — Multi-Branch CNN on Gramian Angular Field Images

[![CI](https://github.com/genellejenkins1/freezing-of-gait/actions/workflows/ci.yml/badge.svg)](https://github.com/genellejenkins1/freezing-of-gait/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)

Detecting **Freezing of Gait (FOG)** episodes in Parkinson's patients from wearable
accelerometer data. Tri-axial signals from ankle, thigh, and trunk sensors are
windowed, transformed into **Gramian Angular Field (GAF)** images, and classified by
a **multi-branch convolutional neural network** (one branch per sensor location) in
TensorFlow/Keras.

> ASU individual capstone project (Aug 2024 – May 2025). Dataset: the public
> **Daphnet Freezing of Gait** dataset (Bächlin et al.).

---

## Why GAF + multi-branch CNN?
FOG is a short, intermittent, highly **class-imbalanced** event. Encoding each
30-step window as a GAF image turns the temporal correlation structure into a 2-D
pattern a CNN can learn, and giving each sensor location (ankle / thigh / trunk) its
own convolutional branch lets the network weigh sensors independently before fusing
them.

![Example GAF images](docs/sample_gaf/S01R01_Thigh_GAF_full.png)

---

## Screenshots

**Downsampled model — confusion matrix** (best-balanced strategy, FOG F1=0.75):

![Confusion Matrix](results/DownsampledModel/DownsampledModel_ConfusionMatrix.png)

**Downsampled model — ROC curve** (AUC=0.85):

![ROC Curve](results/DownsampledModel/DownsampledModel_ROC.png)

**XGBoost baseline — top engineered features** (freeze index dominates, as expected from domain literature):

![XGBoost Feature Importance](advanced/outputs/xgb_feature_importance.png)

---

## Pipeline

Run in order (`pipeline/`):

| Step | Script | What it does |
|---|---|---|
| 1 | `01_sliding_windows.py` | Segment raw accelerometer streams into fixed sliding windows, labeled FOG / non-FOG |
| 2a | `02a_downsample_nonfog.py` | Balance classes by downsampling the majority (non-FOG) windows |
| 2b | `02b_upsample_fog.py` | Alternative balancing: upsample the minority (FOG) windows |
| 3 | `03_gaf_images.py` | Convert each windowed signal into a GAF image per sensor |
| 4 | `04_train_cnn.py` | Train the multi-branch CNN (memory-efficient streamed `.npz` training) |
| 5 | `05_evaluate.py` | Confusion matrix, ROC, PR curve, classification report, misclassified examples |

`util_plot_fog_annotation.py` overlays ground-truth FOG intervals on raw signal for QA.

```bash
pip install -r requirements.txt
# 1. download the Daphnet dataset, then:
python pipeline/01_sliding_windows.py
python pipeline/02a_downsample_nonfog.py     # or 02b for the upsampled variant
python pipeline/03_gaf_images.py
python pipeline/04_train_cnn.py --data_dir preprocessed_numpy --save_dir models
python pipeline/05_evaluate.py
```

---

## Repository layout

```
pipeline/      clean, numbered workflow (01 preprocess -> 05 evaluate)
advanced/      XGBoost baseline, Grad-CAM, PyTorch CNN, 1D sequence models, LLM explainer
results/       evaluation plots + classification reports (real outputs)
docs/          sample GAF images + final capstone report
data/          Daphnet dataset zip (public; cite Bachlin et al.)
experimental/  earlier iterations & exploratory scripts (provenance)
```

Unzip `data/daphnet_freezing_of_gait.zip` before running the pipeline.

## Results — sampling-strategy comparison

The core experiment compares three class-balancing strategies on the same multi-branch
CNN. Reports and plots are in [`results/`](results/).

| Strategy | Test windows | Accuracy | FOG precision | FOG recall | FOG F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| **Downsampled** | 640 | **0.76** | 0.75 | **0.75** | **0.75** | **0.85** |
| Hybrid | 608 | 0.75 | 0.68 | 0.63 | 0.65 | 0.83 |
| Upsampled | 11,488 | 0.72 | 0.75 | 0.62 | 0.68 | 0.82 |

**Takeaway.** Downsampling gave the most *balanced* FOG detection (precision and recall
both ~0.75). Upsampling held FOG precision high but cost recall (more missed freezes),
and the hybrid sat between them. For a fall-risk application where **missing a freeze is
costly**, the downsampled model's higher recall is the safer operating point.

See per-model `*_ROC.png`, `*_PR_Curve.png`, `*_ConfusionMatrix.png`, and
`*_Misclassified.png` in `results/`.

---

## Model
`04_train_cnn.py` builds a multi-branch CNN (192×192×3 GAF inputs per sensor) with
`Conv2D → BatchNorm → MaxPool` blocks per branch, `GlobalAveragePooling`, concatenation,
and dense layers with dropout and L2 regularization. Training uses class weighting,
`ReduceLROnPlateau`, and `EarlyStopping`, and streams `.npz` chunks to keep memory
bounded on large image sets.

## Error analysis & tradeoffs
- **Class imbalance** is the central challenge; the three-way sampling study above is
  the direct response to it.
- **Sensor noise / inter-subject variability** — real-world accelerometer signal is
  noisy and varies by patient; the misclassified-example plots (`*_Misclassified.png`)
  were used to inspect failure modes.
- **Test-set size differs by strategy** because down/upsampling change the evaluable
  population — accuracy is therefore compared alongside per-class F1, not alone.

## Data & reproducibility notes
- The raw Daphnet dataset, generated GAF images (~600k), windowed pickles, and the
  virtualenv are **excluded via `.gitignore`** — they are regenerated by the pipeline.
  (The original working folder committed all of these; this clean copy does not.)
- Download Daphnet from the UCI Machine Learning Repository and cite Bächlin et al.

## Run it for real (GPU) + live demo

- **Train & evaluate on a free GPU**: open [`notebooks/train_and_eval_colab.ipynb`](notebooks/train_and_eval_colab.ipynb) in Google Colab (Runtime → GPU). It builds windows + GAF images, trains the CNN, and produces the real metrics + Grad-CAM heatmaps to paste back into this README.
- **Interactive demo**: [`app/gradio_demo.py`](app/gradio_demo.py) classifies an uploaded GAF image with a Grad-CAM overlay; deploy to Hugging Face Spaces ([`app/README_SPACE.md`](app/README_SPACE.md)) for a clickable portfolio link.

## Advanced ML modules

Beyond the TensorFlow CNN, [`advanced/`](advanced/) adds a **classical XGBoost baseline** on engineered features (freeze index, spectral entropy), **Grad-CAM** interpretability, a **PyTorch** reimplementation of the multi-branch CNN, **1D Bi-LSTM / Transformer** sequence models on the raw signal, and an **LLM explainer** (`llm_explainer.py`) that combines SHAP feature importances with GPT-4o / Claude to produce per-window clinical natural-language explanations. See [`advanced/README.md`](advanced/README.md).

## Not a medical device
Research and education only.

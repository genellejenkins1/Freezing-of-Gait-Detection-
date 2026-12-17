# Freezing of Gait Detection — Multi-Branch CNN on Gramian Angular Field Images

[![CI](https://github.com/genellejenkins1/Freezing-of-Gait-Detection-/actions/workflows/ci.yml/badge.svg)](https://github.com/genellejenkins1/Freezing-of-Gait-Detection-/actions/workflows/ci.yml)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)

Detecting **Freezing of Gait (FOG)** episodes in Parkinson's patients from wearable
accelerometer data. Tri-axial signals from ankle, thigh, and trunk sensors are
windowed, transformed into **Gramian Angular Field (GAF)** images, and classified by
a **multi-branch convolutional neural network** (one branch per accelerometer axis: X, Y, Z)
in TensorFlow/Keras.

> ASU individual capstone project (Aug 2024 – May 2025). Dataset: the public
> **Daphnet Freezing of Gait** dataset (Bächlin et al.).

---

## Why GAF + multi-branch CNN?
FOG is a short, intermittent, highly **class-imbalanced** event. Encoding each
3-second window (192 samples at 64 Hz) as a GAF image turns the temporal correlation
structure into a 2-D pattern a CNN can learn. Each sample is one window from one sensor
(ankle, thigh, or trunk), and each axis (X / Y / Z) gets its own convolutional branch, so
the network learns direction-specific patterns before fusing them.

![Example GAF image of a full recording](docs/sample_gaf/S01R01_Thigh_GAF_full.png)

*GAF of one full recording, for illustration. The model uses one image per axis for each 3-second window.*

---

## Screenshots

**Downsampled model — confusion matrix** (FOG F1=0.75, capstone validation set):

![Confusion Matrix](results/DownsampledModel/DownsampledModel_ConfusionMatrix.png)

**Downsampled model — ROC curve** (AUC=0.85):

![ROC Curve](results/DownsampledModel/DownsampledModel_ROC.png)

**XGBoost baseline — top engineered features on real Daphnet windows** (signal spread and the freeze index rank highest):

![XGBoost Feature Importance](results/Baselines/xgb_feature_importance.png)

---

## Pipeline

Run in order (`pipeline/`):

| Step | Script | What it does |
|---|---|---|
| 1 | `01_sliding_windows.py` | Cut raw accelerometer streams into 3-second windows, labeled FOG / non-FOG |
| 2 | `02_gaf_images.py` | Convert each window into three GAF images (X, Y, Z) |
| 3a | `03a_downsample_nonfog.py` | Balance classes 1:1 by downsampling non-FOG windows |
| 3b | `03b_upsample_fog.py` | Alternative: augment the FOG windows |
| 3c | `03c_hybrid.py` | Alternative: 40% FOG / 60% non-FOG |
| 3d | `03d_make_npz_chunks.py` | Pack the balanced set into `.npz` chunks for streaming |
| 4 | `04_train_cnn.py` | Train the multi-branch CNN |
| 5 | `05_evaluate.py` | Confusion matrix, ROC, PR curve, classification report, bootstrapped confidence intervals |

`04_train_cnn_wandb.py` is the same training run with Weights & Biases tracking, and
`wandb_sweep.yaml` configures a sweep. `util_plot_fog_annotation.py` overlays ground-truth
FOG intervals on raw signal for QA.

```bash
pip install -r requirements.txt
unzip data/daphnet_freezing_of_gait.zip
python pipeline/01_sliding_windows.py --data_dir dataset_fog_release/dataset --output_dir windows
python pipeline/02_gaf_images.py --pickle_dir windows --output_dir gaf_images
python pipeline/03a_downsample_nonfog.py --input_dir gaf_images --output_dir gaf_downsampled
python pipeline/03d_make_npz_chunks.py --data_dir gaf_downsampled --output_dir preprocessed_numpy
python pipeline/04_train_cnn.py --data_dir preprocessed_numpy --save_dir models --model_name fog_cnn.h5
python pipeline/05_evaluate.py --model models/fog_cnn.h5 --val_dir gaf_downsampled/valid --output_dir eval_outputs
python advanced/xgboost_baseline.py --windows_dir windows --out results/Baselines
pytest tests/
```

---

## Repository layout

```
pipeline/      clean, numbered workflow (01 preprocess -> 05 evaluate)
tests/         triplet, label, and Grad-CAM checks
advanced/      XGBoost and Random Forest baselines, Grad-CAM, PyTorch CNN, 1D sequence models, LLM explainer
results/       evaluation plots + classification reports (real outputs)
docs/          sample GAF images + final capstone report
data/          Daphnet dataset zip (public; cite Bachlin et al.)
experimental/  earlier iterations & exploratory scripts (provenance)
```

## Results

### CNN: class-balancing comparison (capstone, May 2025)

The core experiment compares three class-balancing strategies on the same multi-branch
CNN. Reports and plots are in [`results/`](results/).

| Strategy | Validation windows | Accuracy | FOG precision | FOG recall | FOG F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| **Downsampled** | 640 | **0.76** | 0.75 | **0.75** | **0.75** | **0.85** |
| Hybrid | 608 | 0.75 | 0.68 | 0.63 | 0.65 | 0.83 |
| Upsampled | 11,488 | 0.72 | 0.75 | 0.62 | 0.68 | 0.82 |

**Takeaway.** Downsampling gave the highest scores, with FOG precision and recall both at
0.75. The hybrid and upsampled models missed more freezes. Where **missing a freeze is
costly**, the downsampled model is the better starting point. (The final report favored the
hybrid model for its smoother training curves and more realistic class mix.)

### Baselines on engineered features (added December 2026)

XGBoost and Random Forest on 24 time- and frequency-domain features per window, using the
same real windows, balanced 1:1. Averaged over 5 random downsamplings
([`baseline_metrics.json`](results/Baselines/baseline_metrics.json)).

| Model | Split | Accuracy | FOG F1 | ROC-AUC |
|---|---|---|---|---|
| **XGBoost** | Random windows (like the CNN) | 0.89 | 0.89 | **0.95** |
| Random Forest | Random windows (like the CNN) | 0.88 | 0.89 | 0.95 |
| **XGBoost** | Held-out patients | 0.78 | 0.77 | **0.87** |
| Random Forest | Held-out patients | 0.79 | 0.78 | 0.86 |

**Takeaway.** On this small dataset (1,668 FOG windows), features built from domain knowledge
beat the image-based CNN on a similar random split. The held-out-patient rows are the better
guide to how a model would do on someone new.

### Limits of these results

- **The CNN scores are not from held-out patients.** Windows were split at random, so the same
  patient, and the same moment seen by another sensor, can be in both training and validation.
  The validation set was also used for early stopping. Expect lower scores on new patients.
- **The CNN scores predate a fix.** The capstone data generator shuffled single images instead
  of whole X/Y/Z triplets, so a sample could mix axes from different windows. The code is fixed
  and tested, but the CNN has not been retrained, so the table shows the original capstone results.
- **The upsampled validation set is not all original windows.** It lists 5,554 FOG windows, more
  than the 1,668 in the dataset, so it includes repeated or augmented copies.
- The three validation sets differ in size and class mix, so compare strategies with care.

---

## Model
`04_train_cnn.py` builds a multi-branch CNN (one 192×192×3 GAF input per axis) with
`Conv2D → MaxPool → BatchNorm` blocks per branch, `GlobalAveragePooling`, concatenation,
and dense layers with dropout and L2 regularization. Classes are balanced by resampling (step 3)
rather than class weights. Training uses `ReduceLROnPlateau` and `EarlyStopping`, and
streams `.npz` chunks to keep memory bounded on large image sets.

## Error analysis & tradeoffs
- **Class imbalance** is the central challenge; the three-way sampling study above is
  the direct response to it.
- **Sensor noise / inter-subject variability** — real-world accelerometer signal is
  noisy and varies by patient; the misclassified-example plots (`*_Misclassified.png`)
  were used to inspect failure modes.

## Data & reproducibility notes
- The Daphnet dataset zip is in `data/`: 10 patients, 17 recordings. Cite Bächlin et al. (2010).
- Unzipped data, windows, GAF images, and trained models are regenerated by the pipeline and
  **excluded via `.gitignore`**.

## Run it for real (GPU) + live demo

- **Train & evaluate on a free GPU**: open [`notebooks/train_and_eval_colab.ipynb`](notebooks/train_and_eval_colab.ipynb) in Google Colab (Runtime → GPU). It builds windows and GAF images, trains the CNN, and produces metrics and a Grad-CAM heatmap.
- **Interactive demo**: [`app/gradio_demo.py`](app/gradio_demo.py) classifies one window from its X, Y, and Z GAF images and shows a Grad-CAM overlay. It needs a trained model (not included); see [`app/README_SPACE.md`](app/README_SPACE.md) to host it on Hugging Face Spaces.

## Advanced ML modules

Beyond the TensorFlow CNN, [`advanced/`](advanced/) adds **XGBoost and Random Forest baselines** on engineered features (freeze index, spectral entropy), **Grad-CAM** interpretability, a **PyTorch** version of the multi-branch CNN, and **1D Bi-LSTM / Transformer** models for the raw signal. The PyTorch models are checked with forward passes in CI but have not been trained. `llm_explainer.py` is a prototype that turns SHAP-style feature contributions into a plain-language explanation with GPT-4o mini or Claude; its demo uses simulated values. See [`advanced/README.md`](advanced/README.md).

## Not a medical device
Research and education only.

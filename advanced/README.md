# Freezing of Gait: advanced ML modules

Extensions beyond the TensorFlow multi-branch CNN.

| Module | File | What it does | Status |
|---|---|---|---|
| Classical baselines | `xgboost_baseline.py` | XGBoost and Random Forest on time/frequency features, including the freeze index | Scored on the real Daphnet windows |
| Grad-CAM | `gradcam.py` | Heatmap of the GAF regions behind a prediction, one axis branch at a time | Tested; needs a trained model |
| PyTorch CNN | `pytorch_cnn.py` | PyTorch version of the multi-branch CNN | Forward pass checked in CI; not trained |
| 1D sequence models | `seq_models_1d.py` | Bi-LSTM and Transformer on the raw signal | Forward pass checked in CI; not trained |
| LLM explainer | `llm_explainer.py` | Plain-language explanation of feature contributions | Prototype; demo uses simulated values |

```bash
python advanced/xgboost_baseline.py --windows_dir windows --out results/Baselines
python advanced/pytorch_cnn.py --smoke
python advanced/seq_models_1d.py --smoke
python advanced/llm_explainer.py --demo
python advanced/gradcam.py --model models/fog_cnn.h5 --images win_x_1.png win_y_1.png win_z_1.png --axis x
```

## Why each matters
- **Baselines** show what domain features (notably the Bächlin **freeze index**, power in
  3–8 Hz ÷ 0.5–3 Hz) achieve before reaching for a CNN. Here they beat it: 0.95 ROC-AUC on a
  random split, and 0.87 on held-out patients. See the main README for the comparison.
- **Grad-CAM** shows which temporal correlations drove a FOG call.
- **1D sequence models** would test whether the raw signal competes with GAF images.

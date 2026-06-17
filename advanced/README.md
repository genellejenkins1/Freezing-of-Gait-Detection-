# Freezing of Gait — Advanced ML modules

Extensions that broaden the modeling story beyond the TensorFlow multi-branch CNN.

| Module | File | Skills showcased | Status |
|---|---|---|---|
| Classical baseline (XGBoost) | `xgboost_baseline.py` | feature engineering (time/freq domain, freeze index), gradient boosting, baselining | runs |
| Grad-CAM explainability | `gradcam.py` | CNN interpretability (TensorFlow, tf.GradientTape) | code complete, compiles* |
| PyTorch CNN reimplementation | `pytorch_cnn.py` | PyTorch, multi-branch nn.Module design | compiles; `--smoke` runs forward pass* |
| 1D sequence models (Bi-LSTM / Transformer) | `seq_models_1d.py` | PyTorch, LSTM + self-attention on raw signal | compiles; `--smoke` runs forward pass* |

\* The deep-learning modules require `torch` / `tensorflow`, which could not be installed
in the build sandbox (the PyTorch CUDA wheel is blocked by the proxy). They are
syntax-verified; run the smoke tests locally to confirm the forward passes:

```bash
pip install torch torchvision tensorflow xgboost scipy scikit-learn matplotlib
python advanced/xgboost_baseline.py                 # full run, prints metrics + plot
python advanced/pytorch_cnn.py --smoke              # builds multi-branch CNN, forward pass
python advanced/seq_models_1d.py --smoke            # BiLSTM + Transformer forward pass
python advanced/gradcam.py --model models/fog_cnn.h5 \
    --image docs/sample_gaf/S01R01_Thigh_GAF_full.png --last-conv conv2d_5
```

## Why each matters
- **XGBoost baseline** establishes what classical ML on domain features (notably the
  Bächlin **freeze index**, power in 3–8 Hz ÷ 0.5–3 Hz) achieves before reaching for a
  CNN — and indeed the freeze-index features dominate importance. *(On the synthetic
  demo the classes are cleanly separable, so the score is near-perfect; expect realistic
  numbers on real Daphnet data.)*
- **Grad-CAM** turns the CNN from a black box into something a clinician can inspect —
  showing which GAF regions (i.e., which temporal correlations) drove a FOG call.
- **PyTorch CNN** mirrors the Keras model so the project demonstrates both frameworks.
- **1D sequence models** test whether modeling the raw signal directly (LSTM /
  Transformer) competes with the GAF-image approach.

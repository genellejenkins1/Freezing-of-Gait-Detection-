"""
seq_models_1d.py
----------------
Sequence models that classify FOG directly from the raw tri-axial accelerometer
window (no GAF image step): a Bi-LSTM and a small Transformer encoder. Lets you
compare image-based (CNN) vs. sequence-based modeling on the same task.

Demonstrates PyTorch + modern sequence modeling (LSTM, self-attention).

Usage:
    python advanced/seq_models_1d.py --model lstm --epochs 20   # needs windowed .npy data
    python advanced/seq_models_1d.py --smoke
"""
import argparse, math
import torch
import torch.nn as nn

N_CH = 9         # 3 sensors x 3 axes
WIN = 128


class BiLSTM(nn.Module):
    def __init__(self, n_ch=N_CH, hidden=64, n_classes=2):
        super().__init__()
        self.lstm = nn.LSTM(n_ch, hidden, 2, batch_first=True,
                            bidirectional=True, dropout=0.2)
        self.head = nn.Linear(hidden * 2, n_classes)

    def forward(self, x):                      # x: (B, WIN, n_ch)
        out, _ = self.lstm(x)
        return self.head(out[:, -1, :])


class TransformerClassifier(nn.Module):
    def __init__(self, n_ch=N_CH, d_model=64, heads=4, layers=2, n_classes=2):
        super().__init__()
        self.proj = nn.Linear(n_ch, d_model)
        self.pos = nn.Parameter(torch.randn(1, WIN, d_model) * 0.02)
        enc = nn.TransformerEncoderLayer(d_model, heads, d_model * 2,
                                         dropout=0.1, batch_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, n_classes))

    def forward(self, x):                      # x: (B, WIN, n_ch)
        h = self.proj(x) + self.pos[:, :x.size(1)]
        h = self.enc(h)
        return self.head(h.mean(dim=1))        # mean-pool over time


def smoke():
    x = torch.randn(8, WIN, N_CH)
    for name, m in [("BiLSTM", BiLSTM()), ("Transformer", TransformerClassifier())]:
        out = m(x)
        p = sum(t.numel() for t in m.parameters())
        print(f"OK {name}: (8,{WIN},{N_CH}) -> {tuple(out.shape)} | {p:,} params")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["lstm", "transformer"], default="lstm")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        smoke(); return
    raise SystemExit("Load windowed .npy data (B,128,9) to train; use --smoke to verify.")


if __name__ == "__main__":
    main()

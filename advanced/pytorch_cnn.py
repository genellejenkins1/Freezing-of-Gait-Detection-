"""
pytorch_cnn.py
--------------
Multi-branch CNN for FOG detection, reimplemented in PyTorch (the original is
TensorFlow/Keras). One convolutional branch per accelerometer axis (X/Y/Z),
each consuming a GAF image, fused by concatenation before classification.

The architecture is checked with a forward pass; a training loop is not included yet.

Usage:
    python advanced/pytorch_cnn.py --smoke      # build + forward pass on random tensors
"""
import argparse
import torch
import torch.nn as nn

IMG = 192


class AxisBranch(nn.Module):
    def __init__(self, ch=3):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o),
                                 nn.ReLU(), nn.MaxPool2d(2))
        self.net = nn.Sequential(block(ch, 32), block(32, 64), block(64, 128),
                                 nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, x):
        return self.net(x)            # -> (B, 128)


class MultiBranchCNN(nn.Module):
    def __init__(self, n_axes=3, n_classes=2):
        super().__init__()
        self.branches = nn.ModuleList([AxisBranch() for _ in range(n_axes)])
        self.head = nn.Sequential(
            nn.Linear(128 * n_axes, 128), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(128, n_classes))

    def forward(self, xs):
        """xs: list of n_axes tensors, each (B, 3, 192, 192)."""
        feats = [b(x) for b, x in zip(self.branches, xs)]
        return self.head(torch.cat(feats, dim=1))


def smoke():
    model = MultiBranchCNN()
    xs = [torch.randn(4, 3, IMG, IMG) for _ in range(3)]
    out = model(xs)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"OK forward pass: input 3x(4,3,{IMG},{IMG}) -> logits {tuple(out.shape)} "
          f"| {n_params:,} params")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="forward pass on random tensors")
    ap.parse_args()
    smoke()


if __name__ == "__main__":
    main()

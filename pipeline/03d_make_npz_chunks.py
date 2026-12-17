"""
03d_make_npz_chunks.py
----------------------
Packs the train/valid GAF triplets into compressed .npz chunks (keys: x, y, z, labels),
which 04_train_cnn.py and 04_train_cnn_wandb.py stream during training.

Usage:
    python pipeline/03d_make_npz_chunks.py --data_dir gaf_downsampled --output_dir preprocessed_numpy

Author: Genelle Jenkins
"""

import argparse
import os
import random

import numpy as np
from tensorflow.keras.preprocessing.image import img_to_array, load_img

IMG_HEIGHT, IMG_WIDTH = 192, 192


def collect_triplets(split_path):
    """Return (x, y, z, label) for every window that has all three axis images."""
    triplets = []
    for root, _, files in os.walk(split_path):
        for f in sorted(files):
            for label in (0, 1):
                suffix = f"_x_{label}.png"
                if f.endswith(suffix):
                    base = os.path.join(root, f[: -len(suffix)])
                    paths = [f"{base}_{axis}_{label}.png" for axis in "xyz"]
                    if all(os.path.exists(p) for p in paths):
                        triplets.append((*paths, label))
    return triplets


def load(path):
    return img_to_array(load_img(path, target_size=(IMG_HEIGHT, IMG_WIDTH))) / 255.0


def main():
    ap = argparse.ArgumentParser(description="Pack GAF triplets into .npz chunks")
    ap.add_argument("--data_dir", required=True, help="Folder with train/ and valid/")
    ap.add_argument("--output_dir", required=True, help="Where to write the chunks")
    ap.add_argument("--chunk_size", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    for split in ("train", "valid"):
        triplets = collect_triplets(os.path.join(args.data_dir, split))
        random.Random(args.seed).shuffle(triplets)   # mix classes across chunks
        for i in range(0, len(triplets), args.chunk_size):
            chunk = triplets[i:i + args.chunk_size]
            path = os.path.join(args.output_dir, f"{split}_chunk_{i // args.chunk_size:04d}.npz")
            np.savez_compressed(
                path,
                x=np.array([load(t[0]) for t in chunk]),
                y=np.array([load(t[1]) for t in chunk]),
                z=np.array([load(t[2]) for t in chunk]),
                labels=np.array([t[3] for t in chunk]),
            )
            print(f"Saved {path} with {len(chunk)} triplets")


if __name__ == "__main__":
    main()

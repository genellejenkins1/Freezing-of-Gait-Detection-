"""Checks that X/Y/Z triplets and labels stay together through the pipeline."""
import importlib.util
import os
import pickle
import subprocess
import sys

import numpy as np
import pytest
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "advanced"))


def load(path):
    spec = importlib.util.spec_from_file_location("mod", os.path.join(ROOT, path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(script, *args):
    subprocess.run([sys.executable, os.path.join(ROOT, "pipeline", script), *map(str, args)],
                   check=True)


@pytest.fixture
def gaf_dir(tmp_path):
    """20 FOG and 60 non-FOG windows. Pixel colour encodes window id, axis, and label."""
    d = tmp_path / "gaf" / "S01R01" / "ankle"
    d.mkdir(parents=True)
    for w in range(80):
        label = int(w < 20)
        for k, axis in enumerate("xyz"):
            Image.new("RGB", (192, 192), (w, k * 100, label * 200)).save(
                d / f"S01R01_ankle_w{w}_{axis}_{label}.png")
    return tmp_path / "gaf"


def check_triplets(x, y, z, labels):
    for k, imgs in enumerate((x, y, z)):
        px = np.round(np.asarray(imgs)[:, 0, 0] * 255).astype(int)
        assert (px[:, 1] == k * 100).all()                          # right axis per branch
        assert (px[:, 2] == np.asarray(labels) * 200).all()         # image matches label
        if k:
            assert (px[:, 0] == first).all()                        # same window on all axes
        first = px[:, 0]


def test_evaluation_generator_keeps_triplets(gaf_dir):
    gen = load("pipeline/05_evaluate.py").MultiBranchDataGenerator(str(gaf_dir), batch_size=32)
    n = 0
    for i in range(len(gen)):
        inputs, labels = gen[i]
        check_triplets(inputs["input_x"], inputs["input_y"], inputs["input_z"], labels)
        n += len(labels)
    assert n == 80                                                  # no windows dropped


def test_capstone_training_generator_keeps_triplets(gaf_dir):
    gen = load("experimental/CNNModel4.py").MultiBranchDataGenerator(str(gaf_dir), batch_size=16)
    for i in range(len(gen)):
        inputs, labels = gen[i]
        check_triplets(inputs["input_x"], inputs["input_y"], inputs["input_z"], labels)


@pytest.mark.parametrize("script,flag", [("03a_downsample_nonfog.py", "--input_dir"),
                                         ("03b_upsample_fog.py", "--source_dir"),
                                         ("03c_hybrid.py", "--input_dir")])
def test_balancing_scripts_keep_both_classes(gaf_dir, tmp_path, script, flag):
    out = tmp_path / "balanced"
    run(script, flag, gaf_dir, "--output_dir", out)
    for split in ("train", "valid"):
        names = [f for _, _, files in os.walk(out / split) for f in files]
        assert any(f.endswith("_x_1.png") for f in names), f"no FOG windows in {split}"
        assert any(f.endswith("_x_0.png") for f in names), f"no non-FOG windows in {split}"
        if split == "valid":
            assert not any("_aug_" in f for f in names)


def test_npz_chunks_keep_triplets(gaf_dir, tmp_path):
    run("03a_downsample_nonfog.py", "--input_dir", gaf_dir, "--output_dir", tmp_path / "bal")
    run("03d_make_npz_chunks.py", "--data_dir", tmp_path / "bal", "--output_dir", tmp_path / "npz")
    with np.load(tmp_path / "npz" / "train_chunk_0000.npz") as d:
        check_triplets(d["x"], d["y"], d["z"], d["labels"])


def test_window_labels(tmp_path):
    raw = np.zeros((192 * 3, 11))
    raw[:192, -1] = 1                      # all walking            -> non-FOG
    raw[192:384, -1] = [2] * 100 + [1] * 92  # more than half freezing -> FOG
    raw[384:, -1] = [2] * 50 + [1] * 142   # mixed, mostly walking   -> dropped
    labels = [w[1] for w in load("pipeline/01_sliding_windows.py").create_windows(raw, [1, 2, 3])]
    assert labels == ["non_fog", "fog"]


def test_gradcam_uses_each_axis_branch():
    from gradcam import gradcam, last_conv_layer
    model = load("pipeline/04_train_cnn.py").build_model()
    layers = {last_conv_layer(model, a) for a in "xyz"}
    assert len(layers) == 3
    inputs = [np.random.rand(1, 192, 192, 3) for _ in range(3)]
    p, cam = gradcam(model, inputs, "z")
    assert 0 <= p <= 1 and cam.shape == (192, 192)

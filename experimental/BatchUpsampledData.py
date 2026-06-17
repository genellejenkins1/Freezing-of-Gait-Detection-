import os
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# --- CONFIG ---
base_dir = "/Users/genellejenkins/Desktop/School/Capstone/slidingWindowGAFImages_Upsampled"
output_dir = "/Users/genellejenkins/Desktop/School/Capstone/preprocessed_numpy"
splits = ['train', 'valid']
img_height, img_width = 192, 192
chunk_size = 2000

os.makedirs(output_dir, exist_ok=True)

# --- Collect valid triplet sets ---
def collect_triplets(split_path):
    triplets = []
    for root, _, files in os.walk(split_path):
        files = sorted([f for f in files if f.endswith('.png')])
        by_prefix = {}
        for f in files:
            if "_x_" in f:
                label = f.split("_")[-1].split(".")[0]  # 0 or 1
                base = f.replace(f"_x_{label}.png", "")
                base_path = os.path.join(root, base)
                x = f"{base_path}_x_{label}.png"
                y = f"{base_path}_y_{label}.png"
                z = f"{base_path}_z_{label}.png"
                if all(os.path.exists(p) for p in [x, y, z]):
                    triplets.append((x, y, z, int(label)))
    return triplets

# --- Save one chunk at a time ---
def save_chunk(chunk, split, chunk_idx):
    X_x, X_y, X_z, Y = [], [], [], []
    for x_path, y_path, z_path, label in chunk:
        x_img = img_to_array(load_img(x_path, target_size=(img_height, img_width))) / 255.0
        y_img = img_to_array(load_img(y_path, target_size=(img_height, img_width))) / 255.0
        z_img = img_to_array(load_img(z_path, target_size=(img_height, img_width))) / 255.0
        X_x.append(x_img)
        X_y.append(y_img)
        X_z.append(z_img)
        Y.append(label)

    save_path = os.path.join(output_dir, f"{split}_chunk_{chunk_idx}.npz")
    np.savez_compressed(save_path, x=np.array(X_x), y=np.array(X_y), z=np.array(X_z), labels=np.array(Y))
    print(f"✅ Saved {save_path} with {len(X_x)} triplets.")

# --- Main logic ---
for split in splits:
    split_path = os.path.join(base_dir, split)
    print(f"📦 Processing {split} split...")
    triplets = collect_triplets(split_path)
    for i in range(0, len(triplets), chunk_size):
        chunk = triplets[i:i + chunk_size]
        save_chunk(chunk, split, i // chunk_size)

print("✅ All chunks saved successfully.")

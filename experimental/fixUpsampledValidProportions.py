import os
import random
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from PIL import Image

# === CONFIG ===
BASE_DIR = "/Users/genellejenkins/Desktop/School/Capstone/slidingWindowGAFImages"
VALID_OUT_DIR = "/Users/genellejenkins/Desktop/School/Capstone/slidingWindowGAFImages_Upsampled/valid"
AUGMENT_COUNT = 100
AUG_PER_FILE = 1

# === Set up augmentation ===
datagen = ImageDataGenerator(
    rotation_range=20,
    width_shift_range=0.1,
    height_shift_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)

# === Find non-FOG .png files ===
non_fog_images = []
for root, _, files in os.walk(BASE_DIR):
    for f in files:
        if f.endswith("_0.png"):
            non_fog_images.append(os.path.join(root, f))

# === Randomly sample ===
sampled_files = random.sample(non_fog_images, min(AUGMENT_COUNT, len(non_fog_images)))

# === Augment and save ===
counter = 0
for file_path in sampled_files:
    rel_path = os.path.relpath(file_path, BASE_DIR)
    target_dir = os.path.join(VALID_OUT_DIR, os.path.dirname(rel_path))
    os.makedirs(target_dir, exist_ok=True)

    # Load image
    img = load_img(file_path)
    img_array = img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)

    # Use a generator to produce new images
    aug_iter = datagen.flow(img_array, batch_size=1)

    for i in range(AUG_PER_FILE):
        augmented = next(aug_iter)[0].astype(np.uint8)
        augmented_img = Image.fromarray(augmented)

        # Force correct filename to end with _0.png for Non-FOG
        original_base = os.path.splitext(os.path.basename(file_path))[0]
        save_name = f"{original_base}_aug_{i}_0.png"
        save_path = os.path.join(target_dir, save_name)

        augmented_img.save(save_path)

print(f"✅ Saved {AUGMENT_COUNT * AUG_PER_FILE} augmented non-FOG images to {VALID_OUT_DIR}")

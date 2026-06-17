import glob
import numpy as np

train_count = 0
for file in glob.glob("/Users/genellejenkins/Desktop/School/Capstone/preprocessed_numpy/train_chunk_*.npz"):
    data = np.load(file)
    train_count += len(data['labels'])

val_count = 0
for file in glob.glob("/Users/genellejenkins/Desktop/School/Capstone/preprocessed_numpy/valid_chunk_*.npz"):
    data = np.load(file)
    val_count += len(data['labels'])

print(f"Train samples: {train_count}")
print(f"Validation samples: {val_count}")
print(f"Train steps: {train_count // 32}")
print(f"Val steps: {val_count // 32}")

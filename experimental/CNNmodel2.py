import os
import random
import shutil
import numpy as np
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, GlobalAveragePooling2D, Dense, Dropout, BatchNormalization, concatenate
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator, load_img, img_to_array
from tensorflow.keras.utils import Sequence
from tensorflow.keras.regularizers import l2
import tensorflow as tf
from tensorflow.keras import backend as K

# Clear TensorFlow session to avoid conflicts
tf.keras.backend.clear_session()

# Constants
IMG_HEIGHT, IMG_WIDTH, CHANNELS = 192, 192, 3  # GAF images are in RGB (3 channels)
BATCH_SIZE = 32
FOG_LABEL_MAPPING = {'1': 1, '0': 0}  # Label based on GAF image filenames ending in _1 or _0
VALIDATION_SPLIT = 0.2  # 80/20 split for train/validation

# Paths
data_dir = '/Users/genellejenkins/Desktop/School/Capstone/slidingWindowGAFImages'  # Single directory containing all GAF images
train_dir = os.path.join(data_dir, 'train')
val_dir = os.path.join(data_dir, 'valid')

# Step 1: Split Data into Train and Validation Sets
def split_data(data_dir, train_dir, val_dir, validation_split=VALIDATION_SPLIT):
    print("Starting data split...")
    random.seed(42)  # For reproducibility
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    
    for session in os.listdir(data_dir):
        session_path = os.path.join(data_dir, session)
        if not os.path.isdir(session_path) or session in ['train', 'valid']:
            continue

        print(f"Processing session: {session}")
        
        # Create session subfolders in train and validation directories
        train_session_path = os.path.join(train_dir, session)
        val_session_path = os.path.join(val_dir, session)
        os.makedirs(train_session_path, exist_ok=True)
        os.makedirs(val_session_path, exist_ok=True)

        for accel_folder in ["ankle", "hip", "thigh"]:
            accel_path = os.path.join(session_path, accel_folder)
            if not os.path.isdir(accel_path):
                continue

            print(f"  Processing accelerometer data: {accel_folder}")

            train_accel_path = os.path.join(train_session_path, accel_folder)
            val_accel_path = os.path.join(val_session_path, accel_folder)
            os.makedirs(train_accel_path, exist_ok=True)
            os.makedirs(val_accel_path, exist_ok=True)

            # Group images by window ID to keep x, y, z images together
            windows = {}
            for file in os.listdir(accel_path):
                if file.endswith(".png"):
                    parts = file.split("_")
                    window_id = parts[2]      # Extract window number
                    fog_label = parts[4].split(".")[0]  # Fog annotation label: 1 or 0

                    # Group images by window ID
                    if window_id not in windows:
                        windows[window_id] = {'files': [], 'label': fog_label}
                    windows[window_id]['files'].append(file)

            # Convert windows to a list of dictionaries and shuffle
            windows_list = list(windows.values())
            random.shuffle(windows_list)

            # Split windows based on the validation ratio
            split_idx = int(len(windows_list) * (1 - validation_split))
            train_windows = windows_list[:split_idx]
            val_windows = windows_list[split_idx:]

            # Copy grouped images to respective train/validation folders
            for window in train_windows:
                for image in window['files']:
                    shutil.copy(os.path.join(accel_path, image), train_accel_path)
            for window in val_windows:
                for image in window['files']:
                    shutil.copy(os.path.join(accel_path, image), val_accel_path)
    print("Data split completed.")

# Execute the data split
split_data(data_dir, train_dir, val_dir)

# Define the f1_metric function before compiling the model
def f1_metric(y_true, y_pred):
    y_pred = tf.round(y_pred)
    tp = K.sum(K.round(K.clip(y_true * y_pred, 0, 1)))
    predicted_positives = K.sum(K.round(K.clip(y_pred, 0, 1)))
    possible_positives = K.sum(K.round(K.clip(y_true, 0, 1)))
    precision = tp / (predicted_positives + K.epsilon())
    recall = tp / (possible_positives + K.epsilon())
    return 2 * (precision * recall) / (precision + recall + K.epsilon())

def create_branch(input_shape):
    """Creates a single CNN branch for processing one GAF image with L2 regularization."""
    input_layer = Input(shape=input_shape)
    x = Conv2D(32, (3, 3), activation='relu', padding='same')(input_layer)
    x = MaxPooling2D((2, 2))(x)
    x = BatchNormalization()(x)
    
    x = Conv2D(64, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(0.001))(x)
    x = MaxPooling2D((2, 2))(x)
    x = BatchNormalization()(x)
    
    x = Conv2D(128, (3, 3), activation='relu', padding='same', kernel_regularizer=l2(0.001))(x)
    x = MaxPooling2D((2, 2))(x)
    x = BatchNormalization()(x)
    
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    
    # Additional dense layer to deepen the branch before concatenation
    x = Dense(64, activation='relu')(x)
    
    return input_layer, x

print("Defining CNN model branches...")
# Define the three input branches for X, Y, Z GAF images
input_x, branch_x = create_branch((IMG_HEIGHT, IMG_WIDTH, CHANNELS))
input_y, branch_y = create_branch((IMG_HEIGHT, IMG_WIDTH, CHANNELS))
input_z, branch_z = create_branch((IMG_HEIGHT, IMG_WIDTH, CHANNELS))

# Concatenate only high-level features from each branch
merged = concatenate([branch_x, branch_y, branch_z])

# Continue processing after concatenation with independent layers
x = Dense(64, activation='relu')(merged)
x = Dropout(0.5)(x)
output = Dense(1, activation='sigmoid')(x)  # Binary output for FOG or non-FOG

# Define the model with three inputs and one output
model = Model(inputs=[input_x, input_y, input_z], outputs=output)
print("Compiling model...")
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy', f1_metric])
model.summary()
print("Model compiled.")

# Step 3: Custom Data Generator with TensorFlow Dataset compatibility
class MultiBranchDataGenerator(Sequence):
    def __init__(self, image_dir, batch_size=BATCH_SIZE, img_height=IMG_HEIGHT, img_width=IMG_WIDTH, channels=CHANNELS, shuffle=True, augment=True):
        self.image_dir = image_dir
        self.batch_size = batch_size
        self.img_height = img_height
        self.img_width = img_width
        self.channels = channels
        self.shuffle = shuffle
        self.augment = augment
        self.image_paths, self.labels = self._load_image_paths_and_labels()
        self.datagen = ImageDataGenerator(
            width_shift_range=0.1 if self.augment else 0,
            height_shift_range=0.1 if self.augment else 0,
            rescale=1 / 255.0
        )
        self.on_epoch_end()
        print("Data generator initialized.")

    def _load_image_paths_and_labels(self):
        image_paths, labels = [], []
        for session in os.listdir(self.image_dir):
            session_path = os.path.join(self.image_dir, session)
            if not os.path.isdir(session_path):
                continue
            for accel_folder in ["ankle", "hip", "thigh"]:
                accel_path = os.path.join(session_path, accel_folder)
                if not os.path.isdir(accel_path):
                    continue
                for file in sorted(os.listdir(accel_path)):
                    if file.endswith(".png"):
                        label_str = file.split("_")[-1].split(".")[0]
                        label = FOG_LABEL_MAPPING.get(label_str, None)
                        if label is not None:
                            image_paths.append(os.path.join(accel_path, file))
                            labels.append(label)
        print("Loaded image paths and labels.")
        return image_paths, labels

    def __len__(self):
        return int(np.floor(len(self.image_paths) / (self.batch_size * 3)))

    def __getitem__(self, index):
        batch_x, batch_y = [], []
        for i in range(self.batch_size):
            idx = index * self.batch_size * 3 + i * 3
            x_image = self._load_image(self.image_paths[idx])
            y_image = self._load_image(self.image_paths[idx + 1])
            z_image = self._load_image(self.image_paths[idx + 2])
            batch_x.append([x_image, y_image, z_image])
            batch_y.append(self.labels[idx])

        x_images = tf.convert_to_tensor([x[0] for x in batch_x], dtype=tf.float32)
        y_images = tf.convert_to_tensor([x[1] for x in batch_x], dtype=tf.float32)
        z_images = tf.convert_to_tensor([x[2] for x in batch_x], dtype=tf.float32)
        labels = tf.convert_to_tensor(batch_y, dtype=tf.float32)

        return (x_images, y_images, z_images), labels

    def _load_image(self, path):
        image = load_img(path, target_size=(self.img_height, self.img_width))
        image = img_to_array(image)
        return self.datagen.standardize(image)

    def on_epoch_end(self):
        if self.shuffle:
            combined = list(zip(self.image_paths, self.labels))
            random.shuffle(combined)
            self.image_paths, self.labels = zip(*combined)

# Wrapping the generator into a TensorFlow dataset with .repeat()
def generator_to_dataset(generator, batch_size=BATCH_SIZE):
    def gen():
        for i in range(len(generator)):
            yield generator[i]

    output_signature = (
        (
            tf.TensorSpec(shape=(batch_size, IMG_HEIGHT, IMG_WIDTH, CHANNELS), dtype=tf.float32),
            tf.TensorSpec(shape=(batch_size, IMG_HEIGHT, IMG_WIDTH, CHANNELS), dtype=tf.float32),
            tf.TensorSpec(shape=(batch_size, IMG_HEIGHT, IMG_WIDTH, CHANNELS), dtype=tf.float32),
        ),
        tf.TensorSpec(shape=(batch_size,), dtype=tf.float32)
    )

    return tf.data.Dataset.from_generator(gen, output_signature=output_signature).repeat()

# Initialize data generators
print("Initializing data generators...")
train_generator = MultiBranchDataGenerator(image_dir=train_dir, batch_size=BATCH_SIZE, augment=True)
val_generator = MultiBranchDataGenerator(image_dir=val_dir, batch_size=BATCH_SIZE, augment=False)

# Convert generators to TensorFlow datasets with .repeat()
train_dataset = generator_to_dataset(train_generator, batch_size=BATCH_SIZE)
val_dataset = generator_to_dataset(val_generator, batch_size=BATCH_SIZE)

# Training the Model with Validation Data
try:
    print("Starting model training...")
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        steps_per_epoch=len(train_generator),
        validation_steps=len(val_generator),
        epochs=60
    )
    print("Training completed.")
except Exception as e:
    print(f"Training interrupted: {e}")
    tf.keras.backend.clear_session()  # Clear resources if training is interrupted

import os
import random
import shutil
import numpy as np
from tensorflow.keras.layers import Input, Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization, concatenate
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.utils import Sequence

# Constants
IMG_HEIGHT, IMG_WIDTH, CHANNELS = 192, 192, 3  # GAF images are in RGB (3 channels)
BATCH_SIZE = 32
FOG_LABEL_MAPPING = {'fog': 1, 'non_fog': 0}
VALIDATION_SPLIT = 0.2  # 80/20 split for train/validation


data_dir = '/Users/genellejenkins/Desktop/School/Capstone/slidingWindowGAFImages'  # Single directory containing all GAF images
train_dir = os.path.join(data_dir, 'train')
val_dir = os.path.join(data_dir, 'valid')

def split_data(data_dir, train_dir, val_dir, validation_split=VALIDATION_SPLIT):
    random.seed(42)  # For reproducibility
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    
    for session in os.listdir(data_dir):
        session_path = os.path.join(data_dir, session)
        if not os.path.isdir(session_path) or session in ['train', 'valid']:
            continue

        # Create session subfolders in train and validation directories
        train_session_path = os.path.join(train_dir, session)
        val_session_path = os.path.join(val_dir, session)
        os.makedirs(train_session_path, exist_ok=True)
        os.makedirs(val_session_path, exist_ok=True)

        for accel_folder in ["ankle", "hip", "thigh"]:
            accel_path = os.path.join(session_path, accel_folder)
            if not os.path.isdir(accel_path):
                continue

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
                    axis = parts[3]           # Axis: x, y, or z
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

# Execute the data split
split_data(data_dir, train_dir, val_dir)


# Step 2: Define the Multi-branch CNN Model
def create_branch(input_shape):
    """Creates a single CNN branch for processing one GAF image."""
    input_layer = Input(shape=input_shape)
    x = Conv2D(32, (3, 3), activation='relu', padding='same')(input_layer)
    x = MaxPooling2D((2, 2))(x)
    x = BatchNormalization()(x)
    
    x = Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = MaxPooling2D((2, 2))(x)
    x = BatchNormalization()(x)
    
    x = Conv2D(128, (3, 3), activation='relu', padding='same')(x)
    x = MaxPooling2D((2, 2))(x)
    x = BatchNormalization()(x)
    
    x = Flatten()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.5)(x)
    
    return input_layer, x

# Define the three input branches for X, Y, Z GAF images
input_x, branch_x = create_branch((IMG_HEIGHT, IMG_WIDTH, CHANNELS))
input_y, branch_y = create_branch((IMG_HEIGHT, IMG_WIDTH, CHANNELS))
input_z, branch_z = create_branch((IMG_HEIGHT, IMG_WIDTH, CHANNELS))

# Concatenate the branches
merged = concatenate([branch_x, branch_y, branch_z])
x = Dense(128, activation='relu')(merged)
x = Dropout(0.5)(x)
output = Dense(1, activation='sigmoid')(x)  # Binary output for FOG or non-FOG

# Define the model with three inputs and one output
model = Model(inputs=[input_x, input_y, input_z], outputs=output)
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

# Step 3: Custom Data Generator for multi-branch input
class MultiBranchDataGenerator(Sequence):
    def __init__(self, image_dir, batch_size=BATCH_SIZE, img_height=IMG_HEIGHT, img_width=IMG_WIDTH, channels=CHANNELS, shuffle=True):
        self.image_dir = image_dir
        self.batch_size = batch_size
        self.img_height = img_height
        self.img_width = img_width
        self.channels = channels
        self.shuffle = shuffle
        self.image_paths, self.labels = self._load_image_paths_and_labels()
        self.on_epoch_end()

    def _load_image_paths_and_labels(self):
        image_paths = []
        labels = []
        
        # Traverse through each session folder (e.g., S01R01)
        for session in os.listdir(self.image_dir):
            session_path = os.path.join(self.image_dir, session)
            if not os.path.isdir(session_path):
                continue

            # Traverse each accelerator folder within the session (e.g., ankle, hip, thigh)
            for accel_folder in ["ankle", "hip", "thigh"]:
                accel_path = os.path.join(session_path, accel_folder)
                if not os.path.isdir(accel_path):
                    continue

                # Add each image file along with the label
                for file in sorted(os.listdir(accel_path)):
                    if file.endswith(".png"):
                        label_str = file.split("_")[-1].split(".")[0]  # Assuming the format gives label at end (e.g., x_1.png)
                        label = FOG_LABEL_MAPPING.get(label_str, None)
                        if label is not None:
                            image_paths.append(os.path.join(accel_path, file))
                            labels.append(label)
        
        return image_paths, labels

    def __len__(self):
        return int(np.floor(len(self.image_paths) / (self.batch_size * 3)))  # 3 images per window

    def __getitem__(self, index):
        batch_x = []
        batch_y = []

        for i in range(self.batch_size):
            idx = index * self.batch_size * 3 + i * 3
            x_image = self._load_image(self.image_paths[idx])
            y_image = self._load_image(self.image_paths[idx + 1])
            z_image = self._load_image(self.image_paths[idx + 2])
            
            # Stack the three images as inputs for the three branches
            batch_x.append([x_image, y_image, z_image])
            batch_y.append(self.labels[idx])  # Each set of 3 images has the same label

        # Separate the list into three separate arrays for each branch
        x_images = np.array([x[0] for x in batch_x])
        y_images = np.array([x[1] for x in batch_x])
        z_images = np.array([x[2] for x in batch_x])
        labels = np.array(batch_y)

        return [x_images, y_images, z_images], labels

    def _load_image(self, path):
        image = load_img(path, target_size=(self.img_height, self.img_width))
        image = img_to_array(image)
        return image / 255.0  # Normalize to [0, 1]

    def on_epoch_end(self):
        if self.shuffle:
            combined = list(zip(self.image_paths, self.labels))
            np.random.shuffle(combined)
            self.image_paths, self.labels = zip(*combined)

# Step 4: Training the Model with Train and Validation Generators
train_generator = MultiBranchDataGenerator(image_dir=train_dir, batch_size=BATCH_SIZE)
val_generator = MultiBranchDataGenerator(image_dir=val_dir, batch_size=BATCH_SIZE)

history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=60
)

import os
import numpy as np
import pandas as pd
import pickle

# Define constants
WINDOW_SIZE = 192  # 192 samples per window (3 seconds at 64Hz)
DATA_PATH = '/Users/genellejenkins/Desktop/School/Capstone/dataset_fog_release/dataset'  
OUTPUT_PATH = '/Users/genellejenkins/Desktop/School/Capstone/single3DArraySlidingWindows'  
FOG_THRESHOLD = 0.5  # Threshold for labeling a mixed window as fog

# Function to load and clean data
def load_and_clean_data(file_path):
    """
    Read the data from a file and clean it by removing non-experimental rows.
    """
    data = np.loadtxt(file_path)
    mask = data[:, -1] != 0
    cleaned_data = data[mask]
    return cleaned_data

# Function to create non-overlapping windows for each accelerometer
def create_windows(data, accelerometer_columns):
    windows = []
    labels = []
    
    # Iterate over the data in steps of the window size (non-overlapping)
    for start in range(0, len(data), WINDOW_SIZE):
        end = start + WINDOW_SIZE
        window_data = data[start:end]

        if len(window_data) < WINDOW_SIZE:
            # Incomplete window at the end of the file
            is_complete = False
        else:
            is_complete = True

        # Extract the specified columns (accelerometer data and timestamp)
        timestamps = window_data[:, 0]  # First column for timestamps
        accel_data = window_data[:, accelerometer_columns]  # Select accelerometer columns
        fog_annotation = window_data[:, -1]  # Last column for FOG annotation

        # Determine the FOG label based on the window's FOG annotation
        fog_ratio = np.mean(fog_annotation == 2)
        non_fog_ratio = np.mean(fog_annotation == 1)

        if fog_ratio == 1.0 or (fog_ratio > FOG_THRESHOLD):
            label = "fog"
        elif non_fog_ratio == 1.0:
            label = "non_fog"
        elif non_fog_ratio > FOG_THRESHOLD:
            continue  # Discard this window if it’s predominantly non-FOG
        else:
            continue  # Discard 50-50 cases

        # Append window data along with timestamps and labels
        windows.append((timestamps, accel_data, label, is_complete))
        labels.append(label)
    
    return windows, labels


# Function to save all windows in a single .pkl file and create a summary, with padding for incomplete windows
def save_windows_and_summary(windows, output_dir, accelerometer_name):
    os.makedirs(output_dir, exist_ok=True)
    fog_count = 0
    non_fog_count = 0
    incomplete_windows = []
    
    # List to store all window data, including padded incomplete windows
    all_window_data = []
    
    for i, (_, window_data, label, is_complete) in enumerate(windows):
        if not is_complete:
            # Calculate padding needed and pad the window to WINDOW_SIZE
            padding_needed = WINDOW_SIZE - len(window_data)
            window_data = np.pad(window_data, ((0, padding_needed), (0, 0)), mode='constant', constant_values=0)
            # Record the padding details for the summary
            incomplete_windows.append((f"window_{i}_{label}_padded", len(window_data) - padding_needed, padding_needed))
        else:
            # Complete window, no padding needed
            incomplete_windows.append((f"window_{i}_{label}_complete", WINDOW_SIZE, 0))
        
        # Append the (possibly padded) window data to our list
        all_window_data.append(window_data)
        
        # Count labels for summary
        if label == "fog":
            fog_count += 1
        elif label == "non_fog":
            non_fog_count += 1

    # Convert list to array
    all_window_data = np.array(all_window_data)    # Shape: (num_windows, WINDOW_SIZE, 4)

    # Save only the data for the accelerometer in a single .pkl file
    with open(os.path.join(output_dir, f"{accelerometer_name}_windows.pkl"), 'wb') as f:
        pickle.dump(all_window_data, f)

    # Write summary file
    with open(os.path.join(output_dir, f"{accelerometer_name}_summary.txt"), 'w') as f:
        f.write(f"Summary for {accelerometer_name}:\n")
        f.write(f"Total FOG windows: {fog_count}\n")
        f.write(f"Total non-FOG windows: {non_fog_count}\n")
        f.write("Window details:\n")
        for filename, original_size, padded_rows in incomplete_windows:
            if padded_rows > 0:
                f.write(f"{filename} - Original Size: {original_size} rows, Padded with: {padded_rows} rows\n")
            else:
                f.write(f"{filename} - Complete Window, Size: {original_size} rows\n")



# Main processing function for each file
def process_file(file_name):
    file_path = os.path.join(DATA_PATH, file_name)
    main_output_dir = os.path.join(OUTPUT_PATH, os.path.splitext(file_name)[0])
    os.makedirs(main_output_dir, exist_ok=True)
    
    # Load and clean data
    df = load_and_clean_data(file_path)
    
    # Define columns for each accelerometer
    accelerometers = {
        "ankle": [1, 2, 3],
        "thigh": [4, 5, 6],
        "hip": [7, 8, 9]
    }

    # Process each accelerometer and save data
    for accel_name, columns in accelerometers.items():
        windows, labels = create_windows(df, columns)
        accel_output_dir = os.path.join(main_output_dir, accel_name)
        save_windows_and_summary(windows, accel_output_dir, accel_name)

# Process all files in the dataset
for file_name in os.listdir(DATA_PATH):
    if file_name.endswith('.txt'):
        process_file(file_name)

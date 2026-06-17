import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Directory where your data files are stored
data_dir = '/Users/genellejenkins/Desktop/School/Capstone/dataset_fog_release/dataset'

# Function to load and combine data for a patient
def load_patient_data(patient_num):
    patient_files = glob.glob(os.path.join(data_dir, f'S{patient_num:02d}R*.txt'))
    dfs = []
    for file in patient_files:
        df = pd.read_csv(file, delim_whitespace=True, header=None,
                         names=['Time', 'X', 'Y', 'Z', 'Thigh_X', 'Thigh_Y', 'Thigh_Z',
                                'Trunk_X', 'Trunk_Y', 'Trunk_Z', 'Annotation'])
        dfs.append(df)
    return pd.concat(dfs, ignore_index=True)

# Function to plot data for a patient
def plot_patient_data(patient_num, data):
    fig, axs = plt.subplots(2, 2, figsize=(15, 15))
    fig.suptitle(f'Patient {patient_num} Acceleration Data', fontsize=16)

    # X-axis acceleration
    axs[0, 0].plot(data['Time'], data['X'])
    axs[0, 0].set_title('X-axis Acceleration')
    axs[0, 0].set_xlabel('Time (ms)')
    axs[0, 0].set_ylabel('Acceleration (mg)')

    # Y-axis acceleration
    axs[0, 1].plot(data['Time'], data['Y'])
    axs[0, 1].set_title('Y-axis Acceleration')
    axs[0, 1].set_xlabel('Time (ms)')
    axs[0, 1].set_ylabel('Acceleration (mg)')

    # Z-axis acceleration
    axs[1, 0].plot(data['Time'], data['Z'])
    axs[1, 0].set_title('Z-axis Acceleration')
    axs[1, 0].set_xlabel('Time (ms)')
    axs[1, 0].set_ylabel('Acceleration (mg)')

    # Magnitude of acceleration
    magnitude = np.sqrt(data['X']**2 + data['Y']**2 + data['Z']**2)
    axs[1, 1].plot(data['Time'], magnitude)
    axs[1, 1].set_title('Magnitude of Acceleration')
    axs[1, 1].set_xlabel('Time (ms)')
    axs[1, 1].set_ylabel('Acceleration (mg)')

    plt.tight_layout()
    plt.savefig(f'Patient_{patient_num}_Acceleration.png')
    plt.close()

# Main execution
for patient_num in range(1, 11):  # Assuming patients are numbered 1 to 10
    try:
        patient_data = load_patient_data(patient_num)
        plot_patient_data(patient_num, patient_data)
        print(f"Processed data for Patient {patient_num}")
    except Exception as e:
        print(f"Error processing Patient {patient_num}: {str(e)}")

print("All patients processed.")
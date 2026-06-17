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

# Function to plot data for a patient with FOG highlights
def plot_patient_data_with_fog(patient_num, data):
    fig, axs = plt.subplots(2, 2, figsize=(15, 15))
    fig.suptitle(f'Patient {patient_num} Acceleration Data with FOG Highlights', fontsize=16)

    axes = ['X', 'Y', 'Z']
    for i, axis in enumerate(axes):
        ax = axs[i//2, i%2]
        ax.plot(data['Time'], data[axis], label=f'{axis}-axis')
        ax.set_title(f'{axis}-axis Acceleration')
        ax.set_xlabel('Time (ms)')
        ax.set_ylabel('Acceleration (mg)')
        
        # Highlight FOG episodes
        fog_periods = data[data['Annotation'] == 2]
        for _, fog in fog_periods.iterrows():
            ax.axvline(x=fog['Time'], color='red', alpha=0.3, linewidth=1)
        
        ax.legend()

    # Magnitude of acceleration
    magnitude = np.sqrt(data['X']**2 + data['Y']**2 + data['Z']**2)
    axs[1, 1].plot(data['Time'], magnitude, label='Magnitude')
    axs[1, 1].set_title('Magnitude of Acceleration')
    axs[1, 1].set_xlabel('Time (ms)')
    axs[1, 1].set_ylabel('Acceleration (mg)')
    
    # Highlight FOG episodes in magnitude plot
    for _, fog in fog_periods.iterrows():
        axs[1, 1].axvline(x=fog['Time'], color='red', alpha=0.3, linewidth=1)
    
    axs[1, 1].legend()

    plt.tight_layout()
    plt.savefig(f'Patient_{patient_num}_Acceleration_with_FOG_Highlights.png')
    plt.close()

# Main execution
for patient_num in range(1, 11):  # Assuming patients are numbered 1 to 10
    try:
        patient_data = load_patient_data(patient_num)
        plot_patient_data_with_fog(patient_num, patient_data)
        print(f"Processed data for Patient {patient_num}")
        
        # Print summary of FOG episodes
        fog_count = (patient_data['Annotation'] == 2).sum()
        print(f"Number of FOG episodes for Patient {patient_num}: {fog_count}")
    except Exception as e:
        print(f"Error processing Patient {patient_num}: {str(e)}")

print("All patients processed.")
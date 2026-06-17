import os
import numpy as np
import matplotlib.pyplot as plt
from pyts.image import GramianAngularField

def read_and_clean_data(file_path):
    data = np.loadtxt(file_path)
    mask = data[:, -1] != 0
    cleaned_data = data[mask]
    return cleaned_data

def select_pure_snippet(data, event_type, min_duration=5, max_duration=60):
    event_indices = np.where(data[:, -1] == event_type)[0]
    if len(event_indices) == 0:
        return None
    start_index = np.random.choice(event_indices)
    max_end_index = min(start_index + max_duration * 100, len(data))
    end_index = start_index + 1
    while end_index < max_end_index and data[end_index, -1] == event_type:
        end_index += 1
    snippet_duration = (end_index - start_index) / 100
    if snippet_duration < min_duration:
        return None
    return data[start_index:end_index]

def plot_combined_gaf_image(acc_data, title, accelerometer_name, output_dir, event_type, start_time, end_time):
    event_type_str = "FOG" if event_type == 2 else "NonFOG"
    
    # Initialize GAF transformer
    gasf = GramianAngularField(image_size=60, method="summation")
    
    # Transform each axis and stack them into a single image
    X_gaf = gasf.fit_transform(acc_data[:, 0].reshape(1, -1))[0]
    Y_gaf = gasf.fit_transform(acc_data[:, 1].reshape(1, -1))[0]
    Z_gaf = gasf.fit_transform(acc_data[:, 2].reshape(1, -1))[0]
    
    combined_gaf = np.stack((X_gaf, Y_gaf, Z_gaf), axis=-1)
    
    # Plot the combined GAF image
    plt.figure(figsize=(8, 8))
    plt.imshow(combined_gaf, cmap='viridis', aspect='auto')
    plt.title(f'{title} - {accelerometer_name} Combined GAF - {event_type_str}\nTime window: {start_time:.2f}s - {end_time:.2f}s')
    plt.colorbar()
    
    # Save the figure
    output_filename = f"{title}_{accelerometer_name}_Combined_GAF_{event_type_str}_{start_time:.2f}s-{end_time:.2f}s.png"
    output_path = os.path.join(output_dir, output_filename)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def plot_time_series(acc_data, title, accelerometer_name, output_dir, event_type, time):
    """
    Create and save time series plots for the X, Y, Z axes of an accelerometer.
    """
    event_type_str = "FOG" if event_type == 2 else "NonFOG"
    
    # Create a figure with 3 subplots (X, Y, Z)
    fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig.suptitle(f'{title} - {accelerometer_name} Accelerometer (Time Series) - {event_type_str}', fontsize=16)

    axes = ['X', 'Y', 'Z']
    for i in range(3):
        axs[i].plot(time, acc_data[:, i], label=f'{axes[i]}-axis')
        axs[i].set_ylabel(f'{axes[i]} Acceleration (mg)')
        axs[i].legend(loc='upper right')
    
    axs[-1].set_xlabel('Time (s)')
    
    plt.tight_layout()
    
    # Save the figure
    output_filename = f"{title}_{accelerometer_name}_TimeSeries_{event_type_str}.png"
    output_path = os.path.join(output_dir, output_filename)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

def process_file(file_path, output_dir_gaf_base, output_dir_ts_base):
    """
    Process a single data file and create combined GAF and Time Series plots for each accelerometer.
    """
    print(f"Processing file: {file_path}")
    data = read_and_clean_data(file_path)
    
    accelerometers = ['Ankle', 'Thigh', 'Trunk']
    event_types = [1, 2]  # 1 for non-FOG, 2 for FOG
    
    for event_type in event_types:
        snippet = select_pure_snippet(data, event_type)
        if snippet is None:
            print(f"No {'FOG' if event_type == 2 else 'non-FOG'} event found in {file_path}")
            continue
        
        # Create subdirectories based on event type inside GAF and time series folders
        output_folder_gaf = os.path.join(output_dir_gaf_base, f'{"fog_events" if event_type == 2 else "non_fog_events"}')
        output_folder_ts = os.path.join(output_dir_ts_base, f'{"fog_events" if event_type == 2 else "non_fog_events"}')

        os.makedirs(output_folder_gaf, exist_ok=True)
        os.makedirs(output_folder_ts, exist_ok=True)
        
        time = snippet[:, 0] / 1000  # Convert milliseconds to seconds
        start_time = time[0]
        end_time = time[-1]
        
        for i, acc_name in enumerate(accelerometers):
            acc_data = snippet[:, 1+i*3:4+i*3]
            plot_combined_gaf_image(acc_data, os.path.basename(file_path).split('.')[0], acc_name, output_folder_gaf, event_type, start_time, end_time)
            plot_time_series(acc_data, os.path.basename(file_path).split('.')[0], acc_name, output_folder_ts, event_type, time)
    
    print(f"Finished processing file: {file_path}")

def process_patient_data(patient_folder, output_folder):
    """
    Process all patient data files in a folder and create both GAF and time series plots.
    """
    files = [f for f in os.listdir(patient_folder) if f.endswith('.txt')]
    total_files = len(files)
    
    for i, file in enumerate(files, 1):
        file_path = os.path.join(patient_folder, file)
        print(f"\nProcessing file {i}/{total_files}: {file}")
        
        # Base folders for GAF and Time Series plots
        output_folder_gaf = os.path.join(output_folder, 'gaf_images')
        output_folder_ts = os.path.join(output_folder, 'time_series_images')

        os.makedirs(output_folder_gaf, exist_ok=True)
        os.makedirs(output_folder_ts, exist_ok=True)
        
        process_file(file_path, output_folder_gaf, output_folder_ts)

# Main execution
if __name__ == "__main__":
    data_folder = "/Users/genellejenkins/Desktop/School/Capstone/dataset_fog_release/dataset"
    output_folder = "/Users/genellejenkins/Desktop/School/Capstone/Combined_GAF_and_Time_series_pure_Snippets"
    
    os.makedirs(output_folder, exist_ok=True)
    
    process_patient_data(data_folder, output_folder)
    
    print(f"\nAll combined GAF and time series graphs have been saved to: {output_folder}")

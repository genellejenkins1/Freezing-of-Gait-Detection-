import os
import numpy as np
import matplotlib.pyplot as plt
from pyts.image import GramianAngularField

def read_and_clean_data(file_path):
    """
    Read the data from a file and clean it by removing non-experimental rows.
    """
    data = np.loadtxt(file_path)
    mask = data[:, -1] != 0
    cleaned_data = data[mask]
    return cleaned_data

def select_pure_snippet(data, event_type, min_duration=5, max_duration=60):
    """
    Select the largest pure snippet of data that includes only FOG or only non-FOG events, 
    with a maximum duration of `max_duration` seconds.
    """
    event_indices = np.where(data[:, -1] == event_type)[0]
    
    if len(event_indices) == 0:
        return None

    # Find all continuous segments of the event_type
    segments = []
    start_index = event_indices[0]
    
    for i in range(1, len(event_indices)):
        # Check if the current index is continuous with the previous one
        if event_indices[i] != event_indices[i-1] + 1:
            end_index = event_indices[i-1] + 1
            segments.append((start_index, end_index))
            start_index = event_indices[i]
    
    # Append the final segment
    segments.append((start_index, event_indices[-1] + 1))
    
    # Now find the largest segment under the max_duration
    max_duration_samples = max_duration * 100  # Convert max_duration to sample points (assuming 100Hz)
    
    largest_segment = None
    largest_duration = 0
    
    for start_index, end_index in segments:
        segment_duration = end_index - start_index
        if segment_duration <= max_duration_samples and segment_duration > largest_duration:
            largest_segment = (start_index, end_index)
            largest_duration = segment_duration
    
    if largest_segment is None:
        return None
    
    # Check if the snippet is longer than the min_duration (convert to seconds)
    snippet_duration = largest_duration / 100  # Convert from samples to seconds
    if snippet_duration < min_duration:
        print(f"Snippet for event {event_type} is shorter than {min_duration} seconds, but returning the largest available.")
    
    start_index, end_index = largest_segment
    return data[start_index:end_index]

def plot_gaf_images(acc_data, title, accelerometer_name, output_dir, event_type, start_time, end_time):
    """
    Create and save Gramian Angular Field (GAF) images for each axis of an accelerometer.
    """
    axes = ['X', 'Y', 'Z']
    event_type_str = "FOG" if event_type == 2 else "NonFOG"
    
    # Create a figure with 3 subplots (X, Y, Z)
    fig, axs = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle(f'{title} - {accelerometer_name} Accelerometer (GAF) - {event_type_str}\n'
                 f'Time window: {start_time:.2f}s - {end_time:.2f}s', fontsize=16)
    
    # Initialize GAF transformer
    gasf = GramianAngularField(image_size=60, method="summation")
    
    for i in range(3):
        # Transform the data to GAF
        gaf_image = gasf.fit_transform(acc_data[:, i].reshape(1, -1))[0]
        
        # Plot the GAF image
        im = axs[i].imshow(gaf_image, cmap='viridis', aspect='auto')
        axs[i].set_title(f'{axes[i]}-axis')
        
        plt.colorbar(im, ax=axs[i])
    
    plt.tight_layout()
    
    # Save the figure
    output_filename = f"{title}_{accelerometer_name}_GAF_{event_type_str}_{start_time:.2f}s-{end_time:.2f}s.png"
    output_path = os.path.join(output_dir, output_filename)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)  # Close the figure to free up memory

def plot_time_series(acc_data, title, accelerometer_name, output_dir, event_type, time):
    """
    Create and save time series plots for the X, Y, Z axes of an accelerometer.
    """
    event_type_str = "FOG" if event_type == 2 else "NonFOG"
    
    # Create a figure with 3 subplots (X, Y, Z)
    fig, axs = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig.suptitle(f'{title} - {accelerometer_name} Accelerometer (Time Series) - {event_type_str}', fontsize=16)

    axes = ['X', 'Y', 'Z']
    
    # Find global min and max values across all three axes
    global_min = np.min(acc_data)
    global_max = np.max(acc_data)
    
    for i in range(3):
        axs[i].plot(time, acc_data[:, i], label=f'{axes[i]}-axis')
        axs[i].set_ylabel(f'{axes[i]} Acceleration (mg)')
        axs[i].legend(loc='upper right')
        # Apply the same y-axis range for comparability
        axs[i].set_ylim(global_min, global_max)
    
    axs[-1].set_xlabel('Time (s)')
    
    plt.tight_layout()
    
    # Save the figure
    output_filename = f"{title}_{accelerometer_name}_TimeSeries_{event_type_str}.png"
    output_path = os.path.join(output_dir, output_filename)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

def process_file(file_path, output_dir_gaf_base, output_dir_ts_base):
    """
    Process a single data file and create GAF and Time Series plots for each accelerometer.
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
            
            # GAF Images
            plot_gaf_images(acc_data, os.path.basename(file_path).split('.')[0], acc_name, output_folder_gaf, event_type, start_time, end_time)
            
            # Time Series Plot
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
    output_folder = "/Users/genellejenkins/Desktop/School/Capstone/noncombined_matched_GAF_Time_series_pure_Snippets"
    
    os.makedirs(output_folder, exist_ok=True)
    
    process_patient_data(data_folder, output_folder)
    
    print(f"\nAll GAF and time series graphs have been saved to: {output_folder}")


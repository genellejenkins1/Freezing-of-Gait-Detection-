#non combined gaf graphs with pure snippets for both fog and non fog events 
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
    Select a pure snippet of data that includes only FOG or only non-FOG events.
    
    Args:
    data (numpy.ndarray): Cleaned data array.
    event_type (int): 1 for non-FOG, 2 for FOG events.
    min_duration (int): Minimum duration of the snippet in seconds.
    max_duration (int): Maximum duration of the snippet in seconds.
    
    Returns:
    numpy.ndarray: Selected snippet of data.
    """
    event_indices = np.where(data[:, -1] == event_type)[0]
    
    if len(event_indices) == 0:
        return None
    
    start_index = np.random.choice(event_indices)
    max_end_index = min(start_index + max_duration * 100, len(data))
    end_index = start_index + 1
    
    while end_index < max_end_index and data[end_index, -1] == event_type:
        end_index += 1
    
    snippet_duration = (end_index - start_index) / 100  # Convert to seconds
    
    if snippet_duration < min_duration:
        return None
    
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

def process_file(file_path, output_dir):
    """
    Process a single data file and create GAF plots for each accelerometer.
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
        
        time = snippet[:, 0] / 1000  # Convert milliseconds to seconds
        start_time = time[0]
        end_time = time[-1]
        
        for i, acc_name in enumerate(accelerometers):
            acc_data = snippet[:, 1+i*3:4+i*3]
            plot_gaf_images(acc_data, os.path.basename(file_path).split('.')[0], acc_name, output_dir, event_type, start_time, end_time)
    
    print(f"Finished processing file: {file_path}")

def process_patient_data(patient_folder, output_dir):
    """
    Process all patient data files in a folder.
    """
    files = [f for f in os.listdir(patient_folder) if f.endswith('.txt')]
    total_files = len(files)
    
    for i, file in enumerate(files, 1):
        file_path = os.path.join(patient_folder, file)
        print(f"\nProcessing file {i}/{total_files}: {file}")
        process_file(file_path, output_dir)

# Main execution
if __name__ == "__main__":
    data_folder = "/Users/genellejenkins/Desktop/School/Capstone/dataset_fog_release/dataset"
    output_folder_fog = "/Users/genellejenkins/Desktop/School/Capstone/GAF_Graphs_Pure_snippets_noncombined/GAF_Graphs_pure_FOG_snippets"
    output_folder_nonfog = "/Users/genellejenkins/Desktop/School/Capstone/GAF_Graphs_Pure_snippets_noncombined/GAF_Graphs_pure_nonFOG_snippets"
    
    # Create output folders if they don't exist
    os.makedirs(output_folder_fog, exist_ok=True)
    os.makedirs(output_folder_nonfog, exist_ok=True)
    
    # Process all patient data for FOG and non-FOG events
    process_patient_data(data_folder, output_folder_fog)
    process_patient_data(data_folder, output_folder_nonfog)
    
    print(f"\nAll GAF graphs have been saved to their respective folders.")

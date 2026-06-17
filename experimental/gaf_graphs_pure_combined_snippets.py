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

def plot_combined_gaf_image(acc_data, title, accelerometer_name, output_dir, event_type):
    """
    Create and save a combined Gramian Angular Field (GAF) image for all axes of an accelerometer.
    """
    # Initialize GAF transformer
    gasf = GramianAngularField(image_size=60, method="summation")
    
    # Combine all axes data
    combined_data = acc_data.flatten()
    
    # Transform the combined data to GAF
    gaf_image = gasf.fit_transform(combined_data.reshape(1, -1))[0]
    
    # Create a figure
    fig, ax = plt.subplots(figsize=(10, 10))
    fig.suptitle(f'{title} - {accelerometer_name} Accelerometer (GAF) - {"FOG" if event_type == 2 else "Non-FOG"} Event', fontsize=16)
    
    # Plot the combined GAF image
    im = ax.imshow(gaf_image, cmap='viridis', aspect='auto')
    ax.set_title(f'Combined X, Y, Z axes')
    
    plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    
    # Save the figure
    event_type_str = "FOG" if event_type == 2 else "NonFOG"
    output_filename = f"{title}_{accelerometer_name}_GAF_{event_type_str}.png"
    output_path = os.path.join(output_dir, output_filename)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)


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
        
        for i, acc_name in enumerate(accelerometers):
            acc_data = snippet[:, 1+i*3:4+i*3]
            plot_combined_gaf_image(acc_data, os.path.basename(file_path).split('.')[0], acc_name, output_dir, event_type)
    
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
    output_folder = "/Users/genellejenkins/Desktop/School/Capstone/GAF_Graphs_pure_combined_snippets"
    
    os.makedirs(output_folder, exist_ok=True)
    
    process_patient_data(data_folder, output_folder)
    
    print(f"\nAll GAF graphs have been saved to: {output_folder}")
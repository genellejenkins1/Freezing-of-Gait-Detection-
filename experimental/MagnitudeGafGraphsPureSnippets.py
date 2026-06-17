import os
import numpy as np
import matplotlib.pyplot as plt
from pyts.image import GramianAngularField

def read_and_clean_data(file_path):
    """
    Read the data from a file and clean it by removing non-experimental rows.
    """
    data = np.loadtxt(file_path)
    mask = data[:, -1] != 0  # Remove rows where event code is 0
    cleaned_data = data[mask]
    return cleaned_data

def select_pure_snippet(data, event_type, min_duration=5, max_duration=60):
    """
    Select a pure snippet of data that includes only FOG or only non-FOG events.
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

def calculate_magnitude(data):
    """
    Calculate the magnitude from X, Y, and Z axes data.
    """
    x = data[:, 0]
    y = data[:, 1]
    z = data[:, 2]
    magnitude = np.sqrt(x**2 + y**2 + z**2)
    return magnitude

def plot_gaf_magnitude(acc_data, title, accelerometer_name, output_dir, event_type, start_time, end_time):
    """
    Create and save GAF image for the magnitude of an accelerometer for a snippet.
    """
    event_type_str = "FOG" if event_type == 2 else "NonFOG"
    
    # Initialize GAF transformer
    gasf = GramianAngularField(image_size=60, method="summation")
    
    # Transform the magnitude data to GAF
    gaf_image = gasf.fit_transform(acc_data.reshape(1, -1))[0]
    
    # Plot the GAF image
    plt.figure(figsize=(8, 8))
    plt.imshow(gaf_image, cmap='viridis', aspect='auto')
    plt.title(f'{title} - {accelerometer_name} Magnitude GAF - {event_type_str}\nTime window: {start_time:.2f}s - {end_time:.2f}s')
    plt.colorbar()
    
    # Save the figure
    output_filename = f"{title}_{accelerometer_name}_Magnitude_GAF_{event_type_str}_{start_time:.2f}s-{end_time:.2f}s.png"
    output_path = os.path.join(output_dir, output_filename)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def process_file(file_path, output_dir_gaf_base):
    """
    Process a single data file and create GAF plots for each accelerometer for pure FOG and non-FOG snippets.
    """
    print(f"Processing file: {file_path}")
    data = read_and_clean_data(file_path)
    
    accelerometers = {
        'Ankle': data[:, 1:4],  # X, Y, Z for Ankle accelerometer
        'Thigh': data[:, 4:7],  # X, Y, Z for Thigh accelerometer
        'Trunk': data[:, 7:10]  # X, Y, Z for Trunk accelerometer
    }
    
    event_types = [1, 2]  # 1 for non-FOG, 2 for FOG
    
    for event_type in event_types:
        snippet = select_pure_snippet(data, event_type)
        if snippet is None:
            print(f"No {'FOG' if event_type == 2 else 'non-FOG'} event found in {file_path}")
            continue
        
        time = snippet[:, 0] / 1000  # Convert milliseconds to seconds
        start_time = time[0]
        end_time = time[-1]
        
        for acc_name, acc_data in accelerometers.items():
            # Calculate magnitude
            magnitude = calculate_magnitude(acc_data)
            
            # Create folders based on event type
            output_folder_gaf = os.path.join(output_dir_gaf_base, f'{"fog_events" if event_type == 2 else "non_fog_events"}')
            os.makedirs(output_folder_gaf, exist_ok=True)
            
            # Plot and save the GAF image for magnitude
            plot_gaf_magnitude(magnitude, os.path.basename(file_path).split('.')[0], acc_name, output_folder_gaf, event_type, start_time, end_time)
    
    print(f"Finished processing file: {file_path}")

# Main execution
if __name__ == "__main__":
    data_folder = "/Users/genellejenkins/Desktop/School/Capstone/dataset_fog_release/dataset"
    output_folder = "/Users/genellejenkins/Desktop/School/Capstone/magnitude_gaf_images_pure_snippets"
    
    os.makedirs(output_folder, exist_ok=True)
    
    files = [f for f in os.listdir(data_folder) if f.endswith('.txt')]
    for file in files:
        file_path = os.path.join(data_folder, file)
        process_file(file_path, output_folder)
    
    print(f"\nAll magnitude GAF graphs for pure snippets have been saved to their respective folders.")

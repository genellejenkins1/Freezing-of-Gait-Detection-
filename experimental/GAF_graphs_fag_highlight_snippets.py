import os
import numpy as np
import matplotlib.pyplot as plt
from pyts.image import GramianAngularField
import random 

def read_and_clean_data(file_path):
    """
    Read the data from a file and clean it by removing non-experimental rows.
    
    Args:
    file_path (str): Path to the data file.
    
    Returns:
    numpy.ndarray: Cleaned data with non-experimental rows removed.
    """
    # Load the data from the file
    data = np.loadtxt(file_path)
    
    # Create a mask to keep only rows where the event code is not 0
    # The last column (-1) contains the event code
    mask = data[:, -1] != 0
    
    # Apply the mask to keep only experimental data
    cleaned_data = data[mask]
    return cleaned_data

def select_random_snippet(data, min_duration=5, max_duration=60):
    """
    Select a random snippet of data that includes both FOG and non-FOG events if possible.
    
    Args:
    data (numpy.ndarray): Cleaned data array.
    min_duration (int): Minimum duration of the snippet in seconds.
    max_duration (int): Maximum duration of the snippet in seconds.
    
    Returns:
    numpy.ndarray: Selected snippet of data.
    """
    # Find indices where FOG events occur
    fog_indices = np.where(data[:, -1] == 2)[0]
    
    if len(fog_indices) == 0:
        # No FOG events, select a random snippet
        start_index = random.randint(0, len(data) - max_duration * 100)
        end_index = min(start_index + max_duration * 100, len(data))
    else:
        # Randomly choose a FOG event as the center of our snippet
        center_index = np.random.choice(fog_indices)
        
        # Randomly choose a duration in seconds
        duration_seconds = np.random.randint(min_duration, max_duration + 1)
        
        # Convert duration to number of samples (assuming 100Hz sampling rate)
        duration_samples = duration_seconds * 100
        
        # Calculate start and end indices
        start_index = max(0, center_index - duration_samples // 2)
        end_index = min(len(data), start_index + duration_samples)
    
    return data[start_index:end_index]

def plot_gaf_images(acc_data, fog_events, title, accelerometer_name, output_dir, start_time, end_time):
    """
    Create and save Gramian Angular Field (GAF) images for each axis of an accelerometer,
    with an overlay indicating FOG events.
    
    Args:
    acc_data (numpy.ndarray): Accelerometer data.
    fog_events (numpy.ndarray): FOG event data (1 for non-FOG, 2 for FOG).
    title (str): Title for the plot.
    accelerometer_name (str): Name of the accelerometer (Ankle, Thigh, or Trunk).
    output_dir (str): Directory to save the output figure.
    start_time (float): Start time of the selected snippet.
    end_time (float): End time of the selected snippet.
    """
    axes = ['X', 'Y', 'Z']
    
    # Create a figure with 3 subplots (X, Y, Z)
    fig, axs = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle(f'{title} - {accelerometer_name} Accelerometer (GAF)\n'
                 f'Time window: {start_time:.2f}s - {end_time:.2f}s', fontsize=16)
    
    # Initialize GAF transformer
    gasf = GramianAngularField(image_size=60, method="summation")
    
    for i in range(3):
        # Transform the data to GAF
        gaf_image = gasf.fit_transform(acc_data[:, i].reshape(1, -1))[0]
        
        # Plot the GAF image
        im = axs[i].imshow(gaf_image, cmap='viridis', aspect='auto', extent=[0, 60, 60, 0])
        axs[i].set_title(f'{axes[i]}-axis')
        
        # Add FOG event overlay
        fog_overlay = np.where(fog_events == 2, 1, np.nan).reshape(-1, 1)
        fog_overlay_resized = np.repeat(fog_overlay, 60 // len(fog_overlay) + 1, axis=1)[:, :60]
        axs[i].imshow(fog_overlay_resized.T, cmap='Reds', alpha=0.3, aspect='auto', extent=[0, 60, 60, 0])
        
        plt.colorbar(im, ax=axs[i])
    
    # Add a legend for FOG events
    fig.legend(['GAF', 'FOG Events'], loc='lower center', ncol=2)
    
    plt.tight_layout()
    
    # Save the figure
    output_filename = f"{title}_{accelerometer_name}_GAF_{start_time:.2f}s-{end_time:.2f}s.png"
    output_path = os.path.join(output_dir, output_filename)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)  # Close the figure to free up memory

def process_file(file_path, output_dir):
    """
    Process a single data file and create GAF plots for each accelerometer.
    
    Args:
    file_path (str): Path to the data file.
    output_dir (str): Directory to save the output figures.
    """
    print(f"Processing file: {file_path}")
    # Read and clean the data
    data = read_and_clean_data(file_path)
    
    # Select a random snippet
    snippet = select_random_snippet(data)
    
    # Extract time data and convert to seconds
    time = snippet[:, 0] / 1000  # Convert milliseconds to seconds
    start_time = time[0]
    end_time = time[-1]
    
    # Extract FOG event data
    fog_events = snippet[:, -1]
    
    print(f"Selected snippet: {start_time:.2f}s - {end_time:.2f}s")
    
    # Process data for each accelerometer
    accelerometers = ['Ankle', 'Thigh', 'Trunk']
    for i, acc_name in enumerate(accelerometers):
        # Extract data for the current accelerometer
        acc_data = snippet[:, 1+i*3:4+i*3]
        
        # Plot and save the GAF images with FOG event overlay
        plot_gaf_images(acc_data, fog_events, os.path.basename(file_path).split('.')[0], acc_name, output_dir, start_time, end_time)
    
    print(f"Finished processing file: {file_path}")


def process_patient_data(patient_folder, output_dir):
    """
    Process all patient data files in a folder.
    
    Args:
    patient_folder (str): Folder containing patient data files.
    output_dir (str): Directory to save the output figures.
    """
    for file in os.listdir(patient_folder):
        if file.endswith('.txt'):
            file_path = os.path.join(patient_folder, file)
            process_file(file_path, output_dir)

# Main execution
if __name__ == "__main__":
    # Set the paths for input data and output figures
    data_folder = "/Users/genellejenkins/Desktop/School/Capstone/dataset_fog_release/dataset"
    output_folder = "/Users/genellejenkins/Desktop/School/Capstone/GAF_Graphs_fog_highlight_snippets"
    
    # Create the output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Process all patient data
    process_patient_data(data_folder, output_folder)
    print(f"All GAF graphs have been saved to: {output_folder}")
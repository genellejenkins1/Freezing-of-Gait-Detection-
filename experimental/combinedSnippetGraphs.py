import os
import numpy as np
import matplotlib.pyplot as plt
#from scipy.signal import find_peaks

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

def calculate_magnitude(x, y, z):
    """
    Calculate the magnitude of a 3D vector.
    
    Args:
    x, y, z (numpy.ndarray): Components of the vector.
    
    Returns:
    numpy.ndarray: Magnitude of the vector.
    """
    return np.sqrt(x**2 + y**2 + z**2)

def select_random_snippet(data, min_duration=5, max_duration=60):
    """
    Select a random snippet of data that includes both FOG and non-FOG events.
    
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
        return None  # No FOG events in this dataset
    
    # Randomly choose a FOG event as the center of our snippet
    center_index = np.random.choice(fog_indices)
    
    # Randomly choose a duration in seconds
    duration_seconds = np.random.randint(min_duration, max_duration + 1)
    
    # Convert duration to number of samples
    # Assuming data is sampled at 100Hz (100 samples per second)
    duration_samples = duration_seconds * 100
    
    # Calculate start and end indices
    start_index = max(0, center_index - duration_samples // 2)
    end_index = min(len(data), start_index + duration_samples)
    
    return data[start_index:end_index]



def plot_combined_accelerometer_snippet(time, acc_data, fog_events, title, accelerometer_name, output_dir):
    """
    Plot combined accelerometer data snippet (X, Y, Z, Magnitude) for a single accelerometer and save the resulting figure.
    
    Args:
    time (numpy.ndarray): Time data for the snippet.
    acc_data (numpy.ndarray): Accelerometer data for the snippet.
    fog_events (numpy.ndarray): Freezing of Gait event data for the snippet.
    title (str): Title for the plot.
    accelerometer_name (str): Name of the accelerometer (Ankle, Thigh, or Trunk).
    output_dir (str): Directory to save the output figure.
    """
    fig, axs = plt.subplots(2, 2, figsize=(15, 15), sharex=True)
    fig.suptitle(f'{title} - {accelerometer_name} Accelerometer (Combined Snippet)', fontsize=16)
    
    axes = ['X', 'Y', 'Z']
    
    # Calculate magnitude
    magnitude = calculate_magnitude(acc_data[:, 0], acc_data[:, 1], acc_data[:, 2])
    
    # Calculate global min and max for y-axis limits
    all_data = np.concatenate((acc_data.flatten(), magnitude))
    y_min, y_max = np.min(all_data), np.max(all_data)
    
    # Create FOG mask
    fog_mask = fog_events == 2
    
    # Plot X, Y, Z acceleration data and magnitude
    for i in range(4):
        ax = axs[i // 2, i % 2]
        if i < 3:
            ax.plot(time, acc_data[:, i], label=f'{axes[i]}-axis')
            ax.set_ylabel(f'{axes[i]} Acceleration (mg)')
            ax.set_title(f'{axes[i]}-axis')
        else:
            ax.plot(time, magnitude, label='Magnitude')
            ax.set_ylabel('Magnitude (mg)')
            ax.set_title('Magnitude')
        
        ax.legend()
        ax.grid(True)
        ax.set_ylim(y_min, y_max)
        
        # Highlight FOG events with transparent red
        ax.fill_between(time, y_min, y_max, 
                        where=fog_mask, color='red', alpha=0.1)
    
    # Set x-axis label on the bottom subplots
    axs[1, 0].set_xlabel('Time (s)')
    axs[1, 1].set_xlabel('Time (s)')
    
    plt.tight_layout()
    
    # Save the figure
    output_filename = f"{title}_{accelerometer_name}_combined_snippet.png"
    output_path = os.path.join(output_dir, output_filename)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)  # Close the figure to free up memory

def process_file(file_path, output_dir):
    """
    Process a single data file and create combined plots for each accelerometer snippet.
    
    Args:
    file_path (str): Path to the data file.
    output_dir (str): Directory to save the output figures.
    """
    # Read and clean the data
    data = read_and_clean_data(file_path)
    
    # Select a random snippet
    snippet = select_random_snippet(data)
    
    if snippet is None:
        print(f"No FOG events found in {file_path}. Skipping this file.")
        return
    
    # Extract time data and convert to seconds
    time = snippet[:, 0] / 1000  # Convert milliseconds to seconds
    time -= time[0]  # Start time at 0
    
    # Extract FOG event data
    fog_events = snippet[:, -1]
    
    # Process data for each accelerometer
    accelerometers = ['Ankle', 'Thigh', 'Trunk']
    for i, acc_name in enumerate(accelerometers):
        # Extract data for the current accelerometer
        acc_data = snippet[:, 1+i*3:4+i*3]
        
        # Plot and save the combined data
        plot_combined_accelerometer_snippet(time, acc_data, fog_events, os.path.basename(file_path).split('.')[0], acc_name, output_dir)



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
    output_folder = "/Users/genellejenkins/Desktop/School/Capstone/combinedFogAnalysisSnippets"
    
    # Create the output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Process all patient data
    process_patient_data(data_folder, output_folder)
    print(f"All snippet graphs have been saved to: {output_folder}")
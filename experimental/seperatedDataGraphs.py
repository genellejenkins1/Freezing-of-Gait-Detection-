import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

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

def plot_accelerometer_data(time, acc_data, fog_events, title, accelerometer_name, output_dir):
    """
    Plot accelerometer data, highlight FOG events, and outline all data points.
    
    Args:
    time (numpy.ndarray): Time data.
    acc_data (numpy.ndarray): Accelerometer data.
    fog_events (numpy.ndarray): Freezing of Gait event data.
    title (str): Title for the plot.
    accelerometer_name (str): Name of the accelerometer (Ankle, Thigh, or Trunk).
    output_dir (str): Directory to save the output figure.
    """
    # Create a figure with 4 subplots (X, Y, Z, Magnitude)
    fig, axs = plt.subplots(4, 1, figsize=(15, 20), sharex=True)
    fig.suptitle(f'{title} - {accelerometer_name} Accelerometer', fontsize=16)
    
    axes = ['X', 'Y', 'Z']
    
    # Calculate magnitude
    magnitude = calculate_magnitude(acc_data[:, 0], acc_data[:, 1], acc_data[:, 2])
    
    # Calculate global min and max for y-axis limits
    all_data = np.concatenate((acc_data.flatten(), magnitude))
    y_min, y_max = np.min(all_data), np.max(all_data)
    
    # Add a small buffer to y_min and y_max to avoid the warning
    y_buffer = (y_max - y_min) * 0.05
    y_min -= y_buffer
    y_max += y_buffer
    
    # Create FOG mask
    fog_mask = fog_events == 2
    
    # Plot X, Y, Z acceleration data and magnitude
    for i in range(4):
        if i < 3:
            data = acc_data[:, i]
            axs[i].plot(time, data, 'b-', linewidth=1, label=f'{axes[i]}-axis')
            axs[i].plot(time, data, 'y.', markersize=1, alpha=0.5)  # Yellow dots for all points
            axs[i].set_ylabel(f'{axes[i]} Acceleration (mg)')
        else:
            data = magnitude
            axs[i].plot(time, data, 'b-', linewidth=1, label='Magnitude')
            axs[i].plot(time, data, 'y.', markersize=1, alpha=0.5)  # Yellow dots for all points
            axs[i].set_ylabel('Magnitude (mg)')
        
        axs[i].legend()
        axs[i].grid(True)
        axs[i].set_ylim(y_min, y_max)
        
        # Highlight FOG events with transparent red
        axs[i].fill_between(time, y_min, y_max, 
                            where=fog_mask, color='red', alpha=0.1)
    
    # Set x-axis label on the bottom subplot
    axs[3].set_xlabel('Time (s)')
    
    plt.tight_layout()
    
    # Save the figure
    output_filename = f"{title}_{accelerometer_name}.png"
    output_path = os.path.join(output_dir, output_filename)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close(fig)  # Close the figure to free up memory
    
def process_file(file_path, output_dir):
    """
    Process a single data file and create plots for each accelerometer.
    
    Args:
    file_path (str): Path to the data file.
    output_dir (str): Directory to save the output figures.
    """
    # Read and clean the data
    data = read_and_clean_data(file_path)
    
    # Extract time data and convert to seconds
    time = data[:, 0] / 1000  # Convert milliseconds to seconds
    
    # Extract FOG event data
    fog_events = data[:, -1]
    
    # Process data for each accelerometer
    accelerometers = ['Ankle', 'Thigh', 'Trunk']
    for i, acc_name in enumerate(accelerometers):
        # Extract data for the current accelerometer
        acc_data = data[:, 1+i*3:4+i*3]
        
        # Plot and save the data
        plot_accelerometer_data(time, acc_data, fog_events, os.path.basename(file_path).split('.')[0], acc_name, output_dir)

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
    output_folder = "/Users/genellejenkins/Desktop/School/Capstone/newFogAnalysis2"
    
    # Create the output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Process all patient data
    process_patient_data(data_folder, output_folder)
    print(f"All graphs have been saved to: {output_folder}")
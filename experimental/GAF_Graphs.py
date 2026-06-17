import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks
from pyts.image import GramianAngularField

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

def plot_gaf_images(time, acc_data, fog_events, title, accelerometer_name, output_dir):
    """
    Create and save Gramian Angular Field (GAF) images for each axis of an accelerometer.
    
    Args:
    time (numpy.ndarray): Time data.
    acc_data (numpy.ndarray): Accelerometer data.
    fog_events (numpy.ndarray): Freezing of Gait event data.
    title (str): Title for the plot.
    accelerometer_name (str): Name of the accelerometer (Ankle, Thigh, or Trunk).
    output_dir (str): Directory to save the output figure.
    """
    axes = ['X', 'Y', 'Z']
    
    # Create a figure with 3 subplots (X, Y, Z)
    fig, axs = plt.subplots(1, 3, figsize=(20, 6))
    fig.suptitle(f'{title} - {accelerometer_name} Accelerometer (GAF)', fontsize=16)
    
    # Initialize GAF transformer
    gasf = GramianAngularField(image_size=60, method="summation")
    
    # Create FOG mask
    fog_mask = fog_events == 2
    
    for i in range(3):
        # Transform the data to GAF
        gaf_image = gasf.fit_transform(acc_data[:, i].reshape(1, -1))[0]
        
        # Plot the GAF image
        im = axs[i].imshow(gaf_image, cmap='viridis', aspect='auto')
        axs[i].set_title(f'{axes[i]}-axis')
        
        # Highlight FOG events
        fog_indices = np.where(fog_mask)[0]
        for idx in fog_indices:
            axs[i].axhline(y=idx, color='red', alpha=0.3, linewidth=1)
        
        plt.colorbar(im, ax=axs[i])
    
    plt.tight_layout()
    
    # Save the figure
    output_filename = f"{title}_{accelerometer_name}_GAF.png"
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
        
        # Plot and save the GAF images
        plot_gaf_images(time, acc_data, fog_events, os.path.basename(file_path).split('.')[0], acc_name, output_dir)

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
    output_folder = "/Users/genellejenkins/Desktop/School/Capstone/GAF_Graphs"
    
    # Create the output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Process all patient data
    process_patient_data(data_folder, output_folder)
    print(f"All GAF graphs have been saved to: {output_folder}")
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

def calculate_magnitude(data):
    """
    Calculate the magnitude from X, Y, and Z axes data.
    """
    x = data[:, 0]
    y = data[:, 1]
    z = data[:, 2]
    magnitude = np.sqrt(x**2 + y**2 + z**2)
    return magnitude

def plot_gaf_magnitude(acc_data, title, accelerometer_name, output_dir):
    """
    Create and save GAF image for the magnitude of an accelerometer.
    """
    # Initialize GAF transformer
    gasf = GramianAngularField(image_size=60, method="summation")
    
    # Transform the magnitude data to GAF
    gaf_image = gasf.fit_transform(acc_data.reshape(1, -1))[0]
    
    # Plot the GAF image
    plt.figure(figsize=(8, 8))
    plt.imshow(gaf_image, cmap='viridis', aspect='auto')
    plt.title(f'{title} - {accelerometer_name} Magnitude GAF (Full Data)')
    plt.colorbar()
    
    # Save the figure
    output_filename = f"{title}_{accelerometer_name}_Magnitude_GAF_Full.png"
    output_path = os.path.join(output_dir, output_filename)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def process_file(file_path, output_dir):
    """
    Process a single data file and create GAF plots for the magnitude of each accelerometer.
    """
    print(f"Processing file: {file_path}")
    data = read_and_clean_data(file_path)
    
    accelerometers = {
        'Ankle': data[:, 1:4],  # X, Y, Z for the Ankle accelerometer
        'Thigh': data[:, 4:7],  # X, Y, Z for the Thigh accelerometer
        'Trunk': data[:, 7:10]  # X, Y, Z for the Trunk accelerometer
    }
    
    for acc_name, acc_data in accelerometers.items():
        # Calculate magnitude for each accelerometer
        magnitude = calculate_magnitude(acc_data)
        
        # Plot and save the GAF image for magnitude
        plot_gaf_magnitude(magnitude, os.path.basename(file_path).split('.')[0], acc_name, output_dir)
    
    print(f"Finished processing file: {file_path}")

# Main execution
if __name__ == "__main__":
    data_folder = "/Users/genellejenkins/Desktop/School/Capstone/dataset_fog_release/dataset"
    output_folder = "/Users/genellejenkins/Desktop/School/Capstone/magnitude_gaf_images_full_data"
    
    os.makedirs(output_folder, exist_ok=True)
    
    # Process each file in the data folder
    files = [f for f in os.listdir(data_folder) if f.endswith('.txt')]
    for file in files:
        file_path = os.path.join(data_folder, file)
        process_file(file_path, output_folder)
    
    print(f"\nAll magnitude GAF graphs for full data have been saved to: {output_folder}")

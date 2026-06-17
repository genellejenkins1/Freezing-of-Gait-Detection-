#combined full time GAF images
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

def plot_combined_gaf_image(acc_data, title, accelerometer_name, output_dir):
    """
    Create and save a combined Gramian Angular Field (GAF) image for the X, Y, Z axes of an accelerometer.
    """
    # Initialize GAF transformer
    gasf = GramianAngularField(image_size=60, method="summation")
    
    # Transform each axis and stack them into a single image
    X_gaf = gasf.fit_transform(acc_data[:, 0].reshape(1, -1))[0]
    Y_gaf = gasf.fit_transform(acc_data[:, 1].reshape(1, -1))[0]
    Z_gaf = gasf.fit_transform(acc_data[:, 2].reshape(1, -1))[0]
    
    combined_gaf = np.stack((X_gaf, Y_gaf, Z_gaf), axis=-1)  # Create a combined 3D image
    
    # Plot the combined GAF image
    plt.figure(figsize=(8, 8))
    plt.imshow(combined_gaf, cmap='viridis', aspect='auto')
    plt.title(f'{title} - {accelerometer_name} Combined GAF')
    plt.colorbar()
    
    # Save the figure
    output_filename = f"{title}_{accelerometer_name}_Combined_GAF.png"
    output_path = os.path.join(output_dir, output_filename)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

def process_file(file_path, output_dir):
    """
    Process a single data file and create combined GAF images for each accelerometer.
    """
    print(f"Processing file: {file_path}")
    data = read_and_clean_data(file_path)
    
    accelerometers = ['Ankle', 'Thigh', 'Trunk']
    
    # Extract data for each accelerometer
    for i, acc_name in enumerate(accelerometers):
        acc_data = data[:, 1+i*3:4+i*3]
        plot_combined_gaf_image(acc_data, os.path.basename(file_path).split('.')[0], acc_name, output_dir)
    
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
    
    output_folder = "/Users/genellejenkins/Desktop/School/Capstone/CombinedFullTimeGAFImages"
    
    # Create output folder if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Process all patient data
    process_patient_data(data_folder, output_folder)
    
    print(f"\nAll combined GAF graphs have been saved to: {output_folder}")

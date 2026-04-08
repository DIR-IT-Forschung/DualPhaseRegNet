import os
import nibabel as nib
import SimpleITK as sitk
import numpy as np
from multiprocessing import Pool, cpu_count

def load_nifti(file_path):
    """
    Load a NIfTI image and return its data and metadata.

    Parameters
    ----------
    file_path : str
        Path to the .nii or .nii.gz file.

    Returns
    -------
    image_data : numpy.ndarray
        The voxel intensity data.
    affine : numpy.ndarray
        The 4x4 affine transformation matrix.
    header : nibabel.nifti1.Nifti1Header
        The metadata header of the NIfTI file.
    """
    nifti_image = nib.load(file_path)
    image_data = nifti_image.get_fdata()
    affine = nifti_image.affine
    header = nifti_image.header
    return image_data, affine, header

def save_nifti(image_data, affine, header, output_path):
    """
    Save processed image data back into NIfTI format.

    Parameters
    ----------
    image_data : numpy.ndarray
        The voxel data to be saved.
    affine : numpy.ndarray
        The affine matrix for the image.
    header : nibabel.nifti1.Nifti1Header
        The metadata header.
    output_path : str
        Path where the file will be saved.
    """
    nifti_image = nib.Nifti1Image(image_data, affine, header)
    nib.save(nifti_image, output_path)

def run_n4_bias_correction(image_array):
    """
    Perform N4 Bias Field Correction on a 3D image array.

    Parameters
    ----------
    image_array : numpy.ndarray
        The input image data as a numpy array.

    Returns
    -------
    corrected_array : numpy.ndarray
        The bias-field corrected image data.
    """
    # Convert numpy array to SimpleITK image
    sitk_image = sitk.GetImageFromArray(image_array)
    
    # Generate a mask using Otsu thresholding
    mask_image = sitk.OtsuThreshold(sitk_image, 0, 1, 200)
    sitk_image = sitk.Cast(sitk_image, sitk.sitkFloat32)

    # Configure and execute N4 Bias Field Correction
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    output_image = corrector.Execute(sitk_image, mask_image)
    
    corrected_array = sitk.GetArrayFromImage(output_image)
    return corrected_array

def process_single_file(file_pair):
    """
    Worker function to process a single NIfTI file.

    Parameters
    ----------
    file_pair : tuple
        A tuple containing (input_file_path, output_file_path).
    """
    input_path, output_path = file_pair
    
    if os.path.exists(output_path):
        print(f"Skip: File already exists at {output_path}")
        return
    
    try:
        # Load, Correct, and Save
        data, affine, header = load_nifti(input_path)
        corrected_data = run_n4_bias_correction(data)
        save_nifti(corrected_data, affine, header, output_path)
        print(f"Success: {os.path.basename(input_path)} corrected.")
    except Exception as e:
        print(f"Error processing {input_path}: {e}")

def process_directory_recursively(input_dir, output_dir):
    """
    Walk through a directory and apply N4 correction to all NIfTI files.

    Parameters
    ----------
    input_dir : str
        Source directory containing raw .nii.gz files.
    output_dir : str
        Target directory to save corrected files.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    tasks = []

    for root, _, files in os.walk(input_dir):
        for file in files:
            if file.endswith(".nii.gz"):
                input_file_path = os.path.join(root, file)
                
                # Maintain subfolder structure
                relative_path = os.path.relpath(root, input_dir)
                target_subfolder = os.path.join(output_dir, relative_path)
                
                if not os.path.exists(target_subfolder):
                    os.makedirs(target_subfolder)
                
                output_file_path = os.path.join(target_subfolder, file)
                tasks.append((input_file_path, output_file_path))
    
    # Parallel processing using a Process Pool
    num_cores = cpu_count()
    print(f"Starting N4 Correction using {num_cores} cores...")
    with Pool(num_cores) as pool:
        pool.map(process_single_file, tasks)

if __name__ == "__main__":
    # Define datasets to process
    datasets = [
        ('/gpfs/bwfor/work/ws/hd_ck353-my_data/hanyi_liver_project/full_AP_PVP_data/AP', 
         '/gpfs/bwfor/work/ws/hd_ck353-my_data/hanyi_liver_project/full_AP_PVP_data/AP_correction'),
        ('/gpfs/bwfor/work/ws/hd_ck353-my_data/hanyi_liver_project/full_AP_PVP_data/PVP', 
         '/gpfs/bwfor/work/ws/hd_ck353-my_data/hanyi_liver_project/full_AP_PVP_data/PVP_correction')
    ]

    for in_dir, out_dir in datasets:
        print(f"\nProcessing directory: {in_dir}")
        process_directory_recursively(in_dir, out_dir)
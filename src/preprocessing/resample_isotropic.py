import os
import SimpleITK as sitk

def resample_image(image, target_spacing, is_label=False):
    """
    Resample a SimpleITK image to a specified spacing.

    Parameters
    ----------
    image : sitk.Image
        The input SimpleITK image object.
    target_spacing : tuple of float
        The desired spacing (e.g., (1.0, 1.0, 1.0)).
    is_label : bool, optional
        If True, uses Nearest Neighbor interpolation (for masks).
        If False, uses Linear interpolation (for scans). Default is False.

    Returns
    -------
    sitk.Image
        The resampled image object.
    """
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()

    # Calculate new size based on physical dimensions
    new_size = [
        int(round(osz * ospc / tspc))
        for osz, ospc, tspc in zip(original_size, original_spacing, target_spacing)
    ]

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(target_spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    
    if is_label:
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
    else:
        resampler.SetInterpolator(sitk.sitkLinear)

    return resampler.Execute(image)

def run_dynamic_resampling():
    """
    Automatically finds all NIfTI files in the AP folder and resamples 
    them along with their corresponding PVP pairs.
    """
    # 1. Define Paths
    base_path = "/home/hanyi/liver_project/full_dataset"
    input_ap_dir = os.path.join(base_path, "AP_correction")
    input_pvp_dir = os.path.join(base_path, "PVP_correction")
    
    output_ap_dir = os.path.join(base_path, "AP_correction_resampled")
    output_pvp_dir = os.path.join(base_path, "PVP_correction_resampled")

    os.makedirs(output_ap_dir, exist_ok=True)
    os.makedirs(output_pvp_dir, exist_ok=True)

    target_spacing = (1.0, 1.0, 1.0)

    # 2. Automatically find all AP files
    # We assume if AP_001.nii.gz exists, PVP_001.nii.gz should also exist
    all_files = [f for f in os.listdir(input_ap_dir) if f.endswith(".nii.gz")]
    all_files.sort() # Ensure they are processed in order

    print(f"Found {len(all_files)} files in {input_ap_dir}. Starting processing...")

    # 3. Execution Loop
    for idx, ap_filename in enumerate(all_files, 1):
        try:
            # Determine the matching PVP filename
            # Example: AP_001.nii.gz -> PVP_001.nii.gz
            case_id = ap_filename.replace("AP_", "").replace(".nii.gz", "")
            pvp_filename = f"PVP_{case_id}.nii.gz"
            
            ap_input_path = os.path.join(input_ap_dir, ap_filename)
            pvp_input_path = os.path.join(input_pvp_dir, pvp_filename)

            # Safety Check: Does the matching PVP file exist?
            if not os.path.exists(pvp_input_path):
                print(f"Warning: Matching PVP file not found for {ap_filename}. Skipping...")
                continue

            # Load
            ap_img = sitk.ReadImage(ap_input_path)
            pvp_img = sitk.ReadImage(pvp_input_path)

            # Resample
            ap_res = resample_image(ap_img, target_spacing, is_label=False)
            pvp_res = resample_image(pvp_img, target_spacing, is_label=False)

            # Save (using consistent naming)
            sitk.WriteImage(ap_res, os.path.join(output_ap_dir, f"AP_{case_id}_resampled.nii.gz"))
            sitk.WriteImage(pvp_res, os.path.join(output_pvp_dir, f"PVP_{case_id}_resampled.nii.gz"))

            if idx % 10 == 0:
                print(f"Progress: {idx}/{len(all_files)} files processed...")

        except Exception as e:
            print(f"Error processing {ap_filename}: {e}")

    print("Dynamic resampling complete.")

if __name__ == "__main__":
    run_dynamic_resampling()
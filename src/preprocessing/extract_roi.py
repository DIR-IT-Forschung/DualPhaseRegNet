import os
import nibabel as nib
import numpy as np
import pandas as pd

def crop_to_label(image_data, mask_data, label_id):
    """
    Extract the ROI (Region of Interest) by cropping the image based on a mask label.

    Parameters
    ----------
    image_data : numpy.ndarray
        The 3D matrix of the original image.
    mask_data : numpy.ndarray
        The 3D matrix of the segmentation mask.
    label_id : int
        The integer ID of the organ to extract (MRSegmentator labels: 1 for Spleen, 5 for Liver).

    Returns
    -------
    cropped_img : numpy.ndarray or None
        The cropped 3D image array. Returns None if the label is not found.
    bbox : tuple or None
        Bounding box coordinates (z_min, z_max, y_min, y_max, x_min, x_max).
    size : tuple or None
        The shape of the cropped ROI.
    """
    coords = np.where(mask_data == label_id)
    
    # If the label does not exist in the mask, skip it
    if coords[0].size == 0:
        return None, None, None

    # Calculate bounding box coordinates
    z_min, z_max = coords[0].min(), coords[0].max()
    y_min, y_max = coords[1].min(), coords[1].max()
    x_min, x_max = coords[2].min(), coords[2].max()

    # Execute cropping
    cropped_img = image_data[z_min:z_max+1, y_min:y_max+1, x_min:x_max+1]
    bbox = (z_min, z_max, y_min, y_max, x_min, x_max)
    size = cropped_img.shape
    
    return cropped_img, bbox, size

def run_roi_extraction_pipeline():
    """
    Main logic: Iterate through datasets, extract Liver and Spleen ROIs, 
    and save both the cropped images and metadata.
    """
    # --- Configuration ---
    base_path = '/home/hanyi/hanyi_liver_project/full_dataset'
    
    # Structure: Phase -> (Image Subfolder, Mask Subfolder)
    dataset_config = {
        'AP': ('AP_correction_resampled', 'AP_correction_resampled_masks'),
        'PVP': ('PVP_correction_resampled', 'PVP_correction_resampled_masks')
    }
    
    # Map label IDs to organ names
    organs_to_process = {
        1: 'spleen',
        5: 'liver'
    }
    
    # Dictionary to store metadata for CSV export
    roi_statistics = {name: [] for name in organs_to_process.values()}

    # --- Execution ---
    for phase, (img_sub, mask_sub) in dataset_config.items():
        img_dir = os.path.join(base_path, img_sub)
        mask_dir = os.path.join(base_path, mask_sub)
        
        if not os.path.exists(mask_dir):
            print(f"Warning: Skipping {phase}, mask directory not found: {mask_dir}")
            continue

        print(f"Processing phase: {phase}...")

        # Process all .nii.gz files found in the mask directory
        for filename in sorted(os.listdir(mask_dir)):
            if not filename.endswith('.nii.gz'):
                continue
            
            # Extract Case ID (Assumes format: Phase_ID_...)
            parts = filename.split('_')
            if len(parts) < 2:
                continue
            case_id = parts[1]

            # Construct full paths
            mask_path = os.path.join(mask_dir, filename)
            image_path = os.path.join(img_dir, f"{phase}_{case_id}_resampled.nii.gz")  # images are named <PHASE>_<ID>_resampled.nii.gz

            if not os.path.exists(image_path):
                print(f"Error: Image file not found for case {case_id} at {image_path}")
                continue

            # Load NIfTI data
            try:
                mask_nii = nib.load(mask_path)
                img_nii = nib.load(image_path)
                mask_data = mask_nii.get_fdata()
                img_data = img_nii.get_fdata()
                affine = img_nii.affine
            except Exception as e:
                print(f"Failed to load data for case {case_id}: {e}")
                continue

            # Extract ROI for each organ defined in config
            for label_id, organ_name in organs_to_process.items():
                roi_data, bbox, size = crop_to_label(img_data, mask_data, label_id)
                
                if roi_data is not None:
                    # Create save directory
                    save_dir = os.path.join(base_path, f"roi_{organ_name}_{phase}")
                    os.makedirs(save_dir, exist_ok=True)
                    
                    # Save cropped NIfTI image
                    roi_nii = nib.Nifti1Image(roi_data, affine)
                    save_name = f"{phase}_{case_id}_{organ_name}_roi.nii.gz"
                    nib.save(roi_nii, os.path.join(save_dir, save_name))
                    
                    # Store statistics for CSV
                    roi_statistics[organ_name].append({
                        'phase': phase,
                        'id': case_id,
                        'size': size,
                        'bbox': bbox
                    })

    # --- Export Statistics to CSV ---
    for organ_name, info_list in roi_statistics.items():
        if info_list:
            df = pd.DataFrame(info_list)
            csv_path = os.path.join(base_path, f'roi_{organ_name}_info.csv')
            df.to_csv(csv_path, index=False)
            print(f"Statistics saved to: {csv_path}")

if __name__ == "__main__":
    run_roi_extraction_pipeline()
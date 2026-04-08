import os
import torch
import nibabel as nib
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm
from monai.networks.nets import ResNetFeatures

def get_feature_extractor(model_name="resnet50", device="cuda"):
    """
    Initialize a pre-trained 3D ResNet model for feature extraction.

    Parameters
    ----------
    model_name : str
        The name of the ResNet architecture (e.g., "resnet50").
    device : torch.device
        The device to load the model onto.

    Returns
    -------
    torch.nn.Module
        The initialized model in evaluation mode.
    """
    model = ResNetFeatures(
        model_name=model_name,
        pretrained=True, # 
        spatial_dims=3,
        in_channels=1
    ).to(device)
    model.eval()
    return model

def run_feature_extraction():
    """
    Load ROI NIfTI files, normalize intensities, resize to target dimensions,
    and extract deep features using ResNet. Features are saved as .npy files.
    """
    # --- Configuration ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = '/home/hanyi/hanyi_liver_project/full_dataset'
    feat_base_dir = os.path.join(base_dir, 'features')
    
    # Task definitions: (roi_subfolder, target_spatial_size)
    roi_tasks = [
        ('roi_liver_AP', (192, 160, 64)),
        ('roi_liver_PVP', (192, 160, 64)),
        ('roi_spleen_AP', (96, 128, 64)),
        ('roi_spleen_PVP', (96, 128, 64)),
    ]

    # Initialize the model
    print(f"Loading ResNet-50 model on {device}...")
    model = get_feature_extractor(model_name="resnet50", device=device)

    # --- Execution ---
    for roi_folder, target_size in roi_tasks:
        roi_dir = os.path.join(base_dir, roi_folder)
        save_dir = os.path.join(feat_base_dir, f"{roi_folder}_feat50")
        os.makedirs(save_dir, exist_ok=True)

        if not os.path.exists(roi_dir):
            print(f"Warning: Directory not found, skipping: {roi_dir}")
            continue

        # Collect all NIfTI files
        files = [f for f in os.listdir(roi_dir) if f.endswith('.nii') or f.endswith('.nii.gz')]
        
        for filename in tqdm(files, desc=f"Extracting features from {roi_folder}"):
            try:
                # 1. Load and Normalize Image
                img_path = os.path.join(roi_dir, filename)
                img_data = nib.load(img_path).get_fdata().astype(np.float32)
                
                # Min-Max Normalization
                img_min, img_max = img_data.min(), img_data.max()
                img_data = (img_data - img_min) / (img_max - img_min + 1e-8)

                # 2. Prepare Tensor and Resize
                # Convert to (Batch, Channel, Depth, Height, Width)
                img_tensor = torch.from_numpy(img_data).unsqueeze(0).unsqueeze(0)
                img_tensor = F.interpolate(
                    img_tensor, 
                    size=target_size, 
                    mode='trilinear', 
                    align_corners=False
                ).to(device)

                # 3. Feature Extraction
                with torch.no_grad():
                    # model() returns a list of features from different stages
                    # We typically use the last feature map [-1]
                    output_features = model(img_tensor)
                    # Squeeze batch dim and move to CPU: (Channels, D, H, W)
                    feature_map = output_features[-1].squeeze(0).cpu().numpy()

                # 4. Save Feature Map
                # Clean filename to save as .npy
                clean_name = filename.split('.nii')[0] + '_feature.npy'
                save_path = os.path.join(save_dir, clean_name)
                np.save(save_path, feature_map)

            except Exception as e:
                print(f"\n[Error] Failed to process {filename} in {roi_folder}: {e}")

if __name__ == "__main__":
    run_feature_extraction()
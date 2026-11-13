import os
import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
from tqdm import tqdm
from monai.networks.nets import ResNetFeatures

# Frozen, pretrained 3D ResNet-50 (MedicalNet weights via MONAI) used purely as a fixed
# feature extractor: eval mode, no gradients, features computed once and stored as .npy.
TARGET_SIZE = (128, 128, 128)   # every ROI is resized to 128^3 -> layer3 map is 1024 x 8 x 8 x 8
FEATURE_LAYER = -2              # ResNetFeatures returns [stem, layer1, layer2, layer3, layer4]; -2 = layer3


def get_feature_extractor(device="cuda"):
    model = ResNetFeatures(
        model_name="resnet50",
        pretrained=True,
        spatial_dims=3,
        in_channels=1,
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def run_feature_extraction(base_dir='/home/hanyi/hanyi_liver_project/full_dataset'):
    """
    Input : ROI NIfTI files written by extract_roi.py  ->  <base_dir>/roi_<organ>_<phase>/<phase>_<id>_<organ>_roi.nii.gz
    Output: <base_dir>/roi_feat/<phase>_<organ>_roi_feat50/<phase>_<id>_<organ>_roi_feature.npy  (1 x 1024 x 8 x 8 x 8)
            (the folder / file names read by dual_phase_dataset.py)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_feature_extractor(device)

    for phase in ("AP", "PVP"):
        for organ in ("liver", "spleen"):
            roi_dir = os.path.join(base_dir, f"roi_{organ}_{phase}")
            save_dir = os.path.join(base_dir, "roi_feat", f"{phase}_{organ}_roi_feat50")
            if not os.path.exists(roi_dir):
                print(f"Warning: directory not found, skipping: {roi_dir}")
                continue
            os.makedirs(save_dir, exist_ok=True)

            files = sorted(f for f in os.listdir(roi_dir) if f.endswith(".nii") or f.endswith(".nii.gz"))
            for fname in tqdm(files, desc=f"{phase} {organ}"):
                img = nib.load(os.path.join(roi_dir, fname)).get_fdata().astype(np.float32)

                # z-score normalisation per ROI
                img = (img - np.mean(img)) / (np.std(img) + 1e-5)

                x = torch.from_numpy(img).unsqueeze(0).unsqueeze(0)          # (1, 1, D, H, W)
                x = F.interpolate(x, size=TARGET_SIZE, mode="trilinear", align_corners=False).to(device)

                with torch.no_grad():
                    feat = model(x)[FEATURE_LAYER]                           # (1, 1024, 8, 8, 8)

                out_name = fname.split(".nii")[0] + "_feature.npy"
                np.save(os.path.join(save_dir, out_name), feat.cpu().numpy())


if __name__ == "__main__":
    run_feature_extraction()

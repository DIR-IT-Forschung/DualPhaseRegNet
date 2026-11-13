# DualPhaseRegNet

Official implementation of **DualPhaseRegNet**, a multimodal deep learning model that predicts the post-treatment albumin-bilirubin (ALBI) score of patients with hepatocellular carcinoma after drug-eluting bead transarterial chemoembolization (DEB-TACE) from pretreatment dual-phase MRI and clinical features. A predicted increase in ALBI grade is classified as liver function decline.

Study: **"Predicting Liver Function Decline After DEB-TACE in HCC Patients by Pretreatment MRI and Clinical Features"**

## Model

- **Inputs**: liver and spleen ROIs from arterial-phase (AP) and portal venous-phase (PVP) contrast-enhanced MRI, plus four scalar features: liver volume, spleen volume, liver-to-spleen volume ratio (LSVR), and pretreatment ALBI score.
- **Frozen backbone**: a pretrained 3D ResNet-50 (MedicalNet weights, loaded via MONAI) is used only as a fixed feature extractor. It is **not fine-tuned**. Each ROI is z-score normalized, resized to 128 × 128 × 128, and passed once through the backbone. The layer-3 feature map (1024 × 8 × 8 × 8) is stored as `.npy`.
- **Trainable part** (~0.64 M parameters):
  - **Phase fusion**: for each organ, the AP and PVP features are concatenated (2048 channels), then passed through a 1×1×1 convolution (2048→128) and a 3×3×3 grouped convolution (128→64, 4 groups). Each convolution is followed by batch normalization and ReLU, then global average pooling.
  - **Scalar encoder**: Linear 4→16, batch normalization, ReLU, dropout (0.1).
  - **Regression head**: the 144-dim joint vector goes through Linear 144→32, batch normalization, ReLU, dropout (0.1), then Linear 32→1, giving the post-treatment ALBI score.
- **Training**: Huber loss (δ = 1.0), AdamW (lr 1e-3, weight decay 0.01), exponential LR decay, batch size 16, up to 100 epochs, early stopping with patience 10, seed 42, no oversampling. The final-epoch weights (`last.ckpt`) were used for all reported analyses.

## Pipeline

| Step | Script |
| --- | --- |
| 1. N4 bias field correction | `src/preprocessing/n4_correction.py` |
| 2. Resampling to 1 mm isotropic (linear) | `src/preprocessing/resample_isotropic.py` |
| 3. Liver / spleen segmentation (MRSegmentator; labels 1 = spleen, 5 = liver) | `src/preprocessing/run_mrsegmentator.py` |
| 4. ROI cropping | `src/preprocessing/extract_roi.py` |
| 5. Frozen ResNet-50 feature extraction | `src/preprocessing/deep_feature_extraction.py` |
| 6. Organ volumes, LSVR, z-score standardization (fitted on the training cohort) | `src/preprocessing/build_scalar_table.py` |
| 7. Training | `train.py` |
| 8. Inference and evaluation | `predict_evaluate.py` |

Organ volumes are computed on the 1-mm AP and PVP masks and averaged across the two phases.

## Released files

- `weights/DualPhaseRegNet_last.ckpt`: trained weights of the reported model (final epoch).
- `assets/input_scaler.joblib`, `assets/output_scaler.joblib`: standardization parameters fitted on the training cohort. The input scaler columns are `Pre_Score`, `liver_volume`, `spleen_volume`, `ratio`.

Patient images, segmentations, clinical tables, and train/test ID lists are not included because of data-protection regulations.

## Repository structure

```text
DualPhaseRegNet/
├── src/
│   ├── preprocessing/
│   │   ├── n4_correction.py
│   │   ├── resample_isotropic.py
│   │   ├── run_mrsegmentator.py
│   │   ├── extract_roi.py
│   │   ├── deep_feature_extraction.py
│   │   └── build_scalar_table.py
│   └── models/
│       ├── dual_phase_regnet.py
│       └── dual_phase_dataset.py
├── weights/DualPhaseRegNet_last.ckpt
├── assets/                  # input_scaler.joblib, output_scaler.joblib
├── train.py
├── predict_evaluate.py
└── requirements.txt
```

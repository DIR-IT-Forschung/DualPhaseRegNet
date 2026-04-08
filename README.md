# DualPhaseRegNet

Official implementation of **DualPhaseRegNet**, a deep learning framework designed to predict liver function decline (ALBI score changes) in HCC patients following DEB-TACE treatment.

## 📖 Overview

This repository provides the complete end-to-end pipeline for the study:  
**"Predicting Liver Function Decline After DEB-TACE in HCC Patients by Pretreatment MRI and Clinical Features"**.

DualPhaseRegNet is a multi-modal fusion network that integrates:
- **3D Imaging Features**: Extracted from Arterial Phase (AP) and Portal Venous Phase (PVP) MRI of both the liver and spleen.
- **Clinical Tabular Data**: Including pretreatment ALBI scores, organ volumes, and other clinical indicators.

[Image of dual-stream neural network architecture for medical imaging]

## 🛠️ Key Features
- **Automated Preprocessing**: Full pipeline including N4 bias correction, resampling, and ROI extraction.
- **Deep Feature Encoding**: Utilizes a 3D ResNet-50 backbone (via MONAI) to capture high-dimensional radiomic-like features.
- **Clinical Interpretability**: Predicts continuous post-procedural ALBI scores and categorizes clinical worsening (Grade 1/2 to Grade 3).
- **Framework**: Built on PyTorch Lightning for scalable and reproducible deep learning experiments.

## 📁 Repository Structure
```text
DualPhaseRegNet/
├── src/
│   ├── preprocessing/       # Scripts for N4 correction, Resampling, ROI & Feature extraction
│   │   ├── n4_correction.py
│   │   ├── resample_to_1mm.py
│   │   ├── run_segmentation.py
│   │   ├── extract_roi.py
│   │   └── extract_resnet_features.py
│   └── models/              # Model architecture and DataModule
│       ├── dual_phase_regnet.py
│       └── liver_data_module.py
├── assets/                  # Pre-trained scalers (.joblib) and model weights
├── train.py                 # Main training entry point
├── predict_evaluate.py      # Batch inference and clinical metrics evaluation
├── requirements.txt         # Environment dependencies
└── .gitignore               # Files to exclude from version control
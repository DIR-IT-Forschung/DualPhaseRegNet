"""
Build the scalar (tabular) inputs of DualPhaseRegNet and standardize them.

1. Organ volumes: for every patient, liver (MRSegmentator label 5) and spleen (label 1)
   volumes are computed on the 1-mm isotropic AP and PVP masks (voxel count x voxel volume, mm^3)
   and averaged across the two phases. LSVR = liver volume / spleen volume.
2. The volumes are merged with the ALBI table (ID, Pre_Score, Post_Score, label1).
3. Z-score standardization: StandardScaler fitted on the TRAINING cohort only
   - input_scaler  on ['Pre_Score', 'liver_volume', 'spleen_volume', 'ratio']  (column order matters)
   - output_scaler on ['Post_Score']
   and applied to the training and test cohorts.

Outputs
    <tables_dir>/scalar_values_table_before_standarization.csv
    <tables_dir>/scalar_values_table_after_standardization.csv   (read by train.py / predict_evaluate.py)
    <assets_dir>/input_scaler.joblib, <assets_dir>/output_scaler.joblib
"""
import os
import argparse
import joblib
import numpy as np
import pandas as pd
import nibabel as nib
from sklearn.preprocessing import StandardScaler

LABELS = {'spleen': 1, 'liver': 5}          # MRSegmentator labels
INPUT_COLS = ['Pre_Score', 'liver_volume', 'spleen_volume', 'ratio']
OUTPUT_COLS = ['Post_Score']


def organ_volumes(mask_path):
    """Return {'liver': mm^3, 'spleen': mm^3} for one mask."""
    nii = nib.load(mask_path)
    mask = np.asanyarray(nii.dataobj)
    voxel_mm3 = float(np.prod(nii.header.get_zooms()[:3]))
    return {organ: float((mask == lab).sum()) * voxel_mm3 for organ, lab in LABELS.items()}


def compute_volume_table(ap_mask_dir, pvp_mask_dir):
    rows = []
    for fname in sorted(os.listdir(ap_mask_dir)):
        if not fname.endswith('.nii.gz'):
            continue
        case_id = fname.split('_')[1]                     # AP_001_resampled_seg.nii.gz -> 001
        pvp_path = os.path.join(pvp_mask_dir, fname.replace('AP_', 'PVP_', 1))
        if not os.path.exists(pvp_path):
            print(f'Warning: no PVP mask for case {case_id}, skipped')
            continue
        ap = organ_volumes(os.path.join(ap_mask_dir, fname))
        pvp = organ_volumes(pvp_path)
        liver = (ap['liver'] + pvp['liver']) / 2
        spleen = (ap['spleen'] + pvp['spleen']) / 2
        rows.append({'ID': f'P{case_id}', 'spleen_volume': spleen, 'liver_volume': liver,
                     'ratio': liver / spleen})
    return pd.DataFrame(rows)


def read_ids(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def main(args):
    vol = compute_volume_table(args.ap_mask_dir, args.pvp_mask_dir)
    albi = pd.read_csv(args.albi_table)                       # needs ID, Pre_Score, Post_Score, label1
    df = pd.merge(albi, vol, on='ID', how='inner')
    os.makedirs(args.tables_dir, exist_ok=True)
    os.makedirs(args.assets_dir, exist_ok=True)
    df.to_csv(os.path.join(args.tables_dir, 'scalar_values_table_before_standarization.csv'), index=False)

    train_ids = read_ids(os.path.join(args.ids_dir, 'train_ids_label1.txt'))
    test_ids = read_ids(os.path.join(args.ids_dir, 'test_ids_label1.txt'))
    train_df = df[df['ID'].isin(train_ids)].copy()
    test_df = df[df['ID'].isin(test_ids)].copy()

    input_scaler = StandardScaler().fit(train_df[INPUT_COLS])
    output_scaler = StandardScaler().fit(train_df[OUTPUT_COLS])
    for part in (train_df, test_df):
        part[INPUT_COLS] = input_scaler.transform(part[INPUT_COLS])
        part[OUTPUT_COLS] = output_scaler.transform(part[OUTPUT_COLS])

    joblib.dump(input_scaler, os.path.join(args.assets_dir, 'input_scaler.joblib'))
    joblib.dump(output_scaler, os.path.join(args.assets_dir, 'output_scaler.joblib'))
    out = pd.concat([train_df, test_df]).sort_values('ID').reset_index(drop=True)
    out.to_csv(os.path.join(args.tables_dir, 'scalar_values_table_after_standardization.csv'), index=False)
    print(f'Train={len(train_df)}, Test={len(test_df)}; tables written to {args.tables_dir}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description='Organ volumes + z-score standardization')
    p.add_argument('--ap_mask_dir', default='./full_dataset/AP_correction_resampled_masks')
    p.add_argument('--pvp_mask_dir', default='./full_dataset/PVP_correction_resampled_masks')
    p.add_argument('--albi_table', default='./tables/Grade_Score_Label_updated.csv')
    p.add_argument('--ids_dir', default='./fixed_id_189')
    p.add_argument('--tables_dir', default='./tables')
    p.add_argument('--assets_dir', default='./assets')
    main(p.parse_args())

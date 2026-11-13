import os
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, WeightedRandomSampler
from monai.data import DataLoader
import pytorch_lightning as pl
from typing import Optional

class LiverFunctionDataset(Dataset):
    """
    Dataset for loading Multi-phase MRI features and Clinical tabular data.
    """
    def __init__(self, ids_file, 
                 roi_liver_ap_feat, roi_liver_pvp_feat,
                 roi_spleen_ap_feat, roi_spleen_pvp_feat,
                 scalar_values_table_path):
        
        # Read patient IDs from the split file
        with open(ids_file, 'r') as f:
            self.ids = [line.strip() for line in f.readlines()]

        self.roi_dirs = {
            'liver_ap': roi_liver_ap_feat,
            'liver_pvp': roi_liver_pvp_feat,
            'spleen_ap': roi_spleen_ap_feat,
            'spleen_pvp': roi_spleen_pvp_feat,
        }

        # Load clinical data table
        self.scalar_values_table = pd.read_csv(scalar_values_table_path).set_index('ID')

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        pid = self.ids[idx]
        
        # Consistent with your previous naming: AP_001_feature.npy
        # If your IDs in the list are like 'P001', lstrip('P') ensures it matches '001'
        clean_id = pid.lstrip('P')

        # Define file patterns based on your extraction script
        file_patterns = {
            'liver_ap':   f"AP_{clean_id}_liver_roi_feature.npy",
            'liver_pvp':  f"PVP_{clean_id}_liver_roi_feature.npy",
            'spleen_ap':  f"AP_{clean_id}_spleen_roi_feature.npy",
            'spleen_pvp': f"PVP_{clean_id}_spleen_roi_feature.npy",
        }

        # Load pre-extracted deep features
        features = {}
        for key, dir_path in self.roi_dirs.items():
            feature_path = os.path.join(dir_path, file_patterns[key])
            if not os.path.exists(feature_path):
                raise FileNotFoundError(f"Feature not found: {feature_path}")
            
            feature = np.load(feature_path)
            features[key] = torch.tensor(feature, dtype=torch.float32)

        # Load Scalar (Tabular) features
        row = self.scalar_values_table.loc[pid]
        
        return {
            **features,
            'liver_volume': torch.tensor(row['liver_volume'], dtype=torch.float32),
            'spleen_volume': torch.tensor(row['spleen_volume'], dtype=torch.float32),
            'ratio': torch.tensor(row['ratio'], dtype=torch.float32),
            'pre_score': torch.tensor(row['Pre_Score'], dtype=torch.float32),
            'post_score': torch.tensor(row['Post_Score'], dtype=torch.float32)
        }

class LiverFunctionDataModule(pl.LightningDataModule):
    """
    LightningDataModule to manage training, validation datasets and data loaders.
    Optional oversampling for imbalanced data (use_sampler); the reported model was trained WITHOUT oversampling.
    """
    def __init__(self, roi_feat_dir, ids_dir, scalar_values_table_path, 
                 batch_size=4, num_workers=4, use_sampler=False):
        super().__init__()
        self.roi_feat_dir = roi_feat_dir
        self.ids_dir = ids_dir
        self.scalar_values_table_path = scalar_values_table_path
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.use_sampler = use_sampler

    def _get_sampler(self, dataset):
        """
        Computes weights to balance classes based on 'label1' column.
        """
        table_subset = dataset.scalar_values_table.loc[dataset.ids]
        labels = table_subset['label1'].values.astype(int)
        
        class_counts = np.bincount(labels, minlength=2)
        class_counts = np.where(class_counts == 0, 1, class_counts)
        weights_per_class = 1. / class_counts
        
        sample_weights = torch.tensor([weights_per_class[l] for l in labels], dtype=torch.float)

        sampler = WeightedRandomSampler(
            weights=sample_weights, 
            num_samples=len(sample_weights), 
            replacement=True
        )
        
        print(f"\n--- Sampler Initialized ---")
        print(f"Class counts: 0={class_counts[0]}, 1={class_counts[1]}")
        return sampler

    def setup(self, stage: Optional[str] = None):
        # Paths for feature directories
        feat_paths = {
            'roi_liver_ap_feat': os.path.join(self.roi_feat_dir, "AP_liver_roi_feat50"),
            'roi_liver_pvp_feat': os.path.join(self.roi_feat_dir, "PVP_liver_roi_feat50"),
            'roi_spleen_ap_feat': os.path.join(self.roi_feat_dir, "AP_spleen_roi_feat50"),
            'roi_spleen_pvp_feat': os.path.join(self.roi_feat_dir, "PVP_spleen_roi_feat50"),
        }

        if stage in (None, "fit"):
            self.train_dataset = LiverFunctionDataset(
                ids_file=os.path.join(self.ids_dir, "train_ids_label1.txt"),
                scalar_values_table_path=self.scalar_values_table_path,
                **feat_paths
            )
            self.train_sampler = self._get_sampler(self.train_dataset)

        if stage in (None, "fit", "test"):
            self.val_dataset = LiverFunctionDataset(
                ids_file=os.path.join(self.ids_dir, "test_ids_label1.txt"),
                scalar_values_table_path=self.scalar_values_table_path,
                **feat_paths
            )

    def train_dataloader(self):
        # Evaluation: plain, ordered pass over the training set
        if getattr(self, 'eval_mode', False):
            return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=False,
                              num_workers=self.num_workers, pin_memory=True)
        # Training: shuffle (reported model), or oversample if use_sampler=True
        return DataLoader(
            self.train_dataset, 
            batch_size=self.batch_size, 
            sampler=self.train_sampler if self.use_sampler else None,
            shuffle=False if self.use_sampler else True,
            num_workers=self.num_workers, 
            pin_memory=True
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset, 
            batch_size=self.batch_size, 
            shuffle=False, 
            num_workers=self.num_workers, 
            pin_memory=True
        )
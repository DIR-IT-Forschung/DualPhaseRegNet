import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

class DualPhaseRegNet(pl.LightningModule):
    """
    DualPhaseRegNet implementation for predicting liver function decline.
    Fuses Multi-phase MRI features (AP & PVP) with Tabular clinical data.
    """
    def __init__(
        self,
        learning_rate: float = 1e-3,
        dropout_rate: float = 0.2,
        max_epochs: int = 100,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.learning_rate = learning_rate
        self.dropout_rate = dropout_rate
        self.max_epochs = max_epochs

        # 1. Image Phase Fusion Module (AP + PVP)
        # Uses 3x3x3 Conv for spatial features and Grouped Conv to reduce complexity
        def build_fusion_block():
            return nn.Sequential(
                nn.Conv3d(in_channels=2048, out_channels=128, kernel_size=1),
                nn.BatchNorm3d(128),
                nn.ReLU(),
                nn.Conv3d(in_channels=128, out_channels=64, kernel_size=3, padding=1, groups=4),
                nn.BatchNorm3d(64),
                nn.ReLU()
            )

        self.phase_fusion_liver = build_fusion_block()
        self.phase_fusion_spleen = build_fusion_block()

        # 2. Clinical Tabular Encoder
        # Maps 4 features [liver_vol, spleen_vol, ratio, pre_score] to a 16-dim embedding
        self.tabular_encoder = nn.Sequential(
            nn.Linear(4, 16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Dropout(p=self.dropout_rate)
        )

        # 3. Final Regressor Head
        # Input: 64 (liver) + 64 (spleen) + 16 (tabular) = 144 dimensions
        self.regressor = nn.Sequential(
            nn.Linear(64 + 64 + 16, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(p=self.dropout_rate),
            nn.Linear(32, 1),
        )

        self.loss_fn = nn.HuberLoss(delta=1.0)

    def forward(self, batch):
        """
        Forward pass of the DualPhaseRegNet.
        Expected input: Dictionary containing 'liver_ap', 'liver_pvp', 'spleen_ap', 'spleen_pvp',
        and clinical scalars.
        """
        # Squeeze the single channel dimension if present
        l_ap = batch['liver_ap'].squeeze(1)
        l_pvp = batch['liver_pvp'].squeeze(1)
        s_ap = batch['spleen_ap'].squeeze(1)
        s_pvp = batch['spleen_pvp'].squeeze(1)

        # Multi-phase Image Fusion & Global Average Pooling
        # Liver [B, 2048, 8, 8, 8] -> [B, 64]
        liver_feat = self.phase_fusion_liver(torch.cat([l_ap, l_pvp], dim=1))
        liver_feat = F.adaptive_avg_pool3d(liver_feat, 1).view(liver_feat.size(0), -1)

        # Spleen [B, 2048, 8, 8, 8] -> [B, 64]
        spleen_feat = self.phase_fusion_spleen(torch.cat([s_ap, s_pvp], dim=1))
        spleen_feat = F.adaptive_avg_pool3d(spleen_feat, 1).view(spleen_feat.size(0), -1)

        # Clinical Data Encoding
        def get_scalar(key):
            return batch[key].view(-1, 1).float()

        tab_raw = torch.cat([
            get_scalar('liver_volume'),
            get_scalar('spleen_volume'),
            get_scalar('ratio'),
            get_scalar('pre_score')
        ], dim=1)
        
        tab_feat = self.tabular_encoder(tab_raw)

        # Feature Concatenation & Regression
        combined_features = torch.cat([liver_feat, spleen_feat, tab_feat], dim=1)
        return self.regressor(combined_features)

    def training_step(self, batch, batch_idx):
        pred = self.forward(batch).squeeze(1)
        target = batch['post_score'].float()
        loss = self.loss_fn(pred, target)
        self.log("train_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        pred = self.forward(batch).squeeze(1)
        target = batch['post_score'].float()
        loss = self.loss_fn(pred, target)
        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.learning_rate, weight_decay=1e-2)
        
        # Exponential LR Scheduler
        gamma = (1e-6 / self.learning_rate) ** (1 / self.max_epochs)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)
        
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}
        }
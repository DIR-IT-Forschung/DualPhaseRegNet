import os
import joblib
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# Import custom modules
from src.models.dual_phase_dataset import LiverFunctionDataModule
from src.models.dual_phase_regnet import DualPhaseRegNet

def get_albi_grade(score):
    """
    Standard Clinical ALBI Grading Criteria.
    Grade 1: <= -2.60
    Grade 2: > -2.60 and <= -1.39
    Grade 3: > -1.39
    """
    if score <= -2.60:
        return 1
    elif score <= -1.39:
        return 2
    else:
        return 3

class Evaluator:
    def __init__(self, checkpoint_path, scalar_table_path, assets_dir, roi_feat_dir, ids_dir):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Load Model
        print(f"Loading model from {checkpoint_path}...")
        self.model = DualPhaseRegNet.load_from_checkpoint(checkpoint_path)
        self.model.to(self.device)
        self.model.eval()

        # Load Scalers
        self.target_scaler = joblib.load(os.path.join(assets_dir, 'output_scaler.joblib'))
        self.input_scaler = joblib.load(os.path.join(assets_dir, 'input_scaler.joblib'))

        # Setup DataModule
        self.dm = LiverFunctionDataModule(
            roi_feat_dir=roi_feat_dir,
            ids_dir=ids_dir,
            scalar_values_table_path=scalar_table_path,
            batch_size=1,
            num_workers=4
        )
        self.dm.setup(stage='fit')
        self.dm.eval_mode = True

    def _inverse_pre_score(self, val_norm):
        """Inverse transform the normalized Pre_Score using input_scaler."""
        # Assuming Pre_Score was the 4th feature (index 3) during training
        # Adjust index if Pre_Score position in your tabular data is different
        dummy = np.zeros((len(val_norm), 4)) 
        dummy[:, 3] = val_norm.flatten() 
        return self.input_scaler.inverse_transform(dummy)[:, 3]

    def run_inference(self, loader, name="Dataset"):
        """Run forward pass and return raw scores and grades."""
        all_pre_norm = []
        all_actual_post_norm = []
        all_pred_post_norm = []

        with torch.no_grad():
            for batch in tqdm(loader, desc=f"Inference on {name}"):
                batch_gpu = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                             for k, v in batch.items()}
                
                pred_norm = self.model(batch_gpu).cpu().numpy()
                
                all_pred_post_norm.append(pred_norm)
                all_actual_post_norm.append(batch['post_score'].numpy().reshape(-1, 1))
                all_pre_norm.append(batch['pre_score'].numpy().reshape(-1, 1))

        # Inverse Transform to original scale
        pre_raw = self._inverse_pre_score(np.vstack(all_pre_norm))
        actual_post_raw = self.target_scaler.inverse_transform(np.vstack(all_actual_post_norm)).flatten()
        pred_post_raw = self.target_scaler.inverse_transform(np.vstack(all_pred_post_norm)).flatten()

        return pre_raw, actual_post_raw, pred_post_raw

    def evaluate_regression(self, actual, pred, name):
        """Calculate standard regression metrics."""
        mae = np.mean(np.abs(actual - pred))
        rmse = np.sqrt(np.mean((actual - pred)**2))
        p_corr, _ = pearsonr(actual, pred)
        s_corr, _ = spearmanr(actual, pred)

        print(f"\n" + "="*30)
        print(f" {name} Regression Metrics ")
        print("="*30)
        print(f"MAE:  {mae:.4f}")
        print(f"RMSE: {rmse:.4f}")
        print(f"Pearson R:  {p_corr:.4f}")
        print(f"Spearman R: {s_corr:.4f}")

    def evaluate_clinical_trend(self, pre_raw, actual_post_raw, pred_post_raw, name):
        """Evaluate if the model predicts clinical worsening (Grade increase)."""
        pre_grades = np.array([get_albi_grade(s) for s in pre_raw])
        actual_grades = np.array([get_albi_grade(s) for s in actual_post_raw])
        pred_grades = np.array([get_albi_grade(s) for s in pred_post_raw])

        # Define Binary Labels: Worse (Grade Increase) = 1, Others = 0
        y_true = (actual_grades > pre_grades).astype(int)
        y_pred = (pred_grades > pre_grades).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)
        acc = accuracy_score(y_true, y_pred)

        print(f"\n" + "="*50)
        print(f" {name} Clinical Trend Analysis (Worse=1) ")
        print("="*50)
        print(f"TP: {tp} | TN: {tn} | FP: {fp} | FN: {fn}")
        print(f"Accuracy:  {acc:.2%}")
        print(f"Precision: {precision:.2%}")
        print(f"Recall:    {recall:.2%}")
        print(f"F1-Score:  {f1:.4f}")
        print("-" * 50)

def main():
    # --- Paths Configuration ---
    config = {
        'checkpoint_path': './checkpoints/last.ckpt',
        'scalar_table_path': './tables/scalar_values_table_after_standardization.csv',
        'assets_dir': './assets',
        'roi_feat_dir': './roi_feat',
        'ids_dir': './fixed_id_189'
    }

    evaluator = Evaluator(**config)

    # 1. Process Training Set
    train_pre, train_actual, train_pred = evaluator.run_inference(evaluator.dm.train_dataloader(), "Train")
    evaluator.evaluate_regression(train_actual, train_pred, "Train")
    evaluator.evaluate_clinical_trend(train_pre, train_actual, train_pred, "Train")

    # 2. Process Test Set
    test_pre, test_actual, test_pred = evaluator.run_inference(evaluator.dm.val_dataloader(), "Test")
    evaluator.evaluate_regression(test_actual, test_pred, "Test")
    evaluator.evaluate_clinical_trend(test_pre, test_actual, test_pred, "Test")

if __name__ == "__main__":
    main()
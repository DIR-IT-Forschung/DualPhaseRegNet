import argparse
import os
import pytorch_lightning as pl
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint, EarlyStopping
from pytorch_lightning import seed_everything

# Import custom modules
from src.models.dual_phase_dataset import LiverFunctionDataModule
from src.models.dual_phase_regnet import DualPhaseRegNet

def get_args_parser():
    parser = argparse.ArgumentParser(description="DualPhaseRegNet Training Parameters", add_help=False)
    
    # Path Arguments
    parser.add_argument('--roi_feat_dir', type=str, default='./roi_feat', help='Directory containing .npy features')
    parser.add_argument('--ids_dir', type=str, default='./fixed_id_189', help='Directory containing train/test ID lists')
    parser.add_argument('--scalar_values_table_path', type=str, 
                        default='./tables/scalar_values_table_standardized.csv')
    
    # Hyperparameters
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('--dropout_rate', type=float, default=0.1)
    parser.add_argument('--max_epochs', type=int, default=100)
    parser.add_argument('--early_stopping', type=bool, default=True)
    
    # Logging & Experiment Management
    parser.add_argument('--project_name', type=str, default='DualPhaseRegNet_HCC')
    parser.add_argument('--sub_name', type=str, default='resnet50_baseline')
    parser.add_argument('--log_dir', type=str, default='logs/')
    parser.add_argument('--seed', type=int, default=42)
    
    return parser

def train(args):
    # Set seed for reproducibility
    seed_everything(args.seed, workers=True)

    print("--- Training Configuration ---")
    for arg, value in vars(args).items():
        print(f"{arg}: {value}")

    # Initialize DataModule
    dm = LiverFunctionDataModule(
        roi_feat_dir=args.roi_feat_dir,
        ids_dir=args.ids_dir,
        scalar_values_table_path=args.scalar_values_table_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )

    # Initialize Model (DualPhaseRegNet)
    model = DualPhaseRegNet(
        learning_rate=args.learning_rate,
        dropout_rate=args.dropout_rate,
        max_epochs=args.max_epochs
    )

    # Loggers: CSV for local review, WandB for experiment tracking
    os.makedirs(args.log_dir, exist_ok=True)
    csv_logger = pl_loggers.CSVLogger(args.log_dir, name=args.sub_name)
    wandb_logger = pl_loggers.WandbLogger(
        name=f"{args.project_name}_{args.sub_name}",
        project=args.project_name,
        save_dir=args.log_dir
    )

    # === Callbacks ===
    checkpoint_dir = f"checkpoints/{args.sub_name}"
    
    # 1. Best Model Checkpoint (based on validation loss)
    best_checkpoint_cb = ModelCheckpoint(
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        dirpath=checkpoint_dir,
        filename=f"best-{{epoch:02d}}-{{val_loss:.4f}}",
        save_last=True,
        verbose=True
    )

    # 2. Periodic Checkpoint (every 5 epochs)
    periodic_checkpoint_cb = ModelCheckpoint(
        every_n_epochs=5,
        save_top_k=-1,
        dirpath=os.path.join(checkpoint_dir, "periodic"),
        filename=f"checkpoint-{{epoch:02d}}",
        verbose=True
    )

    # 3. Learning Rate Monitor
    lr_monitor = LearningRateMonitor(logging_interval="epoch")

    # 4. Early Stopping
    callbacks = [best_checkpoint_cb, periodic_checkpoint_cb, lr_monitor]
    if args.early_stopping:
        callbacks.append(EarlyStopping(
            monitor="val_loss",
            patience=15,
            mode="min",
            verbose=True
        ))

    # Initialize Trainer
    trainer = pl.Trainer(
        logger=[csv_logger, wandb_logger],
        callbacks=callbacks,
        max_epochs=args.max_epochs,
        accelerator="auto", # Automatically detects GPU/CPU
        devices=1,
        deterministic=True # For reproducibility
    )

    # Start Training
    trainer.fit(model, dm)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='DualPhaseRegNet Training Entry Point', 
        parents=[get_args_parser()]
    )
    args = parser.parse_args()
    train(args)
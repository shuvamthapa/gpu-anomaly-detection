import argparse
import torch
import numpy as np
import os
from pytorch_lightning import Trainer, seed_everything
from data import NADDataModule
from model import AEModule, VAEModule


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="ae", choices=["ae", "vae"],
                        help="Choose which model to train: ae or vae")
    parser.add_argument("--accelerator", type=str, default="gpu")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    # Set random seed for reproducibility
    seed_everything(42)

    # -----------------------------
    # Dataset paths
    # -----------------------------
    TRAIN_DIR = "Dataset Tesi/Training Set"
    TEST_DIR  = "Dataset Tesi/Test All/Test Set ConnDots/Test all"

    train_list_path = "connected_dots_split/training_fixed.npz"
    val_list_path   = "connected_dots_split/validation_fixed.npz"

    # -----------------------------
    # Hyperparameters
    # -----------------------------
    channels = [16, 32, 64]
    dim_input = 256
    kernel_size = 5
    Nfc = 128
    latent_dim = 20
    max_pooling_kernel = 2
    lr = 1e-3
    threshold = 10.0
    wBCE = 1.0

    # -----------------------------
    # DataModule
    # -----------------------------
    datamodule = NADDataModule(
        train_dir=TRAIN_DIR,
        test_dir=TEST_DIR,
        train_list_path=train_list_path,   # ✅ use lowercase vars
        val_list_path=val_list_path,
        batch_size=args.batch_size
    )

    # -----------------------------
    # Choose Model
    # -----------------------------
    if args.model == "ae":
        print("\n🚀 Training AutoEncoder (AE) ...\n")
        model = AEModule(
            channels, dim_input, kernel_size, Nfc, latent_dim,
            max_pooling_kernel, lr, threshold, wBCE
        )
    else:
        print("\n🚀 Training Variational AutoEncoder (VAE) ...\n")
        model = VAEModule(
            channels, dim_input, kernel_size, Nfc, latent_dim,
            max_pooling_kernel, lr, threshold, wBCE
        )

    # -----------------------------
    # Trainer
    # -----------------------------
    trainer = Trainer(
        max_epochs=args.epochs,
        accelerator=args.accelerator,
        devices=args.devices,
        log_every_n_steps=50
    )

    # -----------------------------
    # Start training
    # -----------------------------
    trainer.fit(model, datamodule=datamodule)

    print("\n✅ Training finished!")
    print("You can find logs and checkpoints inside the 'lightning_logs' directory.")

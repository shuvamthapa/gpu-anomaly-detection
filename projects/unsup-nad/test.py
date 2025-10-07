import argparse
import torch
import numpy as np
from pytorch_lightning import Trainer
from data import NADDataModule
from model import AEModule, VAEModule

# -----------------------------
# Helper to compute threshold
# -----------------------------
def find_threshold(errors_tensors_list, pfa):
    """Compute anomaly threshold from validation errors for given PFA."""
    tensor = torch.cat(errors_tensors_list)
    errors_list = tensor.tolist()
    sorted_errors = sorted(errors_list, reverse=True)
    samples_num = int(len(errors_list) * (pfa / 100.0))
    return sorted_errors[samples_num]

# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="ae", choices=["ae", "vae"],
                        help="Choose model to test: ae or vae")
    parser.add_argument("--ckpt_path", type=str, required=True,
                        help="Path to the checkpoint to load")
    parser.add_argument("--accelerator", type=str, default="gpu")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--pfa", type=float, default=0.01,
                        help="Probability of false alarm (for threshold calibration)")
    args = parser.parse_args()

    # -----------------------------
    # Dataset paths
    # -----------------------------
    TRAIN_DIR = "Dataset Tesi/Training Set"
    TEST_DIR = "Dataset Tesi/Test All/Test Set ConnDots/Test all"
    TRAIN_SPLIT = "connected_dots_split/training_fixed.npz"
    VAL_SPLIT   = "connected_dots_split/validation_fixed.npz"

    # -----------------------------
    # Build datamodule
    # -----------------------------
    datamodule = NADDataModule(
        train_dir=TRAIN_DIR,
        test_dir=TEST_DIR,
        train_list_path=TRAIN_SPLIT,
        val_list_path=VAL_SPLIT,
        batch_size=args.batch_size
    )

    # -----------------------------
    # Choose Model Class
    # -----------------------------
    if args.model == "vae":
        model_class = VAEModule
    else:
        model_class = AEModule

    print(f"\n🚀 Testing {args.model.upper()} model from checkpoint: {args.ckpt_path}")

    # -----------------------------
    # Load model
    # -----------------------------
    model = model_class.load_from_checkpoint(
        args.ckpt_path,
        channels=[16, 32, 64],
        dim_input=256,
        kernel_size=5,
        Nfc=128,
        latent_dim=20,
        max_pooling_kernel=2,
        lr=1e-3,
        threshold=10,
        wBCE=1.0
    )

    # -----------------------------
    # Trainer
    # -----------------------------
    trainer = Trainer(
        accelerator=args.accelerator,
        devices=args.devices
    )

    # -----------------------------
    # Calibrate threshold
    # -----------------------------
    print("\n🔎 Calibrating threshold on validation set...")
    trainer.validate(model=model, datamodule=datamodule, ckpt_path=args.ckpt_path)
    model.threshold = find_threshold(model.errors_list, pfa=args.pfa)
    print(f"✅ Final threshold = {model.threshold}")

    # -----------------------------
    # Test the model
    # -----------------------------
    print(f"\n🧪 Testing {args.model.upper()} model...")
    trainer.test(model=model, datamodule=datamodule, ckpt_path=args.ckpt_path)

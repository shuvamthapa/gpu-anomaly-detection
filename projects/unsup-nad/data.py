import os
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from pytorch_lightning import LightningDataModule

# -------------------------------------------------
# Utility to normalize Windows-style paths
# -------------------------------------------------
def normalize_path(path: str) -> str:
    """Normalize Windows-style backslashes to Linux slashes."""
    return path.replace("\\", "/")

# -------------------------------------------------
# Dataset for Training/Validation
# -------------------------------------------------
class CPSDatasetTrain(Dataset):
    def __init__(self, root_dir, file_list):
        self.root_dir = root_dir
        # make sure all paths are normalized
        self.file_list = [normalize_path(f) for f in file_list]

    def __getitem__(self, idx):
        # Build absolute path
        rel_path = self.file_list[idx]
        full_path = os.path.join(self.root_dir, rel_path)
        full_path = normalize_path(full_path)

        if not os.path.exists(full_path):
            raise FileNotFoundError(f"Missing file: {full_path}")

        image = np.load(full_path)["var_hist"].astype(np.float32) / 255.0
        return torch.tensor(image, dtype=torch.float)

    def __len__(self):
        return len(self.file_list)

# -------------------------------------------------
# Dataset for Testing (with labels)
# -------------------------------------------------
class CPSDatasetTest(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.files = []
        self._scan(root_dir)

    def _scan(self, root_dir):
        for r, _, files in os.walk(root_dir):
            for f in files:
                if f.endswith(".npz"):
                    self.files.append(normalize_path(os.path.join(r, f)))

    def __getitem__(self, idx):
        fpath = self.files[idx]
        if not os.path.exists(fpath):
            raise FileNotFoundError(f"Missing test file: {fpath}")

        image = np.load(fpath)["var_hist"].astype(np.float32) / 255.0

        # heuristic label assignment
        label = 1 if any(tag in fpath for tag in ["1_august", "2_august", "5_july"]) else 0
        return torch.tensor(image, dtype=torch.float), torch.tensor(label, dtype=torch.long)

    def __len__(self):
        return len(self.files)

# -------------------------------------------------
# Lightning DataModule
# -------------------------------------------------
class NADDataModule(LightningDataModule):
    def __init__(self, train_dir, test_dir, train_list_path, val_list_path,
                 batch_size=32, num_workers=4):
        super().__init__()
        self.train_dir = train_dir
        self.test_dir = test_dir
        self.train_list_path = train_list_path
        self.val_list_path = val_list_path
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage=None):
        # Load relative file paths from .npz splits
        train_list = np.load(self.train_list_path)["arr_0"]
        val_list = np.load(self.val_list_path)["arr_0"]

        # Ensure normalized
        train_list = [normalize_path(x) for x in train_list]
        val_list   = [normalize_path(x) for x in val_list]

        self.train_dataset = CPSDatasetTrain(self.train_dir, train_list)
        self.val_dataset   = CPSDatasetTrain(self.train_dir, val_list)
        self.test_dataset  = CPSDatasetTest(self.test_dir)

    def train_dataloader(self):
        return DataLoader(self.train_dataset,
                          batch_size=self.batch_size,
                          shuffle=True,
                          num_workers=self.num_workers)

    def val_dataloader(self):
        return DataLoader(self.val_dataset,
                          batch_size=self.batch_size,
                          shuffle=False,
                          num_workers=self.num_workers)

    def test_dataloader(self):
        return DataLoader(self.test_dataset,
                          batch_size=self.batch_size,
                          shuffle=False,
                          num_workers=self.num_workers)

# -------------------------------------------------
# Quick check
# -------------------------------------------------
if __name__ == "__main__":
    train_dir = "Dataset Tesi/Training Set"
    test_dir  = "Dataset Tesi/Test All/Test Set ConnDots/Test all"

    train_list_path = "connected_dots_split/training_fixed.npz"
    val_list_path   = "connected_dots_split/validation_fixed.npz"

    dm = NADDataModule(train_dir, test_dir, train_list_path, val_list_path,
                       batch_size=2, num_workers=2)
    dm.setup()

    xb = next(iter(dm.train_dataloader()))
    print("Train batch:", xb.shape)

    xb = next(iter(dm.val_dataloader()))
    print("Val batch:", xb.shape)

    xt, yt = next(iter(dm.test_dataloader()))
    print("Test batch:", xt.shape, "Labels:", yt.shape)

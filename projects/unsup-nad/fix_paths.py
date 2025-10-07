import numpy as np

# keep only relative paths from the training root
def fix_split(src_path, dst_path):
    arr = np.load(src_path)["arr_0"]
    fixed = []
    for p in arr:
        # normalize to forward slashes
        p = p.replace("\\", "/")
        # we do NOT prepend Dataset Tesi/Training Set here
        # because data.py already uses file_path_training
        fixed.append(p)
    np.savez_compressed(dst_path, fixed)
    print(f"✅ Saved {len(fixed)} fixed paths to {dst_path}")

fix_split("connected_dots_split/training.npz",
          "connected_dots_split/training_fixed.npz")

fix_split("connected_dots_split/validation.npz",
          "connected_dots_split/validation_fixed.npz")

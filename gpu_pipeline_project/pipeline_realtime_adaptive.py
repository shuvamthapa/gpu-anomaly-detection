#!/usr/bin/env python3
"""
pipeline_realtime_adaptive.py
GPU-accelerated, streaming PCAP -> image -> AE/VAE inference with ADAPTIVE THRESHOLDING.

- Loads your trained AE/VAE (from ~/projects/unsup-nad/model.py checkpoints)
- Streams packets from a PCAP with scapy
- Builds fixed-size windows (e.g., 256 packets) -> packet-size histogram image (256x256)
- Optionally uses CuPy on GPU for fast image ops
- Computes reconstruction error per window
- DECISION = adaptive threshold (mean + k*std) over a sliding window of recent errors

Outputs:
- Console summary with latency/throughput
- Optional CSV with per-window score and threshold for plotting

Example:
  WANDB_MODE=disabled python pipeline_realtime_adaptive.py \
    --pcap data/cic17.pcap \
    --model_type ae \
    --ckpt ~/projects/unsup-nad/lightning_logs/AE_trained/checkpoints/epoch=29-step=270000.ckpt \
    --model_repo ~/projects/unsup-nad \
    --device gpu \
    --window 256 \
    --max_windows 2000 \
    --adaptive_threshold \
    --adapt_warmup 200 \
    --adapt_len 500 \
    --adapt_k 2.5 \
    --save_csv results_ae_adaptive.csv
"""

import os
import time
import argparse
import numpy as np
import torch
from importlib import util as importutil
from scapy.all import PcapReader, Raw

# -----------------------------
# Optional CuPy for GPU arrays
# -----------------------------
try:
    import cupy as cp
    CUPY_OK = True
except Exception:
    CUPY_OK = False

def load_model(repo_root: str, model_type: str, ckpt_path: str, device: str):
    """Dynamically import your Lightning modules and load checkpoint."""
    model_py = os.path.join(repo_root, "model.py")
    spec = importutil.spec_from_file_location("model_mod", model_py)
    model_mod = importutil.module_from_spec(spec)
    spec.loader.exec_module(model_mod)

    if model_type.lower() == "ae":
        model_class = model_mod.AEModule
        default_threshold = 0.0316   # your calibrated AE threshold (just for display / baseline)
    elif model_type.lower() == "vae":
        model_class = model_mod.VAEModule
        default_threshold = 0.0348   # your calibrated VAE threshold (just for display / baseline)
    else:
        raise ValueError("model_type must be 'ae' or 'vae'.")

    # These hyperparams must match your training config
    channels = [16, 32, 64]
    dim_input = 256
    kernel_size = 5
    Nfc = 128
    latent_dim = 20
    max_pooling_kernel = 2
    lr = 1e-3
    threshold = 10.0  # placeholder; we use adaptive threshold for decisions
    wBCE = 1.0

    model = model_class.load_from_checkpoint(
        ckpt_path,
        channels=channels,
        dim_input=dim_input,
        kernel_size=kernel_size,
        Nfc=Nfc,
        latent_dim=latent_dim,
        max_pooling_kernel=max_pooling_kernel,
        lr=lr,
        threshold=threshold,
        wBCE=wBCE,
        map_location="cpu",
    )
    model.eval()
    dev = torch.device("cuda" if device == "gpu" and torch.cuda.is_available() else "cpu")
    model.to(dev)
    return model, dev, default_threshold

def window_to_image(pkt_sizes, dim=256, use_gpu=False):
    """
    Convert a sequence of packet sizes to a 256x256 histogram image.
    - Bin x-axis: packet index position (0..255)
    - Bin y-axis: packet size (clipped 0..255)
    """
    n = len(pkt_sizes)
    # positions 0..255 (clip if less than dim)
    pos = np.arange(n)
    pos = np.clip(pos, 0, dim - 1)
    sizes = np.clip(np.array(pkt_sizes, dtype=np.int32), 0, dim - 1)

    if use_gpu and CUPY_OK:
        img = cp.zeros((dim, dim), dtype=cp.float32)
        img[(sizes, pos)] = 1.0
        img = img / img.max() if float(cp.max(img)) > 0 else img
        return cp.asnumpy(img)
    else:
        img = np.zeros((dim, dim), dtype=np.float32)
        img[sizes, pos] = 1.0
        if img.max() > 0:
            img /= img.max()
        return img

@torch.no_grad()
def score_window(model, dev, img_np):
    """Run one image through the model and compute reconstruction error (weighted BCE-like)."""
    x = torch.from_numpy(img_np).unsqueeze(0).unsqueeze(0).to(dev)  # [1,1,256,256]
    out = model(x)

    # AE: returns (encoded, decoded); VAE: returns (decoded, mu, logvar)
    if isinstance(out, tuple) and len(out) == 2:
        _, decoded = out
    elif isinstance(out, tuple) and len(out) == 3:
        decoded, _, _ = out
    else:
        raise RuntimeError("Unexpected forward() output.")

    pred = decoded
    gt = x
    # plain BCE (no weighting); consistent with your adaptive scoring discussion
    eps = 1e-12
    err_map = -(gt * torch.log(pred + eps) + (1 - gt) * torch.log(1 - pred + eps))
    err = err_map.mean(dim=(1, 2, 3))  # scalar per batch
    return float(err.item())

def adaptive_threshold_update(recent_errors, k):
    """Mean + k*std over recent errors."""
    arr = np.array(recent_errors, dtype=np.float32)
    mu = arr.mean()
    sigma = arr.std(ddof=0)
    return float(mu + k * sigma), float(mu), float(sigma)

def parse_pcap(pcap_path, window, max_windows=None):
    """
    Yield windows (list of packet sizes) from the PCAP.
    Silent on non-IP packets; uses payload length if available else raw length.
    """
    sizes = []
    count = 0
    with PcapReader(pcap_path) as pr:
        for pkt in pr:
            try:
                # favor payload length
                if Raw in pkt:
                    sz = len(pkt[Raw].load)
                else:
                    sz = len(bytes(pkt))
                sizes.append(sz)
                if len(sizes) == window:
                    yield sizes
                    sizes = []
                    count += 1
                    if max_windows and count >= max_windows:
                        break
            except Exception:
                continue
    if sizes:
        # pad the last partial window (optional)
        pad = [0] * (window - len(sizes))
        yield (sizes + pad)

def main():
    ap = argparse.ArgumentParser(description="PCAP -> AE/VAE with Adaptive Thresholding")
    ap.add_argument("--pcap", required=True, help="Path to .pcap")
    ap.add_argument("--model_type", choices=["ae", "vae"], default="ae")
    ap.add_argument("--ckpt", required=True, help="Path to Lightning checkpoint")
    ap.add_argument("--model_repo", required=True, help="Path to repo containing model.py")
    ap.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--window", type=int, default=256, help="Packets per window")
    ap.add_argument("--max_windows", type=int, default=None, help="Limit windows for testing")
    # Adaptive threshold flags
    ap.add_argument("--adaptive_threshold", action="store_true", help="Enable adaptive thresholding")
    ap.add_argument("--adapt_len", type=int, default=500, help="Sliding window length for recent errors")
    ap.add_argument("--adapt_k", type=float, default=2.5, help="Threshold = mean + k*std")
    ap.add_argument("--adapt_warmup", type=int, default=200, help="Start adapting after this many windows")
    # Output
    ap.add_argument("--save_csv", type=str, default=None, help="Save per-window score & threshold CSV")
    args = ap.parse_args()

    model, dev, default_thresh = load_model(args.model_repo, args.model_type, args.ckpt, args.device)
    use_gpu_arrays = (args.device == "gpu" and CUPY_OK)

    print(f"🟢 Using device: {'cuda' if args.device=='gpu' and torch.cuda.is_available() else 'cpu'} | CuPy available: {CUPY_OK}")
    if not args.adaptive_threshold:
        print(f"🔧 Fixed (paper-style) threshold for reference = {default_thresh:.4f}")

    # For reporting
    t0 = time.time()
    n_windows = 0
    n_anom = 0
    infer_times_ms = []
    scores = []
    thresholds = []
    means = []
    stds = []

    # Adaptive buffer
    recent = []

    for win_idx, sizes in enumerate(parse_pcap(args.pcap, args.window, args.max_windows)):
        img = window_to_image(sizes, dim=256, use_gpu=use_gpu_arrays)

        t1 = time.time()
        s = score_window(model, dev, img)
        t2 = time.time()
        infer_times_ms.append((t2 - t1) * 1000.0)
        scores.append(s)

        # Decide threshold
        if args.adaptive_threshold:
            # update buffer
            recent.append(s)
            if len(recent) > args.adapt_len:
                recent.pop(0)

            if len(scores) >= args.adapt_warmup and len(recent) >= 2:
                thr, mu, sd = adaptive_threshold_update(recent, args.adapt_k)
            else:
                thr, mu, sd = default_thresh, float(np.mean(recent)), float(np.std(recent))
        else:
            thr, mu, sd = default_thresh, 0.0, 0.0

        thresholds.append(thr)
        means.append(mu)
        stds.append(sd)

        is_anom = (s > thr)
        n_anom += int(is_anom)
        n_windows += 1

        if (win_idx + 1) % 50 == 0:
            status = "ANOM" if is_anom else "OK"
            print(f"[{win_idx+1}] score={s:.6f} thr={thr:.6f} -> {status}")

    T = time.time() - t0
    thr_avg = float(np.mean(thresholds)) if thresholds else 0.0
    print("\n==== Adaptive Pipeline Report ====")
    print(f"PCAP:         {os.path.abspath(args.pcap)}")
    print(f"Model:        {args.model_type.upper()}")
    print(f"Device:       {'cuda' if args.device=='gpu' and torch.cuda.is_available() else 'cpu'}")
    print(f"Windows:      {n_windows}")
    print(f"Anomalies:    {n_anom}")
    print(f"Total time:   {T:.3f} s")
    if n_windows > 0:
        print(f"Throughput:   {n_windows / T:.2f} windows/s")
        print(f"Avg infer:    {np.mean(infer_times_ms):.3f} ms/window")
    print(f"Avg thr:      {thr_avg:.6f}")
    print("==================================")

    # Save CSV if requested
    if args.save_csv:
        try:
            import pandas as pd
        except ImportError:
            print("⚠️ pandas not installed; skipping CSV save. Run: pip install pandas")
            return
        df = pd.DataFrame({
            "window_idx": np.arange(n_windows, dtype=int),
            "score": scores[:n_windows],
            "threshold": thresholds[:n_windows],
            "mean": means[:n_windows],
            "std": stds[:n_windows],
        })
        df.to_csv(args.save_csv, index=False)
        print(f"💾 Saved per-window metrics to {args.save_csv}")

if __name__ == "__main__":
    main()

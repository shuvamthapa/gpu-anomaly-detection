import os, sys, time, argparse, math
import numpy as np
try:
    import cupy as cp
    CUPY_OK = True
except Exception:
    CUPY_OK = False

from scapy.utils import PcapReader
from scapy.layers.inet import IP, TCP, UDP
import torch

# --- Import your trained models (AE / VAE) from unsup-nad repo ---
def add_model_repo(repo_path: str):
    repo_path = os.path.abspath(repo_path)
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)

def load_model(model_type, ckpt_path, device, model_repo):
    add_model_repo(model_repo)
    from model import AEModule, VAEModule   # imported from your existing project

    # hyperparams used during training
    channels = [16, 32, 64]
    dim_input = 256
    kernel_size = 5
    Nfc = 128
    latent_dim = 20
    max_pooling_kernel = 2
    lr = 1e-3
    threshold = 0.0
    wBCE = 1.0

    if model_type == "ae":
        cls = AEModule
    else:
        cls = VAEModule

    model = cls.load_from_checkpoint(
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
        map_location=device,
    )
    model.eval()
    model.to(device)
    return model

# --- Simple packet->feature block ---
def packet_to_features(pkt, last_ts):
    """
    Extract a tiny set of features per packet (fast & robust):
      - size (bytes)
      - delta_t (microseconds since previous packet)
      - L4 src/dst ports (0 if not tcp/udp)
      - proto: 6 for TCP, 17 for UDP, else 0
    Returns a fixed-length vector of 5 floats.
    """
    size = float(len(pkt))
    ts = float(pkt.time) if hasattr(pkt, "time") else 0.0
    dt = float((ts - last_ts) * 1e6) if last_ts is not None else 0.0

    sport = dport = 0.0
    proto = 0.0
    if TCP in pkt:
        proto = 6.0
        sport = float(pkt[TCP].sport)
        dport = float(pkt[TCP].dport)
    elif UDP in pkt:
        proto = 17.0
        sport = float(pkt[UDP].sport)
        dport = float(pkt[UDP].dport)

    return np.array([size, dt, sport, dport, proto], dtype=np.float32), ts

def batch_to_image(features_batch, target_hw=(256, 256)):
    """
    Convert a batch of (N, 5) features to a single 256x256 grayscale image:
    - Flatten to 1D, min-max normalize, pad/crop to 256*256, reshape.
    This is a simple placeholder mapping for demo purposes.
    """
    flat = features_batch.reshape(-1).astype(np.float32)
    if flat.size == 0:
        flat = np.zeros((1,), dtype=np.float32)

    # robust min-max with small epsilon
    fmin, fmax = float(flat.min()), float(flat.max())
    if fmax - fmin < 1e-8:
        norm = np.zeros_like(flat)
    else:
        norm = (flat - fmin) / (fmax - fmin)

    total = target_hw[0] * target_hw[1]
    if norm.size < total:
        pad = np.zeros((total - norm.size,), dtype=np.float32)
        norm = np.concatenate([norm, pad], axis=0)
    elif norm.size > total:
        norm = norm[:total]

    img = norm.reshape(target_hw)
    return img

def main():
    parser = argparse.ArgumentParser(description="GPU-accelerated realtime-ish pipeline: PCAP -> image -> AE/VAE")
    parser.add_argument("--pcap", type=str, default="data/friday.pcap")
    parser.add_argument("--model_type", type=str, choices=["ae", "vae"], default="ae")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to trained checkpoint (.ckpt)")
    parser.add_argument("--model_repo", type=str, default=os.path.expanduser("~/projects/unsup-nad"),
                        help="Path to your unsup-nad repo (contains model.py)")
    parser.add_argument("--device", type=str, choices=["gpu", "cpu"], default="gpu",
                        help="Run inference on GPU or CPU")
    parser.add_argument("--window", type=int, default=256,
                        help="Number of packets per window (mapped to one 256x256 image after feature expand)")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Decision threshold on reconstruction error (if None, just reports scores)")
    parser.add_argument("--max_windows", type=int, default=2000,
                        help="Process at most N windows (useful for quick tests)")
    args = parser.parse_args()

    device = "cuda" if (args.device == "gpu" and torch.cuda.is_available()) else "cpu"
    print(f"🟢 Using device: {device} | CuPy available: {CUPY_OK}")

    # Load model
    model = load_model(args.model_type, args.ckpt, device, args.model_repo)

    # For AE: forward returns (encoded, decoded)
    # For VAE: forward returns (decoded, mu, logvar)
    is_vae = (args.model_type == "vae")

    # If you want to use your previously calibrated thresholds:
    #  - AE:  ~0.0316 (from your run)
    #  - VAE: ~0.0348 (from your run)
    if args.threshold is None:
        if is_vae:
            args.threshold = 0.0348
        else:
            args.threshold = 0.0316
    print(f"🔧 Threshold = {args.threshold}")

    # PCAP streaming
    pcap_path = os.path.abspath(args.pcap)
    if not os.path.exists(pcap_path):
        raise FileNotFoundError(f"PCAP not found: {pcap_path}")

    # Collect metrics
    n_windows = 0
    n_anom = 0
    t0 = time.perf_counter()
    infer_times = []

    with PcapReader(pcap_path) as pr:
        last_ts = None
        buf = []

        for pkt in pr:
            try:
                feats, last_ts = packet_to_features(pkt, last_ts)
                buf.append(feats)
            except Exception:
                # malformed packet—skip
                continue

            if len(buf) >= args.window:
                feats_np = np.stack(buf, axis=0)  # (W, 5)
                buf = []  # reset

                # Expand features to 256x256 via simple mapping
                img_np = batch_to_image(feats_np, target_hw=(256, 256))

                # Move preprocess to GPU if available & desired
                if device == "cuda" and CUPY_OK:
                    img_cp = cp.asarray(img_np, dtype=cp.float32)
                    img_cp = cp.clip(img_cp, 0.0, 1.0)  # just in case
                    img_t = torch.as_tensor(cp.asnumpy(img_cp), dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)
                else:
                    img_t = torch.as_tensor(img_np, dtype=torch.float32, device=device).unsqueeze(0).unsqueeze(0)

                # Inference timing
                t_infer0 = time.perf_counter()
                with torch.no_grad():
                    if is_vae:
                        decoded, mu, logvar = model(img_t)
                        # reconstruct error = weighted BCE inside model expects (B,1,H,W)
                        err_vec = model.weighted_BCELoss(decoded, img_t, batch_mean=True).detach()
                        # add KL term like your test flow
                        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)
                        err_vec = err_vec + 0.00005 * kl
                        score = float(err_vec[0].item())
                    else:
                        encoded, decoded = model(img_t)
                        err_vec = model.weighted_BCELoss(decoded, img_t, batch_mean=True).detach()
                        score = float(err_vec[0].item())
                t_infer1 = time.perf_counter()
                infer_times.append(t_infer1 - t_infer0)

                pred = int(score > args.threshold)
                n_anom += pred
                n_windows += 1

                if n_windows % 50 == 0:
                    print(f"[{n_windows}] score={score:.6f} -> {'ANOM' if pred else 'OK'}")

                if n_windows >= args.max_windows:
                    break

    t1 = time.perf_counter()
    total_time = t1 - t0
    avg_infer = (sum(infer_times) / len(infer_times)) if infer_times else 0.0
    throughput = n_windows / total_time if total_time > 0 else 0.0

    print("\n==== Pipeline Report ====")
    print(f"PCAP:         {pcap_path}")
    print(f"Model:        {args.model_type.upper()}")
    print(f"Device:       {device}")
    print(f"Windows:      {n_windows}")
    print(f"Anomalies:    {n_anom}")
    print(f"Total time:   {total_time:.3f} s")
    print(f"Throughput:   {throughput:.2f} windows/s")
    print(f"Avg infer:    {avg_infer*1000:.3f} ms/window")
    print("=========================")

if __name__ == "__main__":
    main()
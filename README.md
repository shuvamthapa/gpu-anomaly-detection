
# GPU-Accelerated Image-Based Network Anomaly Detection

This repository contains mine **Master’s project** implementation of a  
GPU-accelerated end-to-end pipeline for **real-time anomaly detection**  
using **AE / VAE models** and **PCAP-to-image conversion**.

I extend the original *“Unsupervised Network Anomaly Detection with Autoencoders and Traffic Images”* paper by:
- adding a **GPU-accelerated real-time pipeline**,
- benchmarking **GPU vs CPU inference**,
- and experimenting with **adaptive thresholds** for live anomaly detection.

---

## 📂 Repository Structure
```

gpu-anomaly-detection/
│
├── gpu_pipeline_project/               # New real-time pipeline
│   ├── pipeline_realtime.py            # Main pipeline script
│   ├── adaptive_threshold_test.py      # Online / adaptive threshold experiments
│   ├── summarize_runs.py               # Aggregates latency, throughput, anomalies
│   ├── make_plots.py                    # Generates report figures
│   └── report_artifacts/               # CSVs, charts
│
├── projects/                           # Original AE/VAE training framework
│   └── unsup-nad/                       # Author’s baseline AE/VAE models
│       ├── training.py
│       ├── test.py
│       ├── data.py
│       └── ...
│
├── README.md
└── .gitignore

````

---

## 🚀 Features
✅ Replication of baseline AE and VAE models from the original paper.  
✅ **GPU-accelerated real-time pipeline** for PCAP→image→inference.  
✅ **Performance benchmark** of AE vs VAE on CPU vs GPU.  
✅ Support for **large PCAP files** (e.g., CIC-IDS-2017).  
✅ Pluggable **adaptive threshold** for online detection.  
✅ Generates plots and tables for reports.

---

## ⚙️ Environment Setup
```bash
# Create and activate conda env
conda create -n nad python=3.10 -y
conda activate nad

# Install core dependencies
pip install torch pytorch-lightning scapy cupy numpy pandas matplotlib
````

> **GPU requirement:**
> I used NVIDIA RTX A6000. Any CUDA-enabled GPU will work.

---

## 📥 Data Preparation

Example using CIC-IDS-2017 PCAP:

```bash
cd gpu_pipeline_project/data
# copy or scp the PCAP to this folder
# e.g., scp CIC-IDS-2017_Samples.pcap shuvtha@sprout.siue.edu:~/gpu_pipeline_project/data/cic17.pcap
```

---

## 🏋️ Training (Baseline AE/VAE)

```bash
cd projects/unsup-nad
# Train AE
WANDB_MODE=disabled python training.py --model ae --epochs 30 --batch_size 32

# Train VAE
WANDB_MODE=disabled python training.py --model vae --epochs 30 --batch_size 32
```

Checkpoints will appear in:

```
projects/unsup-nad/lightning_logs/AE_trained/checkpoints/
projects/unsup-nad/lightning_logs/VAE_trained/checkpoints/
```

---

## ⚡ Real-Time Pipeline Inference

Run AE on a PCAP using GPU:

```bash
cd gpu_pipeline_project
nohup python pipeline_realtime.py \
  --pcap data/cic17.pcap \
  --model_type ae \
  --ckpt ~/projects/unsup-nad/lightning_logs/AE_trained/checkpoints/epoch=29-step=270000.ckpt \
  --model_repo ~/projects/unsup-nad \
  --device gpu \
  --window 256 \
  --max_windows 5000 > logs_ae_gpu.txt 2>&1 &
```

Switch between `--device cpu/gpu` and `--model_type ae/vae` for other runs.

---

## 📊 Summaries and Charts

Aggregate the logs:

```bash
python summarize_runs.py \
  --ae_gpu logs_ae_gpu.csv \
  --ae_cpu logs_ae_cpu.csv \
  --vae_gpu logs_vae_gpu.csv \
  --vae_cpu logs_vae_cpu.csv \
  --outdir report_artifacts
```

Generates:

* `summary_metrics.csv` – key results
* `latency_bar.png`, `throughput_bar.png`, `anomalies_bar.png` – figures for report

---

## 📈 Example Results

| Model | Device | Throughput (windows/s) | Avg Latency (ms/window) | Anomalies Detected |
| ----- | ------ | ---------------------- | ----------------------- | ------------------ |
| AE    | GPU    | ~45                    | ~4.8                    | 0                  |
| AE    | CPU    | ~41                    | ~8.7                    | 0                  |
| VAE   | GPU    | ~53                    | ~3.8                    | 0                  |
| VAE   | CPU    | ~43                    | ~8.1                    | 0                  |

> Shows clear GPU speed-up in inference latency & throughput.

---

## 🔑 Contribution

This project:

1. **Replicated** the paper’s AE/VAE anomaly detection on traffic images.
2. Added a **GPU-accelerated pipeline** to approach **real-time performance**.
3. Benchmarked **CPU vs GPU** for AE and VAE.
4. Introduced a framework for **adaptive thresholding** for online detection.

---

## 📜 Citation

If you use this work, cite:

* Original paper: *“Unsupervised Network Anomaly Detection with Autoencoders and Traffic Images”*
* Our extension: **“GPU-Accelerated Real-Time Image-Based Network Anomaly Detection”**

---

## 👨‍💻 Authors

* **Suvam Thapa** – Graduate Student, SIUE
* Advisor: Prof. Mark McKenny

---

## ⚠️ License

MIT License – free to use with attribution.


Would you like me to include a **figure of the pipeline architecture** (like a simple flow diagram) in the README as well?

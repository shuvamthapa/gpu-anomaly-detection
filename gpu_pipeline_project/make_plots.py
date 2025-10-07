#!/usr/bin/env python3
import re, os, glob, sys
import pandas as pd
import matplotlib.pyplot as plt

# -------- Helpers --------
REPORT_KEYS = {
    "PCAP": r"^PCAP:\s*(.*)$",
    "Model": r"^Model:\s*(.*)$",
    "Device": r"^Device:\s*(.*)$",
    "Windows": r"^Windows:\s*([0-9]+)",
    "Anomalies": r"^Anomalies:\s*([0-9]+)",
    "Total time (s)": r"^Total time:\s*([0-9]*\.?[0-9]+)\s*s",
    "Throughput (windows/s)": r"^Throughput:\s*([0-9]*\.?[0-9]+)\s*windows/s",
    "Avg inference (ms/window)": r"^Avg infer:\s*([0-9]*\.?[0-9]+)\s*ms/window",
}

def parse_report_block(lines):
    data = {}
    for line in lines:
        line = line.strip()
        for key, pattern in REPORT_KEYS.items():
            m = re.match(pattern, line)
            if m:
                data[key] = m.group(1).strip()
    # normalize numeric fields
    for k in ["Windows", "Anomalies"]:
        if k in data:
            data[k] = int(data[k])
    for k in ["Total time (s)", "Throughput (windows/s)", "Avg inference (ms/window)"]:
        if k in data:
            data[k] = float(data[k])
    return data

def parse_log_file(path):
    with open(path, "r", errors="ignore") as f:
        content = f.read()
    # Find the last "==== Pipeline Report ====" block to capture final numbers
    parts = content.split("==== Pipeline Report ====")
    if len(parts) < 2:
        return None
    # take the last block
    block = parts[-1]
    # up to the line of equal signs after the block (just to be safe)
    block = block.split("=========================")[0]
    lines = [ln for ln in block.splitlines() if ln.strip()]
    data = parse_report_block(lines)
    if data:
        data["Log file"] = os.path.basename(path)
    return data

def load_all_logs(patterns=None):
    if not patterns:
        patterns = ["logs_*.txt", "*.log"]
    files = []
    for pat in patterns:
        files.extend(glob.glob(pat))
    files = sorted(set(files))
    rows = []
    for fp in files:
        rec = parse_log_file(fp)
        if rec:
            rows.append(rec)
    return pd.DataFrame(rows)

# -------- Main --------
def main():
    # Allow passing specific files: python make_plots.py logs_ae_gpu.txt logs_ae_cpu.txt ...
    if len(sys.argv) > 1:
        df = pd.DataFrame([parse_log_file(p) for p in sys.argv[1:]])
        df = df.dropna(how="all")
    else:
        df = load_all_logs()

    if df.empty:
        print("No valid logs found. Make sure your logs contain a '==== Pipeline Report ====' block.")
        sys.exit(1)

    # Sort nicely by Model/Device if present
    if {"Model", "Device"}.issubset(df.columns):
        order = {"ae": 0, "vae": 1}
        dev_order = {"cuda": 0, "gpu": 0, "cpu": 1}
        df["_model_order"] = df["Model"].str.lower().map(order).fillna(99)
        df["_dev_order"] = df["Device"].str.lower().map(dev_order).fillna(99)
        df = df.sort_values(by=["_model_order", "_dev_order"])
        df = df.drop(columns=["_model_order", "_dev_order"])

    # Save tidy CSV
    out_csv = "pipeline_summary.csv"
    df.to_csv(out_csv, index=False)
    print(f"✅ Wrote {out_csv}")
    print(df.to_string(index=False))

    # Build an id for x-axis labels (e.g., "AE-GPU")
    def label_row(r):
        m = str(r.get("Model", "NA")).upper()
        d = str(r.get("Device", "NA")).upper()
        return f"{m}-{d}"
    df["Setup"] = df.apply(label_row, axis=1)

    # ---- Plot 1: Throughput ----
    plt.figure()
    plt.bar(df["Setup"], df["Throughput (windows/s)"])
    plt.xlabel("Setup")
    plt.ylabel("Throughput (windows/s)")
    plt.title("Throughput by Setup")
    plt.tight_layout()
    plt.savefig("throughput.png", dpi=200)
    plt.close()
    print("📈 Saved throughput.png")

    # ---- Plot 2: Latency ----
    plt.figure()
    plt.bar(df["Setup"], df["Avg inference (ms/window)"])
    plt.xlabel("Setup")
    plt.ylabel("Avg inference (ms/window)")
    plt.title("Average Inference Latency by Setup")
    plt.tight_layout()
    plt.savefig("latency.png", dpi=200)
    plt.close()
    print("📉 Saved latency.png")

if __name__ == "__main__":
    main()

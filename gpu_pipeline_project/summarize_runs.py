import argparse, os, pandas as pd, numpy as np
import matplotlib.pyplot as plt

def load_run(path, label):
    df = pd.read_csv(path)
    df["run"] = label

    # try to synthesize is_anom if not present but score/threshold exist
    if "is_anom" not in df.columns and {"score","threshold"}.issubset(df.columns):
        df["is_anom"] = (df["score"] > df["threshold"]).astype(int)

    # aggregates (guard each metric)
    agg = {"windows": len(df)}
    agg["anomalies"] = int(df["is_anom"].sum()) if "is_anom" in df else np.nan
    if "infer_ms" in df and len(df) > 0:
        agg["avg_infer_ms"]   = float(df["infer_ms"].mean())
        total_s = float(df["infer_ms"].sum())/1000.0
        agg["throughput_wps"] = (len(df)/total_s) if total_s > 0 else np.nan
    else:
        agg["avg_infer_ms"] = np.nan
        agg["throughput_wps"] = np.nan
    agg["median_score"]   = float(df["score"].median()) if "score" in df else np.nan
    agg["mean_threshold"] = float(df["threshold"].mean()) if "threshold" in df else np.nan
    return df, agg

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ae_gpu", required=True)
    ap.add_argument("--ae_cpu", required=True)
    ap.add_argument("--vae_gpu", required=True)
    ap.add_argument("--vae_cpu", required=True)
    ap.add_argument("--outdir", default="report_artifacts")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    runs = [("AE-GPU", args.ae_gpu), ("AE-CPU", args.ae_cpu),
            ("VAE-GPU", args.vae_gpu), ("VAE-CPU", args.vae_cpu)]

    frames, rows = [], []
    for label, path in runs:
        df, agg = load_run(path, label)
        frames.append(df)
        rows.append({"run": label, **agg, "csv": os.path.abspath(path)})

    full = pd.concat(frames, ignore_index=True)
    summary = pd.DataFrame(rows).set_index("run").sort_index()

    # save tables
    summary_csv = os.path.join(args.outdir, "summary_metrics.csv")
    full_csv    = os.path.join(args.outdir, "all_runs_concat.csv")
    summary.to_csv(summary_csv)
    full.to_csv(full_csv, index=False)
    print(f"✅ wrote {summary_csv}")
    print(f"✅ wrote {full_csv}")

    print("\n=== SUMMARY (per run) ===")
    cols = [c for c in ["windows","anomalies","avg_infer_ms","throughput_wps","median_score","mean_threshold"] if c in summary.columns]
    print(summary[cols])

    # plots: only draw if the data exists

    # Latency bar
    if "avg_infer_ms" in summary.columns and summary["avg_infer_ms"].notna().any():
        plt.figure(figsize=(7,4))
        summary["avg_infer_ms"].plot(kind="bar")
        plt.ylabel("Avg Inference (ms / window)")
        plt.title("Latency by Run")
        plt.tight_layout()
        plt.savefig(os.path.join(args.outdir, "latency_bar.png"), dpi=200)
        print("📈 saved", os.path.join(args.outdir, "latency_bar.png"))

    # Throughput bar
    if "throughput_wps" in summary.columns and summary["throughput_wps"].notna().any():
        plt.figure(figsize=(7,4))
        summary["throughput_wps"].plot(kind="bar")
        plt.ylabel("Throughput (windows / s)")
        plt.title("Throughput by Run")
        plt.tight_layout()
        plt.savefig(os.path.join(args.outdir, "throughput_bar.png"), dpi=200)
        print("📈 saved", os.path.join(args.outdir, "throughput_bar.png"))

    # Anomaly counts
    if "anomalies" in summary.columns and summary["anomalies"].notna().any():
        plt.figure(figsize=(7,4))
        summary["anomalies"].plot(kind="bar")
        plt.ylabel("# Anomalies")
        plt.title("Detected Anomalies by Run")
        plt.tight_layout()
        plt.savefig(os.path.join(args.outdir, "anomalies_bar.png"), dpi=200)
        print("📈 saved", os.path.join(args.outdir, "anomalies_bar.png"))

    # Timelines per run (score + threshold + anomalies if available)
    for label, _ in runs:
        d = full[full["run"]==label]
        if d.empty or "score" not in d or "window_idx" not in d:
            continue
        plt.figure(figsize=(9,4))
        plt.plot(d["window_idx"], d["score"], label="score")
        if "threshold" in d:
            plt.plot(d["window_idx"], d["threshold"], label="threshold")
        if "is_anom" in d:
            da = d[d["is_anom"]==1]
            if not da.empty:
                plt.scatter(da["window_idx"], da["score"], s=6, label="anomaly")
        plt.xlabel("window_idx"); plt.ylabel("score")
        plt.title(f"Score/Threshold Timeline — {label}")
        plt.legend(loc="upper right")
        plt.tight_layout()
        out = os.path.join(args.outdir, f"timeline_{label.replace('-','_')}.png")
        plt.savefig(out, dpi=200)
        print("📈 saved", out)

if __name__ == "__main__":
    main()

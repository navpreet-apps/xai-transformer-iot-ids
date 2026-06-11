"""
latency_benchmark.py
--------------------
Measures inference latency using REAL test data and STORED model
checkpoints loaded from experiments/registry.json.

No training. No dummy data. Loads each saved checkpoint, runs it
on the actual test set, and records timing + detection metrics.

Results saved to:
    experiments/latency/latency_results.csv
    experiments/latency/latency_results.json

Usage:
    python latency_benchmark.py
"""

import sys
import os

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(BASE_DIR)

import os
import json
import time
import csv
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    accuracy_score, roc_auc_score
)

from config import (
    SEQ_LEN, BATCH_SIZE, DEVICE,
    CHECKPOINT_DIR, REGISTRY_FILE
)

from _2_models_input.flow_dataset import FlowTensorDataset, fit_scaler
from _3_models.transformer import FlowTransformer

class Flow:
    pass
# ----------------------------------------------------------------
# Settings
# ----------------------------------------------------------------

TEST_PKL = os.path.join(BASE_DIR, "_1_mapped_output", "splits", "test_flows.pkl")
TRAIN_PKL = os.path.join(BASE_DIR, "_1_mapped_output", "splits", "train_flows.pkl") # needed only to re-fit scaler per feature set

CHECKPOINT_DIR = os.path.join(BASE_DIR,  CHECKPOINT_DIR)
REGISTRY_FILE = os.path.join(BASE_DIR, REGISTRY_FILE, )
EXPERIMENT_DIR = os.path.join(BASE_DIR, "experiments")
LATENCY_DIR = os.path.join(EXPERIMENT_DIR, "latency")

N_WARMUP  = 100   # warmup inferences before timing starts
N_RUNS    = 300   # how many test samples to time (picked from test set)
                  # set to None to time the entire test set

os.makedirs(LATENCY_DIR, exist_ok=True)


# ----------------------------------------------------------------
# Load registry
# ----------------------------------------------------------------
def load_registry():
    if not os.path.exists(REGISTRY_FILE):
        raise FileNotFoundError(
            f"Registry not found at {REGISTRY_FILE}. "
            "Run training first to generate checkpoints."
        )
    with open(REGISTRY_FILE, "r") as f:
        return json.load(f)


# ----------------------------------------------------------------
# Load stored checkpoint into a model
# ----------------------------------------------------------------
def load_stored_model(checkpoint_path, feature_dim, device):
    model = FlowTransformer(input_dim=feature_dim).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Handle different checkpoint save formats
    if isinstance(checkpoint, dict) and "model_state" in checkpoint:
        state_dict = checkpoint["model_state"]
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint   # assume raw state_dict

    model.load_state_dict(state_dict)
    model.eval()
    return model


# ----------------------------------------------------------------
# Build test dataset for a given feature subset
# ----------------------------------------------------------------
def build_test_loader(feature_subset, batch_size=1):
    """
    Fits scaler on training data for this feature subset,
    then builds a test dataset with the same scaler applied.
    """
    train_ds_raw = FlowTensorDataset(
        TRAIN_PKL, SEQ_LEN, len(feature_subset),
        feature_subset=feature_subset, scaler=None
    )
    scaler = fit_scaler(train_ds_raw)

    test_ds = FlowTensorDataset(
        TEST_PKL, SEQ_LEN, len(feature_subset),
        feature_subset=feature_subset, scaler=scaler
    )
    loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return test_ds, loader


# ----------------------------------------------------------------
# Measure single-sample latency on real test data
# ----------------------------------------------------------------
def measure_latency_real(model, test_ds, device, n_warmup=100, n_runs=300):
    """
    Measures PURE model forward-pass time on real test data.

    Root cause of previous wrong results: test_ds[i] was called
    inside the timing loop, so pickle seek + unpickle + scaler
    transform were included in the measurement. That I/O noise
    swamped the actual inference difference between K values,
    producing nonsensical results (K=18 appearing slower than K=23).

    Fix: pre-load ALL tensors onto the device before the timing
    loop. Only model(x, mask) sits between t0 and t1.
    """
    model.eval()
    total = len(test_ds)

    if n_runs is None:
        indices = list(range(total))
    else:
        # Evenly spaced to cover the full test distribution
        step    = max(1, total // n_runs)
        indices = list(range(0, total, step))[:n_runs]

    # --- PRE-LOAD: all disk I/O happens here, outside timing ---
    print(f"         Pre-loading {len(indices)} tensors to {device}...",
          end=" ", flush=True)
    xs, masks, labels = [], [], []
    for i in indices:
        x, mask, label = test_ds[i]
        xs.append(x.unsqueeze(0).to(device))
        masks.append(mask.unsqueeze(0).to(device))
        labels.append(int(label))
    print("done")

    # --- WARMUP: run on pre-loaded tensors, not timed ---
    n = len(xs)
    with torch.no_grad():
        for j in range(n_warmup):
            _ = model(xs[j % n], masks[j % n])

    if device.type == "cuda":
        torch.cuda.synchronize()

    # --- TIMED RUNS: only model(x, mask) between t0 and t1 ---
    latencies_ms = []
    y_true, y_prob = [], []

    with torch.no_grad():
        for x, mask, label in zip(xs, masks, labels):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0     = time.perf_counter()
            logits = model(x, mask)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            latencies_ms.append((t1 - t0) * 1000.0)
            probs = torch.softmax(logits, dim=1)
            y_prob.append(probs[0, 1].item())
            y_true.append(label)

    return np.array(latencies_ms), y_true, y_prob


# ----------------------------------------------------------------
# Measure batch throughput latency on real test data
# ----------------------------------------------------------------
def measure_throughput_real(model, test_loader, device, n_warmup=50):
    """
    Runs inference in batches over the full test set.
    Returns per-sample time (ms) and throughput (samples/sec).
    """
    model.eval()
    batches = list(test_loader)

    # Warmup
    with torch.no_grad():
        for i in range(min(n_warmup, len(batches))):
            x, mask, _ = batches[i % len(batches)]
            _ = model(x.to(device), mask.to(device))

    if device.type == "cuda":
        torch.cuda.synchronize()

    # Timed full pass
    total_samples = 0
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        for x, mask, _ in test_loader:
            _ = model(x.to(device), mask.to(device))
            total_samples += x.size(0)

    if device.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()

    elapsed_s        = max(t1 - t0, 1e-9)
    per_sample_ms    = (elapsed_s * 1000.0) / max(total_samples, 1)
    throughput_per_s = total_samples / elapsed_s

    return per_sample_ms, throughput_per_s, total_samples


# ----------------------------------------------------------------
# Main
# ----------------------------------------------------------------
def main():
    registry = load_registry()

    if not registry:
        print("[ERROR] Registry is empty. Run training first.")
        return

    # Devices to benchmark
    devices_to_test = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices_to_test.append(torch.device("cuda"))
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("[INFO] No GPU detected. CPU only.")

    # Sort entries by K descending (full feature set first)
    entries = sorted(
        registry.items(),
        key=lambda kv: len(kv[1].get("feature_subset", [])),
        reverse=True
    )

    print(f"\nFound {len(entries)} saved checkpoints in registry.")
    print(f"Test data : {TEST_PKL}")
    print(f"Timing    : {N_WARMUP} warmup + {N_RUNS} timed samples per model\n")

    all_results = []

    for run_key, run_info in entries:
        feature_subset  = run_info.get("features", [])
        checkpoint_rel  = run_info.get("model_path", "")
        threshold       = run_info.get("best_threshold", 0.5)
        val_f1          = run_info.get("f1", None)

        # Convert relative model path → absolute
        checkpoint_path = os.path.join(BASE_DIR, checkpoint_rel)

        K = run_info.get("k", len(feature_subset))

        if not os.path.exists(checkpoint_path):
            print(f"[SKIP] K={K:2d} — checkpoint not found: {checkpoint_path}")
            continue

        print(f"── K={K:2d}  checkpoint: {os.path.basename(checkpoint_path)}")

        # Build test dataset for this specific feature subset + scaler
        try:
            test_ds, test_loader_batch = build_test_loader(
                feature_subset, batch_size=BATCH_SIZE
            )
        except Exception as e:
            print(f"   [ERROR] Building dataset: {e}")
            continue

        for device in devices_to_test:
            device_name = "cuda" if device.type == "cuda" else "cpu"

            try:
                # Load the stored model — no training
                model = load_stored_model(checkpoint_path, K, device)

                # ---- Single-sample latency on real test data ----
                latencies_ms, y_true, y_prob = measure_latency_real(
                    model, test_ds, device,
                    n_warmup=N_WARMUP,
                    n_runs=N_RUNS,
                )

                # Apply stored threshold to get binary predictions
                y_pred = [1 if p >= threshold else 0 for p in y_prob]

                # Detection metrics on the timed sample subset
                metrics = {
                    "accuracy":  round(accuracy_score(y_true, y_pred), 4),
                    "precision": round(precision_score(
                        y_true, y_pred, zero_division=0), 4),
                    "recall":    round(recall_score(
                        y_true, y_pred, zero_division=0), 4),
                    "f1":        round(f1_score(
                        y_true, y_pred, zero_division=0), 4),
                    "roc_auc":   round(roc_auc_score(y_true, y_prob), 4)
                                 if len(set(y_true)) > 1 else 0.0,
                }

                # Latency stats
                lat = {
                    "mean_ms": round(float(np.mean(latencies_ms)),           4),
                    "std_ms":  round(float(np.std(latencies_ms)),            4),
                    "min_ms":  round(float(np.min(latencies_ms)),            4),
                    "max_ms":  round(float(np.max(latencies_ms)),            4),
                    "p50_ms":  round(float(np.percentile(latencies_ms, 50)), 4),
                    "p95_ms":  round(float(np.percentile(latencies_ms, 95)), 4),
                    "p99_ms":  round(float(np.percentile(latencies_ms, 99)), 4),
                }

                # ---- Batch throughput on real test data ----
                per_sample_ms, throughput_per_s, n_batch_samples = \
                    measure_throughput_real(model, test_loader_batch, device)

                row = {
                    "K":                   K,
                    "device":              device_name,
                    "checkpoint":          os.path.basename(checkpoint_path),
                    "features":            "|".join(feature_subset),
                    "threshold":           round(threshold, 3),
                    "val_f1":              round(val_f1, 4) if val_f1 else "",
                    # Test set metrics
                    "test_accuracy":       metrics["accuracy"],
                    "test_precision":      metrics["precision"],
                    "test_recall":         metrics["recall"],
                    "test_f1":             metrics["f1"],
                    "test_roc_auc":        metrics["roc_auc"],
                    "n_timed_samples":     len(latencies_ms),
                    # Single-sample latency
                    "single_mean_ms":      lat["mean_ms"],
                    "single_std_ms":       lat["std_ms"],
                    "single_min_ms":       lat["min_ms"],
                    "single_max_ms":       lat["max_ms"],
                    "single_p50_ms":       lat["p50_ms"],
                    "single_p95_ms":       lat["p95_ms"],
                    "single_p99_ms":       lat["p99_ms"],
                    # Batch throughput
                    "batch_per_sample_ms": round(per_sample_ms, 4),
                    "throughput_per_s":    round(throughput_per_s, 1),
                    "n_test_total":        n_batch_samples,
                    # Speedup vs full K — filled after loop
                    "speedup_vs_full":     None,
                }
                all_results.append(row)

                print(f"   [{device_name}]  "
                      f"mean={lat['mean_ms']:.3f}ms  "
                      f"p95={lat['p95_ms']:.3f}ms  "
                      f"throughput={throughput_per_s:.0f}/s  "
                      f"F1={metrics['f1']:.4f}")

            except Exception as e:
                print(f"   [ERROR] device={device_name}: {e}")
                import traceback; traceback.print_exc()
                continue

    if not all_results:
        print("\n[ERROR] No results. Check that checkpoint paths in "
              "registry.json exist.")
        return

    # ----------------------------------------------------------------
    # Compute speedup relative to largest K per device
    # ----------------------------------------------------------------
    for device_name in ["cpu", "cuda"]:
        device_rows = [r for r in all_results if r["device"] == device_name]
        if not device_rows:
            continue
        baseline    = max(device_rows, key=lambda r: r["K"])
        baseline_ms = baseline["single_mean_ms"]
        for row in device_rows:
            if baseline_ms > 0:
                row["speedup_vs_full"] = round(
                    baseline_ms / row["single_mean_ms"], 3
                )

    # ----------------------------------------------------------------
    # Save CSV
    # ----------------------------------------------------------------
    csv_path   = os.path.join(LATENCY_DIR, "latency_results.csv")
    fieldnames = list(all_results[0].keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\n[SAVED] CSV  → {csv_path}")

    # ----------------------------------------------------------------
    # Save JSON
    # ----------------------------------------------------------------
    json_path = os.path.join(LATENCY_DIR, "latency_results.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"[SAVED] JSON → {json_path}")

    # ----------------------------------------------------------------
    # Print final summary table
    # ----------------------------------------------------------------
    print(f"\n{'='*72}")
    print("LATENCY SUMMARY — Real test data, stored checkpoints")
    print(f"{'='*72}")
    print(f"{'K':>4}  {'Device':>6}  {'Mean(ms)':>9}  {'P95(ms)':>8}  "
          f"{'Thru/s':>7}  {'Speedup':>8}  {'F1':>7}")
    print(f"{'─'*72}")

    prev_device = None
    for row in sorted(all_results, key=lambda r: (r["device"], -r["K"])):
        if row["device"] != prev_device and prev_device is not None:
            print()
        speedup = (f"{row['speedup_vs_full']:.2f}x"
                   if row["speedup_vs_full"] else "—")
        print(f"{row['K']:>4}  {row['device']:>6}  "
              f"{row['single_mean_ms']:>9.3f}  "
              f"{row['single_p95_ms']:>8.3f}  "
              f"{row['throughput_per_s']:>7.0f}  "
              f"{speedup:>8}  "
              f"{row['test_f1']:>7.4f}")
        prev_device = row["device"]

    print(f"{'='*72}")


if __name__ == "__main__":
    main()
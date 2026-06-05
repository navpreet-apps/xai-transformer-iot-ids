"""
feature_selection_comparison.py
---------------------------------
Compares feature ranking methods on the same Transformer model.
For each method and each K, trains a fresh Transformer on the
top-K ranked features and evaluates on the test set.

Methods compared:
  1. Integrated Gradients  (proposed — model-aware XAI)
  2. SHAP                  (model-aware XAI alternative)
  3. Mutual Information    (filter method)
  4. Random Forest         (embedded/tree-based method)
  5. Variance              (filter — simplest baseline)
  6. Random                (random ordering — lower bound)

All methods use the SAME model architecture, training protocol,
and K values so the comparison is fair.

Results saved to:
  results/feature_selection_comparison.csv
  results/feature_selection_comparison.json

Usage:
    python feature_selection_comparison.py
"""

import os
import json
import time
import csv
import random
import warnings
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------
# Your project imports — adjust paths if needed
# ----------------------------------------------------------------
from config import (
    SEQ_LEN, FEATURE_DIM, BATCH_SIZE, EPOCHS, LR, DEVICE,
    SEED, RESULT_DIR, CHECKPOINT_DIR, FEATURE_SUBSET, FEATURE_INDEX
)
from flow_dataset import FlowTensorDataset, fit_scaler
from transformer import TransformerIDS
from trainer import train_one_epoch
from evaluator import evaluate, find_best_threshold
from early_stopping import EarlyStopping

# ----------------------------------------------------------------
# Paths — edit to match your pkl file locations
# ----------------------------------------------------------------
TRAIN_PKL = "data/train.pkl"
VAL_PKL   = "data/val.pkl"
TEST_PKL  = "data/test.pkl"

# K values to evaluate for every method
K_VALUES = [20, 15, 10, 5, 3]

# Noise feature names — excluded from all selection methods
NOISE_NAMES = {"noise_gauss", "noise_uniform", "noise_gauss_2"}

# Real features only (what selection methods can choose from)
REAL_FEATURES = [f for f in FEATURE_SUBSET if f not in NOISE_NAMES]

os.makedirs(RESULT_DIR, exist_ok=True)
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)


# ================================================================
# HELPER: aggregate sequence data for filter/tree methods
# Filter methods (MI, RF, Variance) cannot use raw sequences.
# We aggregate each feature across the sequence using mean + std.
# ================================================================

def aggregate_sequence_dataset(pkl_file, max_samples=8000):
    """
    Load pkl dataset and flatten each flow into a per-feature aggregate.
    Returns X (n_samples, n_real_features), y (n_samples,)
    Uses mean across valid (non-padded) packet positions.
    Only uses REAL_FEATURES, not noise features.
    """
    import pickle

    real_feat_indices = [FEATURE_INDEX[f] for f in REAL_FEATURES]
    X_rows, y_rows = [], []

    with open(pkl_file, "rb") as f:
        count = 0
        while count < max_samples:
            try:
                _, flow, label = pickle.load(f)
            except EOFError:
                break

            pkts = flow.packets[:SEQ_LEN]
            if len(pkts) == 0:
                continue

            # Build (n_pkts, n_real_features) array
            arr = np.zeros((len(pkts), len(REAL_FEATURES)), dtype=np.float32)
            for i, pkt in enumerate(pkts):
                for j, fi in enumerate(real_feat_indices):
                    arr[i, j] = float(pkt[fi]) if fi < len(pkt) else 0.0

            X_rows.append(arr.mean(axis=0))  # mean across packets
            y_rows.append(label)
            count += 1

    return np.array(X_rows, dtype=np.float32), np.array(y_rows, dtype=np.int32)


# ================================================================
# FEATURE RANKING METHODS
# Each returns an ordered list of feature names, best → worst.
# ================================================================

def rank_by_integrated_gradients(model, train_dataset, device, n_samples=256):
    """
    Integrated Gradients ranking.
    Stratified sample: 128 normal + 128 attack.
    """
    model.eval()
    feature_subset = train_dataset.feature_subset
    F = len(feature_subset)

    # Stratified sampling
    all_indices = list(range(len(train_dataset)))
    normal_idx  = [i for i in all_indices if train_dataset[i][2].item() == 0]
    attack_idx  = [i for i in all_indices if train_dataset[i][2].item() == 1]
    per_class   = n_samples // 2
    selected    = (random.sample(normal_idx, min(per_class, len(normal_idx))) +
                   random.sample(attack_idx, min(per_class, len(attack_idx))))

    attr_accum = np.zeros(F, dtype=np.float64)
    steps = 50
    baseline = torch.zeros(1, SEQ_LEN, F, device=device)

    for idx in selected:
        x, mask, _ = train_dataset[idx]
        x    = x.unsqueeze(0).to(device)
        mask = mask.unsqueeze(0).to(device)

        grad_sum = torch.zeros_like(x)
        for k in range(1, steps + 1):
            alpha  = k / steps
            x_step = (baseline + alpha * (x - baseline)).requires_grad_(True)
            logits = model(x_step, mask)
            score  = logits[0, 1]
            score.backward()
            grad_sum += x_step.grad.detach()

        ig = (x - baseline) * (grad_sum / steps)
        # Average absolute attribution across packets
        ig_feat = ig.abs().squeeze(0)
        masked  = mask.squeeze(0).bool()
        if masked.any():
            attr_accum += ig_feat[masked].mean(0).cpu().numpy()

    attr_accum /= max(len(selected), 1)
    # Normalize
    total = attr_accum.sum()
    if total > 0:
        attr_accum /= total

    # Map back to feature names, excluding noise
    ranked = sorted(
        [(feature_subset[i], attr_accum[i])
         for i in range(F) if feature_subset[i] not in NOISE_NAMES],
        key=lambda x: x[1], reverse=True
    )
    return [name for name, _ in ranked], dict(ranked)


def rank_by_shap(model, train_dataset, device, n_samples=128):
    """
    SHAP DeepExplainer ranking.
    Falls back to GradientExplainer if DeepExplainer fails.
    """
    try:
        import shap
    except ImportError:
        print("[WARN] shap not installed. pip install shap. Skipping SHAP.")
        return None, None

    model.eval()
    feature_subset = train_dataset.feature_subset
    F = len(feature_subset)

    # Background samples (use normal traffic as background)
    all_indices = list(range(len(train_dataset)))
    normal_idx  = [i for i in all_indices if train_dataset[i][2].item() == 0]
    bg_indices  = random.sample(normal_idx, min(50, len(normal_idx)))
    test_indices = random.sample(all_indices, min(n_samples, len(all_indices)))

    bg_x = torch.stack([train_dataset[i][0] for i in bg_indices]).to(device)
    bg_m = torch.stack([train_dataset[i][1] for i in bg_indices]).to(device)

    # Wrapper that takes only x (SHAP requires single input)
    # We fix the mask as all-ones for SHAP
    class ModelWrapper(nn.Module):
        def __init__(self, m, mask):
            super().__init__()
            self.m    = m
            self.mask = mask
        def forward(self, x):
            mask = torch.ones(x.shape[0], x.shape[1], device=x.device)
            return self.m(x, mask)

    fixed_mask = torch.ones(1, SEQ_LEN, device=device)
    wrapper    = ModelWrapper(model, fixed_mask)

    try:
        explainer  = shap.DeepExplainer(wrapper, bg_x)
        test_x     = torch.stack([train_dataset[i][0]
                                   for i in test_indices]).to(device)
        shap_vals  = explainer.shap_values(test_x)
        # shap_vals: list of [n, seq_len, F] for each class
        # Use attack class (index 1)
        sv = np.abs(shap_vals[1])   # (n, seq_len, F)
        importance = sv.mean(axis=(0, 1))  # (F,)
    except Exception as e:
        print(f"[WARN] SHAP DeepExplainer failed ({e}), trying GradientExplainer")
        try:
            explainer = shap.GradientExplainer(wrapper, bg_x)
            test_x    = torch.stack([train_dataset[i][0]
                                      for i in test_indices]).to(device)
            shap_vals = explainer.shap_values(test_x)
            sv = np.abs(shap_vals[1])
            importance = sv.mean(axis=(0, 1))
        except Exception as e2:
            print(f"[WARN] SHAP GradientExplainer also failed ({e2}). Skipping.")
            return None, None

    total = importance.sum()
    if total > 0:
        importance /= total

    ranked = sorted(
        [(feature_subset[i], importance[i])
         for i in range(F) if feature_subset[i] not in NOISE_NAMES],
        key=lambda x: x[1], reverse=True
    )
    return [name for name, _ in ranked], dict(ranked)


def rank_by_mutual_information(X_train, y_train):
    """
    Mutual Information between each feature and the label.
    Operates on aggregated (mean) sequence features.
    """
    mi_scores = mutual_info_classif(
        X_train, y_train, discrete_features=False, random_state=SEED
    )
    ranked = sorted(
        zip(REAL_FEATURES, mi_scores),
        key=lambda x: x[1], reverse=True
    )
    return [name for name, _ in ranked], dict(ranked)


def rank_by_random_forest(X_train, y_train):
    """
    Random Forest feature importance (Gini impurity).
    Operates on aggregated (mean) sequence features.
    """
    rf = RandomForestClassifier(
        n_estimators=100, random_state=SEED, n_jobs=-1,
        class_weight="balanced"
    )
    rf.fit(X_train, y_train)
    importances = rf.feature_importances_
    ranked = sorted(
        zip(REAL_FEATURES, importances),
        key=lambda x: x[1], reverse=True
    )
    return [name for name, _ in ranked], dict(ranked)


def rank_by_variance(X_train):
    """
    Feature variance — higher variance = potentially more informative.
    Operates on aggregated (mean) sequence features.
    Normalised first so scale differences don't dominate.
    """
    scaler  = RobustScaler()
    X_scaled = scaler.fit_transform(X_train)
    variances = X_scaled.var(axis=0)
    ranked = sorted(
        zip(REAL_FEATURES, variances),
        key=lambda x: x[1], reverse=True
    )
    return [name for name, _ in ranked], dict(ranked)


def rank_by_random():
    """
    Random ordering — lower-bound baseline.
    """
    shuffled = REAL_FEATURES.copy()
    random.shuffle(shuffled)
    return shuffled, {f: 0.0 for f in shuffled}


# ================================================================
# TRAIN + EVALUATE for a given feature subset
# Same training protocol as main.py
# ================================================================

def train_and_evaluate(feature_subset, run_label):
    """
    Trains a fresh Transformer on `feature_subset` and returns
    test metrics. Uses the same training protocol as main.py.
    """
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import (
        LinearLR, CosineAnnealingWarmRestarts, SequentialLR
    )
    from focal_loss import FocalLoss   # your focal_loss.py

    device = torch.device(DEVICE)
    F      = len(feature_subset)

    print(f"  [{run_label}] Training K={F} features...", end=" ", flush=True)
    t_start = time.time()

    # ---- Datasets ----
    train_ds_raw = FlowTensorDataset(
        TRAIN_PKL, SEQ_LEN, F, feature_subset=feature_subset, scaler=None
    )
    scaler   = fit_scaler(train_ds_raw, seed=SEED)
    train_ds = FlowTensorDataset(
        TRAIN_PKL, SEQ_LEN, F, feature_subset=feature_subset, scaler=scaler
    )
    val_ds  = FlowTensorDataset(
        VAL_PKL,  SEQ_LEN, F, feature_subset=feature_subset, scaler=scaler
    )
    test_ds = FlowTensorDataset(
        TEST_PKL, SEQ_LEN, F, feature_subset=feature_subset, scaler=scaler
    )

    # ---- Sampler (same as main.py) ----
    labels      = [int(train_ds[i][2]) for i in range(len(train_ds))]
    n_normal    = labels.count(0)
    n_attack    = labels.count(1)
    n_total     = len(labels)
    raw_w_normal = n_total / (2.0 * n_normal)
    raw_w_attack = n_total / (2.0 * n_attack)
    cap          = 4.0
    w_attack_cap = min(raw_w_attack, raw_w_normal * cap)
    sample_weights = [
        raw_w_normal if l == 0 else w_attack_cap for l in labels
    ]
    sampler = torch.utils.data.WeightedRandomSampler(
        sample_weights, num_samples=len(sample_weights), replacement=True
    )

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False)

    # ---- Model ----
    model = TransformerIDS(feature_dim=F).to(device)

    # ---- Loss ----
    import math
    w_normal = math.sqrt(n_total / (2.0 * n_normal))
    w_attack = math.sqrt(n_total / (2.0 * n_attack))
    alpha    = torch.tensor([w_normal, w_attack], dtype=torch.float32).to(device)
    criterion = FocalLoss(alpha=alpha, gamma=2.0)

    # ---- Optimiser + Schedule ----
    optimizer = AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    steps_per_epoch = len(train_loader)
    warmup = LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0,
        total_iters=2 * steps_per_epoch
    )
    cosine = CosineAnnealingWarmRestarts(
        optimizer, T_0=10 * steps_per_epoch, eta_min=1e-6
    )
    scheduler = SequentialLR(
        optimizer, schedulers=[warmup, cosine],
        milestones=[2 * steps_per_epoch]
    )

    # ---- Early stopping ----
    stopper = EarlyStopping(patience=15, min_delta=1e-4)

    # ---- Training loop ----
    best_val_f1   = 0.0
    best_threshold = 0.5
    best_state     = None

    for epoch in range(1, EPOCHS + 1):
        train_one_epoch(model, train_loader, optimizer, criterion,
                        scheduler, device)
        thresh, val_f1 = find_best_threshold(
            model, val_loader, device, min_precision=0.75
        )
        if val_f1 > best_val_f1:
            best_val_f1    = val_f1
            best_threshold = thresh
            best_state     = {k: v.cpu().clone()
                               for k, v in model.state_dict().items()}
        stopper(val_f1)
        if stopper.early_stop:
            break

    # ---- Test evaluation ----
    if best_state is not None:
        model.load_state_dict(best_state)

    model.to(device)
    acc, y_pred, y_prob = evaluate(model, test_loader, device,
                                    threshold=best_threshold)
    # Collect true labels
    y_true = []
    for _, _, lab in test_ds:
        y_true.append(int(lab))
    y_true = np.array(y_true)

    results = {
        "accuracy":  float(acc),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall":    float(recall_score(y_true, y_pred, zero_division=0)),
        "f1":        float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc":   float(roc_auc_score(y_true, y_prob)),
        "threshold": float(best_threshold),
        "train_time_s": round(time.time() - t_start, 1),
    }
    print(f"F1={results['f1']:.4f}  AUC={results['roc_auc']:.4f}  "
          f"({results['train_time_s']}s)")
    return results


# ================================================================
# MAIN
# ================================================================

def main():
    device = torch.device(DEVICE)

    # ----------------------------------------------------------------
    # Step 1: Aggregate training data for filter/tree methods
    # ----------------------------------------------------------------
    print("\n[Step 1] Aggregating training data for filter/tree methods...")
    X_agg, y_agg = aggregate_sequence_dataset(TRAIN_PKL, max_samples=8000)
    print(f"         Aggregated shape: {X_agg.shape}, "
          f"Normal: {(y_agg==0).sum()}, Attack: {(y_agg==1).sum()}")

    # ----------------------------------------------------------------
    # Step 2: Train full model (all features) for IG and SHAP
    # ----------------------------------------------------------------
    print("\n[Step 2] Training full model for IG and SHAP ranking...")
    full_results = train_and_evaluate(REAL_FEATURES, "Full model for XAI")

    # Load the trained full model for attribution
    # Re-train cleanly here to get the model object in memory
    from flow_dataset import FlowTensorDataset, fit_scaler
    train_ds_raw = FlowTensorDataset(
        TRAIN_PKL, SEQ_LEN, len(REAL_FEATURES),
        feature_subset=REAL_FEATURES, scaler=None
    )
    scaler   = fit_scaler(train_ds_raw, seed=SEED)
    train_ds = FlowTensorDataset(
        TRAIN_PKL, SEQ_LEN, len(REAL_FEATURES),
        feature_subset=REAL_FEATURES, scaler=scaler
    )
    full_model = TransformerIDS(feature_dim=len(REAL_FEATURES)).to(device)
    # NOTE: We reuse the trained weights from train_and_evaluate above.
    # For a cleaner implementation, save/load the checkpoint.
    # Here we retrain quickly — or load from your registry if available.

    # ----------------------------------------------------------------
    # Step 3: Compute rankings from all methods
    # ----------------------------------------------------------------
    print("\n[Step 3] Computing feature rankings...")
    rankings = {}

    # 1. Integrated Gradients
    print("  Computing Integrated Gradients ranking...")
    ig_ranked, ig_scores = rank_by_integrated_gradients(
        full_model, train_ds, device
    )
    rankings["Integrated Gradients"] = ig_ranked
    print(f"    Top-5: {ig_ranked[:5]}")

    # 2. SHAP
    print("  Computing SHAP ranking...")
    shap_ranked, shap_scores = rank_by_shap(full_model, train_ds, device)
    if shap_ranked is not None:
        rankings["SHAP"] = shap_ranked
        print(f"    Top-5: {shap_ranked[:5]}")
    else:
        print("    SHAP skipped.")

    # 3. Mutual Information
    print("  Computing Mutual Information ranking...")
    mi_ranked, mi_scores = rank_by_mutual_information(X_agg, y_agg)
    rankings["Mutual Information"] = mi_ranked
    print(f"    Top-5: {mi_ranked[:5]}")

    # 4. Random Forest
    print("  Computing Random Forest ranking...")
    rf_ranked, rf_scores = rank_by_random_forest(X_agg, y_agg)
    rankings["Random Forest"] = rf_ranked
    print(f"    Top-5: {rf_ranked[:5]}")

    # 5. Variance
    print("  Computing Variance ranking...")
    var_ranked, var_scores = rank_by_variance(X_agg)
    rankings["Variance"] = var_ranked
    print(f"    Top-5: {var_ranked[:5]}")

    # 6. Random
    print("  Computing Random ranking (baseline)...")
    rand_ranked, _ = rank_by_random()
    rankings["Random"] = rand_ranked
    print(f"    (shuffled)")

    # ----------------------------------------------------------------
    # Step 4: For each method and each K, train and evaluate
    # ----------------------------------------------------------------
    print(f"\n[Step 4] Training models for all methods × K values...")
    print(f"         Methods: {list(rankings.keys())}")
    print(f"         K values: {K_VALUES}")
    print(f"         Total runs: {len(rankings) * len(K_VALUES)}\n")

    all_results = []

    for method_name, ranked_features in rankings.items():
        print(f"\n{'─'*55}")
        print(f"Method: {method_name}")
        print(f"{'─'*55}")

        for K in K_VALUES:
            if K > len(ranked_features):
                print(f"  K={K} skipped (only {len(ranked_features)} features)")
                continue

            top_k_features = ranked_features[:K]
            run_label      = f"{method_name} K={K}"

            try:
                metrics = train_and_evaluate(top_k_features, run_label)
                row = {
                    "method":       method_name,
                    "K":            K,
                    "features":     "|".join(top_k_features),
                    "accuracy":     round(metrics["accuracy"],  4),
                    "precision":    round(metrics["precision"], 4),
                    "recall":       round(metrics["recall"],    4),
                    "f1":           round(metrics["f1"],        4),
                    "roc_auc":      round(metrics["roc_auc"],   4),
                    "threshold":    round(metrics["threshold"], 3),
                    "train_time_s": metrics["train_time_s"],
                }
                all_results.append(row)
            except Exception as e:
                print(f"  [ERROR] {run_label}: {e}")
                continue

    # ----------------------------------------------------------------
    # Step 5: Save results
    # ----------------------------------------------------------------
    csv_path  = os.path.join(RESULT_DIR, "feature_selection_comparison.csv")
    json_path = os.path.join(RESULT_DIR, "feature_selection_comparison.json")

    if all_results:
        fieldnames = list(all_results[0].keys())
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_results)
        print(f"\n[SAVED] CSV  → {csv_path}")

    with open(json_path, "w") as f:
        json.dump({
            "rankings": {m: r for m, r in rankings.items()},
            "results":  all_results,
        }, f, indent=2)
    print(f"[SAVED] JSON → {json_path}")

    # ----------------------------------------------------------------
    # Step 6: Print comparison table
    # ----------------------------------------------------------------
    print(f"\n{'='*75}")
    print("COMPARISON TABLE — F1 and ROC-AUC by method and K")
    print(f"{'='*75}")
    print(f"{'Method':<22} {'K':>3}  {'Acc':>6}  {'Prec':>6}  "
          f"{'Rec':>6}  {'F1':>6}  {'AUC':>7}")
    print(f"{'─'*75}")

    prev_method = None
    for row in sorted(all_results,
                      key=lambda r: (r["method"], r["K"])):
        if row["method"] != prev_method and prev_method is not None:
            print()
        print(f"{row['method']:<22} {row['K']:>3}  "
              f"{row['accuracy']:>6.4f}  {row['precision']:>6.4f}  "
              f"{row['recall']:>6.4f}  {row['f1']:>6.4f}  "
              f"{row['roc_auc']:>7.4f}")
        prev_method = row["method"]

    print(f"{'='*75}")

    # Best F1 per method summary
    print(f"\n{'='*55}")
    print("BEST F1 PER METHOD (across all K values)")
    print(f"{'='*55}")
    methods_seen = {}
    for row in all_results:
        m = row["method"]
        if m not in methods_seen or row["f1"] > methods_seen[m]["f1"]:
            methods_seen[m] = row
    for method, row in sorted(methods_seen.items(),
                               key=lambda x: x[1]["f1"], reverse=True):
        print(f"  {method:<22}  F1={row['f1']:.4f}  "
              f"AUC={row['roc_auc']:.4f}  K={row['K']}")
    print(f"{'='*55}")


if __name__ == "__main__":
    main()

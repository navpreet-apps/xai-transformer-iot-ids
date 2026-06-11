import json
import os
from datetime import datetime

BASE_DIR = "experiments"

def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)

def _load_or_init(path, default):
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return default

# =========================================================
# 1. Dataset split statistics (Table I)
# =========================================================
def log_split_stats(train, val, test):
    _ensure_dir(f"{BASE_DIR}/splits")
    path = f"{BASE_DIR}/splits/split_stats.json"

    stats = {
        "train": train,
        "val": val,
        "test": test
    }

    with open(path, "w") as f:
        json.dump(stats, f, indent=4)

# =========================================================
# 2. Baseline metrics (Table II)
# =========================================================
def log_baseline_metrics(metrics: dict):
    _ensure_dir(f"{BASE_DIR}/metrics")
    path = f"{BASE_DIR}/metrics/baseline_metrics.json"

    metrics["timestamp"] = datetime.now().isoformat()

    with open(path, "w") as f:
        json.dump(metrics, f, indent=4)

# =========================================================
# 3. Feature subset metrics (Table III & Fig 3)
# =========================================================
def log_feature_subset_metrics(feature_id: str, k: int, metrics: dict):
    _ensure_dir(f"{BASE_DIR}/metrics")
    path = f"{BASE_DIR}/metrics/feature_subset_metrics.json"

    data = _load_or_init(path, {})
    metrics["k"] = k
    metrics["timestamp"] = datetime.now().isoformat()

    data[feature_id] = metrics

    with open(path, "w") as f:
        json.dump(data, f, indent=4)


# =========================================================
# 4. Training history (Fig 1)
# =========================================================
def log_training_epoch(epoch, train_loss, val_f1):
    _ensure_dir(f"{BASE_DIR}/training")
    path = f"{BASE_DIR}/training/training_history.json"

    history = _load_or_init(path, [])
    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_f1": val_f1
    })

    with open(path, "w") as f:
        json.dump(history, f, indent=4)

# =========================================================
# 5. XAI feature importance (Fig 2)
# =========================================================
def log_feature_importance(feature_id, feature_scores):
    path = os.path.join(BASE_DIR, "xai", "feature_importance.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)

    data = _load_or_init(path, {})

    clean_scores = {k: float(v) for k, v in feature_scores.items()}

    data[feature_id] = {
        "scores": clean_scores,
        "timestamp": datetime.now().isoformat()
    }

    tmp_path = path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(data, f, indent=4)

    os.replace(tmp_path, path)  # atomic write

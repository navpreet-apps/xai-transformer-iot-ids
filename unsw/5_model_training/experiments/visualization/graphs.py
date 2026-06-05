import json
import os
import matplotlib.pyplot as plt
import numpy as np

# ==============================
# DIRECTORY CONFIGURATION
# ==============================

INPUT_DIR = "inputs"
OUTPUT_DIR = "graphs"

TRAIN_HISTORY_FILE = os.path.join(INPUT_DIR, "best_model_training_history.json")
FEATURE_METRICS_FILE = os.path.join(INPUT_DIR, "feature_subset_metrics.json")
FEATURE_IMPORTANCE_FILE = os.path.join(INPUT_DIR, "feature_importance.json")

FEATURE_ID = "941dceea7817037d07e3fe2af2091eb0dc111e8d9e9f19b15c9fb59d47e16fb2"

SAVE_FIGURES = True

# Create output folder if it doesn't exist
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ==============================
# IEEE PUBLICATION STYLE
# ==============================

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 9,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "lines.linewidth": 1.8,
    "axes.linewidth": 1,
})

FIG_WIDTH = 3.5   # IEEE one column width (inches)
FIG_HEIGHT = 2.6

PRIMARY_COLOR = "#2F5597"
HIGHLIGHT_COLOR = "#C00000"

# ==============================
# SAVE FUNCTION (VECTOR PDF)
# ==============================

def save_plot(filename):
    if SAVE_FIGURES:
        output_path = os.path.join(OUTPUT_DIR, filename)
        plt.savefig(output_path, format="pdf", bbox_inches="tight")
    plt.show()


# ==============================
# 1️⃣ Training Loss Plot
# ==============================

def plot_training_loss():
    with open(TRAIN_HISTORY_FILE, "r") as f:
        history = json.load(f)

    epochs = [entry["epoch"] for entry in history]
    train_loss = [entry["train_loss"] for entry in history]

    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))
    ax.plot(epochs, train_loss, marker='o', color=PRIMARY_COLOR)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training Loss")
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    save_plot("training_loss.pdf")


# ==============================
# 2️⃣ Validation F1 Plot
# ==============================

def plot_validation_f1():
    with open(TRAIN_HISTORY_FILE, "r") as f:
        history = json.load(f)

    epochs = [entry["epoch"] for entry in history]
    val_f1 = [entry["val_f1"] for entry in history]

    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))
    ax.plot(epochs, val_f1, marker='s', color=PRIMARY_COLOR)

    best_epoch = epochs[np.argmax(val_f1)]
    best_f1 = max(val_f1)

    ax.scatter(best_epoch, best_f1, color=HIGHLIGHT_COLOR, zorder=5)
    ax.annotate(f"Best: {best_f1:.3f}",
                (best_epoch, best_f1),
                textcoords="offset points",
                xytext=(5, 5))

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation F1 Score")
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    save_plot("validation_f1.pdf")


# ==============================
# 3️⃣ Feature Importance (Top 10)
# ==============================

def plot_feature_importance():
    with open(FEATURE_IMPORTANCE_FILE, "r") as f:
        data = json.load(f)

    scores = data[FEATURE_ID]["scores"]
    sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:10]

    features = [item[0] for item in sorted_items]
    values = [item[1] for item in sorted_items]

    fig, ax = plt.subplots(figsize=(FIG_WIDTH, 3.0))
    ax.barh(features[::-1], values[::-1], color=PRIMARY_COLOR)

    ax.set_xlabel("Importance Score")
    ax.grid(axis="x", linestyle="--", alpha=0.3)

    plt.tight_layout()
    save_plot("feature_importance.pdf")


# ==============================
# 4️⃣ F1 vs Number of Features
# ==============================

def plot_f1_vs_k():
    with open(FEATURE_METRICS_FILE, "r") as f:
        metrics = json.load(f)

    k_values = []
    f1_scores = []

    for entry in metrics.values():
        k_values.append(entry["k"])
        f1_scores.append(entry["f1"])

    sorted_pairs = sorted(zip(k_values, f1_scores))
    k_sorted = [pair[0] for pair in sorted_pairs]
    f1_sorted = [pair[1] for pair in sorted_pairs]

    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))
    ax.plot(k_sorted, f1_sorted, marker='o', color=PRIMARY_COLOR)

    # Best (Highest F1)
    best_idx = np.argmax(f1_sorted)
    best_k = k_sorted[best_idx]
    best_f1 = f1_sorted[best_idx]

    ax.scatter(best_k, best_f1, color="red", zorder=5)
    ax.annotate("Best F1 (K=3)",
                (best_k, best_f1),
                textcoords="offset points",
                xytext=(5,5))

    # Balanced point (K=18)
    balanced_k = 18
    balanced_idx = k_sorted.index(balanced_k)
    balanced_f1 = f1_sorted[balanced_idx]

    ax.scatter(balanced_k, balanced_f1, color="green", marker="s", zorder=6)
    ax.annotate("Balanced (K=18)",
                (balanced_k, balanced_f1),
                textcoords="offset points",
                xytext=(5,-15))

    ax.set_xlabel("Number of Selected Features (K)")
    ax.set_ylabel("F1 Score")
    ax.set_ylim(0, 1)
    ax.grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    save_plot("f1_vs_k.pdf")


# ==============================
# MAIN
# ==============================

def main():
    print("Generating Training Loss Plot...")
    plot_training_loss()

    print("Generating Validation F1 Plot...")
    plot_validation_f1()

    print("Generating Feature Importance Plot...")
    plot_feature_importance()

    print("Generating F1 vs K Plot...")
    plot_f1_vs_k()


if __name__ == "__main__":
    main()
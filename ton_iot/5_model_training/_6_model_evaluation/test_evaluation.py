
import os
import sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.append(PROJECT_ROOT)

import json
import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)
import matplotlib.pyplot as plt

from models_input.flow_dataset import FlowTensorDataset
from models.transformer import FlowTransformer
from config import (
    SEQ_LEN,
    FEATURE_SUBSET,
    BATCH_SIZE,
    DEVICE,
    RESULT_DIR
)

class Flow:
    pass

# =========================================================
# PATHS
# =========================================================
MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "checkpoints",
    "best_model.pt"
)
TEST_FILE = os.path.join(
    PROJECT_ROOT,
    "mapped_output",
    "splits",
    "test_flows.pkl"
)

os.makedirs(RESULT_DIR, exist_ok=True)

import pickle
import os

path = r"C:\Navpreet\research\ids code\5_model_training\mapped_output\splits\test_flows.pkl"
count = 0
with open(path, "rb") as f:
    while True:
        try:
            pickle.load(f)
            count += 1
        except EOFError:
            break

print("Flows in test_flows.pkl:", count)

# =========================================================
# LOAD DATASET (TEST SPLIT ONLY)
# =========================================================
test_dataset = FlowTensorDataset(
    TEST_FILE,   
    SEQ_LEN,
    len(FEATURE_SUBSET)
)

test_loader  = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)




print(f"[INFO] Test samples: {len(test_dataset)}")

# =========================================================
# LOAD MODEL
# =========================================================
model = FlowTransformer(
    input_dim=len(FEATURE_SUBSET)
).to(DEVICE)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE)
)

model.eval()
print("[INFO] Best model loaded")

# =========================================================
# RUN TEST EVALUATION
# =========================================================
y_true = []
y_pred = []
y_prob = []

with torch.no_grad():
    for x, mask, y in test_loader:
        x = x.to(DEVICE)
        mask = mask.to(DEVICE)

        logits = model(x, mask)
        probs = torch.softmax(logits, dim=1)[:, 1]
        preds = torch.argmax(logits, dim=1)

        y_true.extend(y.numpy())
        y_pred.extend(preds.cpu().numpy())
        y_prob.extend(probs.cpu().numpy())

y_true = np.array(y_true)
y_pred = np.array(y_pred)
y_prob = np.array(y_prob)

# =========================================================
# METRICS
# =========================================================
metrics = {
    "accuracy": accuracy_score(y_true, y_pred),
    "precision": precision_score(y_true, y_pred),
    "recall": recall_score(y_true, y_pred),
    "f1_score": f1_score(y_true, y_pred),
    "roc_auc": roc_auc_score(y_true, y_prob)
}

print("\n[TEST METRICS]")
for k, v in metrics.items():
    print(f"{k}: {v:.4f}")

# =========================================================
# SAVE METRICS
# =========================================================
with open(os.path.join(RESULT_DIR, "test_metrics.json"), "w") as f:
    json.dump(metrics, f, indent=4)

pd.DataFrame([metrics]).to_csv(
    os.path.join(RESULT_DIR, "test_metrics.csv"),
    index=False
)

# =========================================================
# CONFUSION MATRIX
# =========================================================
cm = confusion_matrix(y_true, y_pred)

plt.figure()
plt.imshow(cm, cmap="Blues")
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("True")
plt.colorbar()
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "confusion_matrix.png"))
plt.close()

# =========================================================
# ROC CURVE
# =========================================================
fpr, tpr, _ = roc_curve(y_true, y_prob)

plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {metrics['roc_auc']:.3f}")
plt.plot([0, 1], [0, 1], "--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(RESULT_DIR, "roc_curve.png"))
plt.close()

print("[DONE] Test evaluation completed")

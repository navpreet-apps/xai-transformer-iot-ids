import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingWarmRestarts

from _2_models_input.flow_dataset import FlowTensorDataset, fit_scaler
from _3_models.transformer import FlowTransformer
from _4_model_training.trainer import train_epoch
from _4_model_training.early_stopping import EarlyStopping
from _4_model_training.checkpoint import save_checkpoint, load_checkpoint, save_best_model

from _5_xai.integrated_gradients import integrated_gradients, get_small_train_loader
from _6_model_evaluation.evaluator import evaluate, find_best_threshold

from config import *
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    accuracy_score, roc_auc_score
)
import numpy as np
import random
import os

from utils.feature_hash import feature_fingerprint
from utils.registry import load_registry, save_registry, load_xai_scores
from utils.experiment_logger import (
    log_split_stats, log_feature_importance,
    log_training_epoch, log_feature_subset_metrics
)

os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark     = False


# ─────────────────────────────────────────────────────────────────────
# Focal Loss  (gamma=2.0)
#
# CHANGED back from gamma=3.0:
#   With 18.5:1 imbalance, the WeightedRandomSampler already aggressively
#   oversamples attack flows. gamma=3.0 on top of that double-penalises
#   the majority class and pushes the model into predicting attack for
#   almost everything (Recall=1.0 degenerate solution).
#   gamma=2.0 is the right value when the sampler is already doing
#   heavy rebalancing.
# ─────────────────────────────────────────────────────────────────────
class FocalLoss(torch.nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits, targets):
        ce   = F.cross_entropy(logits, targets, weight=self.alpha, reduction="none")
        pt   = torch.exp(-ce)
        loss = (1 - pt) ** self.gamma * ce
        return loss.mean()


# ─────────────────────────────────────────────────────────────────────
# Class weights — tuned for 18.5:1 extreme imbalance
# ─────────────────────────────────────────────────────────────────────
def compute_class_weights(dataset, device):
    labels   = np.array([int(dataset[i][2]) for i in range(len(dataset))])
    n_normal = int((labels == 0).sum())
    n_attack = int((labels == 1).sum())
    n_total  = len(labels)
    ratio    = n_normal / max(n_attack, 1)

    print(f"[DEBUG] Normal: {n_normal:,}  |  Attack: {n_attack:,}  |  Ratio: {ratio:.1f}:1")

    # ── alpha for FocalLoss ──────────────────────────────────────────
    # CHANGED: square-root smoothing instead of raw inverse frequency.
    #
    # Raw inverse frequency at 18.5:1 gives w_attack = 18.5 × w_normal.
    # Combined with gamma=2 FocalLoss AND the sampler, this causes the
    # model to massively over-predict attacks (Recall=1, P=low).
    #
    # Square-root smoothing: w = sqrt(n_total / count)
    # At 18.5:1 this gives w_attack ≈ 4.3 × w_normal instead of 18.5×.
    # This is a well-established technique for extreme class imbalance
    # (used in object detection, medical imaging, etc.).
    w_normal = np.sqrt(n_total / (2.0 * n_normal))
    w_attack = np.sqrt(n_total / (2.0 * n_attack))
    print(f"[DEBUG] FocalLoss alpha — Normal: {w_normal:.4f}  Attack: {w_attack:.4f}  "
          f"(ratio {w_attack/w_normal:.2f}x, was {ratio:.1f}x raw)")
    alpha = torch.tensor([w_normal, w_attack], dtype=torch.float32).to(device)

    # ── WeightedRandomSampler ────────────────────────────────────────
    # CHANGED: cap effective ratio at MAX_OVERSAMPLE_RATIO (default 4.0).
    #
    # A 1:1 sampled ratio from 18.5:1 natural ratio is too aggressive —
    # the model sees attack flows 18.5× more than their natural frequency,
    # causing it to become "attack-paranoid" (Recall=1, Precision low).
    #
    # Cap: attack sample weight = min(natural_weight, 4 × normal_weight).
    # This means attacks are seen at most 4× more often than normal.
    # The model learns to detect attacks without becoming paranoid.
    MAX_OVERSAMPLE_RATIO = 4.0
    raw_w_attack = n_total / (2.0 * n_attack)   # raw inverse frequency
    raw_w_normal = n_total / (2.0 * n_normal)
    capped_w_attack = min(raw_w_attack, raw_w_normal * MAX_OVERSAMPLE_RATIO)

    print(f"[DEBUG] Sampler weights — Normal: {raw_w_normal:.4f}  "
          f"Attack: {capped_w_attack:.4f}  (cap={MAX_OVERSAMPLE_RATIO}x)")

    sample_w = torch.tensor(
        [raw_w_normal if l == 0 else capped_w_attack for l in labels],
        dtype=torch.float32
    )
    sampler = WeightedRandomSampler(
        sample_w, num_samples=len(sample_w), replacement=True
    )
    return alpha, sampler


class Flow:
    pass


def main(manual_features=None):
    results_for_each_input = []
    ranked = None
    registry = load_registry()
    xai_scores = load_xai_scores()

    TRAIN_FILE = "_1_mapped_output/splits/train_flows.pkl"
    VAL_FILE   = "_1_mapped_output/splits/val_flows.pkl"
    TEST_FILE  = "_1_mapped_output/splits/test_flows.pkl"

    CURR_FEATURES = list(FEATURE_INDEX.keys())
    K = len(CURR_FEATURES)

    while K > 0:
        print(f"\nCurrent feature set ({K} features): {CURR_FEATURES}")

        features_id = feature_fingerprint(CURR_FEATURES)

        if features_id in registry:
            # print("[INFO] Feature set already evaluated, skipping.")
            # ranked_features = registry[features_id].get("features", CURR_FEATURES)
            # K = K - 5
            # CURR_FEATURES = ranked_features[:K]
            # continue

            print("[INFO] Feature set already evaluated, skipping.")

            if ranked is None:
                print("ranked_features is not set yet")

                scores_dict = xai_scores[features_id]["scores"]

                # Sort features by importance (descending)
                ranked = sorted(scores_dict.items(), key=lambda x: x[1], reverse=True)

                ranked_features = [feature for feature, _ in ranked]
                ranked = None

            # Apply your logic
            K = K - 5
            CURR_FEATURES = ranked_features[:K]
            continue

        CHECKPOINT_PATH = os.path.join(
            CHECKPOINT_DIR, f"feature_{features_id}_last_checkpoint.pt"
        )
        BEST_MODEL_PATH = os.path.join(
            CHECKPOINT_DIR, f"feature_{features_id}_best_model.pt"
        )

        if K <= 0:
            break

        # ── DATASETS ────────────────────────────────────────────────
        train_dataset_raw = FlowTensorDataset(
            TRAIN_FILE, SEQ_LEN, len(CURR_FEATURES), CURR_FEATURES
        )
        scaler = fit_scaler(train_dataset_raw, seed=SEED)

        train_dataset = FlowTensorDataset(
            TRAIN_FILE, SEQ_LEN, len(CURR_FEATURES), CURR_FEATURES, scaler=scaler
        )
        val_dataset   = FlowTensorDataset(
            VAL_FILE,   SEQ_LEN, len(CURR_FEATURES), CURR_FEATURES, scaler=scaler
        )
        test_dataset  = FlowTensorDataset(
            TEST_FILE,  SEQ_LEN, len(CURR_FEATURES), CURR_FEATURES, scaler=scaler
        )

        alpha, sampler = compute_class_weights(train_dataset, DEVICE)

        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, sampler=sampler)
        val_loader   = DataLoader(val_dataset,   batch_size=BATCH_SIZE, shuffle=False)
        test_loader  = DataLoader(test_dataset,  batch_size=BATCH_SIZE, shuffle=False)

        # ── MODEL ───────────────────────────────────────────────────
        model     = FlowTransformer(input_dim=len(CURR_FEATURES)).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        criterion = FocalLoss(alpha=alpha, gamma=2.0)   # gamma back to 2.0

        # LR warmup (2 epochs) then cosine annealing
        steps_per_epoch = len(train_loader)
        warmup_steps    = 2 * steps_per_epoch

        warmup_sched = LinearLR(
            optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_steps
        )
        cosine_sched = CosineAnnealingWarmRestarts(
            optimizer, T_0=LR_T0 * steps_per_epoch, eta_min=1e-6
        )
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_sched, cosine_sched],
            milestones=[warmup_steps]
        )

        start_epoch = 0
        if os.path.exists(CHECKPOINT_PATH):
            print(f"Resuming from checkpoint {CHECKPOINT_PATH}...")
            start_epoch = load_checkpoint(model, optimizer, CHECKPOINT_PATH)
        else:
            print(f"No checkpoint found at {CHECKPOINT_PATH}, starting fresh.")

        # ── TRAINING ────────────────────────────────────────────────
        print(f"[INFO] Starting training from epoch {start_epoch + 1}")
        early_stopper  = EarlyStopping(patience=15, mode="max", min_delta=MIN_DELTA)
        best_threshold = 0.5

        for epoch in range( start_epoch, EPOCHS):
            train_loss = train_epoch(
                model, train_loader, optimizer, criterion, DEVICE, scheduler
            )

            # Threshold sweep on val with precision floor = 0.75
            # CHANGED from 0.70: with 18.5:1 imbalance a classifier
            # that achieves P<0.75 is not practically useful and the
            # higher floor prevents the sweep from locking onto the
            # degenerate high-recall solution.
            thresh, val_f1 = find_best_threshold(
                model, val_loader, DEVICE, min_precision=0.75
            )

            y_true_v, y_pred_v, _ = evaluate(model, val_loader, DEVICE, threshold=thresh)
            val_precision = precision_score(y_true_v, y_pred_v, zero_division=0)
            val_recall    = recall_score(y_true_v,    y_pred_v, zero_division=0)

            # Diagnostic at fixed t=0.5
            _, y_pred_05, _ = evaluate(model, val_loader, DEVICE, threshold=0.5)
            p_at_05 = precision_score(y_true_v, y_pred_05, zero_division=0)
            r_at_05 = recall_score(y_true_v,    y_pred_05, zero_division=0)

            print(
                f"Epoch {epoch+1}/{EPOCHS} | Loss: {train_loss:.4f} | "
                f"Val F1: {val_f1:.4f} | P: {val_precision:.4f} | "
                f"R: {val_recall:.4f} | Thresh: {thresh:.3f} | "
                f"LR: {scheduler.get_last_lr()[0]:.2e}"
            )
            print(f"  [t=0.5] P: {p_at_05:.4f} R: {r_at_05:.4f}  "
                  f"← P should rise, R should come down from 1.0")

            log_training_epoch(epoch=epoch, train_loss=train_loss, val_f1=val_f1)
            save_checkpoint(model, optimizer, epoch + 1, CHECKPOINT_PATH)

            if early_stopper.best_score is None or val_f1 > early_stopper.best_score:
                save_best_model(model, BEST_MODEL_PATH)
                best_threshold = thresh
                print(f"[INFO] Best model saved (val_f1={val_f1:.4f}, "
                      f"threshold={thresh:.3f})")

            if early_stopper.step(val_f1):
                print("[EARLY STOPPING] No meaningful improvement")
                break

        print("[INFO] Training completed")

        # ── TEST EVALUATION ─────────────────────────────────────────
        print("\n[INFO] Evaluating best model on test set...")
        model = FlowTransformer(input_dim=len(CURR_FEATURES)).to(DEVICE)
        model.load_state_dict(torch.load(BEST_MODEL_PATH, map_location=DEVICE))

        y_true, y_pred, y_prob = evaluate(
            model, test_loader, DEVICE, threshold=best_threshold
        )

        f1        = f1_score(y_true,  y_pred, zero_division=0)
        precision = precision_score(y_true, y_pred, zero_division=0)
        recall    = recall_score(y_true,    y_pred, zero_division=0)
        accuracy  = accuracy_score(y_true,  y_pred)
        roc_auc   = roc_auc_score(y_true,   y_prob)

        print(f"[INFO] Threshold:  {best_threshold:.3f}")
        print(f"[INFO] Accuracy:   {accuracy:.4f}")
        print(f"[INFO] Precision:  {precision:.4f}")
        print(f"[INFO] Recall:     {recall:.4f}")
        print(f"[INFO] F1-score:   {f1:.4f}")
        print(f"[INFO] ROC-AUC:    {roc_auc:.4f}")

        log_feature_subset_metrics(
            feature_id=features_id, k=K,
            metrics={"accuracy": accuracy, "precision": precision,
                     "recall": recall, "f1": f1, "roc_auc": roc_auc}
        )

        registry[features_id] = {
            "k": K, "features": CURR_FEATURES,
            "accuracy": accuracy, "precision": precision,
            "recall": recall, "f1": f1, "roc_auc": roc_auc,
            "best_threshold": float(best_threshold),
            "model_path": BEST_MODEL_PATH,
            "status": "k_search"
        }
        save_registry(registry)
        results_for_each_input.append((K, f1, features_id))

        # ── XAI ─────────────────────────────────────────────────────
        print("\n[INFO] Computing feature importances...")
        ig_loader = get_small_train_loader(
            train_dataset, subset_size=256, batch_size=16, seed=SEED
        )
        importances = integrated_gradients(model, ig_loader, DEVICE, steps=50)

        ranked = sorted(
            zip(CURR_FEATURES, importances), key=lambda x: x[1], reverse=True
        )
        log_feature_importance(feature_id=features_id, feature_scores=dict(ranked))

        print("\n[FEATURE IMPORTANCE RANKING]")
        for feat, imp in ranked:
            print(f"  {feat}: {imp:.6f}")

        # ── FEATURE PRUNING ─────────────────────────────────────────
        K = K - 5
        CURR_FEATURES = [f for f, _ in ranked[:K]]

        # OLD_FEATURES = CURR_FEATURES.copy()
        # old_K        = len(OLD_FEATURES)

        # noise_imps = [(f, imp) for f, imp in ranked if f.startswith("noise")]
        # if noise_imps:
        #     noise_cutoff  = max(imp for _, imp in noise_imps) * 0.9
        #     CURR_FEATURES = [
        #         f for f, imp in ranked
        #         if not f.startswith("noise") and imp > noise_cutoff
        #     ]
        # else:
        #     cutoff_idx    = max(1, int(len(ranked) * 0.85))
        #     CURR_FEATURES = [f for f, _ in ranked[:cutoff_idx]]

        # new_K = len(CURR_FEATURES)
        # K     = new_K

        # if new_K == old_K or set(CURR_FEATURES) == set(OLD_FEATURES):
        #     print("[STOP] Feature set unchanged.")
        #     break

    # ── FINAL ───────────────────────────────────────────────────────
    if not results_for_each_input:
        print("[WARN] No results collected.")
        return

    best_f1 = max(r[1] for r in results_for_each_input)
    selected = min(
        [r for r in results_for_each_input if r[1] >= best_f1 - EPS],
        key=lambda x: x[0]
    )
    print(f"\n[FINAL] Best feature set: id={selected[2]}, "
          f"K={selected[0]}, F1={selected[1]:.4f}")


if __name__ == "__main__":
    main()

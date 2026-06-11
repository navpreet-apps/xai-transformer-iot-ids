import pickle
import random
import os
from collections import defaultdict

class Flow:
    pass

# =========================================================
# CONFIG
# =========================================================
INPUT_FILE = "mapped_output/mapped_flows_v3.pkl"

OUT_DIR = "mapped_output/splits"
os.makedirs(OUT_DIR, exist_ok=True)

TRAIN_FILE = os.path.join(OUT_DIR, "train_flows.pkl")
VAL_FILE   = os.path.join(OUT_DIR, "val_flows.pkl")
TEST_FILE  = os.path.join(OUT_DIR, "test_flows.pkl")

TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

SEED = 42
random.seed(SEED)

assert abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) < 1e-6

# =========================================================
# LOAD ALL FLOWS
# =========================================================
flows = []

with open(INPUT_FILE, "rb") as f:
    while True:
        try:
            flows.append(pickle.load(f))
        except EOFError:
            break

print(f"[INFO] Total flows loaded: {len(flows)}")

# =========================================================
# GROUP FLOWS
# =========================================================
normal_flows = []
attack_by_cat = defaultdict(list)

for item in flows:
    flow_key, flow, label, attack_cat = item
    new_item = (flow_key, flow, label)

    if label == 0:
        normal_flows.append(new_item)
    else:
        if not attack_cat:
            attack_cat = "unknown"
        attack_by_cat.setdefault(attack_cat,[]).append(new_item)

# =========================================================
# LOG DATASET DISTRIBUTION
# =========================================================
print("\n[DATASET DISTRIBUTION]")
print(f"Normal flows: {len(normal_flows)}")

total_attacks = 0
for cat, lst in attack_by_cat.items():
    print(f"Attack {cat:15s}: {len(lst)}")
    total_attacks += len(lst)

print(f"Total attack flows: {total_attacks}")

# =========================================================
# SPLIT FUNCTION
# =========================================================
def split_list(data):
    n = len(data)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)

    train = data[:n_train]
    val   = data[n_train:n_train + n_val]
    test  = data[n_train + n_val:]

    return train, val, test

# =========================================================
# SPLIT NORMAL FLOWS
# =========================================================
random.shuffle(normal_flows)
train_norm, val_norm, test_norm = split_list(normal_flows)

# =========================================================
# SPLIT ATTACK FLOWS (PER CATEGORY)
# =========================================================
train_att, val_att, test_att = [], [], []

print("\n[ATTACK CATEGORY SPLITS]")

for cat, cat_flows in attack_by_cat.items():
    random.shuffle(cat_flows)

    tr, va, te = split_list(cat_flows)

    train_att.extend(tr)
    val_att.extend(va)
    test_att.extend(te)

    print(
        f"{cat:15s} | "
        f"Train: {len(tr):4d} | "
        f"Val: {len(va):4d} | "
        f"Test: {len(te):4d}"
    )

# =========================================================
# MERGE & SHUFFLE
# =========================================================
train_flows = train_norm + train_att
val_flows   = val_norm   + val_att
test_flows  = test_norm  + test_att

random.shuffle(train_flows)
random.shuffle(val_flows)
random.shuffle(test_flows)

# =========================================================
# SAVE SPLITS
# =========================================================
def save_pickle(path, data):
    with open(path, "wb") as f:
        for item in data:
            pickle.dump(item, f)

save_pickle(TRAIN_FILE, train_flows)
save_pickle(VAL_FILE,   val_flows)
save_pickle(TEST_FILE,  test_flows)

# =========================================================
# FINAL LOGGING
# =========================================================
print("\n[FINAL SPLIT SIZES]")
print(f"Train: {len(train_flows)}")
print(f"Val  : {len(val_flows)}")
print(f"Test : {len(test_flows)}")

def count_attacks(data):
    return sum(1 for _, _, label in data if label == 1)

def compute_split_stats(flows):
    stats = {
        "total_flows": len(flows),
        "normal_flows": 0,
        "attack_flows": 0,
        "attack_categories": {}
    }

    for _, _, label, attack_cat in flows:
        if label == 0:
            stats["normal_flows"] += 1
        else:
            stats["attack_flows"] += 1
            stats["attack_categories"].setdefault(attack_cat, 0)
            stats["attack_categories"][attack_cat] += 1

    if stats["total_flows"] > 0:
        stats["attack_ratio"] = round(
            stats["attack_flows"] / stats["total_flows"], 6
        )
    else:
        stats["attack_ratio"] = 0.0

    return stats


print("\n[FINAL SPLIT ATTACK COUNTS]")
print(f"Train attacks: {count_attacks(train_flows)}")
print(f"Val attacks  : {count_attacks(val_flows)}")
print(f"Test attacks : {count_attacks(test_flows)}")

print("\n[DONE] Balanced splitting completed successfully.")

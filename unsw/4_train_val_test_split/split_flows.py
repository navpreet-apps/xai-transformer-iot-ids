import pickle
import random
import os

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

TRAIN_RATIO = 0.7
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15

SEED = 42
random.seed(SEED)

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
# SEPARATE BY CLASS
# =========================================================
normal_flows = [f for f in flows if f[2] == 0]
attack_flows = [f for f in flows if f[2] == 1]

print(f"[INFO] Normal flows : {len(normal_flows)}")
print(f"[INFO] Attack flows : {len(attack_flows)}")

# =========================================================
# SHUFFLE
# =========================================================
random.shuffle(normal_flows)
random.shuffle(attack_flows)

# =========================================================
# SPLIT FUNCTION
# =========================================================
def split_classwise(class_flows):
    n = len(class_flows)
    n_train = int(n * TRAIN_RATIO)
    n_val   = int(n * VAL_RATIO)

    train = class_flows[:n_train]
    val   = class_flows[n_train:n_train + n_val]
    test  = class_flows[n_train + n_val:]

    return train, val, test

# =========================================================
# SPLIT NORMAL & ATTACK FLOWS
# =========================================================
train_n, val_n, test_n = split_classwise(normal_flows)
train_a, val_a, test_a = split_classwise(attack_flows)

# =========================================================
# MERGE & SHUFFLE
# =========================================================
train_flows = train_n + train_a
val_flows   = val_n   + val_a
test_flows  = test_n  + test_a

random.shuffle(train_flows)
random.shuffle(val_flows)
random.shuffle(test_flows)

# =========================================================
# SAVE
# =========================================================
def save_flows(path, flows):
    with open(path, "wb") as f:
        for item in flows:
            pickle.dump(item, f)

save_flows(TRAIN_FILE, train_flows)
save_flows(VAL_FILE,   val_flows)
save_flows(TEST_FILE,  test_flows)

print(f"[DONE] Train flows: {len(train_flows)}")
print(f"[DONE] Val flows  : {len(val_flows)}")
print(f"[DONE] Test flows : {len(test_flows)}")

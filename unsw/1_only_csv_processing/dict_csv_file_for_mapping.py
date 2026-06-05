import os
import csv
import pickle
from collections import defaultdict

# =====================================================
# CONFIG
# =====================================================
CSV_DIR = "csv_files"

CSV_FILES = sorted([
    os.path.join(CSV_DIR, f)
    for f in os.listdir(CSV_DIR)
    if f.endswith(".csv")
])

OUT_DIR = "csv_processed"
os.makedirs(OUT_DIR, exist_ok=True)

FLOW_INDEX_FILE = os.path.join(OUT_DIR, "flow_label_index.pkl")
ATTACK_WINDOWS_FILE = os.path.join(OUT_DIR, "attack_windows.pkl")
CHECKPOINT_FILE = os.path.join(OUT_DIR, "csv_checkpoint.pkl")

SAVE_EVERY = 100_000

# =====================================================
# UNSW COLUMN INDEX MAP (NO HEADER FILE)
# =====================================================
UNSW_COL = {
    "srcip": 0,
    "sport": 1,
    "dstip": 2,
    "dsport": 3,
    "proto": 4,
    "stime": 28,
    "ltime": 29,
    "label": 48
}

# =========================================================
# PROTOCOL NORMALIZATION
# =========================================================
PROTO_MAP = {
    "tcp": 6,
    "udp": 17,
    "icmp": 1,
    6: 6,
    17: 17,
    1: 1
}

def normalize_proto(proto):
    if proto is None:
        return None
    if isinstance(proto, str):
        return PROTO_MAP.get(proto.lower())
    return proto

# =====================================================
def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, "rb") as f:
            print("[INFO] Resuming from checkpoint")
            return pickle.load(f)
    return {"csv_idx": 0, "row_idx": 0, "processed": 0}

def save_checkpoint(state):
    with open(CHECKPOINT_FILE, "wb") as f:
        pickle.dump(state, f)
        f.flush()
        os.fsync(f.fileno())

# =====================================================
def process_csv_files_resumable():
    checkpoint = load_checkpoint()

    flow_index = defaultdict(list)
    attack_windows = set()

    # reload partial results if exist
    if os.path.exists(FLOW_INDEX_FILE):
        flow_index = pickle.load(open(FLOW_INDEX_FILE, "rb"))
    if os.path.exists(ATTACK_WINDOWS_FILE):
        attack_windows = pickle.load(open(ATTACK_WINDOWS_FILE, "rb"))

    processed = checkpoint["processed"]

    for csv_i in range(checkpoint["csv_idx"], len(CSV_FILES)):
        csv_path = CSV_FILES[csv_i]
        print(f"[INFO] Processing {csv_path}")

        with open(csv_path, newline="") as f:
            reader = csv.reader(f)

            for row_i, row in enumerate(reader):
                if csv_i == checkpoint["csv_idx"] and row_i < checkpoint["row_idx"]:
                    continue

                try:
                    src_ip = row[UNSW_COL["srcip"]]
                    dst_ip = row[UNSW_COL["dstip"]]
                    src_port = int(row[UNSW_COL["sport"]])
                    dst_port = int(row[UNSW_COL["dsport"]])
                    proto   = normalize_proto(row[UNSW_COL["proto"]])
                    stime = float(row[UNSW_COL["stime"]])
                    ltime = float(row[UNSW_COL["ltime"]])
                    label = int(row[UNSW_COL["label"]])
                except Exception:
                    continue  # skip malformed rows

                # canonical bidirectional key
                a = (src_ip, src_port)
                b = (dst_ip, dst_port)
                key = (a, b, proto) if a <= b else (b, a, proto)

                flow_index[key].append((stime, ltime, label))

                if label == 1:
                    attack_windows.add((stime, ltime))

                processed += 1

                if processed % SAVE_EVERY == 0:
                    print(f"[CHECKPOINT] Rows processed: {processed}")

                    pickle.dump(flow_index, open(FLOW_INDEX_FILE, "wb"))
                    pickle.dump(attack_windows, open(ATTACK_WINDOWS_FILE, "wb"))

                    save_checkpoint({
                        "csv_idx": csv_i,
                        "row_idx": row_i,
                        "processed": processed
                    })

        checkpoint["row_idx"] = 0

    pickle.dump(flow_index, open(FLOW_INDEX_FILE, "wb"))
    pickle.dump(attack_windows, open(ATTACK_WINDOWS_FILE, "wb"))

    if os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)

    print("[DONE] CSV processing completed")
    print(f"Unique flows: {len(flow_index)}")
    print(f"Attack windows: {len(attack_windows)}")

# =====================================================
if __name__ == "__main__":
    process_csv_files_resumable()

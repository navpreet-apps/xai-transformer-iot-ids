import os
import csv
import pickle
import tempfile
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
# TON-IOT COLUMN INDEX MAP
# =====================================================
TON_IOT_COL = {

    "ts": 0,
    "src_ip": 1,
    "src_port": 2,
    "dst_ip": 3,
    "dst_port": 4,
    "proto": 5,

    "duration": 7,

    # labels
    "label": -2,
    "type": -1
}


# =========================================================
# PROTOCOL NORMALIZATION
# =========================================================
PROTO_MAP = {
    "tcp": 6,
    "udp": 17,
    "icmp": 1,
    "ipv6-icmp": 58,
    "arp": 2054,
    6: 6,
    17: 17,
    1: 1
}

def normalize_proto(proto):
    if proto is None: return None
    if isinstance(proto, str): return PROTO_MAP.get(proto.lower(), 0)
    return proto

def parse_port(port_val):
    if not port_val or port_val == '-': return 0
    try:
        if str(port_val).startswith('0x'): return int(port_val, 16)
        return int(port_val)
    except ValueError:
        return 0

# =====================================================
# ATOMIC SAVING FUNCTION
# =====================================================
def atomic_save_pickle(data, filepath):
    """
    Saves data to a temporary file first, then atomically renames it 
    to the target filepath. This prevents 0-byte file corruption if 
    the script is interrupted during the save.
    """
    dir_name = os.path.dirname(filepath)
    fd, temp_path = tempfile.mkstemp(dir=dir_name, suffix=".tmp")
    
    try:
        with os.fdopen(fd, "wb") as f:
            pickle.dump(data, f)
            f.flush()
            os.fsync(f.fileno())
            
        os.replace(temp_path, filepath)
    except Exception as e:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise e

# =====================================================
# CHECKPOINT HANDLING
# =====================================================
def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, "rb") as f:
            print("[INFO] Resuming from checkpoint")
            return pickle.load(f)
    return {"csv_idx": 0, "row_idx": 0, "processed": 0}

def save_checkpoint(state):
    atomic_save_pickle(state, CHECKPOINT_FILE)

# =====================================================
# MAIN PROCESSING
# =====================================================
def process_csv_files_resumable():
    checkpoint = load_checkpoint()

    flow_index = defaultdict(list)
    attack_windows = set()

    if os.path.exists(FLOW_INDEX_FILE):
        with open(FLOW_INDEX_FILE, "rb") as f:
            flow_index = pickle.load(f)
    if os.path.exists(ATTACK_WINDOWS_FILE):
        with open(ATTACK_WINDOWS_FILE, "rb") as f:
            attack_windows = pickle.load(f)

    processed = checkpoint["processed"]

    for csv_i in range(checkpoint["csv_idx"], len(CSV_FILES)):
        csv_path = CSV_FILES[csv_i]
        print(f"[INFO] Processing {csv_path}")

        with open(csv_path, newline="", encoding='utf-8-sig') as f:
            reader = csv.reader(f)

            for row_i, row in enumerate(reader):
                # Skip header
                if row_i == 0 and ("ts" in row or "src_ip" in row):
                    continue

                if csv_i == checkpoint["csv_idx"] and row_i < checkpoint["row_idx"]:
                    continue

                try:

                    src_ip = row[TON_IOT_COL["src_ip"]]
                    dst_ip = row[TON_IOT_COL["dst_ip"]]

                    src_port = parse_port(row[TON_IOT_COL["src_port"]])
                    dst_port = parse_port(row[TON_IOT_COL["dst_port"]])

                    proto = normalize_proto(row[TON_IOT_COL["proto"]])

                    stime = float(row[TON_IOT_COL["ts"]])
                    duration = float(row[TON_IOT_COL["duration"]])

                    # approximate end time
                    ltime = stime + duration

                    label = int(row[TON_IOT_COL["label"]])
                    attack_cat = row[TON_IOT_COL["type"]].strip()
                    
                    if label == 0:
                        attack_cat = "Normal"

                except IndexError:
                    continue
                except Exception:
                    continue 

                a = (src_ip, src_port)
                b = (dst_ip, dst_port)
                key = (a, b, proto) if a <= b else (b, a, proto)

                flow_index[key].append((stime, ltime, label, attack_cat))

                if label == 1:
                    attack_windows.add((stime, ltime))

                processed += 1

                if processed % SAVE_EVERY == 0:
                    print(f"[CHECKPOINT] Rows processed: {processed:,}")

                    atomic_save_pickle(flow_index, FLOW_INDEX_FILE)
                    atomic_save_pickle(attack_windows, ATTACK_WINDOWS_FILE)

                    save_checkpoint({
                        "csv_idx": csv_i,
                        "row_idx": row_i,
                        "processed": processed
                    })

        checkpoint["row_idx"] = 0

    atomic_save_pickle(flow_index, FLOW_INDEX_FILE)
    atomic_save_pickle(attack_windows, ATTACK_WINDOWS_FILE)

    if os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)

    print("\n[DONE] CSV processing completed")
    print(f"Unique flows indexed: {len(flow_index):,}")
    print(f"Attack windows saved: {len(attack_windows):,}")

# =====================================================
if __name__ == "__main__":
    process_csv_files_resumable()

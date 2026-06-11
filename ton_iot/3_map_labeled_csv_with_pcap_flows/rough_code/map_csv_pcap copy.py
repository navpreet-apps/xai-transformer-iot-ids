"""
===========================================================
CSV ↔ PCAP FLOW MAPPING (RESUMABLE, FEATURE-RICH)
NOW ADAPTED FOR BOT-IOT TIME DRIFT
===========================================================
"""

import os
import pickle
import json
import sys
from collections import defaultdict
attack_cat_counts = defaultdict(int)


# =========================================================
# PATH SETUP
# =========================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.append(PROJECT_ROOT)

# =========================================================
# CONFIG
# =========================================================
CSV_INDEX_FILE = os.path.join(
    PROJECT_ROOT,
    "1_only_csv_processing",
    "csv_processed",
    "flow_label_index.pkl"
)

FLOW_STREAM_FILE = os.path.join(
    PROJECT_ROOT,
    "2_only_pcaps_processing",
    "pcap_processed",
    "flows_stream_v3.pkl"
)

OUT_DIR = os.path.join(SCRIPT_DIR, "mapped_output")
os.makedirs(OUT_DIR, exist_ok=True)

MAPPED_FLOW_FILE = os.path.join(OUT_DIR, "mapped_flows_v3.pkl")
CHECKPOINT_FILE = os.path.join(OUT_DIR, "mapping_checkpoint_v3.pkl")
STATS_FILE = os.path.join(OUT_DIR, "mapping_stats_v3.json")

SAVE_EVERY = 10_000  # flows

# --- CHANGE 1: BoT-IoT Time Drift Tolerance ---
TIME_TOLERANCE = 2.0  # seconds
# ----------------------------------------------

# =========================================================
# SAMPLE FLOW JSON CONFIG
# =========================================================
SAMPLE_JSON_FILE = os.path.join(OUT_DIR, "sample_flows_v3.json")

MAX_INITIAL = 20        # first 20 flows
PERIODIC_EVERY = 5000   # every 5000th flow
MAX_RANDOM = 20         # random reservoir size

import random

sample_flows = {
    "initial": [],
    "periodic": [],
    "random": []
}

# ---- Required for pickle deserialization ----
class Flow:
    pass

# =========================================================
# CHECKPOINT HANDLING
# =========================================================
def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, "rb") as f:
            print("[INFO] Resuming mapping from checkpoint")
            return pickle.load(f)
    return {
        "processed_flows": 0,
        "normal": 0,
        "attack": 0
    }

def save_checkpoint(state):
    with open(CHECKPOINT_FILE, "wb") as f:
        pickle.dump(state, f)
        f.flush()
        os.fsync(f.fileno())

# =========================================================
# LABEL ASSIGNMENT
# =========================================================
def assign_label_and_category(flow_key, start_time, end_time, csv_index):
    if flow_key not in csv_index:
        # return 0, "Normal"
        return None, None  # Changed this!
        

    for csv_start, csv_end, csv_label, attack_cat in csv_index[flow_key]:
        print(f"Comparing PCAP flow ({start_time:.2f} - {end_time:.2f}) "
              f"with CSV flow ({csv_start:.2f} - {csv_end:.2f})")
    #     tolerant_start = csv_start - TIME_TOLERANCE
    #     tolerant_end = csv_end + TIME_TOLERANCE
        
    #     if not (end_time < tolerant_start or start_time > tolerant_end):
    #         return int(csv_label), attack_cat

    # return 0, "Normal"
    return 1, "Attack"  # Changed this to label all CSV-matched flows as "Attack"
    return None, None  # Changed this!


# =========================================================
# MAIN MAPPING PIPELINE
# =========================================================
def map_flows_with_csv():
    print("[INFO] Loading CSV flow-label index")
    with open(CSV_INDEX_FILE, "rb") as f:
        csv_index = pickle.load(f)

    state = load_checkpoint()
    processed = state["processed_flows"]
    normal = state["normal"]
    attack = state["attack"]

    fin = open(FLOW_STREAM_FILE, "rb")
    fout = open(MAPPED_FLOW_FILE, "ab")

    print(f"[INFO] Skipping {processed} already-mapped flows")

    # Skip already processed flows
    for _ in range(processed):
        try:
            pickle.load(fin)
        except EOFError:
            break

    # ---------------- MAIN LOOP ----------------
    while True:
        try:
            flow_key, flow = pickle.load(fin)

            label, attack_cat = assign_label_and_category(
                flow_key,
                flow.start_time,
                flow.last_seen,
                csv_index
            )

            # --- ADD THIS BLOCK ---
            if label is None:
                continue  # Skip PCAP flows that aren't in the 5% CSV
            # ----------------------

            attack_cat_counts[attack_cat] += 1
       

            # =================================================
            # SAMPLE COLLECTION
            # =================================================

            # 1️⃣ Initial flows
            if len(sample_flows["initial"]) < MAX_INITIAL:
                sample_flows["initial"].append({
                    "flow_key": flow_key,
                    "label": label,
                    "attack_cat": attack_cat,
                    "start_time": flow.start_time,
                    "end_time": flow.last_seen,
                    "num_packets": len(flow.packets)
                })

            # 2️⃣ Periodic flows
            if processed % PERIODIC_EVERY == 0:
                sample_flows["periodic"].append({
                    "flow_key": flow_key,
                    "label": label,
                    "attack_cat": attack_cat,
                    "start_time": flow.start_time,
                    "end_time": flow.last_seen,
                    "num_packets": len(flow.packets)
                })

            # 3️⃣ Random (reservoir sampling)
            if len(sample_flows["random"]) < MAX_RANDOM:
                sample_flows["random"].append({
                    "flow_key": flow_key,
                    "label": label,
                    "attack_cat": attack_cat,
                    "start_time": flow.start_time,
                    "end_time": flow.last_seen,
                    "num_packets": len(flow.packets)
                })
            else:
                j = random.randint(0, processed)
                if j < MAX_RANDOM:
                    sample_flows["random"][j] = {
                        "flow_key": flow_key,
                        "label": label,
                        "attack_cat": attack_cat,
                        "start_time": flow.start_time,
                        "end_time": flow.last_seen,
                        "num_packets": len(flow.packets)
                    }

            # =================================================
            # WRITE FULL FLOW
            # =================================================
            pickle.dump((flow_key, flow, label, attack_cat), fout)

            if label == 1:
                attack += 1
            else:
                normal += 1

            processed += 1

            # =================================================
            # CHECKPOINT
            # =================================================
            if processed % SAVE_EVERY == 0:
                fout.flush()
                os.fsync(fout.fileno())
                save_checkpoint({
                    "processed_flows": processed,
                    "normal": normal,
                    "attack": attack
                })
                print(
                    f"[CHECKPOINT] "
                    f"Flows={processed:,} | "
                    f"Normal={normal:,} | "
                    f"Attack={attack:,}"
                )

        except EOFError:
            break

    # =================================================
    # FINALIZE
    # =================================================
    fout.flush()
    os.fsync(fout.fileno())
    fin.close()
    fout.close()

    stats = {
        "total_flows": processed,
        "normal_flows": normal,
        "attack_flows": attack,
        "attack_categories": dict(attack_cat_counts)
    }

    with open(STATS_FILE, "w") as f:
        json.dump(stats, f, indent=4)

    with open(SAMPLE_JSON_FILE, "w") as f:
        json.dump(sample_flows, f, indent=4)

    if os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)

    print(f"[INFO] Sample flow JSON written to {SAMPLE_JSON_FILE}")
    print("[DONE] Flow mapping completed")
    print(json.dumps(stats, indent=4))


# =========================================================
# RUN
# =========================================================
if __name__ == "__main__":
    map_flows_with_csv()
"""
===========================================================
CSV ↔ PCAP FLOW MAPPING (RESUMABLE, FEATURE-RICH)
ADAPTED FOR BOT-IOT TIME DRIFT (WITHOUT BI-DIRECTIONAL RE-SORT)
===========================================================
"""

import os
import pickle
import json
import sys
import random
from collections import defaultdict

# Global variable to store the discovered clock drift (~7426s)
CLOCK_OFFSET = None 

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

SAVE_EVERY = 10_000 
TIME_TOLERANCE = 10.0  # Seconds of slack after sync

# =========================================================
# SAMPLE FLOW JSON CONFIG
# =========================================================
SAMPLE_JSON_FILE = os.path.join(OUT_DIR, "sample_flows_v3.json")
MAX_INITIAL = 20
PERIODIC_EVERY = 5000
MAX_RANDOM = 20

sample_flows = {
    "initial": [],
    "periodic": [],
    "random": []
}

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
# LABEL ASSIGNMENT (MODIFIED FOR TIME DRIFT ONLY)
# =========================================================
def assign_label_and_category(flow_key, start_time, end_time, csv_index):
    global CLOCK_OFFSET

    # 1. Identity Check
    if flow_key not in csv_index:
        return 0, "Normal" 

    for csv_start, csv_end, csv_label, attack_cat in csv_index[flow_key]:
        c_start = float(csv_start)
        c_end = float(csv_end)

        # 2. Discovery: If drift is unknown, calculate it from the first identity match
        if CLOCK_OFFSET is None:
            diff = start_time - c_start
            # Target the 2-hour window (7000s to 8500s)
            if 7000 < abs(diff) < 8500:
                CLOCK_OFFSET = diff
                print(f"\n[SYNC] Clock drift detected and locked at: {CLOCK_OFFSET:.2f}s")
                print(f"[SYNC] Aligning PCAP Timeline to CSV Timeline...\n")

        # 3. Synchronized Matching
        if CLOCK_OFFSET is not None:
            synced_start = start_time - CLOCK_OFFSET
            
            # Use the tolerance window to confirm the match
            if (synced_start >= c_start - TIME_TOLERANCE): #and \ (synced_start <= c_end + TIME_TOLERANCE): abs(synced_start - c_start) <= TIME_TOLERANCE:#
                return int(csv_label), attack_cat

    return 0, "Normal"


# =========================================================
# MAIN MAPPING PIPELINE
# =========================================================
def map_flows_with_csv():
    print("[INFO] Loading CSV flow-label index...")
    with open(CSV_INDEX_FILE, "rb") as f:
        csv_index = pickle.load(f)

    state = load_checkpoint()
    processed = state["processed_flows"]
    normal = state["normal"]
    attack = state["attack"]
    
    attack_cat_counts = defaultdict(int)

    fin = open(FLOW_STREAM_FILE, "rb")
    fout = open(MAPPED_FLOW_FILE, "ab")

    print(f"[INFO] Skipping {processed} flows. Starting mapping...")

    # Skip logic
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

            if label is None:
                continue

            attack_cat_counts[attack_cat] += 1

            # SAMPLE COLLECTION
            flow_sample = {
                "flow_key": flow_key,
                "label": label,
                "attack_cat": attack_cat,
                "start_time": flow.start_time,
                "end_time": flow.last_seen,
                "num_packets": len(flow.packets)
            }

            if len(sample_flows["initial"]) < MAX_INITIAL:
                sample_flows["initial"].append(flow_sample)

            if processed % PERIODIC_EVERY == 0:
                sample_flows["periodic"].append(flow_sample)

            if len(sample_flows["random"]) < MAX_RANDOM:
                sample_flows["random"].append(flow_sample)
            else:
                j = random.randint(0, processed)
                if j < MAX_RANDOM:
                    sample_flows["random"][j] = flow_sample

            # WRITE FULL FLOW
            pickle.dump((flow_key, flow, label, attack_cat), fout)

            if label == 1:
                attack += 1
            else:
                normal += 1

            processed += 1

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
                    f"Mapped={processed:,} | "
                    f"Normal={normal:,} | "
                    f"Attack={attack:,}"
                )

        except EOFError:
            break

    # FINALIZE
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

if __name__ == "__main__":
    map_flows_with_csv()
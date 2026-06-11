import os
import pickle
import json
import sys
import random
import numpy as np  # Added for median calculation
from collections import defaultdict

# =========================================================
# PATH SETUP & CLASSES
# =========================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.append(PROJECT_ROOT)

class Flow:
    pass

# =========================================================
# CONFIG
# =========================================================
CSV_INDEX_FILE = os.path.join(PROJECT_ROOT, "1_only_csv_processing", "csv_processed", "flow_label_index.pkl")
FLOW_STREAM_FILE = os.path.join(PROJECT_ROOT, "2_only_pcaps_processing", "pcap_processed", "flows_stream_v3.pkl")

OUT_DIR = os.path.join(SCRIPT_DIR, "mapped_output")
os.makedirs(OUT_DIR, exist_ok=True)

MAPPED_FLOW_FILE = os.path.join(OUT_DIR, "mapped_flows_v3.pkl")
CHECKPOINT_FILE = os.path.join(OUT_DIR, "mapping_checkpoint_v3.pkl")
STATS_FILE = os.path.join(OUT_DIR, "mapping_stats_v3.json")
SAMPLE_JSON_FILE = os.path.join(OUT_DIR, "sample_flows_v3.json")

SAVE_EVERY = 10_000 
TIME_TOLERANCE = 10.0  # Seconds of "slack" allowed after syncing

# =========================================================
# HELPERS
# =========================================================
def get_bidirectional_key(key):
    """Forces (IP_A, IP_B) to always be sorted so direction doesn't matter."""
    (s_ip, s_port), (d_ip, d_port), proto = key
    a = (str(s_ip).strip(), int(s_port))
    b = (str(d_ip).strip(), int(d_port))
    p = int(proto)
    return (a, b, p) if a <= b else (b, a, p)

def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, "rb") as f:
            print("[INFO] Resuming mapping from checkpoint")
            return pickle.load(f)
    return {"processed_flows": 0, "normal": 0, "attack": 0}

def save_checkpoint(state):
    with open(CHECKPOINT_FILE, "wb") as f:
        pickle.dump(state, f)
        f.flush()
        os.fsync(f.fileno())

# =========================================================
# MAIN MAPPING PIPELINE
# =========================================================
def map_flows_with_csv():
    # 1. LOAD AND RE-INDEX CSV (FORCE BIDIRECTIONAL)
    print("[INFO] Loading and standardizing CSV index...")
    with open(CSV_INDEX_FILE, "rb") as f:
        raw_csv_index = pickle.load(f)
    
    csv_index = {}
    for k, v in raw_csv_index.items():
        clean_k = get_bidirectional_key(k)
        csv_index[clean_k] = v

    state = load_checkpoint()
    processed = state["processed_flows"]
    normal = state["normal"]
    attack = state["attack"]
    
    # Clock Sync Variables
    discovered_offset = None
    potential_offsets = []
    
    sample_flows = {"initial": [], "periodic": [], "random": []}
    attack_cat_counts = defaultdict(int)

    fin = open(FLOW_STREAM_FILE, "rb")
    fout = open(MAPPED_FLOW_FILE, "ab")

    print(f"[INFO] Skipping {processed} flows. Starting mapping...")

    # Skip logic
    for _ in range(processed):
        try:
            pickle.load(fin)
        except EOFError: break

    # ---------------- MAIN LOOP ----------------
    while True:
        try:
            raw_flow_key, flow = pickle.load(fin)
            flow_key = get_bidirectional_key(raw_flow_key)

            if flow_key not in csv_index:
                continue # Not in 5% subset

            p_start = flow.start_time
            matched_label = None
            matched_cat = None

            # 2. AUTO-SYNC LOGIC (Discover the 2-hour drift)
            if discovered_offset is None:
                for c_start, c_end, label, cat in csv_index[flow_key]:
                    # Check if this flow is within a 2.5 hour window of the CSV record
                    # (BoT-IoT drift is usually ~7400 seconds)
                    drift_gap = p_start - c_start
                    if 7000 < abs(drift_gap) < 9000:
                        potential_offsets.append(drift_gap)
                
                if len(potential_offsets) >= 5:
                    discovered_offset = np.median(potential_offsets)
                    print(f"\n[SUCCESS] Time Drift Detected: {discovered_offset:.2f}s")
                    print("[INFO] Applying offset to synchronize timelines...\n")
                else:
                    continue # Keep looking for sync points

            # 3. APPLY SYNC AND MATCH
            synced_p_start = p_start - discovered_offset
            for c_start, c_end, label, cat in csv_index[flow_key]:
                if abs(synced_p_start - c_start) < TIME_TOLERANCE:
                    matched_label = int(label)
                    matched_cat = cat
                    break

            if matched_label is None:
                continue

            # =================================================
            # SUCCESSFUL MATCH: STATS & SAMPLES
            # =================================================
            attack_cat_counts[matched_cat] += 1
            
            # (Sample collection logic)
            flow_data = {
                "flow_key": flow_key, "label": matched_label, "attack_cat": matched_cat,
                "start_time": p_start, "num_packets": len(flow.packets)
            }
            if len(sample_flows["initial"]) < 20: sample_flows["initial"].append(flow_data)
            if processed % 5000 == 0: sample_flows["periodic"].append(flow_data)

            pickle.dump((flow_key, flow, matched_label, matched_cat), fout)

            if matched_label == 1: attack += 1
            else: normal += 1
            processed += 1

            if processed % SAVE_EVERY == 0:
                fout.flush()
                os.fsync(fout.fileno())
                save_checkpoint({"processed_flows": processed, "normal": normal, "attack": attack})
                print(f"[CHECKPOINT] Mapped={processed:,} | Normal={normal} | Attack={attack}")

        except EOFError: break

    # FINALIZE
    fout.close()
    fin.close()
    with open(STATS_FILE, "w") as f:
        json.dump({"total": processed, "normal": normal, "attack": attack, "cats": dict(attack_cat_counts)}, f, indent=4)
    with open(SAMPLE_JSON_FILE, "w") as f:
        json.dump(sample_flows, f, indent=4)
    if os.path.exists(CHECKPOINT_FILE): os.remove(CHECKPOINT_FILE)
    print("[DONE] Flow mapping completed.")

if __name__ == "__main__":
    map_flows_with_csv()
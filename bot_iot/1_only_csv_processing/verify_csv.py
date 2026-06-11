import os
import pickle
from collections import Counter

FLOW_INDEX_FILE = os.path.join("csv_processed", "flow_label_index.pkl")
ATTACK_WINDOWS_FILE = os.path.join("csv_processed", "attack_windows.pkl")

def verify_csv_output():
    if not os.path.exists(FLOW_INDEX_FILE):
        print(f"File not found: {FLOW_INDEX_FILE}")
        return

    print("--- Loading CSV Processed Data ---")
    with open(FLOW_INDEX_FILE, "rb") as f:
        flow_index = pickle.load(f)
        
    with open(ATTACK_WINDOWS_FILE, "rb") as f:
        attack_windows = pickle.load(f)

    print(f"Total Unique Flows Mapped : {len(flow_index):,}")
    print(f"Total Attack Windows      : {len(attack_windows):,}")
    
    # Let's count the distribution of the attack categories
    category_counts = Counter()
    label_counts = Counter()
    
    print("\n--- Scanning first 5 flows ---")
    for i, (flow_key, flow_records) in enumerate(flow_index.items()):
        # Just print the first 5 to inspect visually
        if i < 5:
            print(f"\n[Flow {i+1}] Key: {flow_key}")
            for record in flow_records:
                stime, ltime, label, attack_cat = record
                print(f"  -> Start: {stime:.2f} | End: {ltime:.2f} | Label: {label} | Category: {attack_cat}")
        
        # Tally up everything for the summary
        for record in flow_records:
            label_counts[record[2]] += 1
            category_counts[record[3]] += 1

    print("\n==========================================")
    print("        DATASET LABEL DISTRIBUTION")
    print("==========================================")
    print(f"Normal Records (Label 0) : {label_counts.get(0, 0):,}")
    print(f"Attack Records (Label 1) : {label_counts.get(1, 0):,}")
    
    print("\n--- Attack Categories Found ---")
    for cat, count in category_counts.most_common():
        if cat != "Normal":
            print(f"  {cat:<20}: {count:,}")

if __name__ == "__main__":
    verify_csv_output()
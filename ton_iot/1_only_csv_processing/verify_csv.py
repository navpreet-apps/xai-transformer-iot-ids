import os
import pickle
from collections import Counter

# =====================================================
# FILE PATHS
# =====================================================
FLOW_INDEX_FILE = os.path.join("csv_processed", "flow_label_index.pkl")
ATTACK_WINDOWS_FILE = os.path.join("csv_processed", "attack_windows.pkl")


# =====================================================
def verify_csv_output():

    if not os.path.exists(FLOW_INDEX_FILE):
        print(f"[ERROR] File not found: {FLOW_INDEX_FILE}")
        return

    print("\n--- Loading CSV Processed Data ---")

    with open(FLOW_INDEX_FILE, "rb") as f:
        flow_index = pickle.load(f)

    if os.path.exists(ATTACK_WINDOWS_FILE):
        with open(ATTACK_WINDOWS_FILE, "rb") as f:
            attack_windows = pickle.load(f)
    else:
        attack_windows = set()

    print(f"Total Unique Flows Mapped : {len(flow_index):,}")
    print(f"Total Attack Windows      : {len(attack_windows):,}")

    category_counts = Counter()
    label_counts = Counter()

    print("\n--- Scanning first 5 flows ---")

    for i, (flow_key, flow_records) in enumerate(flow_index.items()):

        if i < 5:
            print(f"\n[Flow {i+1}] Key: {flow_key}")

            for record in flow_records:
                stime, ltime, label, attack_cat = record

                print(
                    f"  -> Start: {stime:.2f} | "
                    f"End: {ltime:.2f} | "
                    f"Label: {label} | "
                    f"Category: {attack_cat}"
                )

        for record in flow_records:
            label_counts[record[2]] += 1
            category_counts[record[3]] += 1

    print("\n==========================================")
    print("        TON-IoT DATASET DISTRIBUTION")
    print("==========================================")

    print(f"Normal Records (Label 0) : {label_counts.get(0, 0):,}")
    print(f"Attack Records (Label 1) : {label_counts.get(1, 0):,}")

    total = label_counts.get(0, 0) + label_counts.get(1, 0)

    if total > 0:
        print("\nAttack Ratio:")
        print(f"  {(label_counts.get(1,0)/total)*100:.2f}% attacks")

    print("\n--- Attack Categories Found ---")

    for cat, count in category_counts.most_common():

        if cat != "Normal":
            print(f"  {cat:<20} : {count:,}")

    print("\n--- Top 10 Categories ---")

    for cat, count in category_counts.most_common(10):
        print(f"  {cat:<20} : {count:,}")


# =====================================================
if __name__ == "__main__":
    verify_csv_output()
import os
import pickle

class Flow:
    pass

PKL_FILE = os.path.join("pcap_processed", "flows_stream_v3.pkl")

def count_flows_and_packets():
    if not os.path.exists(PKL_FILE):
        print(f"File not found: {PKL_FILE}")
        return

    total_flows = 0
    total_packets = 0
    flows_with_payload = 0

    with open(PKL_FILE, "rb") as f:
        while True:
            try:
                flow_key, flow_obj = pickle.load(f)

                total_flows += 1
                num_packets = len(flow_obj.packets)
                total_packets += num_packets

                # Check if this flow contains application payload
                for packet in flow_obj.packets:
                    if packet[-4] > 0:  # payload length
                        flows_with_payload += 1
                        break

            except EOFError:
                break

    print("\n=== FILE STATISTICS ===")
    print(f"Total Flows          : {total_flows}")
    print(f"Total Packets        : {total_packets}")
    print(f"Flows with Payload   : {flows_with_payload}")

    if total_flows > 0:
        print(f"Average Packets/Flow : {total_packets / total_flows:.2f}")

if __name__ == "__main__":
    count_flows_and_packets()
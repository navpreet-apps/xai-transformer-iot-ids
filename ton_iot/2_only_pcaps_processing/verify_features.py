import os
import pickle

class Flow:
    pass

PKL_FILE = os.path.join("pcap_processed", "flows_stream_v3.pkl")

def verify_output():
    if not os.path.exists(PKL_FILE):
        print(f"File not found: {PKL_FILE}")
        return

    with open(PKL_FILE, "rb") as f:
        print("--- Hunting for Application Layer Data ---")
        flows_checked = 0
        
        while flows_checked < 10:  # Check up to 10 flows
            try:
                flow_key, flow_obj = pickle.load(f)
                
                # Scan through all packets in this flow to find a payload
                for pkt_idx, packet in enumerate(flow_obj.packets):
                    app_payload_len = packet[-4] # Payload length feature
                    
                    if app_payload_len > 0:
                        print(f"\n[Flow {flows_checked+1}] Key: {flow_key}")
                        print(f"Found Application Data at Packet #{pkt_idx + 1}!")
                        
                        app_proto_id    = packet[-5]
                        http_method     = packet[-3]
                        dns_query_type  = packet[-2]
                        payload_bytes   = packet[-1]
                        
                        print("--- Application Layer Features ---")
                        print(f"  Protocol ID    : {app_proto_id} (0=None, 1=HTTP, 2=DNS, 3=MQTT, 4=Other)")
                        print(f"  Payload Length : {app_payload_len} bytes")
                        print(f"  HTTP Method    : {http_method} (0=None, 1=GET, 2=POST, 3=Other)")
                        print(f"  DNS Query Type : {dns_query_type}")
                        print(f"  Raw Payload    : {payload_bytes}")
                        
                        break # Stop scanning this flow once we find the payload
                
                flows_checked += 1
                
            except EOFError:
                break

if __name__ == "__main__":
    verify_output()
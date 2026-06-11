"""
PCAP files
   |
   v
[1] Read packets sequentially
   |
   v
[2] Group packets into bidirectional flows (5-tuple)
   |
   v
[3] Maintain packet order per flow
   |
   v
[4] Timeout-based flow closing
   |
   v
flows_stream_v3.pkl   (unlabeled, packet-sequence flows)


===========================================================
PCAP PROCESSING (RESUMABLE, STREAMING, CSV-INDEPENDENT)
FEATURE-RICH FLOW EXTRACTION (NOW WITH APP LAYER)
===========================================================
"""
import os
import pickle
from scapy.all import PcapReader, IP, TCP, UDP, Raw
from scapy.layers.dns import DNS, DNSQR
from scapy.layers.http import HTTPRequest, HTTPResponse
import tempfile


# =========================================================
# CONFIG
# =========================================================
PCAP_DIR = "pcaps"
OUT_DIR = "pcap_processed_old"
os.makedirs(OUT_DIR, exist_ok=True)

FLOW_OUT_FILE = os.path.join(OUT_DIR, "flows_stream_v3.pkl")
CHECKPOINT_FILE = os.path.join(OUT_DIR, "pcap_checkpoint_v3.pkl")

FLOW_TIMEOUT = 60            # seconds
CHECKPOINT_EVERY = 50_000    # packets
PAYLOAD_BYTES = 6

# =========================================================
# FLOW KEY (BIDIRECTIONAL)
# =========================================================
def get_flow_key(pkt):
    ip = pkt[IP]
    proto = ip.proto

    if TCP in pkt:
        sport, dport = pkt[TCP].sport, pkt[TCP].dport
    elif UDP in pkt:
        sport, dport = pkt[UDP].sport, pkt[UDP].dport
    else:
        return None

    a = (ip.src, sport)
    b = (ip.dst, dport)
    return (a, b, proto) if a <= b else (b, a, proto)

# =========================================================
# FLOW OBJECT
# =========================================================
class Flow:
    def __init__(self, start_time):
        self.start_time = start_time
        self.last_seen = start_time
        self.last_pkt_time = start_time
        self.packets = []

    def add_packet(self, pkt, direction):
        ts = float(pkt.time)
        inter_arrival = ts - self.last_pkt_time
        self.last_pkt_time = ts
        self.last_seen = ts

        ip = pkt[IP]

        # ---------- Size & Network ----------
        packet_length = len(pkt)
        ip_total_length = int(ip.len)
        ip_proto = int(ip.proto)
        ip_ttl = int(ip.ttl)
        ip_flags = int(ip.flags)
        ip_frag_offset = int(ip.frag)

        # ---------- Transport ----------
        src_port = dst_port = tcp_flags = tcp_window = tcp_seq = tcp_ack = udp_length = 0
        is_syn = is_ack = is_fin = is_rst = 0

        if TCP in pkt:
            tcp = pkt[TCP]
            src_port = int(tcp.sport)
            dst_port = int(tcp.dport)
            tcp_flags = int(tcp.flags)
            tcp_window = int(tcp.window)
            tcp_seq = int(tcp.seq)
            tcp_ack = int(tcp.ack)

            is_syn = int(tcp_flags & 0x02 != 0)
            is_ack = int(tcp_flags & 0x10 != 0)
            is_fin = int(tcp_flags & 0x01 != 0)
            is_rst = int(tcp_flags & 0x04 != 0)

        elif UDP in pkt:
            udp = pkt[UDP]
            src_port = int(udp.sport)
            dst_port = int(udp.dport)
            udp_length = int(udp.len)

        # --- CHANGE 2: Application Layer Extraction ---
        app_proto_id = 0      # 0=None, 1=HTTP, 2=DNS, 3=MQTT (IoT), 4=Other Payload
        app_payload_len = 0   # Size of the actual message
        http_method = 0       # 0=None, 1=GET, 2=POST, 3=Other
        dns_query_type = 0    # e.g., 1 for A, 28 for AAAA

        if Raw in pkt:
            app_payload_len = len(pkt[Raw].load)
            # Heuristic check for MQTT (IoT standard protocol runs on port 1883 or 8883)
            if src_port in [1883, 8883] or dst_port in [1883, 8883]:
                app_proto_id = 3
            else:
                app_proto_id = 4 # Generic data payload

        if pkt.haslayer(HTTPRequest):
            app_proto_id = 1
            method = pkt[HTTPRequest].Method
            if method:
                method_str = method.decode('utf-8', 'ignore')
                if method_str == "GET": http_method = 1
                elif method_str == "POST": http_method = 2
                else: http_method = 3
                
        elif pkt.haslayer(DNS) and pkt.haslayer(DNSQR):
            app_proto_id = 2
            dns_query_type = int(pkt[DNSQR].qtype)
        # ----------------------------------------------

        # ---------- Payload prefix ----------
        payload = [0] * PAYLOAD_BYTES
        if Raw in pkt:
            raw = bytes(pkt[Raw].load[:PAYLOAD_BYTES])
            for i, b in enumerate(raw):
                payload[i] = b

        # ---------- Store packet ----------
        # --- CHANGE 3: Added App Layer features to the packet tuple ---
        self.packets.append((
            ts,
            inter_arrival,
            direction,
            packet_length,
            ip_total_length,
            ip_proto,
            ip_ttl,
            ip_flags,
            ip_frag_offset,
            src_port,
            dst_port,
            tcp_flags,
            tcp_window,
            tcp_seq,
            tcp_ack,
            udp_length,
            is_syn,
            is_ack,
            is_fin,
            is_rst,
            # Newly added application layer features:
            app_proto_id,       
            app_payload_len,    
            http_method,        
            dns_query_type,     
            # Original payload bytes
            payload
        ))

# =========================================================
# CHECKPOINT HANDLING & MAIN PCAP PROCESSING 
# (The rest of your code remains exactly the same below here)
# =========================================================


# =====================================================
# ATOMIC SAVE FUNCTION
# =====================================================
def atomic_save_pickle(data, filepath):
    """
    Saves data safely using a temporary file and rename.
    Prevents corruption if script stops during write.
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


def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, "rb") as f:
            print("[INFO] Resuming PCAP processing from checkpoint")
            return pickle.load(f)
    return {
        "pcap_idx": 0,
        "packet_idx": 0,
        "processed_packets": 0,
        "active_flows": {}
    }

def save_checkpoint(state):
    atomic_save_pickle(state, CHECKPOINT_FILE)

def process_pcaps_resumable():
    pcaps = sorted([
        os.path.join(PCAP_DIR, f)
        for f in os.listdir(PCAP_DIR)
        if f.endswith(".pcap")
    ])

    state = load_checkpoint()
    active_flows = state["active_flows"]
    processed_packets = state["processed_packets"]

    fout = open(FLOW_OUT_FILE, "ab")

    for pcap_i in range(state["pcap_idx"], len(pcaps)):
        pcap_path = pcaps[pcap_i]
        print(f"[PCAP] Processing {pcap_path} ({pcap_i+1}/{len(pcaps)})")

        with PcapReader(pcap_path) as reader:
            for pkt_i, pkt in enumerate(reader):
                if pcap_i == state["pcap_idx"] and pkt_i < state["packet_idx"]:
                    continue

                if IP not in pkt:
                    continue

                key = get_flow_key(pkt)
                if key is None:
                    continue

                ip = pkt[IP]
                if TCP in pkt:
                    src = (ip.src, pkt[TCP].sport)
                elif UDP in pkt:
                    src = (ip.src, pkt[UDP].sport)
                else:
                    continue

                direction = 0 if src == key[0] else 1

                if key not in active_flows:
                    active_flows[key] = Flow(float(pkt.time))

                active_flows[key].add_packet(pkt, direction)

                # ---------- Flow timeout ----------
                expired = []
                for k, f in active_flows.items():
                    if pkt.time - f.last_seen > FLOW_TIMEOUT:
                        pickle.dump((k, f), fout)
                        expired.append(k)

                for k in expired:
                    del active_flows[k]

                processed_packets += 1

                # ---------- Checkpoint ----------
                if processed_packets % CHECKPOINT_EVERY == 0:
                    try:
                        fout.flush()
                        os.fsync(fout.fileno())
                    except OSError:
                        pass

                    save_checkpoint({
                        "pcap_idx": pcap_i,
                        "packet_idx": pkt_i,
                        "processed_packets": processed_packets,
                        "active_flows": active_flows
                    })

                    print(f"[CHECKPOINT] Packets processed: {processed_packets:,}")

        state["packet_idx"] = 0
        print(f"[PCAP DONE] {pcap_path}")

    # ---------- Flush remaining flows ----------
    for k, f in active_flows.items():
        pickle.dump((k, f), fout)

    try:
        fout.flush()
        os.fsync(fout.fileno())
    finally:
        fout.close()

    if os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)

    print("[DONE] PCAP feature-rich processing completed")

if __name__ == "__main__":
    process_pcaps_resumable()
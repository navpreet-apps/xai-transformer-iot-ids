import os
import pickle
import heapq
from scapy.all import PcapReader, IP, TCP, UDP, Raw
from scapy.layers.dns import DNS, DNSQR
from scapy.layers.http import HTTPRequest
import tempfile

# =========================================================
# CONFIG
# =========================================================
PCAP_DIR = "pcaps"
OUT_DIR = "pcap_processed"
os.makedirs(OUT_DIR, exist_ok=True)

FLOW_OUT_FILE = os.path.join(OUT_DIR, "flows_stream_v3.pkl")
CHECKPOINT_FILE = os.path.join(OUT_DIR, "pcap_checkpoint_v3.pkl")

FLOW_TIMEOUT = 60
CHECKPOINT_EVERY = 300_000
PAYLOAD_BYTES = 6
MAX_PACKETS_PER_FLOW = 80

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
        ts = pkt.time
        inter_arrival = ts - self.last_pkt_time
        self.last_pkt_time = ts
        self.last_seen = ts

        ip = pkt[IP]

        packet_length = len(pkt)
        ip_total_length = ip.len
        ip_proto = ip.proto
        ip_ttl = ip.ttl
        ip_flags = ip.flags
        ip_frag_offset = ip.frag

        src_port = dst_port = tcp_flags = tcp_window = tcp_seq = tcp_ack = udp_length = 0
        is_syn = is_ack = is_fin = is_rst = 0

        if TCP in pkt:
            tcp = pkt[TCP]
            src_port = tcp.sport
            dst_port = tcp.dport
            tcp_flags = tcp.flags
            tcp_window = tcp.window
            tcp_seq = tcp.seq
            tcp_ack = tcp.ack

            is_syn = 1 if tcp_flags & 0x02 else 0
            is_ack = 1 if tcp_flags & 0x10 else 0
            is_fin = 1 if tcp_flags & 0x01 else 0
            is_rst = 1 if tcp_flags & 0x04 else 0

        elif UDP in pkt:
            udp = pkt[UDP]
            src_port = udp.sport
            dst_port = udp.dport
            udp_length = udp.len

        # --- Application Layer ---
        app_proto_id = 0
        app_payload_len = 0
        http_method = 0
        dns_query_type = 0

        if Raw in pkt:
            raw = pkt[Raw].load
            app_payload_len = len(raw)
            if src_port in (1883, 8883) or dst_port in (1883, 8883):
                app_proto_id = 3
            else:
                app_proto_id = 4

        if src_port == 80 or dst_port == 80:
            if pkt.haslayer(HTTPRequest):
                app_proto_id = 1
                method = pkt[HTTPRequest].Method
                if method:
                    m = method.decode("utf-8", "ignore")
                    if m == "GET":
                        http_method = 1
                    elif m == "POST":
                        http_method = 2
                    else:
                        http_method = 3

        if src_port == 53 or dst_port == 53:
            if pkt.haslayer(DNS) and pkt.haslayer(DNSQR):
                app_proto_id = 2
                dns_query_type = pkt[DNSQR].qtype

        # --- Store only up to 80 packets ---
        if len(self.packets) < MAX_PACKETS_PER_FLOW:
            payload = [0] * PAYLOAD_BYTES
            if Raw in pkt:
                raw = pkt[Raw].load
                for i in range(min(len(raw), PAYLOAD_BYTES)):
                    payload[i] = raw[i]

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
                app_proto_id,
                app_payload_len,
                http_method,
                dns_query_type,
                payload
            ))

# =========================================================
# ATOMIC SAVE
# =========================================================
def atomic_save_pickle(data, filepath):
    dir_name = os.path.dirname(filepath)
    fd, temp_path = tempfile.mkstemp(dir=dir_name, suffix=".tmp")
    with os.fdopen(fd, "wb") as f:
        pickle.dump(data, f)
    os.replace(temp_path, filepath)

# =========================================================
# CHECKPOINT
# =========================================================
def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, "rb") as f:
            print("[INFO] Resuming PCAP processing from checkpoint")
            state = pickle.load(f)

        # --------- Backward compatibility fix ----------
        if "timeout_heap" not in state:
            print("[INFO] Old checkpoint detected. Rebuilding timeout heap...")
            timeout_heap = []
            for k, flow in state["active_flows"].items():
                heapq.heappush(timeout_heap, (flow.last_seen, k))
            state["timeout_heap"] = timeout_heap
        # ------------------------------------------------

        return state

    return {
        "pcap_idx": 0,
        "packet_idx": 0,
        "processed_packets": 0,
        "active_flows": {},
        "timeout_heap": []
    }

def save_checkpoint(state):
    atomic_save_pickle(state, CHECKPOINT_FILE)

# =========================================================
# MAIN PROCESSING
# =========================================================
def process_pcaps_resumable():
    pcaps = sorted([
        os.path.join(PCAP_DIR, f)
        for f in os.listdir(PCAP_DIR)
        if f.endswith(".pcap")
    ])

    state = load_checkpoint()
    active_flows = state["active_flows"]
    timeout_heap = state["timeout_heap"]
    processed_packets = state["processed_packets"]

    fout = open(FLOW_OUT_FILE, "ab")

    for pcap_i in range(state["pcap_idx"], len(pcaps)):
        pcap_path = pcaps[pcap_i]
        print(f"[PCAP] {pcap_path}")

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
                else:
                    src = (ip.src, pkt[UDP].sport)

                direction = 0 if src == key[0] else 1

                if key not in active_flows:
                    active_flows[key] = Flow(pkt.time)

                flow = active_flows[key]
                flow.add_packet(pkt, direction)

                heapq.heappush(timeout_heap, (flow.last_seen, key))

                # --------- Expire flows efficiently ---------
                current_time = pkt.time
                while timeout_heap:
                    last_seen, k = timeout_heap[0]
                    if current_time - last_seen <= FLOW_TIMEOUT:
                        break
                    heapq.heappop(timeout_heap)
                    if k in active_flows and active_flows[k].last_seen == last_seen:
                        pickle.dump((k, active_flows[k]), fout)
                        del active_flows[k]

                processed_packets += 1

                if processed_packets % CHECKPOINT_EVERY == 0:
                    save_checkpoint({
                        "pcap_idx": pcap_i,
                        "packet_idx": pkt_i,
                        "processed_packets": processed_packets,
                        "active_flows": active_flows,
                        "timeout_heap": timeout_heap
                    })
                    print(f"[CHECKPOINT] {processed_packets:,}")

        state["packet_idx"] = 0

    for k, f in active_flows.items():
        pickle.dump((k, f), fout)

    fout.close()

    if os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)

    print("[DONE] Processing completed")

if __name__ == "__main__":
    process_pcaps_resumable()
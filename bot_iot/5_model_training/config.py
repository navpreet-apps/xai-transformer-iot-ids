import torch

SEQ_LEN    = 64          # was 32 — more packets = richer temporal context
FEATURE_DIM = 26
BATCH_SIZE = 128         # was 64 — larger batch for stable gradients with sampler
EPOCHS     = 50          # was 15 — early stopping handles actual termination
LR         = 1e-4
DEVICE     = "cuda" if torch.cuda.is_available() else "cpu"
EPS        = 0.01
SEED       = 42

CHECKPOINT_DIR = "experiments/checkpoints"
REGISTRY_FILE  = "experiments/registry.json"
RESULT_DIR     = "results"

MIN_DELTA = 1e-4         # new — minimum improvement for early stopping
LR_T0     = 10          # new — cosine warm-restart period in epochs

FEATURE_INDEX = {
    # "timestamp":      0,   # Packet arrival time
    "iat":            1,   # Inter-arrival time
    "direction":      2,   # 0: Forward, 1: Backward
    "pkt_len":        3,   # Total frame length
    "ip_len":         4,   # IP header + payload
    "ip_proto":       5,   # Protocol number (TCP/UDP/ICMP)
    "ip_ttl":         6,   # Time to live
    "ip_flags":       7,   # Fragmentation flags
    "ip_frag":        8,   # Fragment offset
    "src_port":       9,   # Source Port
    "dst_port":       10,  # Destination Port
    "tcp_flags":      11,  # TCP control flags
    # "tcp_window":     12,  # TCP window size
    # "tcp_seq":        13,  # Sequence number
    # "tcp_ack":        14,  # Acknowledgment number
    "udp_len":        15,  # UDP length field
    "payload_len":    16,  # Application payload length
    "is_http":        17,  # Binary: 1 if HTTP
    "is_dns":         18,  # Binary: 1 if DNS
    "http_method":    19,  # Numeric mapping (GET, POST, etc.)
    "dns_query_type": 20,  # Numeric mapping (A, PTR, etc.)
    "dns_ans_count":  21,  # Number of DNS answers
    "entropy":        22,  # Shannon entropy of payload
    "tcp_opt_len":    23,  # TCP options length
    "tcp_urg_ptr":    24   # TCP urgent pointer
}

FEATURE_SUBSET = list(FEATURE_INDEX.keys())

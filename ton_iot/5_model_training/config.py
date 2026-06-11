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
    # "timestamp":        0,   # Packet arrival time
    # "iat":              1,   # Inter-arrival time
    # "direction":        2,   # 0 = forward, 1 = backward

    # "pkt_len":          3,   # Total packet/frame length
    # "ip_len":           4,   # IP total length
    # "ip_proto":         5,   # Protocol (6=TCP,17=UDP,etc.)
    # "ip_ttl":           6,   # Time to live
    "ip_flags":         7,   # Fragmentation flags
    # "ip_frag_offset":   8,   # Fragment offset

    "src_port":         9,   # Source port
    # "dst_port":         10,  # Destination port

    # "tcp_flags":        11,  # TCP flags bitmask
    # "tcp_window":       12,  # TCP window size
    # "tcp_seq":          13,  # TCP sequence number
    # "tcp_ack":          14,  # TCP acknowledgment number

    # "udp_len":          15,  # UDP length field

    # "is_syn":           16,  # SYN flag
    # "is_ack":           17,  # ACK flag
    # "is_fin":           18,  # FIN flag
    "is_rst":           19,  # RST flag

    "app_proto_id":     20,  # Application protocol ID (custom mapping)

    # "payload_len":      21,  # Application payload length

    # "http_method":      22,  # HTTP method numeric mapping
    # "dns_query_type":   23,  # DNS query type numeric mapping

    # "payload":          24   # Raw payload bytes
}

FEATURE_SUBSET = list(FEATURE_INDEX.keys())

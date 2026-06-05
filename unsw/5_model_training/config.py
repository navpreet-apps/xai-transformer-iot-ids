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
    "timestamp":             0,
    "iat":                   1,
    "direction":             2,
    "pkt_len":               3,
    "ip_len":                4,
    "ip_proto":              5,
    "ip_ttl":                6,
    "ip_flags":              7,
    "ip_frag":               8,
    "src_port":              9,
    "dst_port":              10,
    "tcp_flags":             11,
    "tcp_window":            12,
    "tcp_seq":               13,
    "tcp_ack":               14,
    "udp_len":               15,
    "is_syn":                16,
    "is_ack":                17,
    "is_fin":                18,
    "is_rst":                19,
    "noise_gauss":           20,
    "noise_uniform":         21,
    # LINE 42 CHANGED: "noise_shuffle_pkt_len" → "noise_gauss_2"
    #
    # WHY: noise_shuffle_pkt_len samples from cached_pkt_lens — the
    # actual packet length distribution of your training set.  Because
    # attack flows and normal flows have different pkt_len distributions,
    # a random sample from cached_pkt_lens carries the MARGINAL
    # DISTRIBUTION of pkt_len, which IS informative about class label.
    # This is why IG consistently ranked it #1 (0.84 importance) even
    # after per-sample generation — it was never truly uninformative.
    #
    # noise_gauss_2 is a second independent N(0,1) draw — no connection
    # to any real feature in your dataset.  It is guaranteed to be
    # uninformative, giving IG a reliable noise floor for pruning.
    "noise_gauss_2": 22,
}

FEATURE_SUBSET = list(FEATURE_INDEX.keys())

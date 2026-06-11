import pickle
import torch
import numpy as np

from config import FEATURE_INDEX, FEATURE_SUBSET

NOISE_NAMES = {"noise_gauss", "noise_uniform", "noise_gauss_2"}

class Flow:
    pass


def fit_scaler(train_dataset, n_samples=4096, seed=42):
    """
    Fits a RobustScaler on REAL (non-noise) features from training flows only.
    Must be called on a dataset with scaler=None (raw values).
    Pass the returned scaler to val/test FlowTensorDataset instances.
    """
    from sklearn.preprocessing import RobustScaler

    rng = np.random.default_rng(seed)
    indices = rng.choice(len(train_dataset),
                         size=min(n_samples, len(train_dataset)),
                         replace=False)

    # Identify REAL feature column indices — must match exactly what
    # __getitem__ passes to scaler.transform() later.
    feature_subset = train_dataset.feature_subset
    real_feat_cols = [
        j for j, f in enumerate(feature_subset)
        if f not in NOISE_NAMES
    ]

    rows = []
    for idx in indices:
        x, mask, _ = train_dataset[int(idx)]
        real_mask = mask.numpy().astype(bool)
        if real_mask.any():
            rows.append(x.numpy()[np.ix_(real_mask, real_feat_cols)])

    X = np.vstack(rows)
    scaler = RobustScaler()
    scaler.fit(X)
    return scaler


class FlowTensorDataset(torch.utils.data.Dataset):

    def __init__(self, pkl_file, seq_len, feature_dim,
                 feature_subset=FEATURE_SUBSET, scaler=None):
        self.pkl_file       = pkl_file
        self.file           = open(self.pkl_file, "rb")
        self.feature_subset = feature_subset
        self.seq_len        = seq_len
        self.feature_dim    = feature_dim
        self.scaler         = scaler
        self.offsets        = []
        self._index()
        self.cached_pkt_lens = np.array(self._collect_pkt_lens())

        # ── REMOVED from __init__ (were here before, caused noise leak) ──
        # self.noise_gauss  = np.random.normal(0, 1, size=(self.seq_len,))
        # self.noise_uniform = np.random.rand(self.seq_len)
        # self.rand_idx = np.random.randint(0, len(self.cached_pkt_lens), ...)
        #
        # BUG: generating noise arrays ONCE at dataset construction and
        # reusing them for every sample meant every sample at position i
        # got the SAME noise value. If attack flows are systematically
        # longer than normal flows, later positions correlate with labels,
        # making noise_shuffle_pkt_len accidentally informative.
        # FIX: noise is now generated fresh per packet in __getitem__.

    def _collect_pkt_lens(self):
        pkt_lens = []
        self.file.seek(0)
        while True:
            try:
                _, flow, _ = pickle.load(self.file)
                for pkt in flow.packets:
                    pkt_lens.append(pkt[FEATURE_INDEX["pkt_len"]])
            except EOFError:
                break
        return pkt_lens

    def _index(self):
        self.offsets = []
        self.file.seek(0)
        while True:
            try:
                pos = self.file.tell()
                pickle.load(self.file)
                self.offsets.append(pos)
            except EOFError:
                break
            except Exception:
                break

    def __len__(self):
        return len(self.offsets)

    def __getitem__(self, idx):
        self.file.seek(self.offsets[idx])
        try:
            _, flow, label = pickle.load(self.file)
        except EOFError:
            raise IndexError("Invalid pickle offset encountered")

        F    = len(self.feature_subset)
        x    = np.zeros((self.seq_len, F), dtype=np.float32)
        mask = np.zeros(self.seq_len,      dtype=np.float32)

        for i, pkt in enumerate(flow.packets[:self.seq_len]):
            row = []
            for f in self.feature_subset:
                if f in FEATURE_INDEX and f not in NOISE_NAMES:

                    val = pkt[FEATURE_INDEX[f]]

                    # Flatten arrays
                    if isinstance(val, (list, tuple, np.ndarray)):
                        val = val[0]

                    # Convert Scapy flag objects
                    if type(val).__name__ == "FlagValue":
                        val = int(val)

                    # Convert payload bytes
                    elif isinstance(val, (bytes, bytearray)):
                        val = len(val)

                    # Default numeric conversion
                    try:
                        row.append(float(val))
                    except:
                        row.append(0.0)

                elif f == "noise_gauss":
                    # CHANGED: fresh N(0,1) per packet per sample
                    # OLD: self.noise_gauss[i] — same value for every sample
                    row.append(np.random.normal(0.0, 1.0))

                elif f == "noise_uniform":
                    # CHANGED: fresh U(0,1) per packet per sample
                    row.append(np.random.uniform(0.0, 1.0))

                elif f == "noise_gauss_2":
                    row.append(np.random.normal(0.0, 1.0))

                else:
                    raise ValueError(f"Unknown feature: {f}")

            x[i]    = row
            mask[i] = 1.0

        # Apply RobustScaler to real feature columns only (not noise)
        if self.scaler is not None:
            real_mask_bool = mask.astype(bool)
            if real_mask_bool.any():
                real_feat_cols = [
                    j for j, f in enumerate(self.feature_subset)
                    if f not in NOISE_NAMES
                ]
                if real_feat_cols:
                    x[np.ix_(real_mask_bool, real_feat_cols)] = \
                        self.scaler.transform(
                            x[np.ix_(real_mask_bool, real_feat_cols)]
                        )

        return (
            torch.tensor(x,     dtype=torch.float32),
            torch.tensor(mask,  dtype=torch.float32),
            torch.tensor(label, dtype=torch.long),
        )

    def __del__(self):
        if hasattr(self, "file"):
            self.file.close()

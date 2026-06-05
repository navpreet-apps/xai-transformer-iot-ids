import math
import torch
import torch.nn as nn
from _3_models.base import BaseModel


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class FlowTransformer(BaseModel):
    def __init__(self, input_dim: int, d_model: int = 128, dropout: float = 0.1):
        super().__init__()

        self.proj       = nn.Linear(input_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.pos_enc    = PositionalEncoding(d_model, dropout=dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            norm_first=True,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=4)

        self.cls = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 2),
        )

        # Xavier weight initialisation — prevents model collapsing into
        # a one-sided predictor in the very first training step.
        # Without this, random weights can produce high-confidence outputs
        # for one class from the start, and FocalLoss then reinforces this.
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = self.input_norm(x)
        x = self.pos_enc(x)
        x = self.encoder(x, src_key_padding_mask=(mask == 0))

        mask_3d = mask.unsqueeze(-1)
        pooled  = (x * mask_3d).sum(dim=1) / mask_3d.sum(dim=1).clamp(min=1e-9)

        return self.cls(pooled)

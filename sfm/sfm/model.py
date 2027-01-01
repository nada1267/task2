"""Model architecture: hybrid 1D Conv-Transformer encoder, masked autoencoder, gas heads."""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from .config import Config


def sinusoid_table(pos: torch.Tensor, d: int) -> torch.Tensor:
    """Sinusoidal encoding evaluated at (possibly non-integer) positions ``pos`` of shape (L,)."""
    i = torch.arange(0, d, 2, device=pos.device, dtype=torch.float32)
    freq = torch.exp(-math.log(10000.0) * i / d)
    ang = pos[:, None] * freq[None, :]
    pe = torch.zeros(len(pos), d, device=pos.device)
    pe[:, 0::2] = torch.sin(ang)
    pe[:, 1::2] = torch.cos(ang)
    return pe


class SpectralEncoder(nn.Module):
    """One token per spectral channel. Input streams: [absorbance, valid flag, masked flag]."""

    def __init__(self, pos: torch.Tensor, cfg: Config):
        super().__init__()
        d = cfg.d_model
        self.d = d
        self.stem = nn.Sequential(nn.Conv1d(3, d, 5, padding=2), nn.GELU(), nn.Conv1d(d, d, 3, padding=1))
        self.register_buffer("pe", sinusoid_table(pos, d))                      # (L, d)
        self.mask_token = nn.Parameter(torch.randn(d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, cfg.n_heads, cfg.d_ff, cfg.dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, valid, masked=None):
        # x: (B, L) | valid: (B, L) bool | masked: (B, L) bool or None  ->  tokens (B, L, d)
        if masked is None:
            masked = torch.zeros_like(valid)
        xin = x.masked_fill(masked, 0.0)
        inp = torch.stack([xin, valid.float(), masked.float()], dim=1)          # (B, 3, L)
        h = self.stem(inp).transpose(1, 2)                                      # (B, L, d)
        h = h + masked.unsqueeze(-1).float() * self.mask_token
        return self.norm(self.enc(h + self.pe))

    @staticmethod
    def pool(h, valid):
        """Mean over VALID tokens -> (B, d) spectrum embedding."""
        w = valid.unsqueeze(-1).float()
        return (h * w).sum(1) / w.sum(1).clamp(min=1.0)


class MaskedSpectralAutoencoder(nn.Module):
    def __init__(self, pos: torch.Tensor, cfg: Config):
        super().__init__()
        self.encoder = SpectralEncoder(pos, cfg)
        self.decoder = nn.Sequential(nn.Linear(cfg.d_model, cfg.d_model), nn.GELU(), nn.Linear(cfg.d_model, 1))

    def forward(self, x, valid, masked):
        return self.decoder(self.encoder(x, valid, masked)).squeeze(-1)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ------------------------------------------------------------------------------ heads
class AttnPoolHead(nn.Module):
    """12 learnable gas queries attend over all spectral tokens; 3 outputs per gas."""

    def __init__(self, G: int, d: int, heads: int = 4):
        super().__init__()
        self.q = nn.Parameter(torch.randn(G, d) * 0.02)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.W = nn.Parameter(torch.randn(G, d, 3) * 0.02)
        self.b = nn.Parameter(torch.zeros(G, 3))

    def forward(self, tokens, valid):
        q = self.q.unsqueeze(0).expand(tokens.size(0), -1, -1)
        o, _ = self.attn(q, tokens, tokens, key_padding_mask=~valid)
        o = self.ln(o)
        o = o + self.mlp(o)
        out = torch.einsum("bgd,gdo->bgo", o, self.W) + self.b
        return out[..., 0], out[..., 1], out[..., 2]   # presence logit, log10 ppm, log1p scale


class PooledMLPHead(nn.Module):
    """Linear-probe style ablation on the mean-pooled embedding."""

    def __init__(self, G: int, d: int, hidden: int = 256):
        super().__init__()
        self.G = G
        self.net = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden, 3 * G))

    def forward(self, tokens, valid):
        z = SpectralEncoder.pool(tokens, valid)
        out = self.net(z).view(-1, self.G, 3)
        return out[..., 0], out[..., 1], out[..., 2]


class GasModel(nn.Module):
    """Frozen backbone + trainable head."""

    def __init__(self, enc: SpectralEncoder, head_kind: str, G: int, d: int, attn_heads: int = 4):
        super().__init__()
        self.enc = enc.eval()
        for p in self.enc.parameters():
            p.requires_grad = False
        self.head = AttnPoolHead(G, d, attn_heads) if head_kind == "attn" else PooledMLPHead(G, d)

    def train(self, mode: bool = True):
        super().train(mode)
        self.enc.eval()            # backbone always in eval mode
        return self

    def forward(self, x, valid):
        with torch.no_grad():
            tokens = self.enc(x, valid)
        return self.head(tokens.float(), valid)


def build_encoder(data, cfg: Config) -> SpectralEncoder:
    """Fresh (random-weight) encoder on the data's wavenumber axis."""
    pos = data.POS_ENC_WN * (data.L - 1)
    return SpectralEncoder(pos, cfg).to(data.dev)


def build_mae(data, cfg: Config) -> MaskedSpectralAutoencoder:
    pos = data.POS_ENC_WN * (data.L - 1)
    return MaskedSpectralAutoencoder(pos, cfg).to(data.dev)

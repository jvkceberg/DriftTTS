"""Common reusable modules"""

import torch
from einops import rearrange
from reprise import Trackable
from torch import Tensor, dtype, nn
from torch.types import Device

__all__ = ["LayerNorm", "RotaryPositionalEmbeddings", "SpeakerEmbedding"]


class LayerNorm(nn.Module):
    """Channel-wise layer normalization.

    Normalizes each token across its feature channels
    rather than the trailing dimension.
    """

    def __init__(self, channels: int, eps: float = 1e-4):
        super().__init__()
        self.channels = channels
        self.eps = eps

        self.gamma = nn.Parameter(torch.ones(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: Tensor):
        mu = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, keepdim=True)
        x = (x - mu) / (std + self.eps)

        gamma = rearrange(self.gamma, "c -> 1 c 1")
        beta = rearrange(self.beta, "c -> 1 c 1")
        return x * gamma + beta


class RotaryPositionalEmbeddings(nn.Module):
    """Rotary positional embeddings (RoPE).

    Rotary encoding transforms pairs of features by rotating in the 2D plane.
    That is, it organizes `feat_dim` features as `feat_dim // 2` pairs.
    Each pair can be considered a coordinate in a 2D plane,
    and the encoding will rotate it by an angle depending on the position of the token.
    """

    cos_cache: Tensor
    sin_cache: Tensor
    inv_freq: Tensor

    def __init__(self, feat_dim: int, base: float = 10000.0):
        super().__init__()
        self.base = base
        self.feat_dim = feat_dim

        inv_freq = 1.0 / (
            base ** (torch.arange(0, feat_dim, 2, dtype=torch.float32) / feat_dim)
        )
        self._cached_seq_len = 0
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.sin_cache = torch.empty(0)
        self.cos_cache = torch.empty(0)

    def _build_cache(self, seq_len: int, *, device: Device, dtype: dtype):
        """Rebuild the cos/sin cache when the sequence grows or device changes."""
        if (
            seq_len <= self._cached_seq_len
            and self.cos_cache.device == device
            and self.cos_cache.dtype == dtype
        ):
            return

        self._cached_seq_len = seq_len
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)

        angles = torch.outer(positions, self.inv_freq.to(device))
        emb = torch.cat((angles, angles), dim=-1)

        self.cos_cache = emb.cos().to(dtype)[None, None]
        self.sin_cache = emb.sin().to(dtype)[None, None]

    @staticmethod
    def _rotate_half(x: Tensor) -> Tensor:
        """[x1 | x2] -> [-x2 | x1]  (GPT-NeoX convention)."""
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, x: Tensor, *, offset: int = 0) -> Tensor:
        seq_len = x.size(2)
        self._build_cache(offset + seq_len, device=x.device, dtype=x.dtype)

        x_rope = x[..., : self.feat_dim]
        x_pass = x[..., self.feat_dim :]

        cos = self.cos_cache[..., offset : offset + seq_len, :]
        sin = self.sin_cache[..., offset : offset + seq_len, :]

        x_rope = x_rope * cos + self._rotate_half(x_rope) * sin

        return torch.cat((x_rope, x_pass), dim=-1)


class SpeakerEmbedding(Trackable, nn.Embedding):
    def __init__(self, speakers: int, channels: int) -> None:
        super().__init__(speakers, channels)

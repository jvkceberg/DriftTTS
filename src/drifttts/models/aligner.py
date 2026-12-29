import torch
from einops import einsum, rearrange
from reprise import Trackable
from super_monotonic_align import maximum_path
from torch import Tensor, nn

from .modules import LayerNorm


class Aligner(nn.Module):
    durations: Tensor

    def extend(self, mu: Tensor) -> Tensor:
        ends = self.durations.cumsum(dim=-1)
        starts = ends - self.durations
        frames = torch.arange(int(ends[:, -1].max().item()), device=mu.device)

        path = (rearrange(starts, "b t -> b t 1") <= frames) & (
            frames < rearrange(ends, "b t -> b t 1")
        )
        return einsum(mu, path.to(dtype=mu.dtype), "b c t, b t f -> b c f")


class DurationPredictor(Trackable, Aligner):
    def __init__(
        self,
        channels: int,
        hidden_channels: int = 256,
        kernel_size: int = 3,
        p_dropout: float = 0.1,
    ) -> None:
        super().__init__()
        assert kernel_size % 2 == 1

        self.conv_1 = nn.Sequential(
            nn.Conv1d(
                channels,
                hidden_channels,
                kernel_size,
                padding=kernel_size // 2,
            ),
            nn.ReLU(),
            LayerNorm(hidden_channels),
            nn.Dropout(p_dropout),
        )

        self.conv_2 = nn.Sequential(
            nn.Conv1d(
                hidden_channels,
                hidden_channels,
                kernel_size,
                padding=kernel_size // 2,
            ),
            nn.ReLU(),
            LayerNorm(hidden_channels),
            nn.Dropout(p_dropout),
        )

        self.proj = nn.Conv1d(hidden_channels, 1, 1)

    def forward(
        self, context: Tensor, token_mask: Tensor, scalar: float = 1.0
    ) -> Tensor:
        mask = rearrange(token_mask, "b t -> b 1 t")
        context = self.conv_1(context * mask)
        context = self.conv_2(context * mask)

        logw = rearrange(self.proj(context * mask) * mask, "b 1 t -> b t")
        self.durations = ((torch.exp(logw) * token_mask).ceil() * scalar).long()
        return logw


class SuperMAS(Aligner):
    def forward(
        self,
        mu: Tensor,
        latent: Tensor,
        token_mask: Tensor,
        latent_mask: Tensor,
    ) -> Tensor:
        latent_sq = latent.square().sum(dim=1).unsqueeze(1)
        cross = einsum(mu, latent, "b c t, b c f -> b t f")
        mu_sq = mu.square().sum(dim=1).unsqueeze(-1)
        score = -0.5 * (latent_sq - 2 * cross + mu_sq)

        mask = rearrange(token_mask, "b t -> b t 1") & rearrange(
            latent_mask, "b f -> b 1 f"
        )
        path = maximum_path(score, mask).long()

        self.durations = path.sum(dim=-1)
        return torch.log(self.durations + 1e-8) * token_mask

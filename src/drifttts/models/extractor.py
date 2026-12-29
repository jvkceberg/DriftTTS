# The original code uses Flax; it is adapted to PyTorch here.
# ref: https://github.com/lambertae/drifting/blob/main/models/mae_model.py

# ======== Wait, read this first. ========
# Images have a fixed shape, but speech does not.
# Each sample has *padding*, which makes UpSample & GroupNorm hard to adapt.
# Also, a location bias can be assumed for images, but not for speech.
# This makes the adaptation harder!
# So the time axis is padded, and every GroupNorm / pooling skips the padding.

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import cast

import torch
import torch.nn.functional as F
from einops import rearrange
from reprise import Trackable
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint


class Extractor(Trackable, nn.Module, ABC):
    @abstractmethod
    def forward(self, latent: Tensor, latent_mask: Tensor) -> dict[str, Tensor]: ...


def _choose_gn_groups(num_channels: int, max_groups: int = 32) -> int:
    g = min(max_groups, num_channels)
    while g > 1 and (num_channels % g != 0):
        g -= 1
    return max(g, 1)


def _lecun_normal_(module: nn.Module) -> None:
    if isinstance(module, nn.Conv2d):
        fan_in = module.in_channels * module.kernel_size[0] * module.kernel_size[1]
        nn.init.normal_(module.weight, std=(1.0 / fan_in) ** 0.5)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


class _MaskedGroupNorm(nn.Module):
    def __init__(self, num_groups: int, num_channels: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        if mask is None:
            return F.group_norm(
                x,
                self.num_groups,
                self.weight.to(x.dtype),
                self.bias.to(x.dtype),
                self.eps,
            )
        b, c, h, w = x.shape
        g = self.num_groups
        xg = x.reshape(b, g, c // g, h, w).float()
        m = mask.reshape(b, 1, 1, 1, w).float()
        n = (m.sum(dim=(2, 3, 4), keepdim=True) * (c // g) * h).clamp_min(1.0)
        mean = (xg * m).sum(dim=(2, 3, 4), keepdim=True) / n
        var = (((xg - mean) ** 2) * m).sum(dim=(2, 3, 4), keepdim=True) / n
        xg = (xg - mean) * torch.rsqrt(var + self.eps)
        y = xg.reshape(b, c, h, w) * self.weight.view(1, c, 1, 1) + self.bias.view(
            1, c, 1, 1
        )
        return (y * mask.view(b, 1, 1, w)).to(x.dtype)


class _BasicBlock(nn.Module):
    """ResNet basic block: two 3x3 convs with GroupNorm, ReLU, and residual skip.

    Input/output shape: ``(B, C, H, W)``; spatial dims shrink by ``stride``.
    """

    def __init__(
        self,
        in_channels: int,
        filters: int,
        stride: int | tuple[int, int] = 1,
        dropout_prob: float = 0.0,
        gn_max_groups: int = 32,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, filters, 3, stride, 1, bias=False)
        self.gn1 = _MaskedGroupNorm(_choose_gn_groups(filters, gn_max_groups), filters)
        self.conv2 = nn.Conv2d(filters, filters, 3, 1, 1, bias=False)
        self.gn2 = _MaskedGroupNorm(_choose_gn_groups(filters, gn_max_groups), filters)
        self.drop = nn.Dropout(dropout_prob)
        self.needs_proj = stride not in (1, (1, 1)) or in_channels != filters
        if self.needs_proj:
            self.proj_conv = nn.Conv2d(in_channels, filters, 1, stride, bias=False)
            self.proj_gn = _MaskedGroupNorm(
                _choose_gn_groups(filters, gn_max_groups), filters
            )

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        residual = x
        y = self.conv1(x)
        y = self.gn1(y, mask)
        y = F.relu(y)
        y = self.drop(y)
        y = self.conv2(y)
        y = self.gn2(y, mask)

        if self.needs_proj:
            residual = self.proj_conv(residual)
            residual = self.proj_gn(residual, mask)

        return F.relu(residual + y)


class _ResNetEncoder(nn.Module):
    """4-stage ResNet encoder producing multi-scale feature maps.

    Returns a dict ``{conv1, layer1, …, layer4}`` each with shape
    ``(B, C_i, H_i, W_i)``.
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = 64,
        layers: Sequence[int] = (2, 2, 2, 2),
        dropout_prob: float = 0.0,
        gn_max_groups: int = 32,
        strides: Sequence[tuple[int, int]] | None = None,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, base_channels, 3, 1, 1, bias=False)
        self.gn1 = _MaskedGroupNorm(
            _choose_gn_groups(base_channels, gn_max_groups), base_channels
        )

        if strides is None:
            strides = [(1, 1)] + [(2, 2)] * (len(layers) - 1)
        self.strides = [tuple(s) for s in strides]

        stages = []
        ch = base_channels
        for stage_idx, num_blocks in enumerate(layers):
            stride = self.strides[stage_idx]
            out_ch = ch * (2**stage_idx) if stage_idx > 0 else ch
            in_ch = ch if stage_idx == 0 else ch * (2 ** (stage_idx - 1))
            blocks = [_BasicBlock(in_ch, out_ch, stride, dropout_prob, gn_max_groups)]
            for _ in range(1, num_blocks):
                blocks.append(
                    _BasicBlock(out_ch, out_ch, 1, dropout_prob, gn_max_groups)
                )
            stages.append(nn.Sequential(*blocks))
            setattr(
                self,
                f"layer{stage_idx + 1}_norm",
                _MaskedGroupNorm(_choose_gn_groups(out_ch, gn_max_groups), out_ch),
            )
        self.stages = nn.ModuleList(stages)

        self.out_channels = [ch] + [ch * (2**i) for i in range(len(layers))]
        self.time_strides = [1]
        for _, st in self.strides:
            self.time_strides.append(self.time_strides[-1] * st)

    @staticmethod
    def _downsample_mask(mask: Tensor | None, stride: int) -> Tensor | None:
        if mask is None or stride == 1:
            return mask
        return F.max_pool2d(
            mask, kernel_size=(1, stride), stride=(1, stride), ceil_mode=True
        )

    def forward(
        self,
        x: Tensor,
        mask: Tensor | None = None,
        return_block_outputs: bool = False,
        grad_checkpoint: bool = False,
    ):
        use_ckpt = grad_checkpoint and torch.is_grad_enabled() and x.requires_grad
        feats: dict[str, Tensor] = {}
        block_outputs: dict[str, list[Tensor]] = {}
        x = self.conv1(x)
        x = self.gn1(x, mask)
        x = F.relu(x)
        feats["conv1"] = x

        for i, blocks in enumerate(self.stages):
            layer_name = f"layer{i + 1}"
            mask = self._downsample_mask(mask, self.strides[i][1])
            outs: list[Tensor] = []
            for block in cast(nn.Sequential, blocks):
                if use_ckpt:
                    x = checkpoint(block, x, mask, use_reentrant=False)
                else:
                    x = block(x, mask)
                outs.append(x)
            block_outputs[layer_name] = outs
            norm_layer = getattr(self, f"{layer_name}_norm")
            x = norm_layer(x, mask)
            feats[layer_name] = x
        if return_block_outputs:
            return feats, block_outputs
        return feats


class MAEResNet(Extractor):
    def __init__(
        self,
        n_mels: int = 80,
        in_channels: int = 1,
        base_channels: int = 64,
        layers: Sequence[int] = (3, 4, 6, 3),
        dropout_prob: float = 0.0,
        strides: Sequence[tuple[int, int]] = ((1, 1), (2, 2), (2, 2), (2, 1)),
        freq_coord: bool = True,
        every_k_block: int = 2,
    ) -> None:
        super().__init__()
        self.n_mels = n_mels
        self.in_channels = in_channels
        self.freq_coord = freq_coord
        self.every_k_block = every_k_block
        self.encoder = _ResNetEncoder(
            in_channels=in_channels + int(freq_coord),
            base_channels=base_channels,
            layers=layers,
            dropout_prob=dropout_prob,
            strides=strides,
        )
        self.apply(_lecun_normal_)

    def _with_coord(self, x: Tensor) -> Tensor:
        if not self.freq_coord:
            return x
        b, _, h, w = x.shape
        coord = torch.linspace(-1.0, 1.0, h, device=x.device, dtype=torch.float32)
        coord = coord.to(x.dtype).view(1, 1, h, 1).expand(b, 1, h, w)
        return torch.cat([x, coord], dim=1)

    @staticmethod
    def _prepare_input(x: Tensor, mask: Tensor | None) -> tuple[Tensor, Tensor | None]:
        if x.ndim != 3:
            raise ValueError(f"expected mel shaped [B, M, F], got {tuple(x.shape)}")
        if mask is not None:
            if mask.shape != (x.shape[0], x.shape[-1]):
                raise ValueError(
                    f"mask shape {tuple(mask.shape)} does not match "
                    f"mel shape {tuple(x.shape)}"
                )
            mask = mask.to(dtype=x.dtype)[:, None, None, :]
        return x[:, None], mask

    def forward(self, latent: Tensor, latent_mask: Tensor) -> dict[str, Tensor]:
        multiple = self.encoder.time_strides[-1] * 4
        pad = (-latent.size(-1)) % multiple
        latent = F.pad(latent, (0, pad))
        latent_mask = F.pad(latent_mask, (0, pad))

        x, mask = self._prepare_input(latent, latent_mask)
        assert mask is not None
        x = x * mask
        x_in = self._with_coord(x) * mask

        feats, block_outputs = self.encoder(
            x_in,
            mask=mask,
            return_block_outputs=True,
            grad_checkpoint=True,
        )

        out = {
            name: rearrange(feat, "b c h w -> b (h w) c")
            for name, feat in feats.items()
        }
        for name, outputs in block_outputs.items():
            for index, feat in enumerate(outputs, start=1):
                if index % self.every_k_block == 0:
                    out[f"{name}_blk{index}"] = rearrange(feat, "b c h w -> b (h w) c")
        return out

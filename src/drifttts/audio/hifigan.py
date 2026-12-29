"""Reduced & refactored HiFiGAN Generator

from https://github.com/jik876/hifi-gan.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Literal, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn import Conv1d, ConvTranspose1d
from torch.nn.utils import parametrize
from torch.nn.utils.parametrizations import weight_norm

from .vocoder import Vocoder

LRELU_SLOPE = 0.1


def _get_padding(kernel_size: int, dilation: int = 1) -> int:
    return int((kernel_size * dilation - dilation) / 2)


def _remove_weight_norm(module: nn.Module) -> None:
    if parametrize.is_parametrized(module, "weight"):
        parametrize.remove_parametrizations(
            module,
            "weight",
            leave_parametrized=True,
        )


class ResBlock1(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilation: Sequence[int] = (1, 3, 5),
    ) -> None:
        super().__init__()
        self.convs1 = nn.ModuleList(
            weight_norm(
                Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=d,
                    padding=_get_padding(kernel_size, d),
                )
            )
            for d in dilation
        )
        self.convs2 = nn.ModuleList(
            weight_norm(
                Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=1,
                    padding=_get_padding(kernel_size, 1),
                )
            )
            for _ in dilation
        )
        for conv in (*self.convs1, *self.convs2):
            cast(Conv1d, conv).weight.data.normal_(0.0, 0.01)

    def forward(self, x: Tensor) -> Tensor:
        for c1, c2 in zip(self.convs1, self.convs2, strict=True):
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt = c1(xt)
            xt = F.leaky_relu(xt, LRELU_SLOPE)
            xt = c2(xt)
            x = xt + x
        return x

    def remove_weight_norm(self) -> None:
        for conv in (*self.convs1, *self.convs2):
            _remove_weight_norm(conv)


class ResBlock2(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        dilation: Sequence[int] = (1, 3),
    ) -> None:
        super().__init__()
        self.convs = nn.ModuleList(
            weight_norm(
                Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=d,
                    padding=_get_padding(kernel_size, d),
                )
            )
            for d in dilation
        )
        for conv in self.convs:
            cast(Conv1d, conv).weight.data.normal_(0.0, 0.01)

    def forward(self, x: Tensor) -> Tensor:
        for c in self.convs:
            xt = F.leaky_relu(x, LRELU_SLOPE)
            xt = c(xt)
            x = xt + x
        return x

    def remove_weight_norm(self) -> None:
        for conv in self.convs:
            _remove_weight_norm(conv)


class HiFiGAN(Vocoder):
    def __init__(
        self,
        resblock: Literal["1", "2"] = "1",
        upsample_rates: Sequence[int] = (8, 8, 2, 2),
        upsample_kernel_sizes: Sequence[int] = (16, 16, 4, 4),
        upsample_initial_channel: int = 512,
        resblock_kernel_sizes: Sequence[int] = (3, 7, 11),
        resblock_dilation_sizes: Sequence[Sequence[int]] = (
            (1, 3, 5),
            (1, 3, 5),
            (1, 3, 5),
        ),
        n_fft: int = 1024,
        num_mels: int = 80,
        sampling_rate: int = 22050,
        hop_size: int = 256,
        win_size: int = 1024,
        fmin: int = 0,
        fmax: int = 8000,
    ) -> None:
        super().__init__()
        self.sample_rate = sampling_rate
        self.n_fft = n_fft
        self.num_mels = num_mels
        self.hop_size = hop_size
        self.win_size = win_size
        self.fmin = fmin
        self.fmax = fmax

        self.num_kernels = len(resblock_kernel_sizes)
        self.num_upsamples = len(upsample_rates)
        self.conv_pre = weight_norm(
            Conv1d(num_mels, upsample_initial_channel, 7, 1, padding=3)
        )
        resblock_class = ResBlock1 if resblock == "1" else ResBlock2

        self.ups = nn.ModuleList(
            weight_norm(
                ConvTranspose1d(
                    upsample_initial_channel // (2**i),
                    upsample_initial_channel // (2 ** (i + 1)),
                    k,
                    u,
                    padding=(k - u) // 2,
                )
            )
            for i, (u, k) in enumerate(
                zip(upsample_rates, upsample_kernel_sizes, strict=True)
            )
        )
        for up in self.ups:
            cast(ConvTranspose1d, up).weight.data.normal_(0.0, 0.01)

        self.resblocks = nn.ModuleList()
        for i in range(self.num_upsamples):
            ch = upsample_initial_channel // (2 ** (i + 1))
            for k, d in zip(
                resblock_kernel_sizes, resblock_dilation_sizes, strict=True
            ):
                self.resblocks.append(resblock_class(ch, k, d))

        self.conv_post = weight_norm(Conv1d(ch, 1, 7, 1, padding=3))
        self.conv_post.weight.data.normal_(0.0, 0.01)

    @staticmethod
    def load(path: Path) -> dict[str, Tensor]:
        if not path.is_file():
            raise RuntimeError(
                f"HiFi-GAN generator not found: {path}. "
                "Download official LJ_V1 from https://github.com/jik876/hifi-gan"
            )
        return torch.load(path, weights_only=False)["generator"]

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv_pre(x)
        for i in range(self.num_upsamples):
            x = F.leaky_relu(x, LRELU_SLOPE)
            x = self.ups[i](x)
            xs = torch.stack(
                tuple(
                    self.resblocks[i * self.num_kernels + j](x)
                    for j in range(self.num_kernels)
                ),
                dim=0,
            ).sum(dim=0)
            x = xs / self.num_kernels
        x = F.leaky_relu(x)
        x = self.conv_post(x)
        return torch.tanh(x)

    def remove_weight_norm(self) -> None:
        for up in self.ups:
            _remove_weight_norm(up)
        for resblock in self.resblocks:
            cast(ResBlock1 | ResBlock2, resblock).remove_weight_norm()
        _remove_weight_norm(self.conv_pre)
        _remove_weight_norm(self.conv_post)

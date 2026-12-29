"""Compact implementation of MatchaTTS Decoder"""

from collections.abc import Sequence
from functools import partial
from itertools import pairwise

import torch
from diffusers.models.attention_processor import Attention
from einops import pack, rearrange, repeat
from reprise import Trackable
from torch import Tensor, nn

from .modules import LayerNorm

__all__ = ["Decoder"]


class Linear(nn.Linear):
    """Linear, yet second as channel dimension."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bias: bool = True,
    ) -> None:
        super().__init__(
            in_features=in_channels,
            out_features=out_channels,
            bias=bias,
        )

    def forward(self, input: Tensor) -> Tensor:
        """Linear forward, yet second as channel dimension.

        Args:
            input (Tensor):
                tensor shaped (batch_size, in_channels, n_frames)

        Returns:
            tensor shaped (batch_size, out_channels, n_frames)
        """
        input = rearrange(input, "b c f -> b f c")
        out = super().forward(input)
        return rearrange(out, "b f c -> b c f")


class SnakeBeta(nn.Module):
    """Snake beta function

        SnakeBeta(x) = x + sin^2(ax)/b

    Replaces divider to beta, from snake alpha of (Liu et al., 2020)
    Refactored from BigVGAN; (Lee et al., 2023)

    Args:
        channels (int):
            dimension of decoder feature vector.
        initial (float):
            if not logscale, parameters are initialized as initial.
        train (bool):
            whether to train alpha and beta.
        logscale (bool):
            whether to use alpha, beta as logscale.
        eps (float):
            division by zero preventer.
    """

    def __init__(
        self,
        channels: int,
        *,
        initial: float = 1.0,
        train: bool = True,
        logscale: bool = True,
        eps: float = 1e-9,
    ):
        super().__init__()
        self.logscale = logscale

        if logscale:
            self.alpha = nn.Parameter(torch.zeros(channels))
            self.beta = nn.Parameter(torch.zeros(channels))
        else:
            self.alpha = nn.Parameter(torch.ones(channels) * initial)
            self.beta = nn.Parameter(torch.ones(channels) * initial)

        self.alpha.requires_grad = train
        self.beta.requires_grad = train
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        """snake-beta forward.

        Args:
            x (Tensor):
                tensor shaped (batch_size, channels, n_frames)
        """
        alpha = rearrange(self.alpha, "c -> 1 c 1")
        beta = rearrange(self.beta, "c -> 1 c 1")

        if self.logscale:
            alpha = torch.exp(alpha)
            beta = torch.exp(beta)

        return x + ((x * alpha).sin() ** 2) / (beta + self.eps)


class FeedForwardNetwork(nn.Module):
    """Channel preserving Feed-Forward Network.

    Args:
        channels (int):
            dimension of decoder features.
        ff_mult (int):
            multiplier for feed forward channel deepening.
        p_dropout (float):
            probability of dropout layers.
    """

    def __init__(
        self,
        channels: int,
        *,
        ff_mult: int = 4,
        p_dropout: float = 0.0,
    ):
        super().__init__()
        self.proj1 = Linear(channels, channels * ff_mult)
        self.snakebeta = SnakeBeta(channels=channels * ff_mult)
        self.dropout = nn.Dropout(p_dropout)
        self.proj2 = Linear(channels * ff_mult, channels)

    def forward(self, features: Tensor, frame_mask: Tensor) -> Tensor:
        """feed-forward

        Args:
            features (Tensor):
                decoder features,
                shaped (batch_size, channels, n_frames)
            frame_mask (Tensor):
                mask for validity,
                shaped (batch_size, n_frames)

        Returns:
            features, shaped (batch_size, channels, n_frames)
        """
        features = self.proj1(features * frame_mask)
        features = self.snakebeta(features)
        features = self.dropout(features)
        features = self.proj2(features * frame_mask)
        return features * frame_mask


class TransformerBlock(nn.Module):
    """Transformer decoder block for decoder

    Args:
        channels (int):
            dimension of decoder features.
        n_heads (int):
            number of heads used for multi-head attention.
        head_dim (int):
            dimension of each heads for multi-head attention.
        ff_mult (int):
            multiplier for feed forward channel deepening.
        p_dropout (float):
            probability of dropout layers.
        eps (float):
            division by zero preventer.
    """

    def __init__(
        self,
        channels: int,
        *,
        n_heads: int,
        head_dim: int,
        ff_mult: int = 4,
        p_dropout: float = 0.0,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()

        self.norm1 = LayerNorm(channels=channels, eps=eps)
        self.attn = Attention(
            query_dim=channels,
            heads=n_heads,
            dim_head=head_dim,
            dropout=p_dropout,
        )
        self.norm2 = LayerNorm(channels=channels, eps=eps)
        self.proj = FeedForwardNetwork(
            channels=channels,
            ff_mult=ff_mult,
            p_dropout=p_dropout,
        )

    def forward(
        self,
        features: Tensor,
        frame_mask: Tensor,
    ):
        """transformer decoder forward

        Args:
            features (Tensor):
                decoder features,
                shaped (batch_size, channels, n_frames)
            frame_mask (Tensor):
                mask for validity,
                shaped (batch_size, n_frames)

        Returns:
            features, shaped (batch_size, channels, n_frames)
        """
        x = features
        z = self.norm1(x)
        z = rearrange(z, "b c f -> b f c")
        z = self.attn(z, attention_mask=frame_mask)
        z = rearrange(z, "b f c -> b c f") * frame_mask
        x = x + z
        z = self.norm2(x)
        z = self.proj(z, frame_mask)
        return x + z


class ResnetBlock(nn.Module):
    """ResNet block"""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=out_channels),
            nn.Mish(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=out_channels),
            nn.Mish(),
        )
        self.proj = nn.Conv1d(in_channels, out_channels, 1)

    def forward(self, features: Tensor, mask: Tensor) -> Tensor:
        """ResNet forward

        Args:
            features (Tensor):
                decoder features,
                shaped (batch_size, in_channels, n_frames)
            frame_mask (Tensor):
                mask for validity,
                shaped (batch_size, n_frames)

        Returns:
            tensor shaped (batch_size, out_channels, n_frames)
        """
        x = features
        x = self.conv1(x * mask)
        x = self.conv2(x * mask)
        return (x * mask) + self.proj(features * mask)


Downsample: partial[nn.Conv1d] = partial(
    nn.Conv1d,
    kernel_size=3,
    stride=2,
    padding=1,
)
Upsample: partial[nn.ConvTranspose1d] = partial(
    nn.ConvTranspose1d,
    kernel_size=4,
    stride=2,
    padding=1,
)


class Decoder(Trackable, nn.Module):
    """Matcha-TTS style UNet(w/ Transformer) decoder.

    Args:
        channels (int):
            dimension of decoder features.
            must be same as `encoder.out_channels`.
        hidden_channels (Sequence[int]):
            dimensions of decoder features at up/downsampling layers.
            must be divisible with 8::
                assert all(ch % 8 == 0 for ch in hidden_channels)
        n_heads (int):
            number of heads used for multi-head attention.
        head_dim (int):
            dimension of each heads for multi-head attention.
        n_blocks (int):
            number of transformer blocks per up/downsampling layers.
        n_mid_blocks (int):
            number of mid transformer blocks without up/downsampling.
        ff_mult (int):
            multiplier for feed forward channel deepening.
        p_dropout (float):
            probability of dropout layers.
        speakers (int):
            count of speakers;
            if not 1, speaker embedding is assumed.
        speaker_channels (int):
            dimension of speaker embeddings.
        eps (float):
            division by zero preventer.

    Constraints:

        - all hidden_channels must be multiple of 8.
        - n_frames must be multiple of 2^(n_hiddens-1). see utils.permitted_max_length.

    Examples::

        decoder = Decoder(**conf)
        features = decoder(noise, features, frame_mask)

    """

    def __init__(
        self,
        channels: int,
        hidden_channels: Sequence[int] = (256, 256),
        *,
        n_heads: int,
        head_dim: int,
        n_blocks: int,
        n_mid_blocks: int = 1,
        ff_mult: int = 4,
        p_dropout: float = 0.05,
        speakers: int = 1,
        speaker_channels: int = 128,
        eps: float = 1e-4,
    ):
        assert all(ch % 8 == 0 for ch in hidden_channels)
        super().__init__()

        self.speakers = speakers
        self.decoder_channels = 2 * channels + (speaker_channels if speakers > 1 else 0)
        self.n_hiddens = len(hidden_channels)

        self.down_blocks = nn.ModuleList()
        for i, (in_ch, out_ch) in enumerate(
            pairwise([self.decoder_channels, *hidden_channels])
        ):
            resnet = ResnetBlock(in_channels=in_ch, out_channels=out_ch)
            transformers = nn.ModuleList(
                [
                    TransformerBlock(
                        channels=out_ch,
                        n_heads=n_heads,
                        head_dim=head_dim,
                        ff_mult=ff_mult,
                        p_dropout=p_dropout,
                        eps=eps,
                    )
                    for _ in range(n_blocks)
                ]
            )
            downsample = (
                Downsample(in_channels=out_ch, out_channels=out_ch)
                if i != len(hidden_channels) - 1
                else nn.Conv1d(out_ch, out_ch, 3, padding=1)
            )

            self.down_blocks.append(nn.ModuleList([resnet, transformers, downsample]))

        self.mid_blocks = nn.ModuleList()
        for _ in range(n_mid_blocks):
            resnet = ResnetBlock(
                in_channels=hidden_channels[-1],
                out_channels=hidden_channels[-1],
            )
            transformers = nn.ModuleList(
                [
                    TransformerBlock(
                        channels=hidden_channels[-1],
                        n_heads=n_heads,
                        head_dim=head_dim,
                        ff_mult=ff_mult,
                        p_dropout=p_dropout,
                        eps=eps,
                    )
                    for _ in range(n_blocks)
                ]
            )
            self.mid_blocks.append(nn.ModuleList([resnet, transformers]))

        self.up_blocks = nn.ModuleList()
        for i, (in_ch, out_ch) in enumerate(
            pairwise([hidden_channels[0], *hidden_channels][::-1])
        ):
            resnet = ResnetBlock(in_channels=2 * in_ch, out_channels=out_ch)
            transformers = nn.ModuleList(
                [
                    TransformerBlock(
                        channels=out_ch,
                        n_heads=n_heads,
                        head_dim=head_dim,
                        ff_mult=ff_mult,
                        p_dropout=p_dropout,
                        eps=eps,
                    )
                    for _ in range(n_blocks)
                ]
            )
            upsample = (
                Upsample(in_channels=out_ch, out_channels=out_ch)
                if i != len(hidden_channels) - 1
                else nn.Conv1d(out_ch, out_ch, 3, padding=1)
            )

            self.up_blocks.append(nn.ModuleList([resnet, transformers, upsample]))

        self.final_block = nn.Sequential(
            nn.Conv1d(hidden_channels[0], hidden_channels[0], 3, padding=1),
            nn.GroupNorm(num_groups=8, num_channels=hidden_channels[0]),
            nn.Mish(),
        )
        self.proj = nn.Conv1d(hidden_channels[0], channels, 1)

        self.initialize_weights()

    def initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv1d | nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.GroupNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(
        self,
        noise: Tensor,
        features: Tensor,
        frame_mask: Tensor,
        speaker_embs: Tensor | None = None,
    ) -> Tensor:
        """One step forward

        noise (Tensor):
            gaussian noise, shaped (batch_size, channels, n_frames)
        features (Tensor):
            encoder predicted features, shaped (batch_size, channels, n_frames)
        frame_mask (Tensor):
            mask for validity,
            shaped (batch_size, n_frames)
        speaker_embs (Tensor):
            speaker embeddings for multi-speaker,
            shaped (batch_size, speaker_channels).
        """

        if self.speakers > 1:
            assert speaker_embs is not None, (
                "speaker_embs must be provided for multi-speaker model"
            )
            x = torch.cat(
                [
                    noise,
                    features,
                    repeat(speaker_embs, "b c -> b c f", f=features.size(-1)),
                ],
                dim=1,
            )
        else:
            x = torch.cat([noise, features], dim=1)
        frame_mask = rearrange(frame_mask, "b f -> b 1 f")

        # reusable masks
        masks = [frame_mask]
        for _ in range(len(self.down_blocks) - 1):
            masks.append(masks[-1][:, :, ::2])
        mask_mid = masks[-1]

        # down
        skips = []
        for mask, (resnet, transformers, downsample) in zip(
            masks,
            self.down_blocks,
            strict=True,
        ):  # ty: ignore
            x = resnet(x, mask)
            for transformer in transformers:
                x = transformer(x, mask)
            skips.append(x)
            x = downsample(x * mask)

        # mid
        for resnet, transformers in self.mid_blocks:  # ty: ignore
            x = resnet(x, mask_mid)
            for transformer in transformers:
                x = transformer(x, mask_mid)

        # up
        for mask, (resnet, transformers, upsample) in zip(
            masks[::-1],
            self.up_blocks,
            strict=True,
        ):  # ty: ignore
            x, _ = pack([x, skips.pop()], "b * f")
            x = resnet(x, mask)
            for transformer in transformers:
                x = transformer(x, mask)
            x = upsample(x * mask)

        x = self.final_block(x * mask)
        x = self.proj(x * mask)
        return x * mask

import torch
from einops import einsum, rearrange, repeat
from reprise import Trackable
from torch import Tensor, nn

from .aligner import DurationPredictor
from .modules import LayerNorm, RotaryPositionalEmbeddings

__all__ = ["TextEncoder"]


class SelfAttention(nn.Module):
    """Multi-head self-attention with RoPE.

    Scaled dot-product attention over queries, keys, and values produced by 1x1
    convolutions. Queries and keys are rotated by RoPE.

    Args:
        channels (int):
            dimension of encoder feature vector.
            Must be divisible per heads::
                assert channels % n_heads == 0
            Also, for rope embedding, each `head_channels` must be divisible by 4::
                assert (channels // n_heads) % 4 == 0
        n_heads (int):
            count of attention heads.
        p_dropout (float):
            probability of dropout layers.
    """

    def __init__(
        self,
        channels: int,
        n_heads: int = 2,
        p_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert channels % n_heads == 0
        assert (channels // n_heads) % 4 == 0
        self.attn: Tensor
        """Stored attention weight for external usage."""

        self.channels = channels
        self.n_heads = n_heads
        self.head_channels = channels // n_heads

        self.conv_q = nn.Conv1d(channels, channels, 1)
        self.conv_k = nn.Conv1d(channels, channels, 1)
        self.conv_v = nn.Conv1d(channels, channels, 1)

        self.rope = RotaryPositionalEmbeddings(self.head_channels // 2)
        self.proj = nn.Conv1d(channels, channels, 1)
        self.dropout = nn.Dropout(p_dropout)

        nn.init.xavier_uniform_(self.conv_q.weight)
        nn.init.xavier_uniform_(self.conv_k.weight)
        nn.init.xavier_uniform_(self.conv_v.weight)

    def attention(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attn_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Scaled dot-product attention over head-split projections.

        Args:
            query (Tensor):
                query tensor,
                shaped (batch_size, channels, n_tokens).
            key (Tensor):
                key tensor,
                shaped (batch_size, channels, n_tokens).
            value (Tensor):
                value Tensor,
                shaped (batch_size, channels, n_tokens).
            attn_mask (Tensor):
                attention mask,
                shaped (batch_size, n_tokens, n_tokens).

        Returns:
            out (Tensor):
                attended values,
                shaped (batch_size, channels, n_tokens).
            weights (Tensor):
                attention weights,
                shaped (batch_size, n_heads, n_tokens, n_tokens).
        """
        query = rearrange(query, "b (h c) t -> b h t c", h=self.n_heads)
        key = rearrange(key, "b (h c) t -> b h t c", h=self.n_heads)
        value = rearrange(value, "b (h c) t -> b h t c", h=self.n_heads)

        query: Tensor = self.rope(query)
        key: Tensor = self.rope(key)

        scores: Tensor = (
            einsum(query, key, "b h tq c, b h tk c -> b h tq tk")
            / self.head_channels**0.5
        )

        if attn_mask is not None:
            attn_mask = rearrange(attn_mask, "b tq tk -> b 1 tq tk")
            scores = scores.masked_fill(attn_mask == 0, -1e4)

        weights = scores.softmax(dim=-1)
        weights = self.dropout(weights)
        out = weights @ value
        out = rearrange(out, "b h t c -> b (h c) t")
        return out, weights

    def forward(
        self,
        features: Tensor,
        attn_mask: Tensor | None = None,
    ) -> Tensor:
        """Self attention from features

        **side effect!**:
            `self.attn` is updated to attention weight.

        Args:
            features (Tensor):
                encoder features,
                shaped (batch_size, channels, n_tokens).
            attn_mask (Tensor):
                attention mask,
                shaped (batch_size, n_tokens, n_tokens).

        Returns:
            attended values,
            shaped (batch_size, channels, n_tokens).
        """
        q = self.conv_q(features)
        k = self.conv_k(features)
        v = self.conv_v(features)
        features, self.attn = self.attention(q, k, v, attn_mask=attn_mask)

        return self.proj(features)


class FeedForwardNetwork(nn.Module):
    """Channel preserving Feed-Forward Network.

    Args:
        channels (int):
            dimension of encoder feature vector.
        kernel_size (int):
            internal kernel_size of convolutional layers.
            **Must be odd**::
                assert kernel_size % 2 == 1
        ff_mult (int):
            multiplier for feed forward channel deepening.
        p_dropout (float):
            probability of dropout layers.
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int = 3,
        ff_mult: int = 4,
        p_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p_dropout)
        self.conv1 = nn.Conv1d(
            channels,
            channels * ff_mult,
            kernel_size,
            padding=kernel_size // 2,
        )
        self.conv2 = nn.Conv1d(
            channels * ff_mult,
            channels,
            kernel_size,
            padding=kernel_size // 2,
        )

    def forward(self, features: Tensor, token_mask: Tensor) -> Tensor:
        """feed-forward

        Args:
            features (Tensor):
                encoder features,
                shaped (batch_size, channels, n_tokens)
            token_mask (Tensor):
                mask for validity,
                shaped (batch_size, n_tokens)

        Returns:
            features, shaped (batch_size, channels, n_tokens)
        """
        features = self.conv1(features * token_mask)
        features = self.relu(features)
        features = self.dropout(features)
        features = self.conv2(features * token_mask)
        return features * token_mask


class TokenEncoder(nn.Module):
    """Encodes feature tensor into context.

    It's not mu, context!::

        encoder = TextEncoder(**conf)
        context = encoder(features, token_mask)

    Args:
        channels (int):
            dimension of encoder feature vector.
            Must be divisible per heads::
                assert channels % n_heads == 0
            Also, for rope embedding, each `head_channels` must be divisible by 4::
                assert (channels // n_heads) % 4 == 0
        n_heads (int):
            number of heads used for multi-head attention.
        n_layers (int):
            number of self-attention layers.
        kernel_size (int):
            internal kernel_size of convolutional layers.
            **Must be odd**::
                assert kernel_size % 2 == 1
        ff_mult (int):
            multiplier for feed forward channel deepening.
        p_dropout (float):
            probability of dropout layers.
    """

    def __init__(
        self,
        channels: int,
        n_heads: int,
        n_layers: int,
        kernel_size: int,
        ff_mult: int = 4,
        p_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.n_heads = n_heads
        self.kernel_size = kernel_size
        self.n_layers = n_layers
        self.ff_mult = ff_mult
        self.dropout = nn.Dropout(p_dropout)
        self.attention = nn.ModuleList(
            [
                SelfAttention(
                    channels=channels,
                    n_heads=n_heads,
                    p_dropout=p_dropout,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.attention_norm = nn.ModuleList(
            [LayerNorm(channels) for _ in range(n_layers)]
        )
        self.ffn = nn.ModuleList(
            [
                FeedForwardNetwork(
                    channels=channels,
                    kernel_size=kernel_size,
                    ff_mult=ff_mult,
                    p_dropout=p_dropout,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.ffn_norm = nn.ModuleList(LayerNorm(channels) for _ in range(n_layers))

    def forward(self, features: Tensor, token_mask: Tensor) -> Tensor:
        """Generate context tensor from features.

        Args:
            features (Tensor):
                encoder features,
                shaped (batch_size, channels, n_tokens)
            token_mask (Tensor):
                mask for validity,
                shaped (batch_size, n_tokens)

        Returns:
            context: context tensor, shaped (batch_size, n_channels, n_tokens).
        """
        attention_mask = einsum(token_mask, token_mask, "b t1, b t2 -> b t1 t2")
        token_mask = rearrange(token_mask, "b t -> b 1 t")
        x = features

        for i in range(self.n_layers):
            x = x * token_mask
            z = self.attention[i](x, attention_mask)
            z = self.dropout(z)
            x = self.attention_norm[i](x + z)
            z = self.ffn[i](x, token_mask)
            z = self.dropout(z)
            x = self.ffn_norm[i](x + z)
        return x * token_mask


class PreNet(nn.Module):
    """Residual convolutional refinement of token embeddings.

    It's **before** speaker connection.

    Args:
        token_channels (int):
            dimension of feature vector.
        kernel_size (int):
            internal kernel_size of convolutional layers.
            **Must be odd**::
                assert kernel_size % 2 == 1
        n_layers (int):
            number of self-attention layers.
        p_dropout (float):
            probability of dropout layers.
    """

    def __init__(
        self,
        token_channels: int,
        kernel_size: int = 5,
        n_layers: int = 3,
        p_dropout: float = 0.5,
    ):
        super().__init__()
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p_dropout)

        self.conv_layers = nn.ModuleList(
            [
                nn.Conv1d(
                    token_channels,
                    token_channels,
                    kernel_size,
                    padding=kernel_size // 2,
                )
                for _ in range(n_layers)
            ]
        )
        self.norm_layers = nn.ModuleList(
            [LayerNorm(token_channels) for _ in range(n_layers)]
        )
        self.proj = nn.Conv1d(token_channels, token_channels, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)  # ty: ignore

    def forward(self, token_embs: Tensor, token_mask: Tensor) -> Tensor:
        """Get refined token embeddings.

        Args:
            token_embs (Tensor):
                raw token embedding, shaped (batch_size, tokekn_channels, n_tokens)
            token_mask (Tensor):
                mask for validity,
                shaped (batch_size, n_tokens)
        """
        token_mask = rearrange(token_mask, "b t -> b 1 t")
        x = token_embs
        for conv, norm in zip(self.conv_layers, self.norm_layers, strict=True):
            x = conv(x * token_mask)
            x = norm(x)
            x = self.relu(x)
            x = self.dropout(x)
        x = token_embs + self.proj(x)
        return x * token_mask


class TextEncoder(Trackable, nn.Module):
    """Encodes token_ids into gaussian means and log-durations.

    Concatenate token embeddings with speaker embeddings,
    and then process it into predicted `mu` and `logw`::

        text_encoder = TextEncoder(**conf)
        mu, logw = text_encoder(token_ids, token_mask)

    Args:
        token_channels (int):
            dimension of token embeddings.
        out_channels (int):
            number of output channels produced by the encoder.
        n_heads (int):
            number of heads used for multi-head attention.
        n_layers (int):
            number of self-attention layers.
        kernel_size (int):
            internal kernel_size of convolutional layers.
            **Must be odd**::
                assert kernel_size % 2 == 1
        ff_mult (int):
            multiplier for feed forward channel deepening.
        p_dropout (float):
            probability of dropout layers.
        speakers (int):
            count of speakers;
            if not 1, speaker embedding is assumed.
        speaker_channels (int):
            dimension of speaker embeddings.
        n_vocab (int):
            vocab size of tokenizer.
        duration_predictor (DurationPredictor):
            predicts log-durations from the detached context.
    """

    def __init__(
        self,
        *,
        token_channels: int = 192,
        out_channels: int = 80,
        n_heads: int = 2,
        n_layers: int = 6,
        kernel_size: int = 3,
        ff_mult: int = 4,
        p_dropout: float = 0.0,
        speakers: int = 1,
        speaker_channels: int = 128,
        n_vocab: int = 178,
        duration_predictor: DurationPredictor,
    ):
        super().__init__()
        self.token_channels = token_channels

        # Optional multi-speaker setup
        self.speakers = speakers
        self.speaker_channels = speaker_channels if speakers > 1 else 0
        self.channels = token_channels + self.speaker_channels

        self.embedding = nn.Embedding(n_vocab, self.token_channels)
        nn.init.normal_(self.embedding.weight, 0.0, self.token_channels**-0.5)

        # GlowTTS-based codespaces use prenet optionally,
        # but `use_prenet=True` has been fixed so far.
        # Therefore we treat prenet as a part of `TextEncoder`.
        self.prenet = PreNet(self.token_channels)
        self.encoder = TokenEncoder(
            channels=self.channels,
            n_heads=n_heads,
            n_layers=n_layers,
            kernel_size=kernel_size,
            ff_mult=ff_mult,
            p_dropout=p_dropout,
        )
        self.proj_mu = nn.Conv1d(self.channels, out_channels, 1)
        self.duration_predictor = duration_predictor

    def forward(
        self,
        token_ids: Tensor,
        token_mask: Tensor,
        speaker_embs: Tensor | None = None,
        scalar: float = 1.0,
    ) -> tuple[Tensor, Tensor]:
        """Encode token ids into acoustic means and log-durations.

        Args:
            token_ids (Tensor):
                token id tensor, shaped (batch_size, n_tokens).
            token_mask (Tensor):
                mask for validity,
                shaped (batch_size, n_tokens).
            speaker_embs (Tensor):
                speaker embeddings for multi-speaker,
                shaped (batch_size, speaker_channels).
            scalar (float):
                duration scaler, speaking speed control.

        Returns:
            mu (Tensor):
                predicted gaussian mean per token seq,
                shaped (batch_size, n_channels, n_tokens).
            logw (Tensor):
                predicted log-durations per token seq,
                shaped (batch_size, n_tokens).
        """
        token_embs = rearrange(
            self.embedding(token_ids) * self.token_channels**0.5,
            "b t c -> b c t",
        )

        token_embs = self.prenet(token_embs, token_mask)
        if self.speakers > 1:
            assert speaker_embs is not None, (
                "speaker_embs must be provided for multi-speaker model"
            )
            features = torch.cat(
                [
                    token_embs,
                    repeat(speaker_embs, "b d -> b d t", t=token_embs.size(-1)),
                ],
                dim=1,
            )
        else:
            features = token_embs

        context = self.encoder(features, token_mask)
        mu = self.proj_mu(context) * rearrange(token_mask, "b t -> b 1 t")
        logw = self.duration_predictor(context.detach(), token_mask, scalar=scalar)
        return mu, logw

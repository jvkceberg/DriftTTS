import math

from einops import rearrange
from torch import Tensor

__all__ = [
    "compute_duration_loss",
    "compute_prior_loss",
]


def compute_duration_loss(pred: Tensor, target: Tensor, token_mask: Tensor) -> Tensor:
    """Duration loss between logw

    Args:
        pred: predicted logw, shaped (batch_size, n_tokens)
        target: target logw, shaped (batch_size, n_tokens)
        token_mask: length clipper, shaped (batch_size, n_tokens)

    Returns:
        loss: = (pred - target)^2
    """
    return ((pred - target).square() * token_mask).sum() / token_mask.sum()


def compute_prior_loss(pred: Tensor, target: Tensor, frame_mask: Tensor) -> Tensor:
    """Prior loss between mel

    Suppose prior follows N(pred, I),
    then prior loss is negative log likelihood.
    (But already, pred and target are log mel; ref: mel_spectrogram)

    Args:
        pred: predicted mel, shaped (batch_size, n_mels, n_frames)
        target: target mel, shaped (batch_size, n_mels, n_frames)
        frame_mask: length clipper, shaped (batch_size, n_frames)

    Returns:
        loss: = (pred - target)^2 + log(2pi)
    """
    frame_mask = rearrange(frame_mask, "b f -> b 1 f")
    return (
        0.5
        * (((pred - target).square() + math.log(2 * math.pi)) * frame_mask).sum()
        / (frame_mask.sum() * target.size(1))
    )

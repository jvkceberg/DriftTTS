import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = ["apply_segment_mask", "segment_mask"]


def segment_mask(
    frame_mask: Tensor,
    seg_size: int,
) -> Tensor:
    """Sample a random segment as a mask.

    Same structure needed, so masking is the easist way!

    Args:
        frame_mask (Tensor):
            mask for validity,
            shaped (batch_size, n_frames)
        seg_size (int):
            size of segment from mel.

    Returns:
        Bool Tensor shaped (batch_size, max(n_frames, seg_size)).
    """
    n_frames = max(frame_mask.size(-1), seg_size)

    frame_lengths = frame_mask.sum(dim=-1, keepdim=True)
    max_offset = (frame_lengths - seg_size).clamp(min=0)
    offset = (
        (torch.rand_like(max_offset, dtype=torch.float) * (max_offset + 1))
        .long()
        .clamp(max=max_offset)
    )

    positions = torch.arange(n_frames, device=frame_mask.device)
    return (positions >= offset) & (positions < offset + seg_size)


def apply_segment_mask(x: Tensor, seg_mask: Tensor) -> Tensor:
    """Cut the sampled segment out of `x`.

    Args:
        x (Tensor):
            tensor on the frame axis,
            shaped (batch_size, channels, n_frames)
        seg_mask (Tensor):
            segment mask from `segment_mask`,
            shaped (batch_size, n_frames)

    Returns:
        Tensor shaped (batch_size, channels, seg_size),
        zero-padded where `x` is shorter than the segment.
    """
    n_frames = seg_mask.size(-1)
    if x.size(-1) < n_frames:
        x = F.pad(x, (0, n_frames - x.size(-1)))

    seg_mask = seg_mask.unsqueeze(1).expand_as(x)
    return x.masked_select(seg_mask).view(*x.shape[:-1], -1)

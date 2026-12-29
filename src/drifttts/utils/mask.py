import torch
from torch import Tensor


def sequence_mask(lengths: Tensor, max_length: int | None = None) -> Tensor:
    if max_length is None:
        max_length = int(lengths.max().item())
    positions = torch.arange(max_length, dtype=lengths.dtype, device=lengths.device)
    return positions.unsqueeze(0) < lengths.unsqueeze(1)


def permitted_max_length(max_length: int, n_hiddens: int = 2) -> int:
    factor = 1 << (n_hiddens - 1)
    return (max_length + factor - 1) // factor * factor

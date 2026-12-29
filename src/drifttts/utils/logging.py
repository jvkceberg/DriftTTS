"""Plots for training logs."""

from collections.abc import Mapping
from io import BytesIO

import torch
from matplotlib.figure import Figure
from PIL import Image
from torch import Tensor

__all__ = [
    "plot_alignment",
    "plot_mels",
    "render",
]


def plot_mels(mels: Mapping[str, Tensor]) -> Figure:
    reference = next(iter(mels.values()))
    vmin, vmax = float(reference.min()), float(reference.max())

    figure = Figure(figsize=(12, 3 * len(mels)))
    axes = figure.subplots(len(mels), 1, squeeze=False)[:, 0]

    for axis, (name, mel) in zip(axes, mels.items(), strict=True):
        image = axis.imshow(
            mel.detach().float().cpu().numpy(),
            aspect="auto",
            origin="lower",
            interpolation="none",
            cmap="magma",
            vmin=vmin,
            vmax=vmax,
        )
        figure.colorbar(image, ax=axis)
        axis.set_ylabel(name)

    figure.tight_layout()
    return figure


def plot_alignment(durations: Tensor) -> Figure:
    ends = durations.cumsum(dim=-1)
    frames = torch.arange(int(ends[-1]), device=durations.device)
    path = ((ends - durations).unsqueeze(-1) <= frames) & (frames < ends.unsqueeze(-1))

    figure = Figure(figsize=(12, 3))
    axis = figure.subplots()

    image = axis.imshow(
        path.detach().float().cpu().numpy(),
        aspect="auto",
        origin="lower",
        interpolation="none",
        cmap="magma",
    )
    figure.colorbar(image, ax=axis)

    figure.tight_layout()
    return figure


def render(figure: Figure) -> Image.Image:
    buffer = BytesIO()
    figure.savefig(buffer, format="png")
    buffer.seek(0)
    return Image.open(buffer)

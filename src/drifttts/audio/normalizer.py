from abc import ABC, abstractmethod

import torch
from reprise import Trackable
from torch import Tensor, nn


class Normalizer(Trackable, nn.Module, ABC):
    @abstractmethod
    def normalize(self, latent: Tensor) -> Tensor: ...

    @abstractmethod
    def denormalize(self, latent: Tensor) -> Tensor: ...


class Standardize(Normalizer):
    mean: Tensor
    std: Tensor

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.zeros(()))
        self.register_buffer("std", torch.ones(()))

    def normalize(self, latent: Tensor) -> Tensor:
        return (latent - self.mean) / self.std

    def denormalize(self, latent: Tensor) -> Tensor:
        return latent * self.std + self.mean

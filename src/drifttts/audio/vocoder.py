from abc import ABC, abstractmethod

from reprise import Trackable
from torch import Tensor, nn


class Vocoder(Trackable, nn.Module, ABC):
    sample_rate: int

    @abstractmethod
    def forward(self, x: Tensor) -> Tensor: ...

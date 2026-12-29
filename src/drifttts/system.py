from abc import ABC, abstractmethod

import lightning.pytorch as L
from reprise import Trackable
from torch import Tensor, nn

from drifttts.audio import LatentTransform, Normalizer, Vocoder
from drifttts.text import Tokenizer


class AcousticModel(Trackable, L.LightningModule):
    tokenizer: Tokenizer
    latent_transform: LatentTransform
    normalizer: Normalizer


class Synthesizer(Trackable, nn.Module, ABC):
    tokenizer: Tokenizer
    vocoder: Vocoder

    @abstractmethod
    def forward(
        self,
        text: str,
        scalar: float = 1.0,
        speaker_id: int = 0,
    ) -> Tensor: ...

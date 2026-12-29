from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path
from typing import NamedTuple, cast

import lightning.pytorch as L
import torch
from reprise import Trackable
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from drifttts.system import AcousticModel

from .cache import Cache, Sample


class Batch(NamedTuple):
    latent: Tensor
    latent_lengths: Tensor
    token_ids: Tensor
    token_lengths: Tensor
    speaker_id: Tensor

    @classmethod
    def collate(cls, samples: list[Sample]) -> Batch:
        latents = [sample.latent.transpose(0, 1) for sample in samples]
        token_ids = [sample.token_ids for sample in samples]
        return cls(
            latent=pad_sequence(latents, batch_first=True).transpose(1, 2),
            latent_lengths=torch.tensor([latent.size(0) for latent in latents]),
            token_ids=pad_sequence(token_ids, batch_first=True),
            token_lengths=torch.tensor([tokens.size(0) for tokens in token_ids]),
            speaker_id=torch.tensor([sample.speaker_id for sample in samples]),
        )


class SpeechDataModule(Trackable, L.LightningDataModule, ABC):
    def __init__(
        self,
        root: str | Path = "data",
        batch_size: int = 32,
        num_workers: int = 4,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.batch_size = batch_size
        self.num_workers = num_workers

    @property
    @abstractmethod
    def splits(self) -> tuple[str, ...]: ...

    @property
    @abstractmethod
    def speakers(self) -> int: ...

    @abstractmethod
    def download(self) -> None: ...

    @abstractmethod
    def utterances(self, split: str) -> Iterator[tuple[Tensor, str, int]]: ...

    @property
    def model(self) -> AcousticModel:
        if self.trainer is None:
            raise RuntimeError(
                f"{type(self).__qualname__} is not attached to a Trainer."
            )
        return cast(AcousticModel, self.trainer.lightning_module)

    @property
    def cache(self) -> Cache:
        return Cache(
            self.root / "cache" / type(self).__name__,
            self.model.tokenizer,
            self.model.latent_transform,
        )

    def prepare_data(self) -> None:
        self.download()
        if not self.cache.exists():
            self.cache.build({split: self.utterances(split) for split in self.splits})

    def train_dataloader(self) -> DataLoader:
        return self._dataloader("train")

    def val_dataloader(self) -> DataLoader | list:
        return self._dataloader("val") if "val" in self.splits else []

    def test_dataloader(self) -> DataLoader | list:
        return self._dataloader("test") if "test" in self.splits else []

    def _dataloader(self, split: str) -> DataLoader:
        return DataLoader(
            self.cache.dataset(split),
            batch_size=self.batch_size,
            shuffle=split == "train",
            num_workers=self.num_workers,
            drop_last=split == "train",
            persistent_workers=self.num_workers > 0,
            multiprocessing_context="spawn" if self.num_workers > 0 else None,
            collate_fn=Batch.collate,
        )

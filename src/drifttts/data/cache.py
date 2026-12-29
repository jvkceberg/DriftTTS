import hashlib
import json
import shutil
from collections.abc import Iterable, Mapping
from functools import cached_property
from pathlib import Path
from typing import NamedTuple

import torch
from reprise.manifest import TrackableSpec
from torch import Tensor
from torch.utils.data import Dataset
from tqdm import tqdm

from drifttts.audio import LatentTransform
from drifttts.text import Tokenizer


class Sample(NamedTuple):
    latent: Tensor
    token_ids: Tensor
    speaker_id: int = 0


class _CachedDataset(Dataset[Sample]):
    def __init__(self, files: list[Path]) -> None:
        self.files = files

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> Sample:
        return Sample(*torch.load(self.files[index]))


class Cache:
    def __init__(
        self,
        root: Path,
        tokenizer: Tokenizer,
        latent_transform: LatentTransform,
    ) -> None:
        self.root = root
        self.tokenizer = tokenizer
        self.latent_transform = latent_transform

    @cached_property
    def path(self) -> Path:
        specs = [
            TrackableSpec.of(self.tokenizer).model_dump(mode="json"),
            TrackableSpec.of(self.latent_transform).model_dump(mode="json"),
        ]
        digest = hashlib.sha256(json.dumps(specs, sort_keys=True).encode())
        return self.root / digest.hexdigest()[:12]

    def exists(self) -> bool:
        return self.path.is_dir()

    def build(
        self,
        utterances: Mapping[str, Iterable[tuple[Tensor, str, int]]],
    ) -> None:
        partial = self.path.with_name(f"{self.path.name}.partial")
        shutil.rmtree(partial, ignore_errors=True)

        for split, pairs in utterances.items():
            (partial / split).mkdir(parents=True)
            for index, (waveform, text, speaker_id) in enumerate(
                tqdm(pairs, desc=split)
            ):
                latent = self.latent_transform(waveform).squeeze(0)
                token_ids = torch.tensor(self.tokenizer.encode(text))
                torch.save(
                    (latent, token_ids, speaker_id),
                    partial / split / f"{index}.pt",
                )

        partial.rename(self.path)

    def dataset(self, split: str) -> Dataset[Sample]:
        return _CachedDataset(sorted((self.path / split).glob("*.pt")))

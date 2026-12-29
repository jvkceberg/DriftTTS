import csv
import shutil
from collections.abc import Iterator
from pathlib import Path

import torchaudio
from einops import reduce
from huggingface_hub import hf_hub_download
from torch import Tensor
from torchaudio.datasets import LJSPEECH

from .datamodule import SpeechDataModule


class LJSpeech(SpeechDataModule):
    @property
    def splits(self) -> tuple[str, ...]:
        return ("train", "val", "test")

    @property
    def speakers(self) -> int:
        return 1

    @property
    def base(self) -> Path:
        return self.root / "LJSpeech-1.1"

    def download(self) -> None:
        if not (self.base / "metadata.csv").is_file():
            LJSPEECH(self.root, download=True)
        for split in self.splits:
            if not self._filelist(split).is_file():
                shutil.copy(
                    hf_hub_download(
                        "jvkceberg/DriftTTS", f"data/LJSpeech-1.1/{split}.txt"
                    ),
                    self._filelist(split),
                )

    def utterances(self, split: str) -> Iterator[tuple[Tensor, str, int]]:
        with self._filelist(split).open() as f:
            names = {Path(line.partition("|")[0]).stem for line in f if line.strip()}
        sample_rate = self.model.latent_transform.sample_rate

        with (self.base / "metadata.csv").open() as f:
            for name, _, transcript in csv.reader(
                f,
                delimiter="|",
                quoting=csv.QUOTE_NONE,
            ):
                if name not in names:
                    continue

                waveform, rate = torchaudio.load(self.base / "wavs" / f"{name}.wav")
                if rate != sample_rate:
                    raise ValueError(
                        f"Expected {sample_rate} Hz for {name}, but found {rate} Hz."
                    )
                yield reduce(waveform, "c t -> 1 t", "mean"), transcript, 0

    def _filelist(self, split: str) -> Path:
        return self.base / f"{split}.txt"

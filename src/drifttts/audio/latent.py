from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F
import torchaudio
from reprise import Trackable
from torch import Tensor, hann_window


class LatentTransform(Trackable, ABC):
    sample_rate: int
    channels: int

    @abstractmethod
    def __call__(self, waveform: Tensor) -> Tensor: ...


class MelSpectrogram(LatentTransform):
    def __init__(
        self,
        sample_rate: int = 22050,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: int = 1024,
        n_mels: int = 80,
        f_min: float = 0.0,
        f_max: float = 8000.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.channels = n_mels
        self.f_min = f_min
        self.f_max = f_max

        self.spectrogram = torchaudio.transforms.Spectrogram(
            n_fft=n_fft,
            hop_length=hop_length,
            win_length=win_length,
            power=None,
            normalized=False,
            window_fn=hann_window,
            center=False,
            pad_mode="reflect",
            onesided=True,
        )
        self.mel_scale = torchaudio.transforms.MelScale(
            n_mels=n_mels,
            sample_rate=sample_rate,
            f_min=f_min,
            f_max=f_max,
            n_stft=n_fft // 2 + 1,
            norm="slaney",
            mel_scale="slaney",
        )

    def __call__(self, waveform: Tensor) -> Tensor:
        if waveform.ndim != 2:
            raise ValueError(
                "Expected waveform shape (batch_size, n_samples), "
                f"but got {tuple(waveform.shape)}"
            )

        pad_size = (self.n_fft - self.hop_length) // 2
        waveform = F.pad(
            waveform.unsqueeze(1),
            (pad_size, pad_size),
            mode="reflect",
        ).squeeze(1)

        stft = self.spectrogram.to(waveform)(waveform)
        magnitude = torch.sqrt(stft.real.square() + stft.imag.square() + 1e-9)

        mel = self.mel_scale.to(waveform)(magnitude)
        return torch.log(torch.clamp(mel, min=1e-5))

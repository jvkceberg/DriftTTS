from pathlib import Path

import torch
import torchaudio
from reprise import Manifest, Scope

from drifttts.audio import HiFiGAN
from drifttts.system import Synthesizer


class InferenceScope(Scope):
    synthesizer: Synthesizer


def inference(
    synthesizer: Path,
    text: str,
    *,
    vocoder: Path = Path("ckpts/LJ_V1/generator_v1"),
    output: Path = Path("output.wav"),
    scalar: float = 1.0,
    speaker_id: int = 0,
    device: str | None = None,
) -> None:
    """Text to speech

    Args:
        synthesizer: deployed model directory (ckpts/drifttts/inference)
        text: text to synthesize
        vocoder: HiFiGAN generator ckpt
        output: path to output wav
        scalar: duration scalar, bigger is slower
        speaker_id: speaker index, only for multi-speaker models
        device: defaults to cuda if available
    """
    # tip: (scalar of 0.95 is adequate for deployed duration predictor)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    model = (
        Manifest.load(synthesizer / "manifest.yaml")
        .reconstruct(InferenceScope)
        .synthesizer
    )
    state = torch.load(synthesizer / "checkpoint.pt", map_location="cpu")
    generator = HiFiGAN.load(vocoder)
    model.load_state_dict(
        state | {f"vocoder.{key}": value for key, value in generator.items()}
    )
    if isinstance(model.vocoder, HiFiGAN):
        model.vocoder.remove_weight_norm()
    model.to(device).eval()

    with torch.inference_mode():
        waveform = model(text, scalar=scalar, speaker_id=speaker_id)

    torchaudio.save(output, waveform[0].cpu(), model.vocoder.sample_rate)

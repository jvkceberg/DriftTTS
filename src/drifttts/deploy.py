from pathlib import Path

import torch
from reprise import Manifest, Scope, Trackable

from drifttts.inference import InferenceScope
from drifttts.system import AcousticModel, Synthesizer


class Deployer(Trackable):
    def __init__(self, synthesizer: Synthesizer) -> None:
        self.synthesizer = synthesizer

    def deploy(self, model: AcousticModel, output_dir: Path) -> None:
        # 1. copy weights
        keys = self.synthesizer.state_dict().keys()
        missing, _ = self.synthesizer.load_state_dict(
            {key: value for key, value in model.state_dict().items() if key in keys},
            strict=False,
        )
        if any(not key.startswith("vocoder.") for key in missing):
            raise KeyError(f"{type(model).__qualname__} lacks {missing}")

        # 2. save manifest
        output_dir.mkdir(parents=True, exist_ok=True)
        Manifest.of(InferenceScope(synthesizer=self.synthesizer)).save(
            output_dir / "manifest.yaml"
        )

        # 3. save weights without vocoder
        torch.save(
            {
                key: value
                for key, value in self.synthesizer.state_dict().items()
                if not key.startswith("vocoder.")
            },
            output_dir / "checkpoint.pt",
        )


class DeployScope(Scope):
    model: AcousticModel
    deployer: Deployer


def deploy(
    model: Path,
    *,
    checkpoint: Path | None = None,
    output: Path | None = None,
) -> None:
    """Export manifest.yaml and checkpoint.pt for inference

    Args:
        model: model directory
        checkpoint: exact model ckpts, defaults to last.ckpt
        output: where to save synthesizer, defaults to model/inference

    If checkpoint is given, output should be also given to avoid confusion.
    """
    if checkpoint is None:
        checkpoint = model / "checkpoints" / "last.ckpt"
        output = output or model / "inference"
    elif output is None:
        raise ValueError("`output` is required with `checkpoint`.")

    scope = Manifest.load(model / "manifest.yaml").reconstruct(DeployScope)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    scope.model.load_state_dict(state["state_dict"])
    scope.deployer.deploy(scope.model, output)

from __future__ import annotations

import datetime
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast

import lightning.pytorch as L
import torch
import wandb
from lightning.fabric.utilities import rank_zero_info, rank_zero_warn
from lightning.fabric.utilities.seed import _collect_rng_states, _set_rng_states
from lightning.pytorch.callbacks import EMAWeightAveraging, ModelCheckpoint
from lightning.pytorch.loggers import WandbLogger
from lightning.pytorch.utilities import rank_zero_only
from numpy import ndarray
from PIL import Image
from reprise import Manifest, Scope, Trackable

from drifttts.audio import HiFiGAN, MelSpectrogram, Standardize, Vocoder
from drifttts.data import Batch, LJSpeech, SpeechDataModule
from drifttts.deploy import Deployer
from drifttts.models import (
    Decoder,
    DriftTTS,
    DriftTTSInference,
    DurationPredictor,
    MAEResNet,
    SpeakerEmbedding,
    TextEncoder,
)
from drifttts.text import EspeakG2P, IPATokenizer
from drifttts.utils import plot_alignment, plot_mels, render


class TrainerArgs(Trackable):
    def __init__(
        self,
        seed: int = 42,
        max_epochs: int = 2000,
        precision: Literal[64, 32, 16, "bf16"] = 32,
        gradient_clip_val: float = 5.0,
        log_every_n_steps: int = 10,
        check_val_every_n_epoch: int = 5,
        deterministic: bool = False,
    ) -> None:
        self.seed = seed
        self.max_epochs = max_epochs
        self.precision = precision
        self.gradient_clip_val = gradient_clip_val
        self.log_every_n_steps = log_every_n_steps
        self.check_val_every_n_epoch = check_val_every_n_epoch
        self.deterministic = deterministic

    def build(
        self,
        logger: WandbLogger,
        callbacks: Sequence[L.Callback] = (),
    ) -> L.Trainer:
        return L.Trainer(
            accelerator="gpu",  # Can only use CUDA! (super_monotonic_align)
            strategy="auto",
            devices="auto",
            precision=self.precision,
            max_epochs=self.max_epochs,
            gradient_clip_val=self.gradient_clip_val,
            gradient_clip_algorithm="norm",
            num_sanity_val_steps=0,  # TTS struggles with validation...
            check_val_every_n_epoch=self.check_val_every_n_epoch,
            log_every_n_steps=self.log_every_n_steps,
            enable_model_summary=True,
            deterministic=self.deterministic,
            logger=logger,
            callbacks=list(callbacks),
        )


class Wandb(Trackable, WandbLogger):
    def __init__(
        self,
        save_dir: str | Path,
        project: str = "drifttts",
        entity: str | None = None,
        name: str | None = None,
        mode: Literal["online", "offline", "disabled"] = "online",
        id: str | None = None,
    ) -> None:
        if mode == "online" and not wandb.login(verify=False, prompt=False):
            rank_zero_info("W&B is not logged in, logging offline instead.")
            mode = "offline"
        super().__init__(
            save_dir=save_dir,
            project=project,
            entity=entity,
            name=name,
            mode=mode,
            id=id,
        )


class EMA(Trackable, EMAWeightAveraging):
    def __init__(self, decay: float = 0.999) -> None:
        super().__init__(decay=decay)


class Checkpoint(Trackable, ModelCheckpoint):
    def __init__(
        self,
        dirpath: str | Path,
        filename: str | None = None,
        save_last: bool | None = None,
        save_top_k: int = 1,
        every_n_epochs: int | None = None,
        save_on_exception: bool = False,
    ) -> None:
        super().__init__(
            dirpath=dirpath,
            filename=filename,
            save_last=save_last,
            save_top_k=save_top_k,
            every_n_epochs=every_n_epochs,
            save_on_exception=save_on_exception,
        )


class RNGStates(Trackable, L.Callback):
    def __init__(self) -> None:
        super().__init__()

    def on_save_checkpoint(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        checkpoint: dict[str, Any],
    ) -> None:
        checkpoint["rng_states"] = _collect_rng_states()

    def on_load_checkpoint(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        checkpoint: dict[str, Any],
    ) -> None:
        # When GPU counts are different (reproducibility broken)
        states = dict(checkpoint["rng_states"])
        if (saved := len(states["torch.cuda"])) != (
            visible := torch.cuda.device_count()
        ):
            message = (
                f"Checkpoint was saved with {saved} GPU(s), but {visible} visible now. "
                "Training can continue, but is not reproducible."
            )
            if torch.are_deterministic_algorithms_enabled():
                raise RuntimeError(message)
            rank_zero_warn(message)
            states["torch.cuda"] = states["torch.cuda"][:visible]

        _set_rng_states(states)


class NormalizerStats(Trackable, L.Callback):
    def __init__(self) -> None:
        super().__init__()

    def setup(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        stage: str,
    ) -> None:
        if stage != "fit" or trainer.ckpt_path is not None:
            return

        normalizer = cast(DriftTTS, pl_module).normalizer
        if not isinstance(normalizer, Standardize):
            raise TypeError(
                f"{type(self).__qualname__} only fills `Standardize`, "
                f"not {type(normalizer).__qualname__}"
            )

        datamodule = cast(SpeechDataModule, trainer.datamodule)  # ty: ignore[missing-attribute]
        samples = datamodule.cache.dataset("train")

        total = 0.0
        squared = 0.0
        count = 0.0

        for index in range(len(samples)):  # ty: ignore[invalid-argument-type]
            latent, *_ = samples[index]
            total += latent.sum().item()
            squared += latent.square().sum().item()
            count += latent.numel()

        mu = total / count
        std = (squared / count - mu**2) ** 0.5

        normalizer.mean.fill_(mu)
        normalizer.std.fill_(std)


class SampleLogger(Trackable, L.Callback):
    def __init__(self, vocoder: Vocoder, n_samples: int = 4) -> None:
        super().__init__()
        self.vocoder = vocoder
        self.vocoder.requires_grad_(False)
        self.n_samples = n_samples

    def on_validation_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Batch,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        if batch_idx == 0:
            self._log(trainer, cast(DriftTTS, pl_module), batch, prefix="val")

    def on_test_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Batch,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        if batch_idx == 0:
            self._log(trainer, cast(DriftTTS, pl_module), batch, prefix="test")

    @torch.no_grad()
    def _log(
        self,
        trainer: L.Trainer,
        pl_module: DriftTTS,
        batch: Batch,
        prefix: str,
    ) -> None:
        # 1. samples
        batch = Batch(*(field[: self.n_samples] for field in batch))
        mels, durations = pl_module.samples(batch)

        # 2. vocode & draw mel
        if not trainer.is_global_zero:
            return
        self.vocoder.to(pl_module.device).eval()
        images: list[Image.Image] = []
        alignments: list[Image.Image] = []
        captions: list[str] = []
        audios: dict[str, list[ndarray]] = {
            name: [] for name in ("target", "prior", "decoded", "pred")
        }

        for index, (samples, duration) in enumerate(zip(mels, durations, strict=True)):
            images.append(
                render(plot_mels({name: sample[0] for name, sample in samples.items()}))
            )
            alignments.append(render(plot_alignment(duration)))
            captions.append(f"sample {index}")

            for name, sample in samples.items():
                waveform = self.vocoder(sample)
                audios[name].append(waveform.squeeze().float().cpu().numpy())

        # 3. send to wandb
        logger = cast(WandbLogger, trainer.logger)

        logger.log_image(f"{prefix}/mel", images, caption=captions)
        logger.log_image(f"{prefix}/alignment", alignments, caption=captions)
        for name, waveforms in audios.items():
            logger.log_audio(
                f"{prefix}/audio/{name}",
                waveforms,
                caption=captions,
                sample_rate=[self.vocoder.sample_rate] * len(waveforms),
            )


class TrainingScope(Scope):
    datamodule: SpeechDataModule
    model: DriftTTS
    trainer: TrainerArgs
    logger: Wandb
    ema: EMA
    checkpoint: Checkpoint
    archive: Checkpoint
    rng_states: RNGStates
    sample_logger: SampleLogger
    deployer: Deployer
    normalizer_stats: NormalizerStats


def _fit(scope: TrainingScope, ckpt_path: Path | None = None) -> None:
    # CUDA must be accessible!
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"{__name__} depends on super-monotonic-align, which requires CUDA. "
            "But no CUDA gpu has been found."
        )

    trainer = scope.trainer.build(
        scope.logger,
        callbacks=[
            scope.normalizer_stats,
            scope.ema,
            scope.rng_states,
            scope.sample_logger,
            scope.checkpoint,
            scope.archive,
        ],
    )
    trainer.fit(
        scope.model,
        datamodule=scope.datamodule,
        ckpt_path=ckpt_path,
        weights_only=False,
    )


@rank_zero_only
def _save_manifest(save_dir: Path, scope: TrainingScope) -> None:
    manifest = Manifest.of(scope)
    save_dir.mkdir(parents=True, exist_ok=True)
    manifest.save(save_dir / "manifest.yaml")
    scope.logger.log_hyperparams(manifest.model_dump(mode="json"))


def train(
    output: Path | None = None,
    *,
    vocoder: Path = Path("ckpts/LJ_V1/generator_v1"),
    extractor: Path = Path("ckpts/mel_mae/mae_resnet.pt"),
) -> None:
    """Train on LJSpeech. **CUDA REQUIRED**

    Args:
        output: where to save training, defaults to output/drifttts-{now}
        vocoder: HiFiGAN generator ckpt
        extractor: MAE extractor ckpt
    """
    if output is None:
        now = datetime.datetime.now().isoformat(timespec="seconds")
        output = Path(f"output/drifttts-{now}")

    datamodule = LJSpeech(
        root="data",
        batch_size=64,
        num_workers=8,
    )
    speakers = datamodule.speakers
    trainer_args = TrainerArgs()
    L.seed_everything(trainer_args.seed, workers=datamodule.num_workers > 0)

    tokenizer = IPATokenizer(EspeakG2P("en-us"), add_blank=True)
    normalizer = Standardize()
    text_encoder = TextEncoder(
        token_channels=192,
        out_channels=80,
        n_heads=2,
        n_layers=6,
        kernel_size=3,
        ff_mult=4,
        p_dropout=0.1,
        speakers=speakers,
        speaker_channels=64,
        n_vocab=178,
        duration_predictor=DurationPredictor(
            192 + 64 if speakers > 1 else 192,
            hidden_channels=256,
            kernel_size=3,
            p_dropout=0.1,
        ),
    )
    decoder = Decoder(
        80,
        (256, 256),
        n_heads=2,
        head_dim=64,
        n_blocks=1,
        n_mid_blocks=2,
        ff_mult=4,
        p_dropout=0.05,
        speakers=speakers,
        speaker_channels=64,
    )
    speaker_embedding = SpeakerEmbedding(speakers, 64) if speakers > 1 else None
    vocoder_model = HiFiGAN()

    scope = TrainingScope(
        datamodule=datamodule,
        model=DriftTTS(
            tokenizer=tokenizer,
            latent_transform=MelSpectrogram(),
            normalizer=normalizer,
            text_encoder=text_encoder,
            decoder=decoder,
            extractor=MAEResNet(),
            speaker_embedding=speaker_embedding,
            temperatures=(0.02, 0.05, 0.2),
            seg_size=80,
            lr=1e-4,
            weight_decay=0.01,
        ),
        trainer=trainer_args,
        logger=Wandb(save_dir=output, id=uuid.uuid4().hex),
        ema=EMA(decay=0.999),
        checkpoint=Checkpoint(
            dirpath=output / "checkpoints",
            save_last=True,
            save_top_k=1,
            every_n_epochs=1,
            save_on_exception=True,
        ),
        archive=Checkpoint(
            dirpath=output / "checkpoints",
            filename="archive-{epoch}-{step}",
            save_last=False,
            save_top_k=-1,
            every_n_epochs=50,
        ),
        rng_states=RNGStates(),
        sample_logger=SampleLogger(vocoder=vocoder_model, n_samples=4),
        deployer=Deployer(
            synthesizer=DriftTTSInference(
                tokenizer=tokenizer,
                normalizer=normalizer,
                text_encoder=text_encoder,
                decoder=decoder,
                vocoder=vocoder_model,
                speaker_embedding=speaker_embedding,
            ),
        ),
        normalizer_stats=NormalizerStats(),
    )

    scope.sample_logger.vocoder.load_state_dict(HiFiGAN.load(vocoder))
    scope.model.extractor.load_state_dict(torch.load(extractor))

    _save_manifest(output, scope)
    _fit(scope)


def resume(
    model: Path,
    *,
    vocoder: Path = Path("ckpts/LJ_V1/generator_v1"),
) -> None:
    """Resume from last.ckpt. **CUDA REQUIRED**

    Args:
        model: (stopped) training model directory
        vocoder: HiFiGAN generator
    """
    if not model.is_dir():
        raise RuntimeError(f"Not an experiment directory: {model}")

    ckpt_path = model / "checkpoints" / "last.ckpt"
    if not ckpt_path.is_file():
        raise RuntimeError(f"Nothing to resume from: {ckpt_path}")

    scope = Manifest.load(model / "manifest.yaml").reconstruct(TrainingScope)
    L.seed_everything(scope.trainer.seed, workers=scope.datamodule.num_workers > 0)
    scope.sample_logger.vocoder.load_state_dict(HiFiGAN.load(vocoder))
    _fit(scope, ckpt_path)

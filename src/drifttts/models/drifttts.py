from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.optim import AdamW, Optimizer

from drifttts.audio import LatentTransform, Normalizer, Vocoder
from drifttts.data import Batch
from drifttts.system import AcousticModel, Synthesizer
from drifttts.text import Tokenizer
from drifttts.utils import (
    apply_segment_mask,
    compute_drifting,
    compute_duration_loss,
    compute_prior_loss,
    permitted_max_length,
    segment_mask,
    sequence_mask,
)

from .aligner import SuperMAS
from .decoder import Decoder
from .extractor import Extractor
from .modules import SpeakerEmbedding
from .text_encoder import TextEncoder

# Fraction of the batch whose self-negative is replaced with its prior
# segment (the MAS-aligned encoder output).
PRIOR_NEGATIVE_RATE = 0.0
# DETAILS:
# Originally, this method was used because it was expected to improve performance.
# It does improve it slightly, but our ablation before the paper had a small logic error
# and showed no difference, so we removed it from the paper. The released model was
# trained with 0.1. If you want to follow the paper, we recommend using 0.


class DriftTTSInference(Synthesizer):
    def __init__(
        self,
        tokenizer: Tokenizer,
        normalizer: Normalizer,
        text_encoder: TextEncoder,
        decoder: Decoder,
        vocoder: Vocoder,
        speaker_embedding: SpeakerEmbedding | None = None,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.normalizer = normalizer
        self.text_encoder = text_encoder
        self.decoder = decoder
        self.vocoder = vocoder
        self.speaker_embedding = speaker_embedding

    def forward(self, text: str, scalar: float = 1.0, speaker_id: int = 0) -> Tensor:
        device = next(self.parameters()).device
        token_ids = torch.tensor([self.tokenizer.encode(text)], device=device)
        token_mask = torch.ones_like(token_ids, dtype=torch.bool)

        speaker_embs = None
        if self.speaker_embedding is not None:
            speaker_embs = self.speaker_embedding(
                torch.tensor([speaker_id], device=device)
            )

        mu, _ = self.text_encoder(token_ids, token_mask, speaker_embs, scalar=scalar)

        aligner = self.text_encoder.duration_predictor
        features = aligner.extend(mu)

        max_length = permitted_max_length(features.size(-1), self.decoder.n_hiddens)
        features = F.pad(features, (0, max_length - features.size(-1)))
        frame_mask = sequence_mask(aligner.durations.sum(dim=-1), max_length)

        noise = torch.randn_like(features)
        latent = self.decoder(noise, features, frame_mask, speaker_embs)

        return self.vocoder(self.normalizer.denormalize(latent))


class DriftTTS(AcousticModel):
    def __init__(
        self,
        tokenizer: Tokenizer,
        latent_transform: LatentTransform,
        normalizer: Normalizer,
        text_encoder: TextEncoder,
        decoder: Decoder,
        extractor: Extractor,
        speaker_embedding: SpeakerEmbedding | None = None,
        temperatures: Sequence[float] = (0.02, 0.05, 0.2),
        seg_size: int = 80,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
    ) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.latent_transform = latent_transform
        self.normalizer = normalizer
        self.text_encoder = text_encoder
        self.decoder = decoder
        self.aligner = SuperMAS()
        self.extractor = extractor
        self.extractor.requires_grad_(False)
        self.speaker_embedding = speaker_embedding
        self.temperatures = temperatures
        self.seg_size = seg_size
        self.lr = lr
        self.weight_decay = weight_decay

    def train(self, mode: bool = True) -> DriftTTS:
        super().train(mode)
        self.extractor.eval()
        return self

    def training_step(self, batch: Batch, _) -> Tensor:
        losses = self._compute_losses(batch)
        self.log_dict(
            {f"train/{name}": loss for name, loss in losses.items()},
            on_step=True,
            on_epoch=True,
            sync_dist=True,
        )
        return losses["loss"]

    def validation_step(self, batch: Batch, _) -> None:
        self._evaluate(batch, prefix="val")

    def test_step(self, batch: Batch, _) -> None:
        self._evaluate(batch, prefix="test")

    def _evaluate(self, batch: Batch, prefix: str) -> None:
        losses = self._compute_losses(batch)
        self.log_dict(
            {f"{prefix}/{name}": loss for name, loss in losses.items()},
            on_step=False,
            on_epoch=True,
            sync_dist=True,
        )

    def _compute_losses(self, batch: Batch) -> dict[str, Tensor]:
        # 0. prepare batch
        max_length = permitted_max_length(batch.latent.size(-1), self.decoder.n_hiddens)
        target = F.pad(batch.latent, (0, max_length - batch.latent.size(-1)))
        target = self.normalizer.normalize(target)
        frame_mask = sequence_mask(batch.latent_lengths, max_length)
        token_ids = batch.token_ids
        token_mask = sequence_mask(batch.token_lengths)
        speaker_embs = None
        if self.speaker_embedding is not None:
            speaker_embs = self.speaker_embedding(batch.speaker_id)

        # 1. produce token from text
        mu, logw = self.text_encoder(token_ids, token_mask, speaker_embs)

        # 2. get alignment releated informations
        target_logw = self.aligner(mu, target, token_mask, frame_mask)
        prior = self.aligner.extend(mu)
        prior = F.pad(prior, (0, max_length - prior.size(-1)))

        duration_loss = compute_duration_loss(
            pred=logw,
            target=target_logw,
            token_mask=token_mask,
        )

        prior_loss = compute_prior_loss(
            pred=prior,
            target=target,
            frame_mask=frame_mask,
        )

        # 3. prepare decoder input: segment
        seg_mask = segment_mask(frame_mask, self.seg_size)
        frame_mask = frame_mask.new_ones(frame_mask.size(0), self.seg_size)
        features = apply_segment_mask(prior, seg_mask)
        noise = torch.randn_like(features)

        # 4. get decoder output
        x = self.decoder(
            noise=noise,
            features=features,
            frame_mask=frame_mask,
            speaker_embs=speaker_embs,
        )

        # 5. prepare drifting
        pos = apply_segment_mask(target, seg_mask)

        x_features = self.extractor(x, frame_mask)
        with torch.no_grad():
            pos_features = self.extractor(pos, frame_mask)
            neg_features, self_neg = self._intercept_prior(
                x_features, features, frame_mask
            )
        drift_loss = x.new_zeros(())

        # 6. compute drifting
        for feature_name in x_features:
            drift_loss += compute_drifting(
                x_features[feature_name].flatten(start_dim=1),
                pos_features[feature_name].flatten(start_dim=1),
                neg=neg_features[feature_name].flatten(start_dim=1),
                temperatures=self.temperatures,
                mask_self=self_neg,
            )

        drift_loss = drift_loss / len(x_features)

        # 7. compute total loss
        return {
            "loss": duration_loss + prior_loss + drift_loss,
            "duration_loss": duration_loss,
            "prior_loss": prior_loss,
            "drift_loss": drift_loss,
        }

    def _intercept_prior(
        self,
        x_features: dict[str, Tensor],
        prior: Tensor,
        frame_mask: Tensor,
    ) -> tuple[dict[str, Tensor], bool | Tensor]:
        n_intercepted = round(PRIOR_NEGATIVE_RATE * prior.size(0))
        if n_intercepted == 0:
            return x_features, True

        intercepted = torch.randperm(prior.size(0), device=prior.device)[:n_intercepted]
        self_neg = frame_mask.new_ones(prior.size(0)).index_fill(0, intercepted, False)
        prior_features = self.extractor(prior[intercepted], frame_mask[intercepted])
        neg_features = {
            name: feature.index_copy(0, intercepted, prior_features[name])
            for name, feature in x_features.items()
        }
        return neg_features, self_neg

    @torch.no_grad()
    def samples(self, batch: Batch) -> tuple[list[dict[str, Tensor]], list[Tensor]]:
        # 1. process batch
        max_length = permitted_max_length(batch.latent.size(-1), self.decoder.n_hiddens)
        target = F.pad(batch.latent, (0, max_length - batch.latent.size(-1)))
        target = self.normalizer.normalize(target)
        frame_mask = sequence_mask(batch.latent_lengths, max_length)
        token_ids = batch.token_ids
        token_mask = sequence_mask(batch.token_lengths, token_ids.size(-1))
        speaker_embs = None
        if self.speaker_embedding is not None:
            speaker_embs = self.speaker_embedding(batch.speaker_id)

        # 2. text encoder
        mu, _ = self.text_encoder(token_ids, token_mask, speaker_embs)
        duration_predictor = self.text_encoder.duration_predictor

        # 3. prior
        self.aligner(mu, target, token_mask, frame_mask)
        prior = self.aligner.extend(mu)
        prior = F.pad(prior, (0, max_length - prior.size(-1)))

        # 4. decoded prior
        decoded = self.decoder(torch.randn_like(prior), prior, frame_mask, speaker_embs)

        # 5. pure prediction
        features = duration_predictor.extend(mu)
        pred_length = permitted_max_length(features.size(-1), self.decoder.n_hiddens)
        features = F.pad(features, (0, pred_length - features.size(-1)))
        pred_durations = duration_predictor.durations
        pred_mask = sequence_mask(pred_durations.sum(dim=-1), pred_length)
        pred = self.decoder(
            torch.randn_like(features),
            features,
            pred_mask,
            speaker_embs,
        )

        # 6. denormalize
        mels: list[dict[str, Tensor]] = []
        durations: list[Tensor] = []

        for index in range(token_ids.size(0)):
            n_tokens = int(batch.token_lengths[index])
            n_frames = int(batch.latent_lengths[index])
            n_pred_frames = int(pred_durations[index].sum())

            samples = {
                "target": target[index, :, :n_frames],
                "prior": prior[index, :, :n_frames],
                "decoded": decoded[index, :, :n_frames],
                "pred": pred[index, :, :n_pred_frames],
            }
            mels.append(
                {
                    name: self.normalizer.denormalize(sample.unsqueeze(0))
                    for name, sample in samples.items()
                }
            )
            durations.append(pred_durations[index, :n_tokens])

        return mels, durations

    def configure_optimizers(self) -> Optimizer:
        parameters = [*self.text_encoder.parameters(), *self.decoder.parameters()]
        if self.speaker_embedding is not None:
            parameters += self.speaker_embedding.parameters()
        return AdamW(
            parameters,
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

"""Feature-wise drifting."""

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

__all__ = ["compute_drifting"]


def compute_drifting(
    x: Tensor,
    pos: Tensor,
    neg: Tensor,
    temperatures: Sequence[float] = (0.02, 0.05, 0.2),
    mask_self: bool | Tensor = True,
    decay: float = 1.0,
) -> Tensor:
    # for simplicity:
    #   n_samples ~ P
    #   channels ~ C

    with torch.no_grad():
        # 1. compute pairwise distance
        dist_pos = torch.cdist(x, pos, p=2)  # (P, Pp)
        dist_neg = torch.cdist(x, neg, p=2)  # (P, Pq)

        # 2. feature normalization
        # dist: (P, Pp + Pq)
        # E[||x/scale - y/scale||] = E[||x-y||]/scale
        scale = (
            1e-6
            + torch.cat([dist_pos, dist_neg], dim=1).mean().item() / x.size(1) ** 0.5
        )
        dist_pos = dist_pos / scale
        dist_neg = dist_neg / scale

        # 3. ignore self (if neg leads with x)
        if mask_self is not False:
            assert neg.size(0) >= x.size(0)
            mask = torch.eye(x.size(0), neg.size(0), device=x.device)
            if isinstance(mask_self, Tensor):
                mask = mask * mask_self.view(-1, 1)
            dist_neg = dist_neg + mask * 1e6

        drifts: list[Tensor] = []

        for tau in temperatures:
            # 4. normalize temperature  (A.6)
            tau = tau * decay * (x.size(1) ** 0.5)

            # 5. compute logits
            # logit := -1/t * ||x-y||
            logit_pos = -dist_pos / tau  # (P, Pp)
            logit_neg = -dist_neg / tau  # (P, Pq)
            logit = torch.cat([logit_pos, logit_neg], dim=1)  # (P, Pp + Pq)

            # 6. normalize along both dimensions
            # softmax(logit) := 1/Z * exp(-1/t * ||x-y||)
            # therefore, it performs as normalization.
            # additionaly, normalize with x (3.3 .. Kernel)
            # tip: A = k/Z
            affinity_row = logit.softmax(dim=-1)  # normalized with (pos + neg)
            affinity_col = logit.softmax(dim=-2)  # normalized with x
            affinity = (affinity_row * affinity_col) ** 0.5

            # 7. compute weights
            # normalizing with (pos + neg) uses norm neither Ap nor Aq.
            # however, if split, the sum of affinity is just Z*/Z,
            # and each logits are normalized with A::
            #
            #   for given x,
            #
            #       A = [kp / Z :: kq / Z]
            #       Aq.sum = sum(kq / Z) = Zq/Z
            #       Wp = Ap * Aq.sum = [kp * Zq / Z^2]
            #
            #   therefore,
            #
            #       [ Wp*yp - Wq*yq ] = (ZpZq/Z^2) [ kp/Zp*yp - kq/Zq*yq ]
            #       => V = (ZpZq/Z^2) * sum(kp/Zp*yp - kq/Zq*yq)
            #                           ^^^^^^^^^^^^^^^^^^^^^^^^ Eq.11
            affinity_pos = affinity[:, : pos.size(0)]  # (P, Pp)
            affinity_neg = affinity[:, pos.size(0) :]  # (P, Pq)
            weight_pos = affinity_pos * affinity_neg.sum(dim=1, keepdim=True)
            weight_neg = affinity_neg * affinity_pos.sum(dim=1, keepdim=True)

            # 8. compute drift
            field = weight_pos @ pos - weight_neg @ neg

            # 9. normalize drift - A.6 .. Drift Normalization
            norm = field.double().pow(2).mean().clamp_min(1e-30).sqrt().to(field.dtype)

            drifts.append(field / norm)

    # 10. compute loss (needs grad!)
    x = x / scale
    losses = [F.mse_loss(x, (x + drift).detach()) for drift in drifts]

    return torch.stack(losses).mean()

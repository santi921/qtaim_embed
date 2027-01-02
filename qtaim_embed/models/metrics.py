"""Metrics shared by every LightningModule in the package."""

from typing import Tuple, Union

import torch
from torchmetrics import Metric


class EpochLoss(Metric):
    """Weighted mean of the step losses of an epoch, all-reduced across ranks.

    `compute()` returns `(mean, weight)`. A non-finite step loss reaches the
    mean, so a diverged epoch is reported as such; `weight` is 0 only when the
    epoch saw no batch, which is how callers tell an empty epoch from a NaN
    one. torchmetrics.MeanMetric does neither: by default it drops a NaN
    update (one diverged batch leaves a finite mean of the others), and with
    nan_strategy="disable" it ignores its weights (torchmetrics 1.9.0).
    """

    is_differentiable = False
    higher_is_better = False
    full_state_update = False

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("weight", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, value: torch.Tensor, weight: Union[int, float] = 1.0) -> None:
        self.total += value.detach().to(self.total.dtype) * weight
        self.weight += weight

    def compute(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.total / self.weight, self.weight

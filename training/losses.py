"""Controlled training objectives for CSI reconstruction."""

from __future__ import annotations

from torch import Tensor, nn

from datasets.normalization import ChannelStandardizer
from evaluation.metrics import mean_nmse, per_sample_nmse


class PhysicalDomainNMSELoss(nn.Module):
    """Mean per-sample NMSE in the centered source CSI domain."""

    def __init__(
        self,
        standardizer: ChannelStandardizer,
        source_offset: float = 0.5,
    ) -> None:
        super().__init__()

        self.standardizer = standardizer
        self.source_offset = source_offset

    def forward(
        self,
        prediction: Tensor,
        target: Tensor,
    ) -> Tensor:
        per_sample_values = per_sample_nmse(
            prediction=prediction,
            target=target,
            standardizer=self.standardizer,
            source_offset=self.source_offset,
        )

        return mean_nmse(per_sample_values)

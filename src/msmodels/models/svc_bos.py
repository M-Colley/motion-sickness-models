"""Subjective vertical conflict model of Bos and Bles (1998)."""

from __future__ import annotations

from ..accumulators import HillLag2
from ..base import EQUATIONS, Reference, SicknessModel
from ..registry import register
from ..svc import svc_bos1998

BOS1998 = Reference(
    "bos1998modelling",
    "Bos, J. E., and Bles, W. (1998). Modelling motion sickness and subjective vertical "
    "mismatch detailed for vertical motions. Brain Research Bulletin, 47(5), 537-542.",
    "10.1016/S0361-9230(98)00088-4",
)


@register("svc_bos1998_msi")
def svc_bos1998_msi() -> SicknessModel:
    return SicknessModel(
        name="svc_bos1998_msi",
        drive_stage=svc_bos1998(tau=5.0, kvc=5.0),
        accumulator=HillLag2(b=0.7, n=2.0, tau=720.0, p_max=85.0),
        references=(BOS1998,),
        summary=(
            "Subjective vertical conflict for translational motion: the sensed vertical is "
            "the low-passed specific force (5 s), the internal model is driven by the "
            "integrated conflict (gain 5 per second), followed by Hill saturation and a "
            "12 min second-order lag. Structure, the 5 s time constant, the gain, P = 85 % "
            "and the 12 min lag follow restatements in Wada (2021) and Irmak et al. (2023). "
            "The Hill constant b = 0.7 m/s^2 is recalled from the 1998 paper and was not "
            "verified; the 6DoF successors use 0.5 m/s^2. Angular velocity is ignored."
        ),
        status=EQUATIONS,
    )

"""Net dose with leakage (Kufver and Forstberg 1999; Forstberg 2000)."""

from __future__ import annotations

from ..accumulators import LeakyDose
from ..base import ADAPTED, Reference, Scale, SicknessModel
from ..drives import WeightedAcceleration
from ..registry import register

FORSTBERG2000 = Reference(
    "forstberg2000ride",
    "Forstberg, J. (2000). Ride comfort and motion sickness in tilting trains: human "
    "responses to motion environments in train and simulator experiments. Doctoral thesis, "
    "KTH Royal Institute of Technology, TRITA-FKT Report 2000:28.",
)
KUFVER1999 = Reference(
    "kufver1999net",
    "Kufver, B., and Forstberg, J. (1999). A net dose model for development of nausea. "
    "34th UK Group Meeting on Human Response to Vibration, Dunton, 22-24 September 1999.",
)


@register("netdose_forstberg2000")
def netdose_forstberg2000() -> SicknessModel:
    return SicknessModel(
        name="netdose_forstberg2000",
        drive_stage=WeightedAcceleration(weighting="Wf", axes="xyz"),
        accumulator=LeakyDose(gain=1.0, tau=720.0, scale=Scale.DOSE),
        references=(KUFVER1999, FORSTBERG2000),
        summary=(
            "Net dose dN/dt = C_A A(t) - C_L N with a 12 min leakage time constant. The "
            "motion descriptor A(t) and the constant C_A depend on the application in the "
            "sources. This preset uses the W_f-weighted acceleration magnitude and unit "
            "gain, so the output is a relative dose that needs a fitted scale."
        ),
        status=ADAPTED,
    )

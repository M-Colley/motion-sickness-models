"""Dose-value models of ISO 2631-1:1997 and BS 6841:1987."""

from __future__ import annotations

from ..accumulators import EnergyDose
from ..base import ADAPTED, VERIFIED, Reference, Scale, SicknessModel
from ..drives import WeightedAcceleration
from ..motion import Motion
from ..registry import register

ISO2631 = Reference(
    "iso2631-1-1997",
    "ISO 2631-1:1997. Mechanical vibration and shock: evaluation of human exposure to "
    "whole-body vibration. Part 1: general requirements.",
)
LAWTHER1987 = Reference(
    "lawther1987prediction",
    "Lawther, A., and Griffin, M. J. (1987). Prediction of the incidence of motion sickness "
    "from the magnitude, frequency, and duration of vertical oscillation. Journal of the "
    "Acoustical Society of America, 82(3), 957-966.",
    "10.1121/1.395295",
)

K_M = 1.0 / 3.0
"""ISO 2631-1 Annex D: percent vomiting per unit MSDV_z for unadapted adults."""


def msdv(motion: Motion, axes: str = "z", weighting: str = "Wf") -> float:
    """Motion sickness dose value in m/s^1.5 over the whole record."""
    drive = WeightedAcceleration(weighting=weighting, axes=axes).drive(motion)
    dose, _ = EnergyDose(gain=1.0, scale=Scale.DOSE).run(drive, motion.fs)
    return float(dose[-1])


@register("iso2631_msdv_z")
def iso2631_msdv_z() -> SicknessModel:
    return SicknessModel(
        name="iso2631_msdv_z",
        drive_stage=WeightedAcceleration(weighting="Wf", axes="z"),
        accumulator=EnergyDose(gain=K_M, scale=Scale.MSI),
        references=(ISO2631, LAWTHER1987),
        summary=(
            "ISO 2631-1 motion sickness dose value on the vertical axis, converted to "
            "percent vomiting with K_m = 1/3. Standardised for 0.1 to 0.5 Hz vertical "
            "motion, exposures of 20 min to 6 h, and incidences up to 70 %."
        ),
        status=VERIFIED,
    )


@register("msdv_xyz")
def msdv_xyz() -> SicknessModel:
    return SicknessModel(
        name="msdv_xyz",
        drive_stage=WeightedAcceleration(weighting="Wf", axes="xyz"),
        accumulator=EnergyDose(gain=K_M, scale=Scale.MSI),
        references=(ISO2631,),
        summary=(
            "W_f applied to all three translational axes and combined as a root sum of "
            "squares. This is common practice in road-vehicle studies. ISO 2631-1 defines "
            "W_f for the vertical axis only, so the horizontal use is an extrapolation."
        ),
        status=VERIFIED,
    )


DONOHEW2004 = Reference(
    "donohew2004motion",
    "Donohew, B. E., and Griffin, M. J. (2004). Motion sickness: effect of the frequency of "
    "lateral oscillation. Aviation, Space, and Environmental Medicine, 75(8), 649-656.",
)


@register("msdv_horizontal_donohew2004")
def msdv_horizontal_donohew2004() -> SicknessModel:
    return SicknessModel(
        name="msdv_horizontal_donohew2004",
        drive_stage=WeightedAcceleration(weighting="Wlat", axes="xy"),
        accumulator=EnergyDose(gain=K_M, scale=Scale.MSI),
        references=(DONOHEW2004, ISO2631),
        summary=(
            "Dose value of the horizontal acceleration with a weighting that is flat up to "
            "0.25 Hz and falls at 12 dB per octave above, as Donohew and Griffin (2004) "
            "describe for lateral oscillation. The filter realisation, the use on the "
            "fore-aft axis and the gain K_m borrowed from ISO 2631-1 are implementation "
            "choices."
        ),
        status=ADAPTED,
    )


@register("illness_rating_msdv_z")
def illness_rating_msdv_z() -> SicknessModel:
    return SicknessModel(
        name="illness_rating_msdv_z",
        drive_stage=WeightedAcceleration(weighting="Wf", axes="z"),
        accumulator=EnergyDose(gain=1.0 / 50.0, scale=Scale.ILLNESS_RATING),
        references=(LAWTHER1987,),
        summary=(
            "Lawther and Griffin illness rating (0 to 3) predicted as MSDV_z / 50, fitted "
            "to passenger surveys on ships."
        ),
        status=VERIFIED,
    )

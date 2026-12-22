"""Oman-type accumulation presets with Misery Scale output."""

from __future__ import annotations

from ..accumulators import OmanPower
from ..base import ADAPTED, Reference, SicknessModel
from ..drives import AccelerationEnvelope
from ..registry import register
from ..svc import SVC6DoF

OMAN1990 = Reference(
    "oman1990motion",
    "Oman, C. M. (1990). Motion sickness: a synthesis and evaluation of the sensory conflict "
    "theory. Canadian Journal of Physiology and Pharmacology, 68(2), 294-303.",
    "10.1139/y90-044",
)
IRMAK2021 = Reference(
    "irmak2021objective",
    "Irmak, T., Pool, D. M., and Happee, R. (2021). Objective and subjective responses to "
    "motion sickness: the group and the individual. Experimental Brain Research, 239, 515-531.",
    "10.1007/s00221-020-05986-6",
)
IRMAK2022 = Reference(
    "irmak2022amplitude",
    "Irmak, T., Kotian, V., Happee, R., de Winkel, K. N., and Pool, D. M. (2022). Amplitude "
    "and temporal dynamics of motion sickness. Frontiers in Systems Neuroscience, 16, 866503.",
    "10.3389/fnsys.2022.866503",
)
KOTIAN2025 = Reference(
    "kotian2025personalizing",
    "Kotian, V., Pool, D. M., and Happee, R. (2025). Personalizing motion sickness models: "
    "estimation and statistical modeling of individual-specific parameters. Frontiers in "
    "Systems Neuroscience, 19, 1531795.",
    "10.3389/fnsys.2025.1531795",
)


@register("oman_irmak2022_misc")
def oman_irmak2022_misc() -> SicknessModel:
    return SicknessModel(
        name="oman_irmak2022_misc",
        drive_stage=AccelerationEnvelope(axes="xyz", tau=5.0),
        accumulator=OmanPower(k1=70.8, k2=1.0, tau1=66.2, tau2=502.4, p=0.4),
        references=(OMAN1990, IRMAK2021, IRMAK2022),
        summary=(
            "Oman fast and slow path dynamics with output exponent 0.4, using the group "
            "medians that Irmak et al. (2022) fitted to 0.3 Hz fore-aft oscillation. The "
            "source treats the acceleration amplitude as the conflict. The envelope "
            "detector that extends this to arbitrary motion is an implementation choice."
        ),
        status=ADAPTED,
    )


@register("svc_kotian2025_am0_misc")
def svc_kotian2025_am0_misc() -> SicknessModel:
    return SicknessModel(
        name="svc_kotian2025_am0_misc",
        drive_stage=SVC6DoF(
            ka=0.0,
            kw=0.0,
            kwc=10.0,
            kac=1.0,
            kvc=5.0,
            tau=5.0,
            taud=7.0,
            scc_adaptation=False,
            integral_a=True,
            integral_w=True,
        ),
        accumulator=OmanPower(k1=18.0, k2=90.0, tau1=60.0, tau2=420.0, p=0.4),
        references=(KOTIAN2025, OMAN1990),
        summary=(
            "Group-average model AM0 of Kotian et al. (2025): subjective vertical conflict "
            "with integral feedback and no efference copy, then Oman accumulation with "
            "T1 = 60 s, T2 = 7 T1, K2 = 5 K1 and exponent 0.4. K1 = 18 is their median for "
            "the Car and Simulator dataset. Their medians for NDRT Drive and Slalom Drive are "
            "9 and 2. The placement of the slow-path gain follows the Irmak "
            "form because the source block diagram could not be read symbol by symbol."
        ),
        status=ADAPTED,
    )

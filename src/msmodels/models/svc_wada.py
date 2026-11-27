"""6DoF-SVC presets of the Wada group."""

from __future__ import annotations

from ..accumulators import HillLag2, OmanHill
from ..base import EQUATIONS, VERIFIED, Reference, SicknessModel
from ..registry import register
from ..svc import SVC6DoF

KAMIJI2007 = Reference(
    "kamiji2007modeling",
    "Kamiji, N., Kurata, Y., Wada, T., and Doi, S. (2007). Modeling and validation of "
    "carsickness mechanism. SICE Annual Conference 2007, 1138-1143.",
    "10.1109/SICE.2007.4421156",
)
LIU2022 = Reference(
    "liu2022motion",
    "Liu, H., Inoue, S., and Wada, T. (2022). Motion sickness modeling with visual vertical "
    "estimation and its application to autonomous personal mobility vehicles. IEEE "
    "Intelligent Vehicles Symposium (IV), 1415-1422.",
    "10.1109/IV51971.2022.9827161",
)
INOUE2023 = Reference(
    "inoue2023revisiting",
    "Inoue, S., Liu, H., and Wada, T. (2023). Revisiting motion sickness models based on SVC "
    "theory considering motion perception. SAE Technical Paper 2023-01-0176.",
    "10.4271/2023-01-0176",
)
WADA2025 = Reference(
    "wada2025theoretical",
    "Wada, T., and Bos, J. E. (2025). Theoretical considerations on models of vestibular "
    "self-motion perception as inherent in computational frameworks of motion sickness. "
    "Biological Cybernetics, 119, 22.",
    "10.1007/s00422-025-01018-0",
)
INOUE2025 = Reference(
    "inoue2025construction",
    "Inoue, S., Dang, V. T., Liu, H., and Wada, T. (2025). Construction of a computational "
    "model of individual progression of motion sickness symptoms based on subjective vertical "
    "conflict theory. Experimental Brain Research, 243, 108.",
    "10.1007/s00221-025-07052-5",
)
DANG2026 = Reference(
    "dang2026prediction",
    "Dang, V. T., Bourseul, M., and Wada, T. (2026). Prediction of individual motion sickness "
    "of bus passengers using a 6DoF-SVC model driven by handheld tablet motion during visual "
    "tasks. IEEE Transactions on Intelligent Transportation Systems, 27(10), 13461-13472.",
    "10.1109/TITS.2026.3710322",
)


@register("svc6dof_in1_msi")
def svc6dof_in1_msi() -> SicknessModel:
    return SicknessModel(
        name="svc6dof_in1_msi",
        drive_stage=SVC6DoF(),
        accumulator=HillLag2(b=0.5, n=2.0, tau=720.0, p_max=85.0),
        references=(INOUE2023, WADA2025),
        summary=(
            "6DoF-SVC IN1: vestibular subjective vertical conflict with proportional "
            "feedback of the acceleration and angular velocity conflicts, Hill saturation "
            "and a 12 min second-order lag. Predicts vomiting incidence. Ported from the "
            "authors' MIT-licensed MATLAB code."
        ),
        status=VERIFIED,
    )


@register("svc6dof_in1_omanhill_misc")
def svc6dof_in1_omanhill_misc() -> SicknessModel:
    return SicknessModel(
        name="svc6dof_in1_omanhill_misc",
        drive_stage=SVC6DoF(scc_adaptation=False),
        accumulator=OmanHill(),
        references=(INOUE2025, DANG2026),
        summary=(
            "6DoF-SVC IN1 perception with the two-path OmanHILL accumulation and Misery "
            "Scale output, using the group-averaged parameters of Inoue et al. (2025). "
            "Ported from the authors' MIT-licensed MATLAB code."
        ),
        status=VERIFIED,
    )


@register("svc6dof_in3_msi")
def svc6dof_in3_msi() -> SicknessModel:
    return SicknessModel(
        name="svc6dof_in3_msi",
        drive_stage=SVC6DoF(
            ka=0.1,
            kw=0.8,
            kwc=10.0,
            kac=1.0,
            kvc=5.0,
            tau=5.0,
            taud=7.0,
            scc_adaptation=False,
            integral_a=True,
            integral_w=True,
        ),
        accumulator=HillLag2(b=0.5, n=2.0, tau=720.0, p_max=85.0),
        references=(KAMIJI2007, LIU2022, WADA2025),
        summary=(
            "Original 6DoF-SVC structure with integral feedback of the acceleration, "
            "angular velocity and vertical conflicts (Kamiji et al. 2007; In3 in Wada and "
            "Bos 2025). Parameter values are those attributed to Wada et al. (2018) in "
            "Liu et al. (2022, Table I). The feedback equations were assembled from the "
            "text of the later papers and were not checked against Kamiji et al. (2007)."
        ),
        status=EQUATIONS,
    )

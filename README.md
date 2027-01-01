# motion-sickness-models

Reference implementations of published motion sickness models in Python. Every model is built from the same tested helpers, so the models can be compared, recombined, and fitted on equal terms.

The companion repository [motion-sickness-benchmark](https://github.com/M-Colley/motion-sickness-benchmark) scores these models on open datasets and uses them as virtual passengers for closed-loop optimisation studies.

## Install

```bash
pip install "motion-sickness-models[fast] @ git+https://github.com/M-Colley/motion-sickness-models"
```

For development, clone the repository and run `pip install -e ".[dev]"`.

Python 3.11 or newer, NumPy and SciPy. The optional `bayes` extra installs NumPyro and dynamax for the [state-space model of ratings](#ratings-of-several-persons). The optional `fast` extra installs numba, which compiles the perception kernels and makes them many times faster. Without numba the same code runs in the interpreter and gives identical results.

## Use

```python
import msmodels as ms

# 30 min synthetic urban journey, 20 Hz, x forward, y left, z up, gravity excluded
journey = ms.synth.urban_drive(fs=20.0, duration=1800.0, seed=1)

model = ms.get_model("svc6dof_in1_omanhill_misc")
prediction = model.predict(journey)
print(prediction.scale, prediction.final)  # misc, rating at the end

# Recombine stages: 6DoF-SVC conflict with the Oman accumulation of Kotian et al. (2025)
custom = ms.SicknessModel(
    name="svc_in1_oman",
    drive_stage=ms.svc.SVC6DoF(),
    accumulator=ms.accumulators.OmanPower(k1=18.0, k2=90.0, tau1=60.0, tau2=420.0, p=0.4),
)
```

`python -m msmodels` lists every preset with its sources and verification status.

## Design

Most published models factor into two stages. `SicknessModel` composes one of each.

1. A **drive stage** maps motion to an instantaneous, non-negative scalar: a frequency-weighted acceleration or the magnitude of a sensory conflict.
2. An **accumulator** maps the drive signal to sickness over time.

| drive stage | what it computes |
|---|---|
| `drives.WeightedAcceleration` | magnitude of the frequency-weighted acceleration on chosen axes (`Wf` of ISO 2631-1, `Wlat` after Donohew and Griffin) |
| `drives.AccelerationEnvelope` | equivalent sinusoidal amplitude of the acceleration |
| `svc.SVC6DoF` | subjective vertical conflict in six degrees of freedom, with proportional or integral feedback of the acceleration and angular velocity conflicts |

| accumulator | dynamics | recovery |
|---|---|---|
| `EnergyDose` | `gain * sqrt(integral drive^2 dt)` (MSDV) | none |
| `LeakyDose` | first-order net dose with leakage | exponential |
| `HillLag2` | Hill saturation, then a critically damped second-order lag (Bos and Bles) | second-order |
| `OmanHill` | Hill saturation, slow path that sets the gain of a fast path (Inoue et al.) | two time scales |
| `OmanPower` | slow and fast path with an output power law (Oman; Irmak et al.; Kotian et al.) | two time scales |

Accumulators accept a batch of drive signals of shape `(batch, n)`, so many virtual passengers can be simulated in one call. They can also continue from a saved state, so a drive signal can be accumulated in chunks. A state belongs to one sampling rate and one parameter set. Drive stages keep no state and start from rest in every call, so compute the drive of the whole record first. Parameters are declared with units and fitting bounds (`model.param_specs()`), and `model.with_params(...)` returns a modified copy. Where a source orders two parameters, such as a fast and a slow time constant, `ParamSpec.below` of the lower one names the upper one. Fitting code has to impose that order.

### Conventions

- Body-fixed right-handed frame: x forward, y left, z up (ISO 8855 and the seated basicentric axes of ISO 2631-1).
- `Motion.acc` is the inertial acceleration with gravity excluded, in m/s^2. `Motion.gravity` is the gravitational acceleration in the body frame, `(0, 0, -9.80665)` for an upright body. `Motion.specific_force = acc - gravity` is what an accelerometer reads and equals the gravito-inertial acceleration `f = g + a` of the subjective vertical literature.
- Continuous-time filters are defined once as analog prototypes and discretised with the bilinear transform. Nonlinear perception models are integrated with classical Runge-Kutta and linear interpolation of the input between samples.

## Presets and verification status

| preset | output | status | basis of the implementation |
|---|---|---|---|
| `iso2631_msdv_z` | % vomiting | verified | ISO 2631-1:1997 `W_f` and MSDV. The weighting reproduces the 24 tabulated one-third-octave factors within 1 % (median deviation 0.05 %). |
| `illness_rating_msdv_z` | illness rating 0 to 3 | verified | MSDV_z / 50 (Lawther and Griffin 1987). |
| `msdv_xyz` | % vomiting | adapted | `W_f` on all three axes. The standard defines `W_f` for the vertical axis only. |
| `msdv_horizontal_donohew2004` | % vomiting | adapted | Weighting flat to 0.25 Hz and falling at 12 dB per octave above, as described by Donohew and Griffin (2004). The filter realisation is ours. |
| `netdose_forstberg2000` | relative dose | adapted | Net dose with 12 min leakage (Kufver and Förstberg 1999). The motion descriptor and gain are not fixed by the accessible sources. |
| `mccauley1976_msi` | % vomiting | equations | Closed-form incidence surface for vertical sinusoids. Coefficients as reproduced in the secondary literature. It agrees with ISO 2631-1 within 7 percentage points at 0.167 and 0.2 Hz. |
| `svc_bos1998_msi` | % vomiting | equations | Subjective vertical conflict for translation (Bos and Bles 1998). The simulated conflict matches the analytic transfer function `s / (tau s^2 + s + K)`. The Hill constant is unverified. |
| `svc6dof_in3_msi` | % vomiting | equations | 6DoF-SVC with integral feedback of all three conflicts (Kamiji et al. 2007), parameters attributed to Wada et al. (2018). Assembled from later papers. |
| `svc6dof_in1_msi` | % vomiting | verified | 6DoF-SVC IN1 (Inoue, Liu and Wada 2023). Ported from the authors' MIT-licensed MATLAB code. |
| `svc6dof_in1_omanhill_misc` | MISC | verified | IN1 with OmanHILL accumulation (Inoue et al. 2025). Ported from the authors' MIT-licensed MATLAB code. |
| `oman_irmak2022_misc` | MISC | adapted | Oman dynamics with the group medians of Irmak et al. (2022). The envelope detector for arbitrary motion is ours. |
| `svc_kotian2025_am0_misc` | MISC | adapted | Group-average model AM0 of Kotian et al. (2025). The placement of the slow-path gain follows the Irmak form. |

Status values:

- **verified**: the implementation reproduces an independent reference. For `W_f` this is the table in the standard. For the IN1 models it is a line-by-line port of the authors' MATLAB code (`tests/reference/`), which the library matches to rounding error in Euler mode.
- **equations**: implemented from published equations and checked against analytic results, without an independent numerical reference.
- **adapted**: a published idea with documented implementation choices where the source is silent.

`docs/models.md` gives the equations, parameter provenance, open questions, and the models that are catalogued without an implementation.

### Ratings of several persons

`msmodels.statespace` fits ratings of many journeys at once (extra `bayes`). It is a hierarchical Bayesian version of the leaky dose: every person has a level, the dose is uncertain, and the ratings are ordinal. The forward algorithm gives the exact likelihood on a grid of the latent state. [docs/statespace.md](docs/statespace.md) describes the model, its calibration on simulated studies, and a fit to an open in-car study.

### What is still open

1. The IN1 parity test compares against a Python port of the MATLAB reference, because no MATLAB installation was available. Running `tests/reference/wada_in1_msi/test6dofSVC_IN1_public.m` in MATLAB and comparing `MSIfile.dat` with `wada_port.run_msi` closes that gap.
2. The McCauley coefficients and the Bos and Bles Hill constant need a check against the primary sources (DTIC AD-A024709; Brain Research Bulletin 47(5)). The `W_f` table in the test suite was transcribed without access to the standard document and needs the same check against ISO 2631-1, Table 3.
3. Models that are not implemented because their equations could not be obtained from accessible sources: UniPG (Braccesi and Cianetti 2011), the subjective vertical-horizontal model (Khalid et al. 2011), observer models with sickness output (Irmak et al. 2023; Allred and Clark 2023, 2024), the visual-vestibular extension of Bos et al. (2008), and the road-vehicle predictors of Turner and Griffin (1999) and others. Visual-vertical variants (Liu et al. 2022, 2023) and the learning model of Wada (2021) are specified but not yet implemented.

### A numerical finding

The reference code of the IN1 model integrates with forward Euler at 100 Hz. The vertical-estimate loop of the model is lightly damped near 0.2 Hz, and forward Euler removes damping in proportion to the step. At the 0.2 Hz test condition of the reference script the Euler solution therefore reads 5.0 % above the converged solution of the same equations. The library defaults to Runge-Kutta, which is independent of the sampling rate, and offers `method="euler"` for parity. Parameters that were fitted with the Euler scheme carry this bias.

## Adding a model

Write the drive stage or accumulator as a frozen dataclass, declare parameters with `param(default, lo, hi, unit)`, and register a preset:

```python
from msmodels import SicknessModel, register
from msmodels.base import Reference


@register("my_model")
def my_model() -> SicknessModel:
    return SicknessModel(
        name="my_model",
        drive_stage=...,
        accumulator=...,
        references=(Reference("key", "Author (year). Title. Venue.", "doi"),),
        summary="What the model is and where every constant comes from.",
        status="equations",
    )
```

Add a test that ties the implementation to something published: a tabulated value, an analytic response, or the output of reference code.

## Development

```bash
ruff check --fix . && ruff format .
pytest
```

## Licence and attribution

MIT. `src/msmodels/svc.py` ports state equations from two MIT-licensed repositories by Takahiro Wada ([6DoF-SVC_model-IN1_Vestibular](https://github.com/wachan459/6DoF-SVC_model-IN1_Vestibular), [6DoF-SVC_model_IN1_OmanHILL_MISC](https://github.com/wachan459/6DoF-SVC_model_IN1_OmanHILL_MISC)). Copies of the original files and their licences are in `tests/reference/`.

Cite the original publication of every model you use. `python -m msmodels` prints them, and `CITATION.cff` covers this software.

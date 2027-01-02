# Changelog

## 0.3.0 (2027-01-02)

### Added
- `msmodels.statespace`, a hierarchical Bayesian state-space model of ratings (optional extra `bayes`, NumPyro and dynamax). The latent state is the leaky dose with a personal level, and the forward algorithm gives the exact likelihood of the ordinal ratings on a grid.
- `examples/glasgow_statespace.py` fits the model to the open in-car study of Pöhlmann et al. (2024). `examples/statespace_calibration.py` checks it by simulation-based calibration. `docs/statespace.md` reports both.

## 0.2.1 (2026-12-23)

### Fixed
- The 6DoF-SVC models with integral feedback gave NaN predictions for `kwc` or `kac` above about 56 on records sampled at 20 Hz or below, although the fitting bounds reach 100. The integration step now shrinks with the feedback gains. Predictions with the preset parameters are bit-identical to 0.2.0.
- Accumulators and models accept a chunk or a record without samples. Four of the five accumulators and eleven of the twelve presets raised an error. An empty chunk leaves the state as it is.
- `Motion.crop` returns the samples with `t0 <= t < t1`, as its docstring says. It rounded both bounds to the nearest sample, and a negative `t1` counted from the end of the record. Bounds that equal a sample time give the same samples as before.
- `Motion.resample` keeps a constant gravity constant. It let the gravity of a body at rest oscillate by up to 6.6e-3 m/s^2, which the 6DoF-SVC stage reported as a conflict. Resampled signals change slightly.
- `Motion.resample` reaches the requested rate within 1e-6. A record at 99.96 Hz came out at 9.996 Hz when 10 Hz was requested, and `concatenate` then refused it. A record of one sample no longer raises an error.
- `synth.urban_drive` squeezed a turn that started shortly before the end into the samples that were left, with a lateral jerk of up to 18.5 m/s^3. The end of the record now cuts the turn. Journeys that end in a turn change in their last 8 s, and `prediction.final` on such a journey can change with them.
- `python -m msmodels` prints the citations of every preset, as the README says.
- The documentation states that the McCauley surface agrees with ISO 2631-1 within 7 percentage points (it said 6), that the README example uses the accumulator of Kotian et al. (2025), that forward Euler needs a step below `1 / kvc`, and that a saved state covers the accumulator only, at one sampling rate.

### Changed
- `svc_kotian2025_am0_misc` and `docs/models.md` state that K1 = 18 is the median of the Car and Simulator dataset of Kotian et al. (2025), and give the medians of NDRT Drive (9) and Slalom Drive (2). Parameters are unchanged.
- `synth.urban_drive` runs faster. The faster code gives the same bits. The turn at the end of a journey changes as described above.
- The drive stages cache their filter designs. A prediction for a 60 s trial at 10 Hz takes 0.26 to 0.46 ms instead of 1.1 to 2.9 ms. Predictions are bit-identical.
- Without numba the 6DoF-SVC kernel runs about four times faster. Its output is bit-identical.

## 0.2.0 (2026-12-21)

### Fixed
- `synth.urban_drive` ended every record with a braking of 10 to 13 m/s^2 in the last half second, because the moving average that limits the jerk padded the speed with zeros. The record now ends at the current speed. Journeys built from `urban_drive` change in their last samples, and `prediction.final` on such a journey changes with them.

### Changed
- `OmanHill` and `OmanPower` declare the search ranges of Inoue et al. (2025, Table 2) as fitting bounds, and `ParamSpec.below` states the order of the fast and the slow time constant. These changes reached `main` on 30 November and 1 December 2026 under the version number 0.1.0. Results that name version 0.1.0 can therefore come from either set of bounds.
- The accumulators cache the discretised filters. A run over a 120-sample trial takes 26 to 72 microseconds instead of 210 to 420.

### Added
- Tests of the synthetic journeys and of the version number.

## 0.1.0 (2026-11-28)

First release: shared drive stages and accumulators, twelve model presets, parity tests against the reference code of the 6DoF-SVC IN1 models.

# Changelog

## 0.2.1 (unreleased)

### Fixed
- The 6DoF-SVC models with integral feedback gave NaN predictions for `kwc` or `kac` above about 56 on records sampled at 20 Hz or below, although the fitting bounds reach 100. The integration step now shrinks with the feedback gains. Predictions with the preset parameters are bit-identical to 0.2.0.

### Changed
- `svc_kotian2025_am0_misc` and `docs/models.md` state that K1 = 18 is the median of the Car and Simulator dataset of Kotian et al. (2025), and give the medians of NDRT Drive (9) and Slalom Drive (2). Parameters are unchanged.
- `synth.urban_drive` runs faster. Its output is bit-identical for the same seed.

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

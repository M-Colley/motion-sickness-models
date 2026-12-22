# Changelog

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

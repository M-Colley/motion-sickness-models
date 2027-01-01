# Hierarchical state-space model of ratings

`msmodels.statespace` fits the leaky dose with a personal sensitivity to ratings of several journeys and persons. Every parameter gets a posterior distribution, and a new person starts from the population. The model needs the extra `bayes`, which installs [NumPyro](https://num.pyro.ai) and [dynamax](https://github.com/probml/dynamax).

```python
from functools import partial

import jax
from msmodels.statespace import rated_dose_model
from numpyro.infer import MCMC, NUTS

design = dict(
    drive=drive,  # journeys x minutes, mean 1 over the minutes in motion
    rated=rated,  # journeys x minutes, True where a rating exists
    person=person,  # index of the person of every journey
    first=first,  # rating before departure
)
mcmc = MCMC(NUTS(partial(rated_dose_model, **design)), num_warmup=500, num_samples=500)
mcmc.run(jax.random.PRNGKey(0), rating=rating)
```

## Model

Time runs in steps of one minute. `tau` is the recovery time constant and `a = exp(-1 / tau)`.

| part | equation |
|---|---|
| dose | `d_t = a d_(t-1) + tau (1 - a) u_t` for the drive `u_t`, divided by the dose after 20 min of average drive |
| deviation | `e_t = a e_(t-1) + w_t` with normal `w_t`, the part of the dose that the recorded drive misses. Its SD after 20 min is `missed` |
| state | `s_t = L_j (d_t + e_t) + s_0 a^t` for the rating `s_0` before departure |
| level of a journey | `log L_j ~ Normal(log L_i + conditions, sd_journey)` |
| level of a person | `log L_i ~ Normal(log level + traits, sd_person)` |
| rating | `y_t = k` if `s_t` plus normal noise (SD `noise`) lies between `k - 1/2` and `k + 1/2` |

- The level is the rating that a person gains in 20 min of average drive. A gain per minute would be confounded with `tau`.
- The dose alone equals `accumulators.LeakyDose`.
- A new rating is random with the probability `lapse`, which limits the influence of a single rating.
- With `dial=True`, a rating is new with the probability `report` per minute and repeats the previous rating otherwise. This describes a dial that keeps its position between changes. Ratings that were asked for need `dial=False`.

## Likelihood

The deviation moves on a grid (Tauchen 1986, [doi](https://doi.org/10.1016/0165-1765(86)90168-0)). The forward algorithm of dynamax sums over all paths on this grid, so the sampler draws the parameters only. Three choices keep the error of the grid small.

1. The grid covers four standard deviations of the deviation at the end of the journey, and the number of points grows with the square root of the number of steps. The spacing `h` is therefore at most one standard deviation of the change `w_t`, for every `tau`.
2. Rounding to the grid adds the variance `h^2 / 12` in every step. The change `w_t` is drawn with that much less variance (Sheppard's correction).
3. The probability of a rating is the mean over the grid cell. The mean adds the same variance to the rating noise, so the noise has that much less.

Simulated ratings come from the process without a grid. The level of a journey is sampled relative to the level of the person if its ratings stay at 0, and on its own scale to a growing extent for higher ratings. This helps the sampler and leaves the model unchanged.

`tests/test_statespace.py` compares

1. the likelihood with the sum over all paths of a small grid,
2. the likelihood with importance sampling of the process without a grid,
3. the default grid with a grid of 257 points for `tau` from 5 to 500 min,
4. the dose with `accumulators.LeakyDose`, and
5. the frequencies of simulated ratings with their probabilities.

## Calibration

`examples/statespace_calibration.py` draws the parameters from the prior, simulates a study, and fits the model to it (simulation-based calibration, Talts et al. 2018, [arXiv:1804.06788](https://arxiv.org/abs/1804.06788), with [simuk](https://github.com/arviz-devs/simuk)). CALIBRATION_TEXT

## Fit to an open in-car study

GLASGOW_TEXT

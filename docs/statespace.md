# Hierarchical state-space model of ratings

`msmodels.statespace` fits the leaky dose with a personal sensitivity to ratings of several journeys and persons. Every parameter gets a posterior distribution, and a new person starts from the population. The model needs the extra `bayes`, which installs [NumPyro](https://num.pyro.ai) and [dynamax](https://github.com/probml/dynamax).

```python
from functools import partial

import jax
from msmodels.statespace import rated_dose_model
from numpyro.infer import MCMC, NUTS, init_to_median

design = dict(
    drive=drive,  # journeys x minutes, mean 1 over the minutes in motion
    rated=rated,  # journeys x minutes, True where a rating exists
    person=person,  # index of the person of every journey
    first=first,  # rating before departure
)
kernel = NUTS(
    partial(rated_dose_model, **design), target_accept_prob=0.9, init_strategy=init_to_median
)
mcmc = MCMC(kernel, num_warmup=500, num_samples=500)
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

For the fit below, the grid has 65 points. On average over the posterior, the log likelihood of all ratings differs by 0.04 (SD 0.10) from that on 257 points. The argument `n_states` sets a finer grid for larger studies. Simulated ratings come from the process without a grid.

`tests/test_statespace.py` compares

1. the likelihood with the sum over all paths of a small grid,
2. the likelihood with importance sampling of the process without a grid,
3. the default grid with a grid of 257 points for `tau` from 5 to 500 min,
4. the dose with `accumulators.LeakyDose`, and
5. the frequencies of simulated ratings with their probabilities.

## Calibration

`examples/statespace_calibration.py` draws the parameters from the prior, simulates a study, and fits the model to it (simulation-based calibration, Talts et al. 2018, [arXiv:1804.06788](https://arxiv.org/abs/1804.06788), with [simuk](https://github.com/arviz-devs/simuk)). Each of the 200 studies has 10 persons with two journeys of 30 min, one without and one with a cue, and one rating per minute from a dial. If the likelihood and the sampler are correct, a 90 % interval contains the true value in 90 % of the studies.

| parameter | 50 % interval | 90 % interval | `p` | contraction, road study |
|---|---|---|---|---|
| level | 48.5 % | 89.5 % | 0.69 | 0.98 |
| SD between persons | 46 % | 85.5 % | 0.28 | 0.85 |
| SD between journeys | 49.5 % | 87 % | 0.61 | 0.83 |
| `tau` | 43 % | 87 % | 0.37 | 0.98 |
| `missed` | 46.5 % | 88 % | 0.47 | 0.99 |
| `noise` | 51.5 % | 92 % | 0.20 | 0.99 |
| `lapse` | 51 % | 90 % | 1.00 | 0.92 |
| `report` | 45 % | 91 % | 0.29 | no dial |
| effect of a cue | 53 % | 89.5 % | 0.95 | 0.95 |
| level of the first person | 54.5 % | 88.5 % | 0.14 | 0.97 |
| level of the first journey | 48.5 % | 89.5 % | 0.07 | 0.98 |

The columns of the intervals hold the share of studies in which the interval contains the true value. The standard error is 3.5 percentage points for the 50 % interval and 2.1 for the 90 % interval. `p` belongs to a Kolmogorov-Smirnov test of uniform ranks. The coverage is lowest for the SD between persons. One chain of 1000 draws explores small SDs slowly, which can explain this.

The last column is the contraction, the share of the prior variance that the data remove. It comes from 16 simulated road studies. Each has 48 persons, 30 min per journey, one journey without a cue and three with different cues, and a rating on request every minute. Sixteen studies are too few to judge the coverage.

The tables are `statespace/calibration.csv` and `statespace/planned.csv`.

## Fit to an open in-car study

`examples/glasgow_statespace.py` fits the model to the 51 journeys of 17 passengers in Pöhlmann et al. (2024, [doi](https://doi.org/10.1145/3613904.3642298); data under CC BY 4.0, [doi](https://doi.org/10.5281/zenodo.10138112)). The passengers read in a VR headset while the car drove. The visual speed matched the speed of the car, was faster, or was slower. The files hold the current rating (MISC, 0 to 10) once per second, so the fit uses the value at the end of every minute in motion and `dial=True`.

| parameter | posterior median (95 % interval) | prior median (95 % interval) |
|---|---|---|
| level, rating points in 20 min | 0.56 (0.25 to 1.14) | 1.02 (0.14 to 6.73) |
| SD of the log level between persons | 1.33 (0.84 to 2.10) | 0.67 (0.03 to 2.18) |
| SD of the log level between journeys | 0.34 (0.02 to 0.77) | 0.34 (0.01 to 1.15) |
| `tau`, min | 43 (22 to 98) | 12 (3 to 51) |
| `missed` | 0.48 (0.34 to 0.71) | 0.31 (0.08 to 1.20) |
| `noise`, rating points | 0.11 (0.06 to 0.18) | 0.30 (0.11 to 0.79) |
| `report`, per minute | 0.40 (0.30 to 0.53) | 0.48 (0.03 to 0.97) |
| `lapse` | 0.005 (0.001 to 0.016) | 0.007 (0.000 to 0.038) |
| faster visual speed, log level | 0.28 (-0.20 to 0.72) | 0.00 (-0.95 to 0.95) |
| slower visual speed, log level | 0.23 (-0.30 to 0.65) | 0.00 (-0.99 to 0.97) |
| susceptibility (MSSQ), log level per SD | 0.49 (-0.15 to 1.06) | 0.00 (-0.98 to 0.98) |

- Persons differ strongly. One SD between persons changes the level by the factor 3.8.
- The intervals of both visual speeds and of the susceptibility score include no effect.
- The sampler had no divergences. R-hat is at most 1.01 for all parameters except the SD between journeys (1.02, 348 effective draws).
- The 90 % predictive intervals contain the mean rating, the share of ratings of 0, and the last rating of every condition (`statespace/glasgow_checks.csv`). The model predicts too many decreases. They are 21 % of all observed changes, and the predictive interval is 22 to 35 %.

![Mean rating over time for each visual speed with 90 % predictive intervals, and the level of each person with 95 % intervals](statespace/glasgow.png)

### Limits

1. The passengers seldom lowered their rating. It was the same before and after 152 of 153 breaks between the sections of a journey. The long `tau` rests on this, and it is too long if passengers recover without a change of the rating. Ratings on request avoid this problem.
2. Four of the 21 recruited passengers stopped early and are not in the published data. The levels are therefore too low for the recruited group.
3. The files hold the speed of the car only. Lateral motion and rotation are part of `missed`.
4. The files do not define the numbers of the three conditions. The labels come from the benchmark package, which infers them from the questionnaires.

## Repeat the results

The workflow "State-space results" repeats both calculations from the Actions tab. The tables come from [this run](https://github.com/M-Colley/motion-sickness-models/actions/runs/53211018670). The fit takes about 45 min on four cores. The memory of four parallel chains grows during the run (jaxlib 0.12.2). A fit with 2000 draws per chain stopped on a runner with 16 GB, and 1000 draws passed.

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
| dose | `d_t = a d_(t-1) + tau (1 - a) u_t` for the drive `u_t` |
| deviation | `e_t = a e_(t-1) + w_t`, normal `w_t`, the dose that the recorded drive misses |
| state | `s_t = L_j (d_t + e_t) / D + s_0 a^t`, with `D` the dose after 20 min of average drive |
| level of a journey | `log L_j ~ Normal(log L_i + conditions, sd_journey)` |
| level of a person | `log L_i ~ Normal(log level + traits, sd_person)` |
| rating | `y_t = k` if `s_t` plus normal noise lies between `k - 1/2` and `k + 1/2` |

- The level is the rating that a person gains in 20 min of average drive. A gain per minute would be confounded with `tau`.
- The dose alone equals `accumulators.LeakyDose`.
- A new rating is random with the probability `lapse`, which limits the influence of a single rating.
- With `dial=True`, a rating is new with the probability `report` per minute and repeats the previous rating otherwise. This describes a dial that keeps its position between changes. Ratings that were asked for need `dial=False`.

## Likelihood

The deviation moves on a grid of 31 points from -4 to 4 standard deviations (Tauchen 1986, [doi](https://doi.org/10.1016/0165-1765(86)90168-0)). The forward algorithm of dynamax sums over all paths on this grid, so the sampler draws the parameters only. Two corrections keep the error of the grid small. The innovations have less variance by `h^2 / 12` for the grid spacing `h` (Sheppard's correction), and the rating probability is the mean over the grid cell.

`tests/test_statespace.py` compares

1. the likelihood with the sum over all paths of a small grid,
2. the likelihood with importance sampling of the process without a grid,
3. the dose with `accumulators.LeakyDose`, and
4. the frequencies of simulated ratings with their probabilities.


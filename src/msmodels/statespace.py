"""Hierarchical Bayesian state-space model of sickness ratings.

The model is the leaky dose with a personal gain, in which the dose is not known exactly.
It needs the optional extra ``bayes`` (NumPyro for the sampler, dynamax for the forward
algorithm). All times are in minutes, and the drive has the mean 1 over the minutes in motion.

With ``a = exp(-step / tau)``, journey ``j`` of a person has

* dose ``d_t = a d_{t-1} + tau (1 - a) u_t``, which is ``accumulators.LeakyDose`` with gain 1
  at the end of the step for a drive ``u_t`` that is constant within the step,
* deviation ``e_t = a e_{t-1} + sd_dose sqrt(tau (1 - a^2) / 2) w_t`` with standard normal
  ``w_t``, the dose that the recorded drive misses,
* state ``s_t = gain_j (d_t + e_t) + s_0 a^t`` on the scale of the ratings, and
* rating ``y_t = k`` if the state plus normal noise lies between ``k - 1/2`` and ``k + 1/2``.
  The lowest and the highest category are open.

The deviation moves on a grid (Tauchen 1986, doi:10.1016/0165-1765(86)90168-0). The forward
algorithm sums over the grid, so the likelihood of the gridded model is exact, and the sampler
never sees the state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
from dynamax.hidden_markov_model import HMMPosteriorFiltered, hmm_filter
from jax.scipy.stats import norm
from numpyro.distributions import constraints

GRID_LIMIT = 4.0
"""Half-width of the grid in stationary standard deviations of the deviation."""
REFERENCE = 20.0
"""Minutes of average drive after which the level of a person is defined."""


def transition_matrix(persistence: Any, n_states: int) -> tuple[jax.Array, jax.Array]:
    """Grid and transition matrix of a first-order autoregressive process with unit variance.

    Rounding to a grid with spacing ``h`` adds the variance ``h^2 / 12`` in every step (Sheppard's
    correction), so the innovations are drawn with that much less variance. Their standard
    deviation cannot fall below ``h / 2``, where rounding would start to bias the mean.
    """
    grid, spacing = jnp.linspace(-GRID_LIMIT, GRID_LIMIT, n_states, retstep=True)
    edges = (grid[1:] + grid[:-1]) / 2.0
    variance = jnp.maximum(1.0 - persistence**2 - spacing**2 / 12.0, spacing**2 / 4.0)
    below = norm.cdf((edges - persistence * grid[:, None]) / jnp.sqrt(variance))
    return grid, jnp.diff(below, axis=1, prepend=0.0, append=1.0)


def leaky_dose(drive: Any, tau: Any, step: float = 1.0) -> jax.Array:
    """Leaky dose at the end of every step for a drive of shape ``(..., steps)``."""
    a = jnp.exp(-step / tau)

    def advance(dose, u):
        dose = a * dose + tau * (1.0 - a) * u
        return dose, dose

    drive = jnp.moveaxis(jnp.asarray(drive), -1, 0)
    return jnp.moveaxis(jax.lax.scan(advance, jnp.zeros(drive.shape[1:]), drive)[1], 0, -1)


class LatentStateRatings(dist.Distribution):
    """Ordinal ratings of an autoregressive state that is summed out.

    Parameters
    ----------
    location : expected state at every step, shape ``(..., steps)``.
    scale : stationary standard deviation of the state around ``location``, one per series.
    persistence : autocorrelation of the state over one step, shared by all series.
    noise : standard deviation of the rating noise, in rating points.
    rated : True where a rating exists. Values at other steps are ignored.
    first : rating before the first step, one per series.
    report : probability that a rating is new. Otherwise it repeats the previous one, as with a
        dial that keeps its position. Use 1 if every rating was asked for.
    lapse : probability that a new rating is random, which bounds the influence of one rating.
    top : highest category.
    n_states : odd number of grid points. With 31 points the process is represented correctly
        for a persistence up to 0.985, a time constant of 66 steps.
    """

    arg_constraints = {  # noqa: RUF012 (the interface of NumPyro)
        "location": constraints.real_vector,
        "scale": constraints.positive,
        "persistence": constraints.unit_interval,
        "noise": constraints.positive,
        "report": constraints.unit_interval,
    }
    support = constraints.independent(constraints.nonnegative_integer, 1)
    pytree_data_fields = ("rated", "first", "lapse")
    pytree_aux_fields = ("top", "n_states")

    def __init__(
        self,
        location: Any,
        scale: Any,
        persistence: Any,
        noise: Any,
        rated: Any,
        first: Any,
        report: Any = 1.0,
        lapse: Any = 1e-3,
        *,
        top: int = 10,
        n_states: int = 31,
        validate_args: bool | None = None,
    ) -> None:
        self.location = jnp.asarray(location)
        batch, event = self.location.shape[:-1], self.location.shape[-1:]
        self.scale = jnp.broadcast_to(scale, batch)
        self.persistence, self.noise, self.report = persistence, noise, report
        self.rated = jnp.broadcast_to(rated, batch + event)
        self.first = jnp.broadcast_to(first, batch)
        self.top, self.lapse, self.n_states = top, lapse, n_states
        super().__init__(batch, event, validate_args=validate_args)

    def _rating_probability(self, value: jax.Array, grid: jax.Array) -> jax.Array:
        """Probability of every rating given the previous rating and each grid point."""
        steps = jnp.arange(1, value.shape[-1] + 1)
        last = jax.lax.cummax(jnp.where(self.rated, steps, 0), axis=value.ndim - 1)
        last = jnp.concatenate([jnp.zeros_like(last[..., :1]), last[..., :-1]], axis=-1)
        previous = jnp.take_along_axis(
            jnp.concatenate([self.first[..., None], value], axis=-1), last, axis=-1
        )
        spacing = grid[1] - grid[0]
        edges = jnp.append(grid - spacing / 2.0, grid[-1] + spacing / 2.0)
        edges = self.location[..., None] + self.scale[..., None, None] * edges
        width = self.scale[..., None, None] * spacing

        def below(threshold):
            """Mean probability over each grid cell that the noisy state is below the threshold."""
            z = (threshold - edges) / self.noise
            area = self.noise * (z * norm.cdf(z) + norm.pdf(z))  # integral of the normal CDF
            return -jnp.diff(area, axis=-1) / width

        y = value[..., None]
        upper = jnp.where(y >= self.top, 1.0, below(y + 0.5))
        lower = jnp.where(y <= 0, 0.0, below(y - 0.5))
        new = jnp.clip(upper - lower, 0.0, 1.0)
        new = (1.0 - self.lapse) * new + self.lapse / (self.top + 1)
        kept = (value == previous)[..., None]
        return self.report * new + (1.0 - self.report) * kept

    def filter(self, value: Any) -> HMMPosteriorFiltered:
        """Forward algorithm: state probabilities on the grid and the log likelihood."""
        value = jnp.broadcast_to(value, self.batch_shape + self.event_shape)
        grid, move = transition_matrix(self.persistence, self.n_states)
        log_p = jnp.log(self._rating_probability(value, grid))
        log_p = jnp.where(self.rated[..., None], log_p, 0.0)
        start = move[self.n_states // 2]  # the deviation is 0 before the first step
        run = hmm_filter
        for _ in self.batch_shape:
            run = jax.vmap(run, in_axes=(None, None, 0))
        return run(start, move, log_p)

    def log_prob(self, value: Any, intermediates: Any = None) -> jax.Array:
        return self.filter(value).marginal_loglik

    def sample(self, key: jax.Array, sample_shape: tuple[int, ...] = ()) -> jax.Array:
        shape = tuple(sample_shape) + self.batch_shape
        grid, move = transition_matrix(self.persistence, self.n_states)
        log_move = jnp.log(move)

        def advance(carry, step):
            state, previous = carry
            key, location, rated = step
            k_state, k_noise, k_report, k_lapse, k_random = jax.random.split(key, 5)
            state = jax.random.categorical(k_state, log_move[state])
            noisy = location + self.scale * grid[state]
            noisy = noisy + self.noise * jax.random.normal(k_noise, shape)
            new = jnp.clip(jnp.round(noisy), 0, self.top).astype(int)
            anything = jax.random.randint(k_random, shape, 0, self.top + 1)
            new = jnp.where(jax.random.bernoulli(k_lapse, self.lapse, shape), anything, new)
            is_new = rated & jax.random.bernoulli(k_report, self.report, shape)
            rating = jnp.where(is_new, new, previous)
            return (state, rating), rating

        start = (
            jnp.full(shape, self.n_states // 2),
            jnp.broadcast_to(self.first, shape).astype(int),
        )
        steps = (
            jax.random.split(key, self.event_shape[0]),
            jnp.moveaxis(self.location, -1, 0),
            jnp.moveaxis(self.rated, -1, 0),
        )
        return jnp.moveaxis(jax.lax.scan(advance, start, steps)[1], 0, -1)


@dataclass(frozen=True)
class Priors:
    """Prior distributions of ``rated_dose_model``. Pairs are the median and the log-scale SD."""

    level: tuple[float, float] = (1.0, 1.0)
    """Rating points that the average person gains in ``REFERENCE`` minutes of average drive."""
    effect: float = 0.5
    """SD of the change of the log level per unit of a covariate."""
    sd_person: float = 1.0
    """Half-normal scale of the SD of the log level between persons."""
    sd_journey: float = 0.5
    """Half-normal scale of the SD of the log level between journeys of a person."""
    tau: tuple[float, float] = (12.0, 0.7)
    """Recovery time constant in minutes. 12 min is the leakage of Kufver and Förstberg (1999)."""
    missed: tuple[float, float] = (0.3, 0.7)
    """SD of the dose that the recorded drive misses, relative to the dose at ``REFERENCE``."""
    noise: tuple[float, float] = (0.3, 0.5)
    """SD of the rating noise in rating points."""
    lapse: tuple[float, float] = (1.0, 99.0)
    """Beta parameters of the probability that a new rating is random."""
    report: tuple[float, float] = (1.0, 1.0)
    """Beta parameters of the probability per step that a dial is moved to the current state."""


def rated_dose_model(
    drive: Any,
    rated: Any,
    person: Any,
    first: Any,
    conditions: Any = None,
    traits: Any = None,
    rating: Any = None,
    *,
    step: float = 1.0,
    dial: bool = False,
    priors: Priors | None = None,
    n_states: int = 31,
    top: int = 10,
) -> None:
    """NumPyro model of ``journeys x steps`` ratings with personal gains.

    Parameters
    ----------
    drive : mean drive per step, scaled to the mean 1 over the steps in motion.
    rated : True where a rating exists at the end of the step.
    person : index of the person of every journey, ``0 .. persons - 1``.
    first : rating before departure.
    conditions : optional ``journeys x conditions`` that shift the log level of a journey.
    traits : optional ``persons x traits`` that shift the log level of a person.
    rating : ratings at the end of every step, or None to simulate them.
    step : length of a step in minutes.
    dial : True if the ratings come from a dial that keeps its position between changes.
    """
    p = priors or Priors()
    person = np.asarray(person)
    n_journeys, n_persons = person.size, int(person.max()) + 1

    def positive(name: str, median_sd: tuple[float, float]) -> jax.Array:
        return numpyro.sample(name, dist.LogNormal(np.log(median_sd[0]), median_sd[1]))

    level = positive("level", p.level)
    sd_person = numpyro.sample("sd_person", dist.HalfNormal(p.sd_person))
    sd_journey = numpyro.sample("sd_journey", dist.HalfNormal(p.sd_journey))
    tau = positive("tau", p.tau)
    missed = positive("missed", p.missed)
    noise = positive("noise", p.noise)
    lapse = numpyro.sample("lapse", dist.Beta(*p.lapse))
    report = numpyro.sample("report", dist.Beta(*p.report)) if dial else 1.0

    def shift(name: str, x: Any) -> Any:
        if x is None:
            return 0.0
        x = jnp.asarray(x)
        effect = dist.Normal(0.0, p.effect).expand([x.shape[1]]).to_event(1)
        return x @ numpyro.sample(name, effect)

    mean_person = jnp.log(level) + shift("effect_trait", traits)
    with numpyro.plate("persons", n_persons):
        log_person = numpyro.sample("log_person", dist.Normal(mean_person, sd_person))
    mean_journey = log_person[person] + shift("effect_condition", conditions)

    persistence = jnp.exp(-step / tau)
    decay = persistence ** jnp.arange(1, jnp.shape(drive)[1] + 1)
    reference = tau * (1.0 - jnp.exp(-REFERENCE / tau))  # dose after REFERENCE minutes
    dose = leaky_dose(drive, tau, step) / reference
    spread = missed / jnp.sqrt(1.0 - jnp.exp(-2.0 * REFERENCE / tau))  # stationary SD
    with numpyro.plate("journeys", n_journeys):
        log_journey = numpyro.sample("log_journey", dist.Normal(mean_journey, sd_journey))
        level_journey = jnp.exp(log_journey)
        numpyro.sample(
            "rating",
            LatentStateRatings(
                location=level_journey[:, None] * dose + jnp.asarray(first)[:, None] * decay,
                scale=level_journey * spread,
                persistence=persistence,
                noise=noise,
                rated=rated,
                first=first,
                report=report,
                lapse=lapse,
                top=top,
                n_states=n_states,
            ),
            obs=rating,
        )

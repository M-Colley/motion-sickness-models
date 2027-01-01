"""The state-space model against enumeration, simulation, and the deterministic accumulator."""

import itertools
from functools import partial

import numpy as np
import pytest

pytest.importorskip("numpyro")
pytest.importorskip("dynamax")

import jax
import jax.numpy as jnp
from numpyro.infer import MCMC, NUTS, Predictive

from msmodels.accumulators import LeakyDose
from msmodels.statespace import (
    LatentStateRatings,
    leaky_dose,
    rated_dose_model,
    transition_matrix,
)

KEY = jax.random.PRNGKey(0)
LOCATION = np.array([0.3, 0.9, 1.6, 2.0])
RATED = np.array([True, False, True, True])


def series(location=LOCATION, rated=RATED, **kwargs):
    defaults = dict(scale=0.8, persistence=0.9, noise=0.3, first=1, report=0.7)
    return LatentStateRatings(location, rated=rated, **(defaults | kwargs))


@pytest.mark.parametrize("persistence", [0.7, 0.92, 0.985])
def test_grid_has_the_moments_of_the_process(persistence):
    grid, move = (np.asarray(x, dtype=float) for x in transition_matrix(persistence, 31))
    np.testing.assert_allclose(move.sum(axis=1), 1.0, atol=1e-6)
    assert move[20] @ grid == pytest.approx(persistence * grid[20], rel=1e-3)
    p = np.linalg.matrix_power(move, 10)[15]
    assert p @ grid**2 == pytest.approx(1.0 - persistence**20, rel=5e-3)


def test_dose_equals_the_leaky_dose_accumulator():
    rng = np.random.default_rng(0)
    drive, tau, fs = rng.gamma(4.0, 0.25, size=(2, 30)), 9.0, 10.0
    fine = np.repeat(drive, int(60 * fs), axis=1)
    reference = LeakyDose(gain=1 / 60, tau=tau * 60).run(fine, fs)[0][:, int(60 * fs) - 1 :: 600]
    np.testing.assert_allclose(leaky_dose(drive, tau), reference, rtol=2e-3)


def test_likelihood_equals_the_sum_over_all_paths():
    d = series(n_states=5)
    y = jnp.array([1, 0, 1, 3])
    grid, move = transition_matrix(d.persistence, 5)
    p = np.where(RATED[:, None], d._rating_probability(y, grid), 1.0)
    total = 0.0
    for path in itertools.product(range(5), repeat=4):
        before = (2, *path[:-1])
        total += np.prod(
            [move[i, j] * p[t, j] for t, (i, j) in enumerate(zip(before, path, strict=True))]
        )
    assert float(d.log_prob(y)) == pytest.approx(np.log(total), abs=1e-5)


@pytest.mark.parametrize("report", [1.0, 0.4])
def test_probabilities_of_all_ratings_sum_to_one(report):
    d = series(LOCATION[:3], rated=np.ones(3, bool), report=report, top=4)
    y = np.array(list(itertools.product(range(5), repeat=3)))
    assert float(jnp.exp(jax.vmap(d.log_prob)(y)).sum()) == pytest.approx(1.0, abs=1e-5)


def test_grid_reproduces_the_continuous_process():
    """Importance sampling with paths of the process without a grid gives the same likelihood."""
    d, y, n = series(), jnp.array([1, 0, 2, 2]), 400_000
    shocks = np.random.default_rng(1).normal(size=(n, 4)) * np.sqrt(1.0 - 0.9**2)
    e, weight = np.zeros(n), np.ones(n)
    fine = np.linspace(-6.0, 6.0, 2401)
    p = np.asarray(d._rating_probability(y, jnp.asarray(fine)))
    for t in range(4):
        e = 0.9 * e + shocks[:, t]
        if RATED[t]:
            weight *= np.interp(e, fine, p[t])
    assert float(d.log_prob(y)) == pytest.approx(np.log(weight.mean()), abs=0.01)


def test_simulation_has_the_frequencies_of_the_likelihood():
    d = series(LOCATION[:2], rated=np.ones(2, bool), top=3)
    draws = np.asarray(d.sample(KEY, (40_000,)))
    for y in ([1, 1], [0, 1], [1, 2], [2, 3]):
        expected = float(jnp.exp(d.log_prob(jnp.array(y))))
        assert (draws == y).all(axis=1).mean() == pytest.approx(expected, abs=0.008)


def test_dial_keeps_its_position():
    held = series(report=0.0, first=2).sample(KEY, (50,))
    np.testing.assert_array_equal(held, 2)
    asked = np.asarray(series(report=1.0).sample(KEY, (50,)))
    np.testing.assert_array_equal(asked[:, 1], asked[:, 0])  # the second step has no rating


def test_sampler_recovers_simulated_levels():
    persons, steps = 8, 24
    design = dict(
        drive=np.ones((persons, steps)),
        rated=np.ones((persons, steps), bool),
        person=np.arange(persons),
        first=np.zeros(persons, int),
    )
    model = partial(rated_dose_model, n_states=21, **design)
    truth = dict(level=1.5, tau=12.0, missed=0.2, noise=0.3, lapse=0.001)
    truth |= dict(sd_person=0.8, sd_journey=0.1)
    truth["log_person"] = np.log(1.5) + np.linspace(-1.2, 1.2, persons)
    drawn = Predictive(model, {k: np.array([v]) for k, v in truth.items()})(KEY)
    mcmc = MCMC(NUTS(model), num_warmup=200, num_samples=200, progress_bar=False)
    mcmc.run(KEY, rating=np.asarray(drawn["rating"][0]))
    levels, true = (np.asarray(x["log_journey"]) for x in (mcmc.get_samples(), drawn))
    true = true[0]
    low, high = np.quantile(levels, [0.01, 0.99], axis=0)
    assert ((low < true) & (true < high)).sum() >= persons - 1
    assert np.corrcoef(levels.mean(axis=0), true)[0, 1] > 0.9

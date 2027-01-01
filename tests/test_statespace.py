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


def series(location=LOCATION, rated=RATED, scale=0.8, tau=10.0, **kwargs):
    defaults = dict(noise=0.3, first=1, report=0.7)
    return LatentStateRatings(location, scale, tau, rated=rated, **(defaults | kwargs))


@pytest.mark.parametrize("tau", [2.0, 20.0, 1e9])
def test_grid_has_the_moments_of_the_process(tau):
    grid, move = (np.asarray(x, dtype=float) for x in transition_matrix(tau, 40))
    np.testing.assert_allclose(move.sum(axis=1), 1.0, atol=1e-6)
    k = 3 * len(grid) // 4
    assert move[k] @ grid == pytest.approx(np.exp(-1.0 / tau) * grid[k], rel=1e-3)
    p = np.linalg.matrix_power(move, 40)[len(grid) // 2]
    assert p @ grid**2 == pytest.approx(-np.expm1(-80.0 / tau), rel=5e-3)


@pytest.mark.parametrize("tau", [5.0, 50.0, 500.0])
def test_default_grid_is_fine_enough(tau):
    """Four times as many points change the log likelihood of a journey by less than 0.2."""
    steps = 62
    location = 2.0 * np.arange(1, steps + 1) / 20.0
    scale = np.linspace(0.3, 1.5, 6) / np.sqrt(-np.expm1(-40.0 / tau))  # SD after 20 steps
    d = partial(series, np.tile(location, (6, 1)), np.ones(steps, bool), scale, tau, noise=0.1)
    y = d().sample(KEY)
    np.testing.assert_allclose(d().log_prob(y), d(n_states=257).log_prob(y), atol=0.2)


def test_dose_equals_the_leaky_dose_accumulator():
    rng = np.random.default_rng(0)
    drive, tau, fs = rng.gamma(4.0, 0.25, size=(2, 30)), 9.0, 10.0
    fine = np.repeat(drive, int(60 * fs), axis=1)
    reference = LeakyDose(gain=1 / 60, tau=tau * 60).run(fine, fs)[0][:, int(60 * fs) - 1 :: 600]
    np.testing.assert_allclose(leaky_dose(drive, tau), reference, rtol=2e-3)


def test_likelihood_equals_the_sum_over_all_paths():
    d = series(n_states=5)
    y = jnp.array([1, 0, 1, 3])
    grid, move = transition_matrix(d.tau, 4, 5)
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


@pytest.mark.parametrize("scale", [1e-3, 1e-6, 1e-9])
def test_gradient_is_stable_for_low_levels(scale):
    """A level close to 0 has hardly any effect on ratings of 0, in single precision too."""

    def log_prob(log_level):
        level = jnp.exp(log_level)
        return series(level * LOCATION, scale=level, first=0).log_prob(jnp.zeros(4, int))

    assert abs(jax.grad(log_prob)(jnp.log(scale))) < 10 * scale


def test_influence_of_a_single_rating_is_bounded():
    d = series(np.zeros(1), rated=np.ones(1, bool), noise=0.1, report=1.0, lapse=0.0)
    assert float(d.log_prob(jnp.array([10]))) == pytest.approx(np.log(1e-4 / 11), abs=0.05)


def test_likelihood_equals_importance_sampling_without_a_grid():
    d, y, n = series(), jnp.array([1, 0, 2, 2]), 400_000
    a = np.exp(-1.0 / d.tau)
    shocks = np.random.default_rng(1).normal(size=(n, 4)) * np.sqrt(1.0 - a**2)
    e, weight = np.zeros(n), np.ones(n)
    fine = np.linspace(-6.0, 6.0, 2401)
    p = np.asarray(d._rating_probability(y, jnp.asarray(fine)))
    for t in range(4):
        e = a * e + shocks[:, t]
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
    model = partial(rated_dose_model, **design)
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

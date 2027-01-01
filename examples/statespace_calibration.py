"""Simulation-based calibration of the state-space model (Talts et al. 2018, arXiv:1804.06788).

Each simulation draws all parameters from the prior, simulates the ratings of a small study with
them, and fits the model to these ratings. If the likelihood and the sampler are correct, the
rank of the true value among the posterior draws is uniform.

    pip install -e ".[examples]"
    python examples/statespace_calibration.py --dial --simulations 100 --seed 1 --out ranks.csv
    python examples/statespace_calibration.py --summarise ranks.csv --out calibration.csv
"""

from __future__ import annotations

import argparse
import logging
from functools import partial

import jax
import numpy as np
import pandas as pd
import simuk
from numpyro.infer import NUTS, Predictive, init_to_median
from scipy.stats import kstest, kstwo

from msmodels.statespace import rated_dose_model

MINUTES = 30
UNBOUNDED = ("effect_condition", "log_person", "log_journey")


def study(persons: int, journeys: int) -> dict:
    """Journeys of 30 min with one rating per minute. Every second journey has a cue."""
    n = persons * journeys
    design = dict(
        drive=np.random.default_rng(0).gamma(4.0, 0.25, size=(n, MINUTES)),
        rated=np.ones((n, MINUTES), bool),
        person=np.repeat(np.arange(persons), journeys),
        first=np.zeros(n, int),
    )
    cue = np.tile(np.arange(journeys) % 2, persons).astype(float)
    return design | (dict(conditions=cue[:, None]) if journeys > 1 else {})


def calibrate(
    design: dict, simulations: int, seed: int, dial: bool, warmup: int, draws: int
) -> pd.DataFrame:
    """Rank of the true value and posterior moments for every simulation and parameter.

    Of the effects that exist per person or journey, the table holds the first one.
    """
    settings = dict(num_warmup=warmup, num_samples=draws, thinning=5)
    model = partial(rated_dose_model, dial=dial, **design)
    sbc = simuk.SBC(
        NUTS(model, target_accept_prob=0.9, init_strategy=init_to_median),
        num_simulations=simulations,
        seed=seed,
        sample_kwargs=settings | dict(jit_model_args=True, progress_bar=False),
        data_dir=dict(rating=np.zeros(design["drive"].shape, int)),
    )
    sbc.run_simulations()
    names = [name for name in sbc.posteriors[0] if not name.endswith("_decentered")]
    prior = Predictive(model, num_samples=4000, return_sites=names)(jax.random.PRNGKey(seed))

    def first(name: str, x) -> np.ndarray:
        """First element of a parameter for every draw, without bounds."""
        x = np.asarray(x, dtype=float)
        x = x.reshape(len(x), -1)[:, 0]
        return x if name in UNBOUNDED else np.log(x)

    rows = []
    for name in names:
        prior_sd = first(name, prior[name]).std()
        for i, posterior in enumerate(sbc.posteriors):
            x = first(name, posterior[name].values[0])
            true = first(name, np.asarray(sbc.ref_params[name])[i : i + 1])[0]
            rank = int((x < true).sum())
            rows.append((seed, i, name, true, rank, x.size, x.mean(), x.std(ddof=1), prior_sd))
    columns = ["seed", "simulation", "parameter", "true", "rank", "draws", "mean", "sd", "prior_sd"]
    return pd.DataFrame(rows, columns=columns)


def summarise(table: pd.DataFrame) -> pd.DataFrame:
    """Coverage of the central intervals, test of uniform ranks, and contraction per parameter.

    ``contraction`` is the share of the prior variance that the data of one study remove.
    """
    rows = []
    for name, x in table.groupby("parameter", sort=False):
        u = (x["rank"] + 0.5) / (x["draws"] + 1)
        rows.append(
            dict(
                parameter=name,
                simulations=len(x),
                coverage_50=(abs(u - 0.5) < 0.25).mean(),
                coverage_90=(abs(u - 0.5) < 0.45).mean(),
                p_uniform=kstest(u, "uniform").pvalue,
                contraction=1.0 - (x["sd"] ** 2).mean() / (x["prior_sd"] ** 2).mean(),
            )
        )
    return pd.DataFrame(rows).round(3)


def figure(table: pd.DataFrame, path: str) -> None:
    """Empirical distribution of the ranks minus the uniform distribution, for every parameter."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    u = (table["rank"] + 0.5) / (table["draws"] + 1)
    n = table.groupby("parameter").size().min()
    grid = np.linspace(0.0, 1.0, 101)
    limit = kstwo.ppf(0.95, n)  # 95 % band of the Kolmogorov-Smirnov test
    ax.fill_between([0, 1], -limit, limit, color="0.9", lw=0)
    for _, x in u.groupby(table["parameter"]):
        ax.plot(grid, (x.to_numpy()[:, None] <= grid).mean(axis=0) - grid, color="#1F5FA8", lw=0.8)
    ax.axhline(0, color="0.4", lw=0.8)
    ax.set(xlim=(0, 1), ylim=(-1.6 * limit, 1.6 * limit))
    ax.set(xlabel="Rank of the true value (scaled)", ylabel="Difference from uniform")
    fig.tight_layout()
    fig.savefig(path, dpi=200)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--simulations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--persons", type=int, default=10)
    parser.add_argument("--journeys", type=int, default=2, help="journeys per person")
    parser.add_argument("--warmup", type=int, default=300)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--dial", action="store_true", help="ratings from a dial that is held")
    parser.add_argument("--summarise", nargs="+", help="tables of ranks to summarise")
    parser.add_argument("--figure", help="file for the figure of the summarised ranks")
    parser.add_argument("--out", default="ranks.csv")
    args = parser.parse_args()
    if args.summarise:
        table = pd.concat([pd.read_csv(f) for f in args.summarise])
        summary = summarise(table)
        summary.to_csv(args.out, index=False)
        if args.figure:
            figure(table, args.figure)
        raise SystemExit(print(summary.to_string(index=False)))
    logging.getLogger("simuk").setLevel(logging.WARNING)
    # Every simulation has the same program, so a cache saves the compilation.
    jax.config.update("jax_compilation_cache_dir", ".jax_cache")
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.2)
    design = study(args.persons, args.journeys)
    table = calibrate(design, args.simulations, args.seed, args.dial, args.warmup, args.draws)
    table.to_csv(args.out, index=False)

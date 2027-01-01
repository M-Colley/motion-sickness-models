"""Fit the hierarchical state-space model to the open Glasgow in-car study.

Seventeen passengers read in a VR headset on three drives each (Pöhlmann et al. 2024,
doi:10.1145/3613904.3642298). The data are open under CC BY 4.0 (doi:10.5281/zenodo.10138112).
The benchmark package downloads them from Zenodo and verifies the checksums.

    pip install -e ".[examples]"
    pip install "motion-sickness-benchmark @ git+https://github.com/M-Colley/motion-sickness-benchmark"
    python examples/glasgow_statespace.py --out docs/statespace
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path

import arviz as az
import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import pandas as pd
from numpyro.infer import MCMC, NUTS, Predictive, init_to_value
from numpyro.infer.reparam import LocScaleReparam

numpyro.set_host_device_count(4)  # parallel chains, has no effect after the import of dynamax

from msmodels.drives import AccelerationEnvelope  # noqa: E402
from msmodels.statespace import rated_dose_model  # noqa: E402

STEP_S = 60.0
CONDITIONS = ("gain", "attenuation")  # compared with matched visual and vehicle speed


def per_minute(session) -> dict:
    """Mean drive, share of the minute in motion, and rating at the start and after every minute."""
    n, fs = int(session.duration // STEP_S), session.motion.fs
    k = round(STEP_S * fs)

    def mean(x):
        return x[: n * k].reshape(n, k).mean(axis=1)

    tick = np.isclose(session.ratings.t % STEP_S, 0.0)
    rating = np.full(n + 1, np.nan)
    rating[np.round(session.ratings.t[tick] / STEP_S).astype(int)] = session.ratings.value[tick]
    return dict(
        person=session.participant,
        condition=session.condition["visual_condition"],
        mssq=session.covariates["mssq"],
        drive=mean(AccelerationEnvelope().drive(session.motion)),
        moving=mean(session.exposure(fs)),
        rating=rating,
    )


def arrays(rows: list[dict]) -> tuple[dict, np.ndarray]:
    """Arguments of ``rated_dose_model`` and the ratings from the rows of ``per_minute``."""
    steps = max(r["drive"].size for r in rows)

    def padded(values, fill):
        return np.array([np.pad(v, (0, steps - v.size), constant_values=fill) for v in values])

    _, person = np.unique([r["person"] for r in rows], return_inverse=True)
    mssq = np.array([r["mssq"] for r in rows], dtype=float)
    per_person = mssq[np.unique(person, return_index=True)[1]]
    rating = padded([r["rating"][1:] for r in rows], np.nan)
    design = dict(
        drive=padded([r["drive"] for r in rows], 0.0)
        * sum(r["moving"].sum() for r in rows)
        / sum(r["drive"].sum() for r in rows),
        rated=~np.isnan(rating),
        person=person,
        first=np.array([r["rating"][0] for r in rows]).astype(int),
        conditions=np.array([[r["condition"] == c for c in CONDITIONS] for r in rows], float),
        traits=((per_person - per_person.mean()) / per_person.std(ddof=1))[:, None],
    )
    return design, np.nan_to_num(rating).astype(int)


def fit(
    design: dict, rating: np.ndarray, warmup: int = 500, draws: int = 500, seed: int = 0
) -> MCMC:
    """Four chains of the No-U-Turn sampler.

    The ratings of a journey say more about its level the higher they are. A level is therefore
    sampled relative to the level of the person (non-centred) for a journey without a rating above
    zero, and on its own scale (centred) to a growing extent for higher ratings. The chains start
    close to the highest ratings, and short trees save time in the warm-up.
    """
    highest = np.where(design["rated"], rating, 0).max(axis=1)
    start = np.log(highest + 0.3)
    persons = design["person"].max() + 1
    values = dict(
        log_person=np.array([start[design["person"] == i].mean() for i in range(persons)]),
        log_journey=start,
        sd_person=1.0,
        sd_journey=0.5,
    )
    model = numpyro.handlers.reparam(
        partial(rated_dose_model, dial=True, **design),
        config={"log_journey": LocScaleReparam(centered=jnp.asarray(highest / (highest + 2.0)))},
    )
    kernel = NUTS(
        model,
        target_accept_prob=0.9,
        max_tree_depth=(6, 10),
        init_strategy=init_to_value(values=values),
    )
    mcmc = MCMC(kernel, num_warmup=warmup, num_samples=draws, num_chains=4)
    mcmc.run(jax.random.PRNGKey(seed), rating=rating, extra_fields=("diverging", "num_steps"))
    return mcmc


def log_scale(name: str, x: np.ndarray) -> np.ndarray:
    """Scale on which a parameter has no bounds."""
    if name.startswith("effect"):
        return x
    return np.log(x / (1.0 - x)) if name in ("lapse", "report") else np.log(x)


def population(mcmc: MCMC, design: dict, seed: int = 1) -> pd.DataFrame:
    """Posterior and prior of the parameters that all persons share.

    ``contraction`` is the share of the prior variance that the data remove. It is close to 0
    for a parameter on which the data say nothing.
    """
    names = ["level", "sd_person", "sd_journey", "tau", "missed", "noise", "lapse", "report"]
    names += ["effect_condition", "effect_trait"]
    prior = Predictive(
        partial(rated_dose_model, dial=True, **design), num_samples=4000, return_sites=names
    )(jax.random.PRNGKey(seed))
    labels = {"effect_condition": CONDITIONS, "effect_trait": ("mssq",)}
    by_chain = mcmc.get_samples(group_by_chain=True)
    data = az.from_dict({"posterior": {name: np.asarray(by_chain[name]) for name in names}})
    ess, rhat = az.ess(data), az.rhat(data)
    rows = []
    for name in names:
        after = np.asarray(by_chain[name], float)
        after = after.reshape(after.shape[0] * after.shape[1], -1)
        before = np.asarray(prior[name], float).reshape(len(prior[name]), -1)
        for i, label in enumerate(labels.get(name, ("",))):
            x, x0 = after[:, i], before[:, i]
            low, median, high = np.quantile(x, [0.025, 0.5, 0.975])
            prior_low, prior_median, prior_high = np.quantile(x0, [0.025, 0.5, 0.975])
            rows.append(
                dict(
                    parameter=f"effect_{label}" if label else name,
                    median=median,
                    low=low,
                    high=high,
                    prior_median=prior_median,
                    prior_low=prior_low,
                    prior_high=prior_high,
                    contraction=1.0 - log_scale(name, x).var() / log_scale(name, x0).var(),
                    ess=float(np.ravel(ess[name])[i]),
                    rhat=float(np.ravel(rhat[name])[i]),
                )
            )
    return pd.DataFrame(rows)


def persons(mcmc: MCMC, rows: list[dict]) -> pd.DataFrame:
    """Level of every person with matched visual and vehicle speed, next to the raw ratings."""
    level = np.exp(np.asarray(mcmc.get_samples()["log_person"]))
    names, index = np.unique([r["person"] for r in rows], return_inverse=True)
    low, mid, high = np.quantile(level, [0.025, 0.5, 0.975], axis=0)
    first = np.unique(index, return_index=True)[1]
    highest = [max(np.nanmax(r["rating"]) for r in rows if r["person"] == n) for n in names]
    return pd.DataFrame(
        dict(
            person=names,
            mssq=[rows[i]["mssq"] for i in first],
            highest_rating=highest,
            level=mid,
            low=low,
            high=high,
        )
    )


def describe(rating: np.ndarray, rated: np.ndarray, person: np.ndarray, conditions: np.ndarray):
    """Features of a set of ratings that the model does not fit directly."""
    y = np.where(rated, rating, np.nan)
    highest = np.nanmax(y, axis=1)
    final = np.array([row[~np.isnan(row)][-1] for row in y])
    steps = [np.diff(row[~np.isnan(row)]) for row in y]
    change = np.concatenate(steps)
    mean_person = [np.nanmean(y[person == i]) for i in range(person.max() + 1)]
    matched = conditions.sum(axis=1) == 0
    return {
        "mean rating": np.nanmean(y),
        "share of ratings of 0": np.mean(y[rated] == 0),
        "share of journeys that reach 2": np.mean(highest >= 2),
        "share of journeys that reach 4": np.mean(highest >= 4),
        "last rating, matched": final[matched].mean(),
        **{
            f"last rating, {c}": final[conditions[:, i] == 1].mean()
            for i, c in enumerate(CONDITIONS)
        },
        "share of minutes with a change": np.mean(change != 0),
        "share of changes that are decreases": np.mean(change[change != 0] < 0)
        if change.any()
        else 0,
        "SD between persons of the mean rating": np.std(mean_person, ddof=1),
    }


def checks(mcmc: MCMC, design: dict, rating: np.ndarray, seed: int = 2) -> tuple:
    """Posterior predictive check: features of the ratings against simulated repetitions."""
    model = partial(rated_dose_model, dial=True, **design)
    simulated = Predictive(model, mcmc.get_samples())(jax.random.PRNGKey(seed))["rating"]
    simulated = np.asarray(simulated)
    args = design["rated"], design["person"], design["conditions"]
    observed = describe(rating, *args)
    repeated = pd.DataFrame([describe(y, *args) for y in simulated])
    table = pd.DataFrame(
        dict(
            observed=observed,
            median=repeated.median(),
            low=repeated.quantile(0.05),
            high=repeated.quantile(0.95),
            share_below=(repeated <= pd.Series(observed)).mean(),
        )
    )
    return table.rename_axis("feature").reset_index(), simulated


def figure(path: Path, design: dict, rating: np.ndarray, simulated: np.ndarray, table) -> None:
    """Mean rating over time with its predictive interval, and the level of every person."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    minutes, rated = 20, design["rated"]
    order = np.argsort(~rated, axis=1, kind="stable")[:, :minutes]  # the rated minutes first
    enough = rated.sum(axis=1)
    groups = {"matched": design["conditions"].sum(axis=1) == 0}
    groups |= {c: design["conditions"][:, i] == 1 for i, c in enumerate(CONDITIONS)}

    def held(y):
        """Ratings in the order of the rated minutes. The last one is kept after the journey."""
        taken = np.minimum(np.arange(minutes), enough[:, None] - 1)
        index = np.take_along_axis(order, np.minimum(taken, minutes - 1), axis=1)
        return np.take_along_axis(y, index, axis=-1)

    titles = dict(matched="Matched visual speed", gain="Faster", attenuation="Slower")
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplot_mosaic([["matched", *CONDITIONS, "level"]], figsize=(7.2, 2.7))
    observed = held(rating)
    repeated = np.stack([held(y) for y in simulated])
    x = np.arange(1, minutes + 1)
    for name, members in groups.items():
        ax = axes[name]
        low, high = np.quantile(repeated[:, members].mean(axis=1), [0.05, 0.95], axis=0)
        ax.fill_between(x, low, high, color="0.85", lw=0, label="90 % predictive interval")
        ax.plot(x, observed[members].mean(axis=0), color="#1F5FA8", lw=1.6, label="observed mean")
        ax.set(title=titles[name], ylim=(0, 2.6), xlim=(0, minutes), xlabel="Minutes in motion")
        ax.title.set_fontsize(8)
        if name != "matched":
            ax.set_yticklabels([])
    axes["matched"].set_ylabel("Rating (MISC)")
    axes["matched"].legend(frameon=False, fontsize=7, loc="upper left")
    table = table.sort_values("level").reset_index(drop=True)
    ax, never = axes["level"], table.highest_rating == 0
    for k, row in table.iterrows():
        ax.plot([row.low, row.high], [k, k], color="0.6", lw=1.2, zorder=1)
    for mask, face, label in ((~never, "#1F5FA8", "rated above 0"), (never, "white", "always 0")):
        ax.scatter(
            table.level[mask], table.index[mask], s=16, c=face, ec="#1F5FA8", zorder=2, label=label
        )
    ax.set(xscale="log", yticks=[], xlabel="Level after 20 min (MISC points)", ylabel="Persons")
    ax.set_xticks([0.01, 0.1, 1, 10], ["0.01", "0.1", "1", "10"])
    ax.legend(frameon=False, fontsize=7, loc="upper left", handletextpad=0.1)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    from msbench.dataset import get_dataset

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("glasgow"))
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--draws", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [per_minute(s) for s in get_dataset("ludicrous_speed").sessions]
    write(args.out, rows, *arrays(rows), args.warmup, args.draws, args.seed)


def write(out: Path, rows, design, rating, warmup: int, draws: int, seed: int) -> MCMC:
    """Fit the model and write the tables and the figure."""
    mcmc = fit(design, rating, warmup, draws, seed)
    extra = mcmc.get_extra_fields()
    print("divergences:", int(extra["diverging"].sum()))
    table, simulated = checks(mcmc, design, rating)
    people = persons(mcmc, rows)
    population(mcmc, design).round(4).to_csv(out / "glasgow_population.csv", index=False)
    people.round(4).to_csv(out / "glasgow_persons.csv", index=False)
    table.round(4).to_csv(out / "glasgow_checks.csv", index=False)
    figure(out / "glasgow.png", design, rating, simulated, people)
    return mcmc


if __name__ == "__main__":
    main()

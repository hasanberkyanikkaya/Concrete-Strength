"""Extra experiments for the poster, run separately from run_experiment.py.

1. Split protocol. The same models, tuned and tested the same way, under a
   row-level random 70/15/15 split and under the mix-grouped split. A random
   split lets one mix sit in training at one age and in testing at another, so
   the gap between the two shows how much a random split overstates accuracy.
2. XGBoost. A gradient-boosting baseline, tuned on each split's validation set
   like every other model (early stopping on the validation set, as for the MLPs).

Usage:
    python extra_experiments.py              # 20 seeds, both protocols
    python extra_experiments.py --fast       # smoke test (tiny grids, 2 seeds)
    python extra_experiments.py --seeds 10   # fewer seeds
Progress is saved after every (protocol, seed); a rerun resumes where it stopped.
"""
import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src import data as D
from src import evaluate as E
from src import models as M
from src import plotting as P

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # Segoe UI missing on Linux

MODELS = C.MODEL_ORDER + ["XGBoost"]
PROTOCOLS = ("grouped", "random")
XGB_GRID = {
    "max_depth": [3, 4, 6],
    "learning_rate": [0.03, 0.1],
    "subsample": [0.8, 1.0],
    "min_child_weight": [1, 5],
}
XGB_MAX_TREES = 3000
XGB_EARLY_STOP = 100
# Paired comparisons on the grouped splits: (a, b) reports RMSE_a - RMSE_b.
XGB_PAIRS = [
    ("XGBoost", "RandomForest"),
    ("XGBoost", "SVR"),
    ("MLP-B", "XGBoost"),
    ("MLP-C", "XGBoost"),
]
P.MODEL_COLORS.setdefault("XGBoost", P.SERIES[6])


def log(msg=""):
    print(msg, flush=True)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true", help="tiny grids, few epochs, 2 seeds (smoke test)")
    ap.add_argument("--seeds", type=int, default=len(C.REPEAT_SEEDS), help="number of seeds (max 20)")
    ap.add_argument("--protocols", default="grouped,random", help="comma-separated: grouped,random")
    ap.add_argument("--out", default=None, help="output folder (default results/extra)")
    ap.add_argument("--fresh", action="store_true", help="ignore saved progress and start over")
    return ap.parse_args()


# ---------------------------------------------------------------- splitting
def random_split(n_rows, seed, fractions=C.SPLIT_FRACTIONS) -> D.Split:
    """Row-level random 70/15/15 split: the same mix can land in several subsets."""
    _, f_val, f_test = fractions
    idx = np.random.default_rng(seed).permutation(n_rows)
    n_test, n_val = round(f_test * n_rows), round(f_val * n_rows)
    return D.Split(train=np.sort(idx[n_test + n_val:]),
                   val=np.sort(idx[n_test:n_test + n_val]),
                   test=np.sort(idx[:n_test]))


def make_split(df, protocol, seed) -> D.Split:
    if protocol == "grouped":
        return D.group_split(df, seed)
    if protocol == "random":
        return random_split(len(df), seed)
    raise ValueError(protocol)


# ---------------------------------------------------------------- XGBoost
class XGBBest:
    """Predicts with the trees up to the best validation iteration."""

    def __init__(self, model):
        self.model = model
        self.n_trees = int(model.best_iteration) + 1

    def predict(self, X):
        return self.model.predict(X, iteration_range=(0, self.n_trees))


def fit_xgb(params, seed, data) -> M.FitResult:
    from xgboost import XGBRegressor

    model = XGBRegressor(
        n_estimators=XGB_MAX_TREES, early_stopping_rounds=XGB_EARLY_STOP,
        objective="reg:squarederror", tree_method="hist",
        random_state=seed, n_jobs=-1, **params,
    )
    t0 = time.perf_counter()
    model.fit(data.X_train, data.y_train, eval_set=[(data.X_val, data.y_val)], verbose=False)
    elapsed = time.perf_counter() - t0
    wrapped = XGBBest(model)
    return M.FitResult("XGBoost", {**params, "n_trees": wrapped.n_trees}, wrapped, elapsed,
                       wrapped.n_trees, "trees", M.rmse(data.y_val, wrapped.predict(data.X_val)))


def tune_xgb(seed, data, fast=False) -> M.FitResult:
    best = None
    for params in M.iter_grid(XGB_GRID, fast):
        res = fit_xgb(params, seed, data)
        if best is None or res.val_rmse < best.val_rmse:
            best = res
    return best


def tune_all(seed, data, fast=False) -> dict:
    """Every model tuned on this split's validation set, exactly as in run_experiment.py."""
    quiet = lambda *_: None
    fitted = {}
    for name in C.MODEL_ORDER:
        base = fitted["MLP-B"].params if name == "MLP-C" else None
        fitted[name], _ = M.tune(name, seed, data, base_params=base, fast=fast, log=quiet)
    fitted["XGBoost"] = tune_xgb(seed, data, fast)
    return fitted


# ---------------------------------------------------------------- experiment
def run(df, protocols, seeds, raw_path, fast, fresh):
    raw = pd.read_csv(raw_path) if raw_path.exists() and not fresh else pd.DataFrame()
    mix = df["mix_id"].to_numpy()
    for protocol in protocols:
        for seed in seeds:
            if len(raw) and ((raw["protocol"] == protocol) & (raw["seed"] == seed)).any():
                log(f"   {protocol:>7} seed {seed:>5} already done, skipped")
                continue
            t0 = time.perf_counter()
            split = make_split(df, protocol, seed)
            data = D.make_arrays(df, split)
            # Share of test rows whose mix also appears in training (0 for the grouped split).
            leak = float(np.isin(mix[split.test], mix[split.train]).mean())
            fitted = tune_all(seed, data, fast)
            rows = []
            for name in MODELS:
                p = fitted[name].model.predict(data.X_test)
                rows.append({
                    "protocol": protocol, "seed": seed, "model": name,
                    **E.regression_metrics(data.y_test, p),
                    "val_RMSE": fitted[name].val_rmse,
                    "params": json.dumps(fitted[name].params, default=str),
                    "train_rows": len(split.train), "test_rows": len(split.test),
                    "test_mix_in_train": leak,
                })
            raw = pd.concat([raw, pd.DataFrame(rows)], ignore_index=True)
            raw.to_csv(raw_path, index=False)      # save progress after every split
            log(f"   {protocol:>7} seed {seed:>5} done in {time.perf_counter() - t0:5.1f} s "
                f"(test rows whose mix is in train: {leak:.0%})")
    return raw


def summarise(raw):
    summ = raw.groupby(["protocol", "model"])[["RMSE", "MAE", "R2"]].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    return summ.reset_index()


def protocol_gap(raw, summ):
    """Per model: grouped vs. random RMSE and R², and how much the random split flatters."""
    piv = summ.pivot(index="model", columns="protocol", values=["RMSE_mean", "R2_mean"])
    rows = []
    for name in MODELS:
        if name not in piv.index:
            continue
        g_rmse, r_rmse = piv.loc[name, ("RMSE_mean", "grouped")], piv.loc[name, ("RMSE_mean", "random")]
        wide = raw[raw["model"] == name].pivot(index="seed", columns="protocol", values="RMSE")
        rows.append({
            "model": name,
            "RMSE_grouped": g_rmse, "RMSE_random": r_rmse,
            "RMSE_lower_with_random_pct": 100 * (g_rmse - r_rmse) / g_rmse,
            "R2_grouped": piv.loc[name, ("R2_mean", "grouped")],
            "R2_random": piv.loc[name, ("R2_mean", "random")],
            "seeds_random_lower": f"{int((wide['random'] < wide['grouped']).sum())}/{len(wide.dropna())}",
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figures
def plot_protocols(gap, path):
    names = list(gap["model"])
    ypos = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.0, 0.5 * len(names) + 1.5))
    for y_, row in zip(ypos, gap.itertuples()):
        color = P.MODEL_COLORS[row.model]
        ax.plot([row.RMSE_random, row.RMSE_grouped], [y_, y_], color=P.GRID, lw=4, zorder=1)
        ax.scatter(row.RMSE_random, y_, s=52, facecolor=P.SURFACE, edgecolor=color, linewidth=2, zorder=3)
        ax.scatter(row.RMSE_grouped, y_, s=52, color=color, zorder=3)
        ax.text(1.01, y_, f"{row.RMSE_random:.2f} → {row.RMSE_grouped:.2f}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=8, color=P.INK)
    ax.set_yticks(ypos, names)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(gap["RMSE_grouped"].max(), gap["RMSE_random"].max()) * 1.15)
    ax.set_xlabel("Test RMSE (MPa), mean over seeds")
    handles = [
        Line2D([], [], marker="o", ls="none", mfc=P.SURFACE, mec=P.INK2, mew=2, ms=7, label="random split (rows)"),
        Line2D([], [], marker="o", ls="none", color=P.INK2, ms=7, label="grouped split (mixes)"),
    ]
    ax.legend(handles=handles, loc="lower right")
    P._suptitle(fig, "A random split makes every model look better")
    ax.set_title("same models, tuning and test protocol; only the way the data are split differs",
                 fontsize=8, fontweight="normal", color=P.INK2)
    fig.tight_layout()
    P._save(fig, path)


# ---------------------------------------------------------------- summary
def write_summary(out, raw, summ, gap, comps, fast):
    lines = ["# Extra experiments: split protocol and XGBoost", ""]
    if fast:
        lines += ["> **FAST smoke-test run** - grids, epochs and seeds reduced; numbers are not final.", ""]
    seeds = raw.groupby("protocol")["seed"].nunique().to_dict()
    lines += [f"Seeds per protocol: {seeds}.", ""]

    if gap is not None:
        leak = raw.loc[raw["protocol"] == "random"].groupby("seed")["test_mix_in_train"].first()
        lines += ["## Random vs. grouped split", "",
                  f"Under the random split, on average {leak.mean():.0%} of the test rows belong to a mix "
                  "that also appears in training (at another age). Under the grouped split this share is 0.", "",
                  "`RMSE_lower_with_random_pct`: how much lower the random-split RMSE is, relative to the "
                  "grouped-split RMSE. `seeds_random_lower`: seeds where the random split gave the lower RMSE.",
                  "", E.md_table(gap), ""]

    for protocol in PROTOCOLS:
        part = summ[summ["protocol"] == protocol].drop(columns="protocol").set_index("model")
        if len(part):
            part = part.reindex([m for m in MODELS if m in part.index])
            lines += [f"## Test performance, {protocol} split (mean / std over seeds)", "",
                      E.md_table(part.reset_index()), ""]

    original = C.RESULTS_DIR / "repeated_splits_summary.csv"
    if original.exists() and (summ["protocol"] == "grouped").any():
        orig = pd.read_csv(original).set_index("model")["RMSE_mean"]
        here = summ[summ["protocol"] == "grouped"].set_index("model")["RMSE_mean"]
        check = pd.DataFrame({"RMSE_this_run": here, "RMSE_run_experiment": orig}).dropna().reset_index()
        lines += ["## Check against run_experiment.py (grouped split)", "",
                  "Same seeds and protocol; small differences come from library versions and hardware.", "",
                  E.md_table(check), ""]

    if comps is not None and len(comps):
        cols = ["comparison", "mean_diff", "std_diff", "ci95_low", "ci95_high", "a_better_count",
                "p_corrected_t", "p_corrected_t_holm", "p_wilcoxon_holm"]
        lines += ["## XGBoost: paired comparisons on the grouped splits (RMSE_a - RMSE_b, negative = a better)",
                  "", "Corrected resampled t-test (Nadeau & Bengio, 2003) and Wilcoxon, Holm-adjusted "
                  "over these comparisons.", "", E.md_table(comps[cols]), ""]
        xgb = raw[(raw["protocol"] == "grouped") & (raw["model"] == "XGBoost")]["params"]
        lines += ["## XGBoost hyperparameters chosen per split", "",
                  E.md_table(xgb.value_counts().rename("splits").reset_index()), ""]
    (out / "summary_extra.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    args = parse_args()
    out = Path(args.out) if args.out else C.RESULTS_DIR / ("extra_fast" if args.fast else "extra")
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    P.apply_style()
    t_start = time.perf_counter()

    protocols = [p.strip() for p in args.protocols.split(",") if p.strip()]
    if not set(protocols) <= set(PROTOCOLS):
        raise SystemExit(f"--protocols must be from {PROTOCOLS}")
    n_seeds = 2 if args.fast else max(1, min(args.seeds, len(C.REPEAT_SEEDS)))
    seeds = list(C.REPEAT_SEEDS[:n_seeds])

    df, _ = D.prepare()
    log(f"== {len(protocols)} protocol(s) x {len(seeds)} seeds x {len(MODELS)} models -> {out}")
    raw = run(df, protocols, seeds, out / "protocol_raw.csv", args.fast, args.fresh)
    raw = raw[raw["seed"].isin(seeds) & raw["protocol"].isin(protocols)]

    summ = summarise(raw)
    summ.to_csv(out / "protocol_summary.csv", index=False)

    gap = None
    if {"grouped", "random"} <= set(raw["protocol"]):
        gap = protocol_gap(raw, summ)
        gap.to_csv(out / "protocol_gap.csv", index=False)
        plot_protocols(gap, figs / "split_protocol_rmse.png")
        log("\n   Random vs. grouped split (mean test RMSE, MPa):")
        log(gap.round(3).to_string(index=False))

    comps = None
    grouped = raw[raw["protocol"] == "grouped"]
    if grouped["seed"].nunique() >= 2:
        ratio = float((grouped["test_rows"] / grouped["train_rows"]).mean())
        comps = E.paired_comparison(grouped[["seed", "model", "RMSE"]], XGB_PAIRS, ratio)
        comps.to_csv(out / "xgb_paired_comparisons.csv", index=False)
        P.plot_paired_differences(grouped[["seed", "model", "RMSE"]], comps, figs / "xgb_paired_differences.png")
        log("\n   XGBoost paired comparisons (grouped splits):")
        log(comps[["comparison", "mean_diff", "ci95_low", "ci95_high", "a_better_count",
                   "p_corrected_t_holm", "p_wilcoxon_holm"]].round(3).to_string(index=False))

    write_summary(out, raw, summ, gap, comps, args.fast)
    log(f"\nDone in {time.perf_counter() - t_start:.0f} s. Results in {out}")


if __name__ == "__main__":
    main()

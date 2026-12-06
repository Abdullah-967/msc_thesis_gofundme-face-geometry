"""Plot the paired bootstrap AUROC contrast between two feature sets, one row per model family.

Usage: python src/plot_paired_bootstrap_contrast.py [--stage tuned] [--base FS2] [--cand FS3]
Inputs : mlruns/mlflow.db and the child-run predictions.csv files of one nested-CV sweep
         (generated locally by running notebooks/modelling/01_train_and_track.ipynb)
Output : notebooks/modelling/figures/paired_bootstrap_contrast_<stage>_<cand>_vs_<base>.{png,pdf,csv}
Left column: replicate AUROC of the two feature sets; right column: their difference per replicate.
The paired replicates repeat the sweep's within-fold observation bootstrap (same seed, same draws);
the unpaired replicates resample the candidate feature set independently, as a counterfactual only.
"""
import argparse
import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.offsetbox import AnchoredText
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
MLFLOW_DB = ROOT / "mlruns" / "mlflow.db"
ARTIFACT_ROOT = ROOT / "mlruns" / "artifacts"
DEFAULT_OUT_DIR = ROOT / "notebooks" / "modelling" / "figures"
EXPERIMENT_ID = 2
DEFAULT_SWEEP = "fs1_fs2_fs3_nested_5x5_unweighted"

# Colour encodes the resampling scheme (slots of the seaborn theme palette); rows identify the family.
PAIRED_COLOR = "C1"
UNPAIRED_COLOR = "C7"
REFERENCE_COLOR = "0.2"
FIG_WIDTH_IN = 5.0
ROW_HEIGHT_IN = 1.9
FIG_DPI = 300
CI_LEVEL = 95.0
# Logged contrasts are rounded to four decimals, so a faithful rerun agrees within half a unit.
LOGGED_ROUNDING_TOL = 5.1e-5


def load_sweep(sweep_name: str, stage: str) -> tuple[dict[str, str], dict[tuple[str, str], pd.DataFrame], Path]:
    """Return the sweep's parameters, its stage predictions keyed by (feature_set, family), and its artifact dir."""
    finished = "{alias}status = 'FINISHED' AND {alias}lifecycle_stage = 'active'"
    con = sqlite3.connect(f"file:{MLFLOW_DB.as_posix()}?mode=ro", uri=True)
    try:
        parents = pd.read_sql(
            f"SELECT run_uuid FROM runs WHERE experiment_id = ? AND name = ? AND {finished.format(alias='')}",
            con,
            params=(EXPERIMENT_ID, sweep_name),
        )
        if len(parents) != 1:
            raise ValueError(f"Expected one finished run named {sweep_name!r}; found {len(parents)}.")
        parent_id = str(parents["run_uuid"].iloc[0])
        sweep_params = pd.read_sql(
            "SELECT key, value FROM params WHERE run_uuid = ?", con, params=(parent_id,)
        ).set_index("key")["value"].to_dict()
        children = pd.read_sql(
            "SELECT r.run_uuid, p.key, p.value FROM runs r "
            "JOIN tags t ON t.run_uuid = r.run_uuid AND t.key = 'mlflow.parentRunId' "
            "JOIN params p ON p.run_uuid = r.run_uuid "
            f"WHERE t.value = ? AND {finished.format(alias='r.')} "
            "AND p.key IN ('stage', 'feature_set', 'model_family')",
            con,
            params=(parent_id,),
        ).pivot(index="run_uuid", columns="key", values="value")
    finally:
        con.close()

    predictions: dict[tuple[str, str], pd.DataFrame] = {}
    for run_id, row in children[children["stage"] == stage].iterrows():
        predictions[(row["feature_set"], row["model_family"])] = pd.read_csv(
            ARTIFACT_ROOT / str(run_id) / "artifacts" / "tables" / "predictions.csv"
        )
    if not predictions:
        raise ValueError(f"No finished child runs for stage {stage!r} in {sweep_name!r}.")
    return sweep_params, predictions, ARTIFACT_ROOT / parent_id / "artifacts"


def draw_fold_counts(y_fold: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Draw (n_boot x n_fold) observation-bootstrap multiplicity counts for one outer test fold."""
    n_fold = len(y_fold)
    boot_idx = rng.integers(0, n_fold, size=(n_boot, n_fold))
    positives = y_fold[boot_idx].sum(axis=1)
    if ((positives < 2) | ((n_fold - positives) < 2)).any():
        raise RuntimeError("A bootstrap replicate lost a class; the sweep's redraw rule would be needed here.")
    counts = np.zeros((n_boot, n_fold), dtype=np.float64)
    np.add.at(counts, (np.broadcast_to(np.arange(n_boot)[:, None], boot_idx.shape), boot_idx), 1.0)
    return counts


def weighted_auroc(y_fold: np.ndarray, prob_fold: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Return the tie-aware AUROC of every bootstrap replicate described by a row of counts."""
    order = np.argsort(prob_fold, kind="mergesort")
    prob_sorted = prob_fold[order]
    y_sorted = y_fold[order].astype(np.float64)
    tie_starts = np.r_[0, np.flatnonzero(prob_sorted[1:] != prob_sorted[:-1]) + 1]
    weights = counts[:, order]
    pos = np.add.reduceat(weights * y_sorted[None, :], tie_starts, axis=1)
    neg = np.add.reduceat(weights * (1.0 - y_sorted[None, :]), tie_starts, axis=1)
    neg_below = np.cumsum(neg, axis=1) - neg
    return np.sum(pos * (neg_below + 0.5 * neg), axis=1) / (pos.sum(axis=1) * neg.sum(axis=1))


def bootstrap_replicates(
    predictions: dict[tuple[str, str], pd.DataFrame],
    families: list[str],
    base_fs: str,
    cand_fs: str,
    n_boot: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return one row per (family, replicate) with both AUROCs and their deltas, plus the observed delta."""
    reference = next(iter(predictions.values()))
    for key, frame in predictions.items():
        if not frame["campaign_id"].equals(reference["campaign_id"]):
            raise ValueError(f"campaign_id order differs between prediction tables ({key}).")
    y_all = reference["y_true"].to_numpy(dtype=np.int64)
    fold_all = reference["outer_fold"].to_numpy(dtype=np.int64)
    fold_ids = sorted(int(k) for k in np.unique(fold_all))

    paired_rng = np.random.default_rng(seed)
    # A separate stream leaves the paired draws identical to the sweep's own.
    independent_rng = np.random.default_rng(seed + 1)
    sums = {
        fam: {name: np.zeros(n_boot) for name in ("base", "cand", "cand_independent")} for fam in families
    }
    observed = pd.Series(0.0, index=pd.Index(families, name="model"), name="d_auroc")
    for k in fold_ids:
        in_fold = fold_all == k
        y_k = y_all[in_fold]
        shared_counts = draw_fold_counts(y_k, n_boot, paired_rng)
        independent_counts = draw_fold_counts(y_k, n_boot, independent_rng)
        for fam in families:
            base_prob = predictions[(base_fs, fam)]["y_prob"].to_numpy(dtype=np.float64)[in_fold]
            cand_prob = predictions[(cand_fs, fam)]["y_prob"].to_numpy(dtype=np.float64)[in_fold]
            sums[fam]["base"] += weighted_auroc(y_k, base_prob, shared_counts)
            sums[fam]["cand"] += weighted_auroc(y_k, cand_prob, shared_counts)
            sums[fam]["cand_independent"] += weighted_auroc(y_k, cand_prob, independent_counts)
            observed[fam] += roc_auc_score(y_k, cand_prob) - roc_auc_score(y_k, base_prob)

    n_folds = float(len(fold_ids))
    frames = []
    for fam in families:
        base = sums[fam]["base"] / n_folds
        cand = sums[fam]["cand"] / n_folds
        frames.append(
            pd.DataFrame(
                {
                    "model": fam,
                    "base_auroc": base,
                    "cand_auroc": cand,
                    "paired_delta": cand - base,
                    "unpaired_delta": sums[fam]["cand_independent"] / n_folds - base,
                }
            )
        )
    return pd.concat(frames, ignore_index=True), observed / n_folds


def summarise(replicates: pd.DataFrame, observed: pd.Series) -> pd.DataFrame:
    """Tabulate observed Delta AUROC, percentile intervals, and replicate correlation per family."""
    tail = (100.0 - CI_LEVEL) / 200.0
    by_model = replicates.groupby("model", sort=False)
    return pd.DataFrame(
        {
            "d_auroc": observed,
            "paired_ci_low": by_model["paired_delta"].quantile(tail),
            "paired_ci_high": by_model["paired_delta"].quantile(1.0 - tail),
            "unpaired_ci_low": by_model["unpaired_delta"].quantile(tail),
            "unpaired_ci_high": by_model["unpaired_delta"].quantile(1.0 - tail),
            "replicate_corr": by_model.apply(lambda g: g["base_auroc"].corr(g["cand_auroc"]), include_groups=False),
            "share_paired_above_zero": by_model["paired_delta"].agg(lambda d: (d > 0.0).mean()),
        }
    )


def check_against_logged(summary: pd.DataFrame, sweep_dir: Path, stage: str, base_fs: str, cand_fs: str) -> None:
    """Raise if the recomputed paired contrasts differ from the sweep's logged paired_comparisons.csv."""
    logged = pd.read_csv(sweep_dir / "summary" / "paired_comparisons.csv")
    logged = logged[(logged["stage"] == stage) & (logged["contrast"] == f"{cand_fs} - {base_fs}")].set_index("model")
    pairs = (("d_auroc", "d_auroc"), ("paired_ci_low", "auroc_ci95_low"), ("paired_ci_high", "auroc_ci95_high"))
    for fam in summary.index:
        for ours, theirs in pairs:
            gap = abs(float(summary.loc[fam, ours]) - float(logged.loc[fam, theirs]))
            if gap > LOGGED_ROUNDING_TOL:
                raise AssertionError(f"{fam} {ours} differs from the logged {theirs} by {gap:.5f}.")


def signed(value: float, decimals: int) -> str:
    """Format a number with an explicit sign and a typographic minus."""
    return f"{value:+.{decimals}f}".replace("-", "−")


def plot_contrast(replicates: pd.DataFrame, summary: pd.DataFrame, base_fs: str, cand_fs: str) -> plt.Figure:
    """Draw one row per family: replicate AUROC scatter (left) and replicate Delta AUROC densities (right)."""
    sns.set_theme(context="paper", style="ticks", rc={"pdf.fonttype": 42, "ps.fonttype": 42})
    families = list(summary.index)
    fig, axes = plt.subplots(
        len(families),
        2,
        figsize=(FIG_WIDTH_IN, ROW_HEIGHT_IN * len(families)),
        sharex="col",
        sharey="col",
        width_ratios=(1.0, 1.7),
        layout="constrained",
        squeeze=False,
    )
    auroc_values = replicates[["base_auroc", "cand_auroc"]].to_numpy()
    auroc_limits = (auroc_values.min(), auroc_values.max())
    by_model = dict(tuple(replicates.groupby("model", sort=False)))

    for (ax_joint, ax_delta), fam in zip(axes, families):
        stats = summary.loc[fam]
        sns.scatterplot(
            data=by_model[fam], x="base_auroc", y="cand_auroc", color=PAIRED_COLOR, s=6, alpha=0.35,
            linewidth=0, rasterized=True, ax=ax_joint,
        )
        ax_joint.axline((auroc_limits[0], auroc_limits[0]), slope=1.0, color=REFERENCE_COLOR, ls="--", lw=0.8,
                        label=f"{cand_fs} = {base_fs}")
        ax_joint.set(xlim=auroc_limits, ylim=auroc_limits, box_aspect=1.0,
                     xlabel=f"{base_fs} AUROC", ylabel=f"{cand_fs} AUROC")
        ax_joint.locator_params(nbins=4)
        ax_joint.tick_params(labelbottom=True)
        ax_joint.set_title(fam.upper(), loc="left")
        ax_joint.add_artist(AnchoredText(f"r = {stats['replicate_corr']:.3f}", loc="upper left", frameon=False))
        sns.despine(ax=ax_joint)

        sns.kdeplot(data=by_model[fam], x="paired_delta", color=PAIRED_COLOR, fill=True, alpha=0.3,
                    label="paired resampling", ax=ax_delta)
        # Re-evaluating the same density between the interval bounds shades the interval inside the curve.
        sns.kdeplot(data=by_model[fam], x="paired_delta", color=PAIRED_COLOR, fill=True, alpha=0.5, linewidth=0,
                    clip=(stats["paired_ci_low"], stats["paired_ci_high"]),
                    label=f"{CI_LEVEL:.0f}% paired interval", ax=ax_delta)
        ax_delta.axvline(stats["d_auroc"], color=PAIRED_COLOR, lw=1.5, label="observed Δ")
        ax_delta.set_title(
            f"Δ = {signed(stats['d_auroc'], 4)}  "
            f"[{signed(stats['paired_ci_low'], 4)}, {signed(stats['paired_ci_high'], 4)}]",
            loc="left",
        )

    # The x-axis is set by the paired replicates; the much wider unpaired density is evaluated inside it only.
    delta_limits = axes[0, 1].get_xlim()
    for ax_delta, fam in zip(axes[:, 1], families):
        sns.kdeplot(data=by_model[fam], x="unpaired_delta", color=UNPAIRED_COLOR, fill=True, alpha=0.45,
                    linewidth=0, clip=delta_limits, zorder=0, label="unpaired resampling (continues off-axis)",
                    ax=ax_delta)
        ax_delta.axvline(0.0, color=REFERENCE_COLOR, lw=0.8)
        ax_delta.set(xlim=delta_limits, yticks=[], ylabel="", xlabel=f"Δ AUROC ({cand_fs} − {base_fs})")
        ax_delta.tick_params(labelbottom=True)
        sns.despine(ax=ax_delta, left=True)

    joint_handles, joint_labels = axes[-1, 0].get_legend_handles_labels()
    delta_handles, delta_labels = axes[-1, 1].get_legend_handles_labels()
    fig.legend(joint_handles + delta_handles, joint_labels + delta_labels, loc="outside lower center",
               ncol=2, frameon=False)
    return fig


def main() -> None:
    """Recompute the contrasts, check them against the logged table, and save the figure and its numbers."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sweep", default=DEFAULT_SWEEP, help="MLflow parent run name of the nested-CV sweep.")
    parser.add_argument("--stage", default="tuned")
    parser.add_argument("--base", default="FS2")
    parser.add_argument("--cand", default="FS3")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    sweep_params, predictions, sweep_dir = load_sweep(args.sweep, args.stage)
    replicates, observed = bootstrap_replicates(
        predictions,
        sweep_params["model_families"].split(","),
        args.base,
        args.cand,
        n_boot=int(sweep_params["n_bootstrap"]),
        seed=int(sweep_params["seed"]),
    )
    summary = summarise(replicates, observed)
    check_against_logged(summary, sweep_dir, args.stage, args.base, args.cand)
    print(summary.round(4).to_string())

    fig = plot_contrast(replicates, summary, args.base, args.cand)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"paired_bootstrap_contrast_{args.stage}_{args.cand.lower()}_vs_{args.base.lower()}"
    fig.savefig(args.out_dir / f"{stem}.png", dpi=FIG_DPI, bbox_inches="tight")
    fig.savefig(args.out_dir / f"{stem}.pdf", dpi=FIG_DPI, bbox_inches="tight")
    summary.to_csv(args.out_dir / f"{stem}.csv")
    print(f"Saved {stem}.png/.pdf/.csv to {args.out_dir}")


if __name__ == "__main__":
    main()

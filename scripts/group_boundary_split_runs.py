"""Runs of ``train_boundary_split_model.py`` grouped by experiment: the seeds of each experiment,
their mean, and the score of the mean of their predictions.

``scripts/summarise_boundary_split_runs.py`` lists runs one by one and
``scripts/compare_boundary_split_runs.py`` compares a few in depth; this script answers "which
EXPERIMENT is better" when every experiment was run with several seeds. Runs belong to one
experiment when their names differ only in the timestamp and a ``_seed<N>`` tag.

Reads ``evaluation/predictions_<split>_<checkpoint>.nc`` of each run directory and prints, in ppb:

1. the summed background on the validation and test splits: RMSE of every seed, their mean, the
   RMSE (and bias, and RMSE by season) of the seed-averaged prediction, and its difference from
   the seed-averaged prediction of ``--reference`` with a 95 % interval from a bootstrap over days;
2. for four-output experiments, the same for the contribution of each boundary (test split).

The interval covers the sampling of the test days only. It says nothing about the spread between
seeds, which the per-seed columns show: with two seeds per experiment, differences smaller than
that spread are not established.

All runs are compared on the soundings they share (the intersection of their times), so runs
scored on every sounding can be set beside runs scored on every 2nd one.

Usage::

    python scripts/group_boundary_split_runs.py RUN_DIR [RUN_DIR ...] [--checkpoint best_total]
        [--reference LABEL] [--json OUT.json]
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_boundary_split_runs import bootstrap_rmse_difference  # noqa: E402
from gates.data.boundary_targets import BOUNDARIES, PPB  # noqa: E402
from gates.evaluation.boundary_metrics import SEASONS, error_statistics, seasonal_statistics  # noqa: E402

SPLITS = ("val", "test")


def experiment_of(run_name):
    """``(experiment label, seed tag or None)`` of a run directory name."""
    label = re.sub(r"_\d{8}_\d{6}$", "", run_name)             # the timestamp
    seed = re.search(r"_seed(\d+)(?=_|$)", label)
    label = re.sub(r"_seed\d+(?=_|$)", "", label)
    for prefix in ("boundary_split_brazil_", "boundary_split_"):
        if label.startswith(prefix):
            label = label[len(prefix):]
    return label, (int(seed.group(1)) if seed else None)


def read_predictions(run_dir, split, checkpoint):
    """Times, truth and prediction [ppb] (n, outputs) and the checkpoint's epoch."""
    path = Path(run_dir) / "evaluation" / f"predictions_{split}_{checkpoint}.nc"
    with xr.open_dataset(path, engine="h5netcdf") as ds:
        return {"time": ds.time.values, "truth": ds.truth.values * PPB, "pred": ds.prediction.values * PPB,
                "epoch": int(ds.attrs.get("checkpoint_epoch", -1))}


def group_runs(run_dirs, checkpoint):
    """``{label: [(seed, run dir, {split: predictions}), ...]}`` of the finished runs, and the skipped ones."""
    groups, skipped = {}, []
    for run in run_dirs:
        run = Path(run)
        if not all((run / "evaluation" / f"predictions_{s}_{checkpoint}.nc").exists() for s in SPLITS):
            skipped.append(run.name)
            continue
        label, seed = experiment_of(run.name)
        groups.setdefault(label, []).append((seed, run, {s: read_predictions(run, s, checkpoint) for s in SPLITS}))
    return groups, skipped


def shared_times(groups, split):
    times = None
    for runs in groups.values():
        for _, _, data in runs:
            times = data[split]["time"] if times is None else np.intersect1d(times, data[split]["time"])
    return times


def score_group(runs, split, times):
    """Scores of one experiment on the soundings ``times`` of a split."""
    cut = []
    for _, _, data in runs:
        d = data[split]
        keep = np.isin(d["time"], times)
        cut.append({"truth": d["truth"][keep], "pred": d["pred"][keep], "epoch": d["epoch"]})
    truth = cut[0]["truth"]
    if any(not np.allclose(c["truth"], truth, rtol=0, atol=1e-6) for c in cut[1:]):
        raise ValueError("the runs of one experiment disagree on the truth of the shared soundings")
    total_true = truth.sum(axis=1)
    mean_pred = np.mean([c["pred"] for c in cut], axis=0)
    out = {"n": int(len(times)), "epochs": [c["epoch"] for c in cut],
           "rmse_seeds": [error_statistics(c["pred"].sum(axis=1), total_true)["rmse"] for c in cut],
           "mean_prediction": seasonal_statistics(times, mean_pred.sum(axis=1), total_true),
           "error_of_mean_prediction": mean_pred.sum(axis=1) - total_true}
    if truth.shape[1] == len(BOUNDARIES):
        out["boundaries"] = {
            b: {"rmse_seeds": [error_statistics(c["pred"][:, k], truth[:, k])["rmse"] for c in cut],
                "mean_prediction": error_statistics(mean_pred[:, k], truth[:, k])}
            for k, b in enumerate(BOUNDARIES)}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="Run directories")
    ap.add_argument("--checkpoint", default="best_total", choices=["best", "best_total", "final"])
    ap.add_argument("--reference", default=None, help="Experiment label the others are compared with (default: the first)")
    ap.add_argument("--json", default=None, help="Also write the scores to this JSON file")
    args = ap.parse_args()

    groups, skipped = group_runs(args.runs, args.checkpoint)
    if not groups:
        sys.exit("no run with saved predictions among the directories given")
    reference = args.reference or next(iter(groups))
    if reference not in groups:
        sys.exit(f"--reference {reference!r} is not one of {list(groups)}")
    times = {split: shared_times(groups, split) for split in SPLITS}
    scores = {label: {"seeds": [seed for seed, _, _ in runs], "runs": [run.name for _, run, _ in runs],
                      **{split: score_group(runs, split, times[split]) for split in SPLITS}}
              for label, runs in groups.items()}

    width = max(len(label) for label in scores)
    print(f"Summed background, RMSE in ppb; checkpoint '{args.checkpoint}'; soundings shared by all runs: "
          f"validation {len(times['val'])}, test {len(times['test'])}. 'mean pred.' = the mean of the seeds' predictions.")
    print(f"{'experiment':{width}s} {'epochs':>11s} | {'val, seeds':>14s} {'mean':>6s} {'mean pred.':>10s} | "
          f"{'test, seeds':>14s} {'mean':>6s} {'mean pred.':>10s} {'bias':>6s} | " + " ".join(f"{s:>6s}" for s in SEASONS)
          + f" | test, mean pred. minus that of '{reference}' [95 % interval over days]")
    ref_error = scores[reference]["test"]["error_of_mean_prediction"]
    for label, entry in scores.items():
        val, test = entry["val"], entry["test"]
        annual = test["mean_prediction"]["annual"]
        line = (f"{label:{width}s} {'/'.join(str(e) for e in test['epochs']):>11s} | "
                f"{'/'.join(f'{x:.2f}' for x in val['rmse_seeds']):>14s} {np.mean(val['rmse_seeds']):6.2f} "
                f"{val['mean_prediction']['annual']['rmse']:10.2f} | "
                f"{'/'.join(f'{x:.2f}' for x in test['rmse_seeds']):>14s} {np.mean(test['rmse_seeds']):6.2f} "
                f"{annual['rmse']:10.2f} {annual['bias']:+6.2f} | "
                + " ".join(f"{test['mean_prediction'][s]['rmse']:6.2f}" for s in SEASONS))
        if label != reference:
            low, high, _ = bootstrap_rmse_difference(times["test"], test["error_of_mean_prediction"], ref_error)
            entry["test"]["difference_from_reference"] = {
                "reference": reference, "rmse_difference": annual["rmse"] - scores[reference]["test"]["mean_prediction"]["annual"]["rmse"],
                "interval_95": [low, high]}
            line += f" | {entry['test']['difference_from_reference']['rmse_difference']:+.2f} [{low:+.2f}, {high:+.2f}]"
        print(line)

    four = [label for label, entry in scores.items() if "boundaries" in entry["test"]]
    if four:
        print("\nContribution of each boundary, test split, RMSE in ppb: seeds, then the mean of the seeds' predictions [R2]")
        print(f"{'experiment':{width}s} " + " ".join(f"{b:>32s}" for b in BOUNDARIES))
        for label in four:
            b_scores = scores[label]["test"]["boundaries"]
            print(f"{label:{width}s} " + " ".join(
                f"{'/'.join(f'{x:.1f}' for x in b_scores[b]['rmse_seeds']):>17s} {b_scores[b]['mean_prediction']['rmse']:6.1f} "
                f"[{b_scores[b]['mean_prediction']['r2']:5.2f}]" for b in BOUNDARIES))
        first = scores[four[0]]["test"]["boundaries"]
        print("standard deviation of the truth [ppb]: "
              + ", ".join(f"{b} {first[b]['mean_prediction']['true_sd']:.1f}" for b in BOUNDARIES))
    if skipped:
        print(f"\nwithout saved predictions (still training?): {skipped}")
    if args.json:
        for entry in scores.values():
            for split in SPLITS:
                entry[split].pop("error_of_mean_prediction")
        Path(args.json).write_text(json.dumps({"checkpoint": args.checkpoint, "reference": reference,
                                               "n_shared": {s: int(len(times[s])) for s in SPLITS}, "scores": scores}, indent=1))
        print(f"\nwritten: {args.json}")


if __name__ == "__main__":
    main()

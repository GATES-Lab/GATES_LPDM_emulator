"""Compare runs of ``train_boundary_split_model.py``: one-output and four-output background models.

Reads what ``evaluate_run`` wrote in each run directory (``evaluation/scores_<run>.json`` and
``evaluation/predictions_<split>_<checkpoint>.nc``) and prints, in ppb:

1. the summed background of every run (validation and test; test by season);
2. the four boundary contributions of the four-output runs (test);
3. every run against a reference run (default: the first one-output run) on the same test
   soundings, with a 95 % interval of the RMSE difference from a bootstrap over days;
4. how the boundary errors of a four-output run combine in the sum (correlations, variances);
5. a combination that needs no training: the reference run's summed background, split between the
   boundaries in the proportions the four-output run predicts;
6. what the errors mean when an inversion scales each boundary by its own factor.

Usage::

    python scripts/compare_boundary_split_runs.py RUN_DIR [RUN_DIR ...] [--checkpoint best_total]
        [--reference RUN_DIR] [--json OUT.json]

Checkpoints: ``best`` (lowest validation loss), ``best_total`` (lowest validation RMSE of the
summed background; the default here, because the summed background is what is compared) and
``final``. All three were chosen without the test split.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gates.data.boundary_targets import BOUNDARIES, PPB  # noqa: E402
from gates.evaluation.boundary_metrics import SEASONS, error_statistics  # noqa: E402


def load_run(run_dir):
    """Settings, history and scores of a run directory."""
    run_dir = Path(run_dir)
    name = run_dir.name
    out = run_dir / "training_outputs"
    settings = json.loads((out / f"training_settings_{name}.json").read_text())
    history = json.loads((out / f"history_{name}.json").read_text())
    scores = json.loads((run_dir / "evaluation" / f"scores_{name}.json").read_text())
    label = "_".join(name.split("_")[:-2])   # without the timestamp
    for prefix in ("boundary_split_brazil_", "boundary_split_"):
        if label.startswith(prefix):
            label = label[len(prefix):]
    return {"dir": run_dir, "name": name, "label": label, "settings": settings, "history": history,
            "scores": scores, "four": settings["model_parameters"].get("num_classes", 1) == 4}


def predictions(run, split, checkpoint):
    """Truth and prediction of a split in ppb: ``(times, truth (n, k), prediction (n, k))``."""
    with xr.open_dataset(run["dir"] / "evaluation" / f"predictions_{split}_{checkpoint}.nc", engine="h5netcdf") as ds:
        return ds.time.values, ds.truth.values * PPB, ds.prediction.values * PPB


def bootstrap_rmse_difference(times, err_a, err_b, n_boot=2000, seed=0):
    """95 % interval of RMSE(a) - RMSE(b) on the same soundings, resampling whole days (soundings
    of one day share the weather, so they are not independent)."""
    days = pd.DatetimeIndex(times).normalize()
    codes, _ = pd.factorize(days)
    n_days = codes.max() + 1
    sq_a = np.bincount(codes, weights=err_a ** 2, minlength=n_days)
    sq_b = np.bincount(codes, weights=err_b ** 2, minlength=n_days)
    count = np.bincount(codes, minlength=n_days).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, n_days, size=(n_boot, n_days))
    n = count[pick].sum(axis=1)
    diff = np.sqrt(sq_a[pick].sum(axis=1) / n) - np.sqrt(sq_b[pick].sum(axis=1) / n)
    return float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5)), int(n_days)


def fmt(v, width=7, digits=2, sign=False):
    return f"{v:{'+' if sign else ''}{width}.{digits}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="Run directories")
    ap.add_argument("--checkpoint", default="best_total", choices=["best", "best_total", "final"])
    ap.add_argument("--reference", default=None, help="Run directory to compare against (default: first one-output run)")
    ap.add_argument("--json", default=None, help="Also write the numbers to this JSON file")
    args = ap.parse_args()
    ck = args.checkpoint

    runs = [load_run(r) for r in args.runs]
    reference = load_run(args.reference) if args.reference else next((r for r in runs if not r["four"]), None)
    width = max(len(r["label"]) for r in runs)
    result = {"checkpoint": ck, "runs": {}}

    print(f"\n1. Summed background [ppb], checkpoint '{ck}' (chosen on the validation year)\n")
    print(f"{'run':{width}s}  {'lr':>7s} {'seed':>4s} {'epoch':>5s} | {'val RMSE':>8s} | {'test n':>6s} {'RMSE':>7s} {'bias':>7s} "
          f"{'sigma':>7s} {'R2':>6s} | " + " ".join(f"{s:>6s}" for s in SEASONS) + "   (test RMSE by season)")
    for r in runs:
        s = r["settings"]
        val = r["scores"]["val"][ck]["total"]["annual"]
        test = r["scores"]["test"][ck]["total"]
        a = test["annual"]
        print(f"{r['label']:{width}s}  {s['learning_rate']:7.0e} {s['seed']:4d} {str(r['scores']['checkpoint_epochs'][ck]):>5s} | "
              f"{fmt(val['rmse'], 8)} | {a['n']:6d} {fmt(a['rmse'])} {fmt(a['bias'], sign=True)} {fmt(a['sigma'])} {fmt(a['r2'], 6, 3)} | "
              + " ".join(fmt(test[season]["rmse"], 6) for season in SEASONS))
        result["runs"][r["name"]] = {"label": r["label"], "learning_rate": s["learning_rate"], "seed": s["seed"],
                                     "epoch": r["scores"]["checkpoint_epochs"][ck], "val_total": val, "test_total": test}
    a = runs[0]["scores"]["test"][ck]["total"]["annual"]
    print(f"\n   Truth, test year: mean {a['true_mean']:.1f} ppb, SD {a['true_sd']:.2f} ppb. "
          f"Validation: n = {runs[0]['scores']['n_samples']['val']}.")
    print("   Other checkpoints, test RMSE of the summed background [ppb]: " + "; ".join(
        f"{r['label']}: " + ", ".join(f"{c} {r['scores']['test'][c]['total']['annual']['rmse']:.2f} "
                                     f"(ep {r['scores']['checkpoint_epochs'][c]})" for c in ("best", "best_total", "final"))
        for r in runs))

    four_runs = [r for r in runs if r["four"]]
    if four_runs:
        print(f"\n2. Contribution of each boundary, test year [ppb], checkpoint '{ck}'\n")
        print(f"{'run':{width}s}  {'boundary':8s} {'truth mean':>10s} {'truth SD':>8s} | {'RMSE':>7s} {'bias':>7s} {'sigma':>7s} {'R2':>7s}")
        for r in four_runs:
            for b in BOUNDARIES:
                a = r["scores"]["test"][ck][b]["annual"]
                print(f"{r['label']:{width}s}  {b:8s} {fmt(a['true_mean'], 10, 1)} {fmt(a['true_sd'], 8, 1)} | {fmt(a['rmse'])} "
                      f"{fmt(a['bias'], sign=True)} {fmt(a['sigma'])} {fmt(a['r2'], 7, 4)}")

    if reference is not None:
        t_ref, true_ref, pred_ref = predictions(reference, "test", ck)
        err_ref = pred_ref.sum(axis=1) - true_ref.sum(axis=1)
        print(f"\n3. Against the reference run '{reference['label']}' on the same test soundings: RMSE of the summed "
              f"background [ppb]\n")
        print(f"{'run':{width}s}  {'RMSE':>7s} {'reference':>9s} {'difference':>10s}  95 % interval (bootstrap over days)")
        for r in runs:
            if r["name"] == reference["name"]:
                continue
            t, true, pred = predictions(r, "test", ck)
            if not np.array_equal(t, t_ref):
                print(f"{r['label']:{width}s}  different test soundings: skipped")
                continue
            if not np.allclose(true.sum(axis=1), true_ref.sum(axis=1), atol=1e-3):
                raise ValueError(f"{r['label']}: the summed truth differs from the reference run's")
            err = pred.sum(axis=1) - true.sum(axis=1)
            lo, hi, n_days = bootstrap_rmse_difference(t, err, err_ref)
            rmse, rmse_ref = np.sqrt(np.mean(err ** 2)), np.sqrt(np.mean(err_ref ** 2))
            print(f"{r['label']:{width}s}  {fmt(rmse)} {fmt(rmse_ref, 9)} {fmt(rmse - rmse_ref, 10, sign=True)}  "
                  f"[{lo:+.2f}, {hi:+.2f}]  ({n_days} days)   error correlation with the reference: "
                  f"{np.corrcoef(err, err_ref)[0, 1]:.2f}")
            result["runs"][r["name"]]["vs_reference"] = {"reference": reference["name"], "rmse_difference": float(rmse - rmse_ref),
                                                         "interval95": [lo, hi]}

    for r in four_runs:
        t, true, pred = predictions(r, "test", ck)
        err = pred - true
        total_err = err.sum(axis=1)
        print(f"\n4. {r['label']}: how the boundary errors combine in the sum (test year)\n")
        corr = np.corrcoef(err.T)
        print("   correlation of the errors:      " + " ".join(f"{b:>7s}" for b in BOUNDARIES))
        for i, b in enumerate(BOUNDARIES):
            print(f"   {b:30s}  " + " ".join(fmt(corr[i, j]) for j in range(4)))
        independent = float(np.sqrt(np.sum(err.var(axis=0))))
        print(f"   SD of the four errors: " + ", ".join(f"{b} {err[:, i].std():.2f}" for i, b in enumerate(BOUNDARIES))
              + f" ppb.\n   If they were independent the error of the sum would have SD {independent:.2f} ppb; "
              f"it is {total_err.std():.2f} ppb (bias {total_err.mean():+.2f}).")
        entry = {"error_sd": {b: float(err[:, i].std()) for i, b in enumerate(BOUNDARIES)},
                 "sum_sd_if_independent": independent, "sum_sd": float(total_err.std())}

        # 6. a boundary scaled by x_b = 1 + d_b, d_b independent with SD s: the error of the scaled
        # background is sum_b e_b + sum_b d_b e_b, so its mean square is MSE(sum) + s^2 sum_b MSE_b
        mse_b = float(np.sum(np.mean(err ** 2, axis=0)))
        scaled = {s: float(np.sqrt(np.mean(total_err ** 2) + (s / 100.0) ** 2 * mse_b)) for s in (0.0, 0.5, 1.0, 2.0)}
        entry["rmse_with_boundary_scaling_sd_percent"] = scaled

        if reference is not None and np.array_equal(t, predictions(reference, "test", ck)[0]):
            _, true_ref, pred_ref = predictions(reference, "test", ck)
            shares = pred / pred.sum(axis=1, keepdims=True)
            hybrid = shares * pred_ref.sum(axis=1, keepdims=True)
            herr = hybrid - true
            print(f"\n5. {r['label']}: its proportions applied to the summed background of '{reference['label']}' (test year) [ppb]\n")
            print(f"   {'':8s} {'four-output run':>32s} | {'combination':>32s}")
            print(f"   {'':8s} {'RMSE':>10s} {'bias':>10s} {'sigma':>10s} | {'RMSE':>10s} {'bias':>10s} {'sigma':>10s}")
            for i, b in enumerate(BOUNDARIES + ("sum",)):
                e1 = total_err if b == "sum" else err[:, i]
                e2 = herr.sum(axis=1) if b == "sum" else herr[:, i]
                print(f"   {b:8s} {fmt(np.sqrt(np.mean(e1 ** 2)), 10)} {fmt(e1.mean(), 10, sign=True)} {fmt(e1.std(), 10)} | "
                      f"{fmt(np.sqrt(np.mean(e2 ** 2)), 10)} {fmt(e2.mean(), 10, sign=True)} {fmt(e2.std(), 10)}")
            hmse_b = float(np.sum(np.mean(herr ** 2, axis=0)))
            hybrid_scaled = {s: float(np.sqrt(np.mean(herr.sum(axis=1) ** 2) + (s / 100.0) ** 2 * hmse_b)) for s in scaled}
            entry["combination"] = {"rmse": {b: float(np.sqrt(np.mean(herr[:, i] ** 2))) for i, b in enumerate(BOUNDARIES)},
                                    "rmse_sum": float(np.sqrt(np.mean(herr.sum(axis=1) ** 2))),
                                    "rmse_with_boundary_scaling_sd_percent": hybrid_scaled}
        else:
            hybrid_scaled = None

        print(f"\n6. {r['label']}: RMSE of the background when each boundary is scaled by its own factor [ppb]")
        print("   (factors 1 + d with independent d of standard deviation s; computed from the errors above as")
        print("   sqrt(MSE of the sum + s^2 x sum of the four boundary MSEs); s is an assumption, not a result)\n")
        print("   s [%]            " + " ".join(f"{s:>7.1f}" for s in scaled))
        print("   four-output run  " + " ".join(fmt(v) for v in scaled.values()))
        if hybrid_scaled:
            print("   combination      " + " ".join(fmt(v) for v in hybrid_scaled.values()))
        result["runs"][r["name"]]["error_structure"] = entry

    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1))
        print(f"\nwritten: {args.json}")


if __name__ == "__main__":
    main()

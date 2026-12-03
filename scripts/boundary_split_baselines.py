"""Baselines without meteorology for the runs of ``train_boundary_split_model.py``.

They answer "how much of the score needs the emulator?". Each baseline is fitted on the training
split of a parameter file and scored on its validation and test splits with the statistics of
``evaluate_run`` (ppb), for the summed background and for the contribution of each boundary:

- ``constant``: the training mean of the target. The background is then the reference plus a
  constant, and each boundary contributes a constant fraction of the reference;
- ``position``: gradient-boosted trees on latitude and longitude;
- ``position+season``: the same, plus the day of year;
- ``position+season+CAMS``: the same, plus the auxiliary CAMS values the model is given (as their
  difference from the reference).

Targets are those of the emulator: summed background minus reference (one output) and
contribution divided by reference (four outputs). The four baseline contributions are also summed,
which shows whether "the sum of four is worse than the direct value" belongs to the problem or to
the network. The trees are scikit-learn's ``HistGradientBoostingRegressor`` with its default
settings and a fixed seed: nothing is tuned, so nothing is chosen on the validation or test split.
Only the small data of the month cache are read (no input windows), so this takes about a minute.

Usage::

    python scripts/boundary_split_baselines.py parameter_boundary_split_brazil.json [--file_path DIR]
        [--json OUT.json]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gates  # noqa: E402
from gates.data.boundary_targets import BOUNDARIES, PPB, build_targets, targets_to_mole_fractions  # noqa: E402
from gates.evaluation.boundary_metrics import SEASONS, seasonal_statistics  # noqa: E402
from gates.training.boundary_split_data import load_split, split_specs  # noqa: E402
from gates.training.training_boundary_split import resolve_background_setup  # noqa: E402

BASELINES = ("constant", "position", "position+season", "position+season+CAMS")
SEED = 0


def features(split, with_season, with_cams):
    """Latitude and longitude; optionally the day of year as one sine and cosine pair; optionally
    the CAMS values minus the reference [ppb]. Shape (n, 2 [+ 2] [+ n_aux])."""
    columns = [split.release_lat, split.release_lon]
    if with_season:
        phase = 2.0 * np.pi * pd.DatetimeIndex(split.times).dayofyear.values / 365.25
        columns += [np.sin(phase), np.cos(phase)]
    if with_cams:
        if split.aux is None:
            raise ValueError("the parameter file has use_auxiliary_bc false: no CAMS values to use")
        columns += list(((split.aux - split.reference[:, None]) * PPB).T)
    return np.column_stack(columns)


def fit_predict(baseline, train, others, num_classes):
    """Mole fractions [mol/mol] predicted for every split of ``others``: ``{name: (n, num_classes)}``."""
    per_boundary = "ratio" if num_classes == 4 else "none"
    y_train = build_targets(train.contributions, train.reference, num_classes, True, per_boundary)
    out = {}
    if baseline == "constant":
        for name, split in others.items():
            values = np.broadcast_to(y_train.mean(axis=0), (len(split), num_classes))
            out[name] = targets_to_mole_fractions(values, split.reference, num_classes, True, per_boundary)
        return out
    with_season, with_cams = "season" in baseline, "CAMS" in baseline
    x_train = features(train, with_season, with_cams)
    models = [HistGradientBoostingRegressor(random_state=SEED).fit(x_train, y_train[:, k]) for k in range(num_classes)]
    for name, split in others.items():
        x = features(split, with_season, with_cams)
        values = np.column_stack([m.predict(x) for m in models])
        out[name] = targets_to_mole_fractions(values, split.reference, num_classes, True, per_boundary)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file_name", help="Parameter file of train_boundary_split_model.py")
    ap.add_argument("--file_path", default=None, help="Its folder. Default: parameter_files_dir of config.yml.")
    ap.add_argument("--json", default=None, help="Also write the scores to this JSON file")
    args = ap.parse_args()

    folder = Path(args.file_path) if args.file_path else gates.config.get_config().parameter_files_dir
    parameters = json.loads((Path(folder) / args.file_name).read_text())
    background = resolve_background_setup(parameters)
    specs = split_specs(parameters)
    splits = {name: load_split(name, specs[name], background, read_inputs=False, verbose=False) for name in specs}
    train, others = splits["train"], {name: splits[name] for name in ("val", "test")}
    print(f"training: {len(train)} soundings; validation: {len(others['val'])}; test: {len(others['test'])}")

    scores = {}
    for baseline in BASELINES:
        direct = fit_predict(baseline, train, others, 1)
        four = fit_predict(baseline, train, others, 4)
        scores[baseline] = {}
        for name, split in others.items():
            truth = split.contributions * PPB
            entry = {"total_direct": seasonal_statistics(split.times, direct[name][:, 0] * PPB, truth.sum(axis=1)),
                     "total_sum_of_four": seasonal_statistics(split.times, four[name].sum(axis=1) * PPB, truth.sum(axis=1))}
            for k, b in enumerate(BOUNDARIES):
                entry[b] = seasonal_statistics(split.times, four[name][:, k] * PPB, truth[:, k])
            scores[baseline][name] = entry

    for name in others:
        print(f"\n{name}: RMSE [ppb] (bias; R2)")
        print(f"{'baseline':22s} {'background, direct':>22s} {'background, sum of 4':>22s} "
              + " ".join(f"{b:>22s}" for b in BOUNDARIES))
        for baseline in BASELINES:
            cells = []
            for key in ("total_direct", "total_sum_of_four") + BOUNDARIES:
                a = scores[baseline][name][key]["annual"]
                cells.append(f"{a['rmse']:8.2f} ({a['bias']:+6.1f}; {a['r2']:5.2f})")
            print(f"{baseline:22s} " + " ".join(f"{c:>22s}" for c in cells))
        test = scores[BASELINES[-1]][name]
        print("   by season, " + BASELINES[-1] + ", background direct / sum of 4: "
              + ", ".join(f"{s} {test['total_direct'][s]['rmse']:.2f} / {test['total_sum_of_four'][s]['rmse']:.2f}" for s in SEASONS))

    if args.json:
        Path(args.json).write_text(json.dumps({"parameter_file": args.file_name, "seed": SEED, "scores": scores}, indent=1))
        print(f"\nwritten: {args.json}")


if __name__ == "__main__":
    main()

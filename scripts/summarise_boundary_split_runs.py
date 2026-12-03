"""One line per run of ``train_boundary_split_model.py``: set-up, speed and scores in ppb.

For looking over many runs at once (a sweep of batch sizes, optimizers or learning rates).
``scripts/compare_boundary_split_runs.py`` compares a few finished runs in depth.

Reads ``training_outputs/training_settings_*.json`` and ``history_*.json`` of each run directory
and, when the run has finished, ``evaluation/scores_*.json``. A run that is still training is
listed with the epochs it has done and no test scores.

Usage::

    python scripts/summarise_boundary_split_runs.py RUN_DIR [RUN_DIR ...] [--checkpoint best_total]
        [--sort val|test|time|name] [--csv OUT.csv]

Columns: ``out`` = number of outputs; ``gpus x batch`` = GPUs and samples per GPU of one optimizer
step; ``lr`` = learning rate of AdamW, and of Muon when it is used; ``s/ep`` = median seconds per
epoch (training and validation); ``min`` = minutes of the epochs done; ``val best`` = lowest
validation RMSE of the summed background and its epoch; ``val last`` = that of the last epoch;
``test`` / ``bias`` = RMSE and bias of the summed background on the test split for ``--checkpoint``;
for four outputs, the test RMSE of each boundary contribution.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

BOUNDARIES = ("north", "south", "east", "west")


def summarise(run_dir, checkpoint="best_total"):
    """The table row of one run directory (dict), or None when it has no history yet."""
    run_dir = Path(run_dir)
    name, out = run_dir.name, run_dir / "training_outputs"
    settings_path, history_path = out / f"training_settings_{name}.json", out / f"history_{name}.json"
    if not (settings_path.exists() and history_path.exists()):
        return None
    settings = json.loads(settings_path.read_text())
    history = json.loads(history_path.read_text())
    if not history.get("val_total_rmse_ppb"):
        return None
    label = "_".join(name.split("_")[:-2])   # without the timestamp
    for prefix in ("boundary_split_brazil_", "boundary_split_"):
        if label.startswith(prefix):
            label = label[len(prefix):]
    optimizer = settings.get("optimizer") or {"name": "adamw"}
    schedule = settings.get("lr_schedule") or {"name": "constant"}
    num_gpus = (settings.get("distributed_resolved") or {}).get("num_gpus", 1)
    lr = f"{settings['learning_rate']:g}"
    if optimizer["name"] == "muon":
        lr = f"{optimizer['muon_lr']:g}/{lr}"
    val = np.asarray(history["val_total_rmse_ppb"])
    seconds = np.asarray(history["epoch_seconds"])
    row = {
        "run": label, "out": settings["model_parameters"].get("num_classes", 1),
        "n_train": settings["resolved"]["n_samples"]["train"],
        "gpus x batch": f"{num_gpus} x {settings['dataloader'].get('batch_size', 5)}",
        "optimizer": optimizer["name"], "lr": lr, "schedule": schedule["name"],
        "epochs": f"{len(val)}/{settings['epochs']['training']}",
        "s/ep": float(np.median(seconds)), "min": float(seconds.sum() / 60.0),
        "val best": float(val.min()), "at": int(val.argmin()), "val last": float(val[-1]),
        "test": float("nan"), "bias": float("nan"),
    }
    scores_path = run_dir / "evaluation" / f"scores_{name}.json"
    if scores_path.exists():
        scores = json.loads(scores_path.read_text())
        test = scores.get("test", {}).get(checkpoint)
        if test:
            row["test"], row["bias"] = test["total"]["annual"]["rmse"], test["total"]["annual"]["bias"]
            for boundary in BOUNDARIES:
                if boundary in test:
                    row[boundary] = test[boundary]["annual"]["rmse"]
    return row


def format_table(rows):
    """The rows as lines of aligned text."""
    columns = ["run", "out", "n_train", "gpus x batch", "optimizer", "lr", "schedule", "epochs", "s/ep", "min",
               "val best", "at", "val last", "test", "bias"]
    if any(b in row for row in rows for b in BOUNDARIES):
        columns += list(BOUNDARIES)
    digits = {"s/ep": 1, "min": 0, "bias": 2}

    def cell(row, column):
        value = row.get(column, "")
        if isinstance(value, float):
            if np.isnan(value):
                return "-"
            return f"{value:+.2f}" if column == "bias" else f"{value:.{digits.get(column, 2)}f}"
        return str(value)

    table = [columns] + [[cell(row, c) for c in columns] for row in rows]
    widths = [max(len(line[i]) for line in table) for i in range(len(columns))]
    lines = ["  ".join(text.ljust(w) if i == 0 else text.rjust(w) for i, (text, w) in enumerate(zip(line, widths)))
             for line in table]
    return lines[:1] + ["  ".join("-" * w for w in widths)] + lines[1:]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="Run directories")
    ap.add_argument("--checkpoint", default="best_total", choices=["best", "best_total", "final"],
                    help="Checkpoint of the test scores (all three were chosen without the test split)")
    ap.add_argument("--sort", default="name", choices=["val", "test", "time", "name"])
    ap.add_argument("--csv", default=None, help="Also write the table to this CSV file")
    args = ap.parse_args()

    rows, skipped = [], []
    for run in args.runs:
        row = summarise(run, args.checkpoint)
        (rows if row else skipped).append(row or run)
    if not rows:
        sys.exit("no run with a training history among the directories given")
    key = {"val": lambda r: r["val best"], "test": lambda r: (np.isnan(r["test"]), r["test"]),
           "time": lambda r: r["min"], "name": lambda r: (r["out"], r["run"])}[args.sort]
    rows.sort(key=key)
    print(f"Summed background, RMSE in ppb; test scores of checkpoint '{args.checkpoint}'")
    print("\n".join(format_table(rows)))
    if skipped:
        print(f"\nno history yet: {[Path(s).name for s in skipped]}")
    if args.csv:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with open(args.csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()

"""Train the background-only GATES model with a validation year.

The model predicts the background mole fraction of a sounding as ONE value (the summed
background, ``model_parameters.num_classes = 1``) or as FOUR values (the contribution of each
domain boundary, ``num_classes = 4``; predicted directly, or as the background and the share of
each boundary in it, ``background_setup.per_boundary_detrend = "share"``). No footprint is
predicted (for joint footprint + background training use the ``train_dual_*`` scripts).

The checkpoints are chosen on the validation split; the test split is scored once, after training.
The samples come from cached months (``"cached_months"`` in the parameter file; see
``How_Tos/HOW_TO_BOUNDARIES.md``).

Usage::

    python train_boundary_split_model.py parameter_boundary_split_brazil.json
    python train_boundary_split_model.py parameter_boundary_split_brazil.json \\
        --experiments experiments_boundary_split_brazil.json --experiment four_ratio
    python train_boundary_split_model.py parameter_boundary_split_brazil.json --override learning_rate=5e-5 --tag lr5e-5
    python train_boundary_split_model.py --evaluate /path/to/model_runs/<run>

``--experiments`` / ``--experiment`` merge one named entry of an experiments file onto the
parameter file (as ``run_dual_experiments.py`` does); ``--override KEY=JSON`` (repeatable, dotted
keys) changes single settings; ``--tag`` is appended to the model name. All are saved with the
run's settings. ``--evaluate`` scores a finished run again, rebuilding the model from the run's
saved artifacts.

Optional blocks of the parameter file: ``"optimizer"`` and ``"lr_schedule"`` (AdamW or Muon, warm-up
and decay; ``gates/training/optimizers.py``) and ``"distributed": {"num_gpus": N}`` (several GPUs
of one node; ``dataloader.batch_size`` is then the batch size PER GPU).
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import torch

import gates
import gates.training.training_boundary_split as boundary_split
from gates.training.distributed import resolve_num_gpus
from gates.training.experiment_utils import build_experiment_params, deep_update, expand_dotted_keys, load_experiments
from gates.training.training_dataclasses import PathContext
from gates.training.training_helperfuns import (
    enable_deterministic_algorithms, ensure_usable_tmpdir, init_wandb_run, load_parameter_file, set_reproducibility,
    write_to_file,
)


def apply_overrides(parameters, items):
    """Apply ``KEY=JSON`` overrides (dotted keys) and record them in ``parameters["overrides_applied"]``."""
    applied = dict(parameters.get("overrides_applied", {}))
    for item in items or []:
        key, sep, raw = item.partition("=")
        if not sep:
            raise SystemExit(f"--override expects KEY=JSON, got {item!r}")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as e:
            raise SystemExit(f"--override {key}: value {raw!r} is not valid JSON ({e})")
        parameters = deep_update(parameters, expand_dotted_keys({key.strip(): value}))
        applied[key.strip()] = value
    if applied:
        parameters["overrides_applied"] = applied
    return parameters


def train_and_evaluate(parameters, model_save_dir):
    """One full run: prepare the data, train, then score the checkpoints on the validation and
    test splits. Returns ``(run directory, scores)``."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = f"{parameters['model_name']}_{timestamp}"
    paths_ctx = PathContext(model_save_dir=model_save_dir, model_name=model_name,
                            model_path=Path(model_save_dir) / model_name)
    paths_ctx.make_dirs()
    print(f"Initialising run {model_name} in {paths_ctx.model_path}")

    parameters["seed"] = set_reproducibility(parameters.get("seed", 34))
    enable_deterministic_algorithms(parameters)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    write_to_file(f"using device {device}", paths_ctx.updates_path)

    # validated before W&B starts and the data are read; recorded as parameters["distributed_resolved"]
    num_gpus = resolve_num_gpus(parameters)

    use_wandb = bool(parameters.get("use_wandb", False))
    if use_wandb:
        import wandb
        settings = parameters.get("wandb", {})
        if not settings.get("project"):
            print("Warning: 'use_wandb' is true but no 'wandb.project' is given. W&B is not used.")
            use_wandb = parameters["use_wandb"] = False
        else:
            # online where the account's key can write (the entity of the parameter file, else the key's own
            # entity), offline otherwise: see init_wandb_run and How_Tos/HOW_TO_WandB.md
            init_wandb_run(parameters, project=settings["project"], entity=settings.get("entity"), name=model_name,
                           group=settings.get("group"), config=parameters, tags=settings.get("tags", []))
            print(f"W&B run ({'offline' if wandb.run.offline else 'online'}): {wandb.run.url or wandb.run.dir}")

    threads = int(parameters.get("dataloader", {}).get("threads", 8))
    model, train, val, val_split, norm_vals, settings = boundary_split.prepare_run(
        parameters, paths_ctx, device, threads=threads, use_wandb=use_wandb)
    counts = parameters["resolved"]["n_parameters"]
    scalar_inputs = boundary_split.scalar_inputs_of(parameters)
    print(f"Model: {counts['in_use']} parameters in use ({counts['stored']} stored, the rest are never used: see "
          f"parameter_counts), {parameters['resolved']['n_input_channels']} input channels "
          f"+ {parameters['resolved']['aux_dim']} auxiliary values (CAMS mole fractions"
          + (f" and the scalar inputs {scalar_inputs}" if scalar_inputs else "")
          + f"); training on {num_gpus} GPU(s)")
    if use_wandb:
        wandb.config.update({"resolved": parameters["resolved"], "optimizer": parameters["optimizer"],
                             "lr_schedule": parameters["lr_schedule"]}, allow_val_change=True)
    write_to_file("starting training", paths_ctx.updates_path)

    history = boundary_split.train_model(parameters, model, train, val, val_split, norm_vals, settings,
                                         paths_ctx, device, use_wandb=use_wandb)

    # the training data are released before the test split is read
    del train, val, val_split
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    write_to_file("scoring the checkpoints on the validation and test splits", paths_ctx.updates_path)
    scores = boundary_split.evaluate_run(paths_ctx.model_path, device=device, threads=threads)
    for checkpoint in boundary_split.CHECKPOINTS:
        print(f"\n--- {model_name}: checkpoint '{checkpoint}' (epoch {scores['checkpoint_epochs'][checkpoint]}), ppb ---")
        print("\n".join(boundary_split.summarise_scores(scores, checkpoint)))

    if use_wandb:
        import wandb
        for split_name in ("val", "test"):
            for checkpoint in boundary_split.CHECKPOINTS:
                for output, by_season in scores[split_name][checkpoint].items():
                    for key in ("rmse", "bias", "sigma"):
                        wandb.summary[f"{split_name}/{checkpoint}/{output}/{key}_ppb"] = by_season["annual"][key]
        wandb.summary["best_epoch"] = history["best_epoch"]
        wandb.summary["best_total_epoch"] = history["best_total_epoch"]
        wandb.summary["training_minutes"] = float(sum(history["epoch_seconds"])) / 60.0
        wandb.summary["median_epoch_seconds"] = float(sorted(history["epoch_seconds"])[len(history["epoch_seconds"]) // 2])
        wandb.finish()
    write_to_file("finished", paths_ctx.updates_path)
    return paths_ctx.model_path, scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the background-only GATES model with a validation year "
                                                 "(one output or one per boundary).")
    parser.add_argument("file_name", nargs="?", help="Parameter file name")
    parser.add_argument("--file_path", default=None,
                        help="Folder of the parameter (and experiments) file. Default: parameter_files_dir of config.yml.")
    parser.add_argument("--experiments", default=None, help="Experiments file (list of named overrides)")
    parser.add_argument("--experiment", default=None, help="Name of the experiment of --experiments to run")
    parser.add_argument("--override", action="append", default=[], metavar="KEY=JSON",
                        help="Change one setting (dotted key, JSON value); repeatable")
    parser.add_argument("--tag", default=None, help="Appended to the model name (e.g. to tell overridden runs apart)")
    parser.add_argument("--evaluate", default=None, metavar="RUN_DIR",
                        help="Score the checkpoints of a finished run instead of training")
    args = parser.parse_args()

    if args.evaluate:
        scores = boundary_split.evaluate_run(args.evaluate)
        for checkpoint in boundary_split.CHECKPOINTS:
            print(f"\n--- checkpoint '{checkpoint}' (epoch {scores['checkpoint_epochs'][checkpoint]}), ppb ---")
            print("\n".join(boundary_split.summarise_scores(scores, checkpoint)))
        sys.exit(0)

    if not args.file_name:
        parser.error("give a parameter file, or --evaluate RUN_DIR")
    cfg = gates.config.get_config()
    folder = Path(args.file_path) if args.file_path else cfg.parameter_files_dir
    parameters = load_parameter_file(folder / args.file_name)
    if parameters is None:
        print("Error loading parameters. Exiting.")
        sys.exit(1)

    if bool(args.experiments) != bool(args.experiment):
        parser.error("--experiments and --experiment go together")
    if args.experiments:
        experiments = load_experiments(load_parameter_file(folder / args.experiments))
        chosen = [e for e in experiments if e.get("name") == args.experiment]
        if len(chosen) != 1:
            parser.error(f"experiment {args.experiment!r} not found in {args.experiments}: "
                         f"{[e.get('name') for e in experiments]}")
        _, parameters = build_experiment_params(parameters, chosen[0])
        parameters["experiment"] = {"file": args.experiments, **chosen[0]}
    parameters = apply_overrides(parameters, args.override)
    if args.tag:
        parameters["model_name"] = f"{parameters['model_name']}_{args.tag}"

    print("PARAMETERS:")
    print(json.dumps(parameters, indent=1))

    if parameters.get("use_wandb", False):
        import wandb
        ensure_usable_tmpdir()  # W&B's GPU-metrics sidecar needs a TMPDIR that exists inside the container
        wandb.login()

    model_save_dir = Path(parameters["model_save_dir"]) if parameters.get("model_save_dir") else cfg.save_models_dir
    train_and_evaluate(parameters, model_save_dir=model_save_dir)

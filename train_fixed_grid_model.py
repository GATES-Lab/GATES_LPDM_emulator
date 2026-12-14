"""Train the dual-head model on a FIXED grid of the whole LPDM domain (the fixed-grid study, 2026-10-30).

The window trainers move a 50 x 50 window with the release point. Here the model's grid is the
footprint domain itself (357 x 190 cells) or that domain in bins of whole cells (``fixed_grid.bin``
= [2, 2] -> 179 x 95 nodes), the same for every sample; the release node is marked by input
channels and by release edges built per sample (``gates/data/fixed_grid.py``, ``model.layers.encoder``
``dynamic_release_marker``); the footprint is predicted on the WHOLE grid and the background from
the whole grid. Everything else - the per-head learning rates, the bg schedule, the multi-GPU
training, the checkpoints, the metrics, the W&B logging - is ``train_dual_headlr_model``'s, whose
helpers this script imports; its training loop is COPIED here (``run_full_training``: the head-LR
loop plus the GPU assembly of the inputs and the resume of a run, 2026-11-03) so that the shared
trainer stays untouched by the fixed-grid work (a unit test keeps the copy in sync); the batches
are assembled on the GPU from a shared slot table (``gates/training/fixed_grid_data.py``). Parameter files without an enabled ``fixed_grid`` block
are refused (use the window trainers).

Usage::

    python train_fixed_grid_model.py parameter_fixed_grid_bin2_brazil4yr_f2_2013-14-15-17_test2016.json
    python run_dual_experiments_shared_data.py <base file> <experiments file> --index 0 --trainer train_fixed_grid_model
    python train_fixed_grid_model.py --predict model_runs/<run dir> --checkpoint best_fp      # predictions of a checkpoint

Parameter file: ``"fixed_grid": {"enabled": true, "bin": [2, 2], "dynamic_release_edges": true}``,
``"input_scaler": {"scaler": "FixedGridScaler"}``, ``dataloader.nans_to_zeros`` false,
``grid_node_order`` "latitude_major" (or absent), ``data_cache.enabled`` true (the cache directory);
not combinable with ``augmentation``, ``train_load_data.input_domain``, ``dynamic_edges``,
``variables.far_field``, ``pretrained_trunk`` or ``num_classes`` 4. Details: How_Tos/HOW_TO_FIXED_GRID.md.

``model_parameters.processor_type`` "transformer" (2026-12-06): global attention over the mesh nodes
instead of the message passing. It needs a mesh of a few thousand nodes, i.e. a coarser H3 mesh
(``model_parameters.resolution`` 3 under the 179 x 95 grid) or larger bins, and no release edges; the
trainer resolves the reference point of its position features (the centre of the domain) and the
release channel (``resolve_transformer``). How_Tos/HOW_TO_FIXED_GRID.md, section 6.
"""

import argparse
import glob
import json
import os
import pickle
import random
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path

import h3
import numpy as np
import torch
import wandb
import xarray as xr

import gates
import gates.training.distributed as gates_distributed
import gates.training.fixed_grid_data as fg_data
import gates.training.training_dual as gates_training_dual
import train_dual_headlr_model as headlr
from train_dual_headlr_model import BgSchedule, LrSchedule, PHASE_CODES, train_one_epoch   # helpers of the copied loop
import gates.data.input_domain as gates_input_domain
import gates.training.training as gates_training
from gates.training.training_helperfuns import (HeadCheckpoint, export_results_to_netcdf, save_bg_timeseries_plots,
                                                save_training_plots, save_wandb_artifact)
from gates.data.fixed_grid import AssemblingLoader, FixedGridAssembler, FixedGridScaler, fixed_grid_settings
from gates.training.training_background import denormalize, format_aux_data, normalize_boundary_data
from gates.training.training_dataclasses import BoundaryTrainingContext, PathContext
from gates.training.training_helperfuns import (enable_deterministic_algorithms, ensure_usable_tmpdir, init_wandb_run,
                                                load_parameter_file, save_object, set_reproducibility, write_to_file)
from train_dual_model import log_data_loading_summary_run, resolve_background_params, validate_and_predict

# the shared-data driver (run_dual_experiments_shared_data.py --trainer train_fixed_grid_model) needs these three
__all__ = ["train_and_save_model", "load_dual_data", "log_data_loading_summary_run", "build_model_and_context",
           "run_full_training"]

build_model_and_context = headlr.build_model_and_context   # the multi-GPU workers call it with our context


def load_dual_data(parameters, verbose=True, return_summary=False):
    """The fixed-grid counterpart of ``train_dual_model.load_dual_data``: a ``FixedGridBundle``."""
    bundle, summary = fg_data.load_fixed_grid_bundle(parameters, verbose=verbose)
    return (bundle, summary) if return_summary else bundle


def check_parameters(parameters):
    """Validate the parameter file for the fixed grid; returns the fixed_grid settings."""
    settings = fixed_grid_settings(parameters)
    if settings is None:
        raise ValueError("train_fixed_grid_model needs \"fixed_grid\": {\"enabled\": true, ...}; use train_dual_headlr_model otherwise")
    for key, why in (("augmentation", "the east-west mirror is a window operation"),
                     ("dynamic_edges", "wind-aware mesh edges are not supported with dynamic release edges"),
                     ("pretrained_trunk", "the pretrained trunks have the window geometry")):
        if parameters.get(key):
            raise ValueError(f"fixed_grid cannot be combined with {key!r}: {why}")
    if parameters["train_load_data"].get("input_domain"):
        raise ValueError("fixed_grid cannot be combined with train_load_data.input_domain (the grid IS the whole domain)")
    if (parameters.get("variables", {}) or {}).get("far_field"):
        raise ValueError("fixed_grid cannot be combined with variables.far_field")
    scaler_name = (parameters.get("input_scaler", {}) or {}).get("scaler", None)
    if scaler_name not in (None, FixedGridScaler.scaler_name):
        raise ValueError(f"fixed_grid runs scale their inputs with FixedGridScaler; input_scaler.scaler is {scaler_name!r}")
    order = parameters.get("grid_node_order", None)
    if order not in (None, "latitude_major"):
        raise ValueError(f"fixed_grid grids are latitude-major; grid_node_order is {order!r}")
    if int(parameters["model_parameters"].get("num_classes", 1)) != 1:
        raise ValueError("fixed_grid runs predict the summed background (num_classes 1)")
    processor = parameters["model_parameters"].get("processor_type", "gnn")
    if processor not in ("gnn", "transformer"):
        raise ValueError(f"model_parameters.processor_type must be 'gnn' or 'transformer', got {processor!r}")
    trunk = parameters["model_parameters"].get("trunk_type", "mesh")
    if trunk != "mesh":
        raise ValueError(f"fixed_grid runs use the mesh trunk; model_parameters.trunk_type is {trunk!r}")
    if processor == "transformer":
        # attention has no edges: the release is marked through the position features (resolve_transformer)
        if parameters["model_parameters"].get("release_edges", False):
            raise ValueError("fixed_grid with processor_type 'transformer': the attention replaces the mesh edges, so "
                             "release edges would be built and never used; set model_parameters.release_edges to false")
        if parameters["model_parameters"].get("num_mesh_levels", 1) != 1:
            raise ValueError("fixed_grid with processor_type 'transformer': num_mesh_levels adds mesh edges, which the "
                             "attention does not use")
    elif "transformer_release_positions" in settings:
        raise ValueError("fixed_grid.transformer_release_positions belongs to model_parameters.processor_type "
                         "'transformer'; the message-passing processor marks the release with dynamic_release_edges")
    elif settings["dynamic_release_edges"] and not parameters["model_parameters"].get("release_edges", False):
        raise ValueError("fixed_grid.dynamic_release_edges needs model_parameters.release_edges (true, 'out' or 'both')")
    return settings


# Limits of the transformer processor on a fixed grid (measured on 2026-12-06 on the 179 x 95 grid with 32
# samples on a GPU, 4 blocks x 4 heads: How_Tos/HOW_TO_FIXED_GRID.md, section 6). Its time grows with the
# PAIRS of mesh nodes: 0.56 s per step with 4,915 nodes, 4.6 s with 16,896. With the relative-position bias
# the attention maps are also kept in memory for the gradient: 77 GiB with 4,915 nodes, i.e. 6.7 bytes per
# sample, block, head and pair; without it the memory does not grow with the pairs.
MAX_TRANSFORMER_MESH_NODES = 20000
BIAS_ATTENTION_BYTES_PER_PAIR = 6.7
MAX_BIAS_ATTENTION_GIB = 40.0


def mesh_node_count(lat_lons, resolution):
    """Number of mesh nodes ``SatelliteEncoder`` builds for a grid: the distinct H3 cells of its nodes."""
    return len({h3.geo_to_h3(lat, lon, int(resolution)) for lat, lon in lat_lons})


def resolve_transformer(parameters, spec, settings, marker_index):
    """What the transformer processor needs to know about a fixed grid, written into
    ``parameters["model_parameters"]`` (saved with the training settings, so that a run is rebuilt
    from them); returns the summary kept in ``fixed_grid_resolved``. Assumptions (principle 1):

    * ``release_coords`` = the centre of the grid (mean of its first and last bin centres): the
      transformer's position features then say where a mesh node lies in the DOMAIN;
    * ``transformer_release_marker`` = the release-marker channel, unless
      ``fixed_grid.transformer_release_positions`` is false: every mesh node also gets its offset
      from the release of its sample (model/layers/transformer_processor.py).

    Refuses meshes whose attention does not fit: more than ``MAX_TRANSFORMER_MESH_NODES`` nodes, or,
    with ``transformer_relative_bias`` (the default), attention maps of more than
    ``MAX_BIAS_ATTENTION_GIB`` per GPU for ``dataloader.batch_size`` samples.
    """
    model_parameters = parameters["model_parameters"]
    resolution = int(model_parameters.get("resolution", 2))
    n_mesh = mesh_node_count(spec.lat_lons(), resolution)
    coarser = (f"a coarser mesh (model_parameters.resolution {resolution - 1}: "
               f"{mesh_node_count(spec.lat_lons(), resolution - 1)} nodes)" if resolution > 0 else "a coarser grid")
    what = (f"processor_type 'transformer' on a fixed grid of {spec.n_lat} x {spec.n_lon} nodes with an H3 mesh of "
            f"resolution {resolution}: {n_mesh} mesh nodes, i.e. {n_mesh ** 2 / 1e6:.1f} million pairs per attention map")
    if n_mesh > MAX_TRANSFORMER_MESH_NODES:
        raise ValueError(f"{what} (limit: {MAX_TRANSFORMER_MESH_NODES} nodes). Use {coarser} or larger bins (fixed_grid.bin).")
    relative_bias = bool(model_parameters.get("transformer_relative_bias", True))
    bias_gib = None
    if relative_bias:
        batch = int((parameters.get("dataloader", {}) or {}).get("batch_size", 1))
        maps = batch * int(model_parameters.get("num_blocks", 9)) * int(model_parameters.get("transformer_heads", 4))
        bias_gib = BIAS_ATTENTION_BYTES_PER_PAIR * maps * n_mesh ** 2 / 2 ** 30
        if bias_gib > MAX_BIAS_ATTENTION_GIB:
            raise ValueError(
                f"{what}. With the relative-position bias the {maps} attention maps of a batch of {batch} are kept for "
                f"the gradient: about {bias_gib:.0f} GiB per GPU (limit {MAX_BIAS_ATTENTION_GIB:.0f}). Set "
                f"model_parameters.transformer_relative_bias to false (the memory then does not grow with the pairs), "
                f"or use {coarser}, or a smaller dataloader.batch_size.")
    centre = [float(0.5 * (spec.lat[0] + spec.lat[-1])), float(0.5 * (spec.lon[0] + spec.lon[-1]))]
    release_positions = bool(settings.get("transformer_release_positions", True))
    model_parameters["release_coords"] = centre
    if release_positions:
        model_parameters["transformer_release_marker"] = int(marker_index)
    else:
        model_parameters.pop("transformer_release_marker", None)
    return {"mesh_nodes": n_mesh, "mesh_resolution": resolution, "position_reference_lat_lon": centre,
            "release_positions": release_positions, "relative_bias": relative_bias,
            "relative_bias_attention_gib_estimate": None if bias_gib is None else round(bias_gib, 2)}


LOG_EPOCH = re.compile(r"Epoch (\d+) \(\w+\), total ([\d.]+)/([\d.]+), fp ([\d.]+)/([\d.]+), bg ([\d.]+)/([\d.]+)")


def _numbered_checkpoints(run_dir):
    """(model name, {epoch: path}) of the numbered ``<model name>_<epoch>.pt`` files of a run directory (links included)."""
    run_dir = Path(run_dir)
    model_name = Path(glob.glob(str(run_dir / "training_outputs" / "training_settings_*.json"))[0]).stem.replace("training_settings_", "")
    numbered = {}
    for f in run_dir.glob(f"{model_name}_*.pt"):
        m = re.fullmatch(rf"{re.escape(model_name)}_(\d+)\.pt", f.name)
        if m:
            numbered[int(m.group(1))] = f
    return model_name, numbered


def resolve_resume(parameters, model_save_dir):
    """The optional ``resume`` block: continue an earlier run of the same configuration from one of its
    periodic checkpoints, in a NEW run directory that carries the earlier history (2026-11-02)::

        "resume": {"run_dir": "latest:fixed_grid_full_brazil4yr_f2_zarr_full_dual",   # a run directory, or
                                                                                       # "latest:<name prefix>" = of the directories of
                                                                                       # model_save_dir with that prefix, the one with the
                                                                                       # HIGHEST numbered checkpoint (the newest among equals)
                   "checkpoint": "last"}                                               # an epoch number, or "last" = the highest
                                                                                       # numbered *_<epoch>.pt of that directory

    Returns None without the block, else ``{"run_dir", "model_name", "epoch", "checkpoint_path"}``.
    """
    cfg = parameters.get("resume", None)
    if not cfg:
        return None
    unknown = set(cfg) - {"run_dir", "checkpoint"}
    if unknown:
        raise ValueError(f"resume: unknown keys {sorted(unknown)}; allowed: ['checkpoint', 'run_dir']")
    run_dir = str(cfg.get("run_dir", ""))
    if run_dir.startswith("latest:"):
        prefix = run_dir[len("latest:"):]
        candidates = [p for p in Path(model_save_dir).glob(f"{prefix}*") if p.is_dir()
                      and glob.glob(str(p / "training_outputs" / "training_settings_*.json"))]
        if not candidates:
            raise FileNotFoundError(f"resume: no run directory {prefix}* with saved settings in {model_save_dir}")
        # the run that got furthest (highest numbered checkpoint; a continuation links the earlier ones and adds its own),
        # the newest directory among equals: the mtime alone is fragile (2026-11-03: an analysis job writing a prediction
        # file into an earlier run's directory between two segments would have made that run the "newest")
        run_dir = max(candidates, key=lambda p: (max(_numbered_checkpoints(p)[1], default=-1), p.stat().st_mtime))
    run_dir = Path(run_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"resume: run directory {run_dir} does not exist")
    model_name, numbered = _numbered_checkpoints(run_dir)
    if not numbered:
        raise FileNotFoundError(f"resume: {run_dir} holds no numbered checkpoint")
    ck = cfg.get("checkpoint", "last")
    epoch = max(numbered) if ck == "last" else int(ck)
    if epoch not in numbered:
        raise FileNotFoundError(f"resume: {run_dir} has no checkpoint for epoch {epoch} (available: {sorted(numbered)})")
    return {"run_dir": str(run_dir), "model_name": model_name, "epoch": epoch, "checkpoint_path": str(numbered[epoch])}


def _history_from_log(log_path, up_to_epoch):
    """The ``Epoch N (...)`` lines of a run's log up to ``up_to_epoch`` (the last occurrence of each
    epoch wins: a log that was itself continued may hold an epoch twice) and the test losses per epoch."""
    lines, per_epoch = {}, {}
    for line in Path(log_path).read_text().splitlines():
        m = LOG_EPOCH.search(line)
        if m and int(m.group(1)) <= up_to_epoch:
            e = int(m.group(1))
            lines[e] = line
            per_epoch[e] = {"test": float(m.group(3)), "test_fp": float(m.group(5)), "test_bg": float(m.group(7))}
    missing = [e for e in range(up_to_epoch + 1) if e not in lines]
    if missing:
        raise ValueError(f"resume: the log {log_path} lacks epochs {missing[:5]} of 0..{up_to_epoch}")
    return [lines[e] for e in range(up_to_epoch + 1)], per_epoch


def carry_history(resume, paths_ctx, verbose=True):
    """Bring the earlier run's history into the continuation's directory: its log lines up to the resume
    epoch (so the new log is the complete history), symbolic links to its numbered checkpoints, and the
    best-head files as they stood at the resume epoch (the earlier run's own best file when its best epoch
    is the best up to the resume epoch; else the weights of that epoch's numbered checkpoint). Returns the
    notes written to the new log."""
    old_dir, old_name, epoch = Path(resume["run_dir"]), resume["model_name"], int(resume["epoch"])
    new_dir, new_name = Path(paths_ctx.model_path), paths_ctx.model_name
    old_logs = sorted(old_dir.glob(f"{old_name}_updates.txt"))
    if len(old_logs) != 1:
        raise FileNotFoundError(f"resume: expected one log {old_name}_updates.txt in {old_dir}, found {len(old_logs)}")
    lines, per_epoch = _history_from_log(old_logs[0], epoch)
    notes = [f"resumed from {old_dir} at epoch {epoch} ({Path(resume['checkpoint_path']).name}); the {epoch + 1} epoch lines "
             f"below are copied from its log, the numbered checkpoints up to epoch {epoch} are links into it"]
    with open(paths_ctx.updates_path, "a") as f:
        f.write(f"{datetime.now().strftime('%d/%m/%y %H:%M:%S')} {notes[0]}\n")
        for line in lines:
            f.write(line + "\n")
    for f in sorted(old_dir.glob(f"{old_name}_*.pt")):
        m = re.fullmatch(rf"{re.escape(old_name)}_(\d+)\.pt", f.name)
        if m and int(m.group(1)) <= epoch:
            target = new_dir / f"{new_name}_{m.group(1)}.pt"
            if not target.exists():
                os.symlink(os.path.relpath(f, new_dir), target)
    # the bests up to the resume epoch; the earlier run's summary line tells which epochs its best files hold
    summary = [l for l in old_logs[0].read_text().splitlines() if "Per-head bests" in l]
    old_best = {}
    if summary:
        for head in ("fp", "bg"):
            m = re.search(rf"{head} ([\d.]+) at epoch (\d+)", summary[-1])
            if m:
                old_best[head] = int(m.group(2))
    for head, key in (("fp", "test_fp"), ("bg", "test_bg")):
        best_epoch = min(per_epoch, key=lambda e: (per_epoch[e][key], e))
        target = new_dir / f"{new_name}_best_{head}.pt"
        source = old_dir / f"{old_name}_best_{head}.pt"
        if old_best.get(head) == best_epoch and source.exists():
            # copied, not linked: the trackers overwrite best_<head>.pt when the continuation improves, and a
            # link would make that write land in the earlier run's directory
            shutil.copyfile(source, target)
            notes.append(f"best_{head}: epoch {best_epoch} = the earlier run's best file (copied)")
        elif (old_dir / f"{old_name}_{best_epoch}.pt").exists():
            state = torch.load(old_dir / f"{old_name}_{best_epoch}.pt", map_location="cpu", weights_only=False)
            torch.save(state["model_state_dict"], target)
            notes.append(f"best_{head}: epoch {best_epoch} = the weights of its numbered checkpoint")
        else:
            state = torch.load(resume["checkpoint_path"], map_location="cpu", weights_only=False)
            torch.save(state["model_state_dict"], target)
            notes.append(f"FLAG: best_{head} up to epoch {epoch} is epoch {best_epoch}, which has no saved weights "
                         f"(the earlier run's best file is epoch {old_best.get(head)}): best_{head}.pt holds the "
                         f"resume epoch's weights until the continuation improves on {per_epoch[best_epoch][key]:.6f}")
    for note in notes[1:]:
        write_to_file(note, paths_ctx.updates_path)
    if verbose:
        for note in notes:
            print(note)
    return notes


def run_full_training(model, model_ctx, training_ctx, paths_ctx, train_loader, test_loader,
                      test_fp_dataset, losses, output_norm=None, epoch_so_far=0,
                      bg_detrended=True, resume_from=None):
    """The head-LR training loop (``train_dual_headlr_model.run_full_training``) on batches assembled
    from the shared slot table, plus the continuation of a run (section 52, 2026-11-02 / 03).

    This is a COPY of the head-LR loop as committed, so that the shared trainer stays untouched by the
    fixed-grid work: every line outside the blocks marked ``>>> fixed-grid only`` equals the head-LR
    loop's (``tests/test_fixed_grid_resume.py::test_loop_is_the_headlr_loop_plus_resume`` enforces it;
    mirror changes of the shared loop here). The marked blocks add: the GPU assembly of the
    (B, nodes, features) inputs from ``training_ctx.extra`` (also the entry point of the multi-GPU
    workers); ``resume_from`` = the path of a periodic checkpoint (``*_<epoch>.pt``: model and
    optimizer state, loss history) - its states are loaded on every rank, the loss history restored
    and the per-head bests / early stopping start from the history's minima, so ``best_fp`` /
    ``best_bg`` stay the bests over the WHOLE run (the caller passes ``epoch_so_far`` = checkpoint
    epoch + 1 and a ``paths_ctx`` whose directory carries the earlier history, see ``carry_history``);
    ``epochs.save_last`` (default false) saves a periodic checkpoint at the last epoch of the run so
    that the next segment continues exactly there.
    """
    # >>> fixed-grid only (GPU assembly of the inputs; save_last) >>>
    assembler = FixedGridAssembler(training_ctx.extra, training_ctx.device)
    if gates_distributed.is_main_process():
        print(assembler.describe())
        write_to_file(assembler.describe(), paths_ctx.updates_path)
    train_loader = AssemblingLoader(train_loader, assembler)
    test_loader = AssemblingLoader(test_loader, assembler)
    save_last = bool((training_ctx.parameters.get("epochs", None) or {}).get("save_last", False))
    # <<< fixed-grid only <<<
    write_to_file("starting dual refit training loop", paths_ctx.updates_path)

    sched = BgSchedule(training_ctx.parameters)
    lr_sched = LrSchedule(training_ctx.parameters, total_epochs=epoch_so_far + model_ctx.epochs_num)
    if lr_sched.active:
        msg = (f"lr schedule: {lr_sched.kind}, warm-up {lr_sched.warmup_epochs} epochs from scale "
               f"{lr_sched.warmup_start:g}, floor {lr_sched.min_scale:g} at epoch {lr_sched.total_epochs - 1}")
        print(msg)
        write_to_file(msg, paths_ctx.updates_path)
    if (sched.refit_start_epoch is not None
            and sched.refit_start_epoch >= epoch_so_far + model_ctx.epochs_num):
        print(f"Warning: bg_schedule.refit_start_epoch={sched.refit_start_epoch} is beyond the "
              f"last training epoch ({epoch_so_far + model_ctx.epochs_num - 1}) — no refit will run.")

    # Multi-GPU: every rank runs this loop in lockstep (identical losses -> identical
    # decisions), but only rank 0 evaluates metrics, logs, plots and writes files; the other
    # ranks get test_fp_dataset=None. Always True on a single GPU.
    is_main = gates_distributed.is_main_process()

    bg_true_ppb = bg_pred_ppb = None
    bg_plot_params = training_ctx.parameters.get("bg_timeseries_plot", {})
    bg_plot_n_windows = bg_plot_params.get("n_windows", 4)

    objective_bg_weight = training_ctx.parameters.get("sweep", {}).get("objective_bg_weight", 1.0)
    best_test_fp = float("inf")
    best_test_bg = float("inf")

    verbose = training_ctx.parameters.get("verbose", True)
    fp_ckpt = HeadCheckpoint("fp", paths_ctx.model_path / f"{paths_ctx.model_name}_best_fp.pt",
                             verbose=verbose)
    bg_ckpt = HeadCheckpoint("bg", paths_ctx.model_path / f"{paths_ctx.model_name}_best_bg.pt",
                             delta=model_ctx.bg_freeze_min_delta, verbose=verbose)
    fp_mass_targets = None  # test targets of the optional mass term, built at the first evaluation
    # >>> fixed-grid only (resume: states, history, trackers) >>>
    if resume_from is not None:
        device = next(model.parameters()).device
        ck = torch.load(resume_from, map_location=device, weights_only=False)
        if not isinstance(ck, dict) or "optimizer_state_dict" not in ck:
            raise ValueError(f"resume_from {resume_from}: not a periodic checkpoint (no optimizer state)")
        if int(ck["epoch"]) + 1 != epoch_so_far:
            raise ValueError(f"resume_from {resume_from} holds epoch {ck['epoch']}: epoch_so_far must be "
                             f"{int(ck['epoch']) + 1}, got {epoch_so_far}")
        model.load_state_dict(ck["model_state_dict"])
        model_ctx.optimizer.load_state_dict(ck["optimizer_state_dict"])
        history = ck["loss"]
        if len(history.get("test_fp", [])) != epoch_so_far:
            raise ValueError(f"resume_from {resume_from}: the loss history holds {len(history.get('test_fp', []))} "
                             f"epochs, expected {epoch_so_far}")
        losses.clear()
        losses.update(history)
        best_test_fp, best_test_bg = float(min(losses["test_fp"])), float(min(losses["test_bg"]))
        for ckpt, key in ((fp_ckpt, "test_fp"), (bg_ckpt, "test_bg")):
            values = list(losses[key])
            ckpt.best_loss = float(min(values))
            ckpt.best_epoch = int(np.argmin(values))
            ckpt.counter = len(values) - 1 - ckpt.best_epoch
        totals = list(losses["test"])
        model_ctx.early_stopping.best_score = -float(min(totals))
        model_ctx.early_stopping.val_loss_min = float(min(totals))
        model_ctx.early_stopping.counter = len(totals) - 1 - int(np.argmin(totals))
        msg = (f"resumed from {Path(resume_from).name} (epoch {ck['epoch']}): model and optimizer states loaded, "
               f"{len(totals)} epochs of history; bests so far fp {fp_ckpt.best_loss:.6f} @ {fp_ckpt.best_epoch}, "
               f"bg {bg_ckpt.best_loss:.6f} @ {bg_ckpt.best_epoch}; training continues at epoch {epoch_so_far}")
        print(msg)
        if is_main:
            write_to_file(msg, paths_ctx.updates_path)
    # <<< fixed-grid only <<<

    for epoch_idx in range(model_ctx.epochs_num):
        epoch = epoch_idx + epoch_so_far
        print(f"\n--- Start Epoch: {epoch} (phase: {sched.phase}) ---")

        # --- Schedule transitions, applied BEFORE the epoch trains ---
        sched.apply_warmup(model_ctx, epoch, paths_ctx)
        lr_sched.apply(model_ctx, sched, epoch)
        sched.maybe_freeze(model, model_ctx, epoch, paths_ctx)
        sched.maybe_start_refit(model, model_ctx, epoch, paths_ctx, bg_ckpt, losses)

        avg_train_total, avg_train_fp, avg_train_bg = train_one_epoch(
            model, train_loader, model_ctx, sched, epoch, paths_ctx=paths_ctx
        )
        avg_test_total, avg_test_fp, avg_test_bg, bg_mae_denorm, fp_test_out, bg_test_out, bg_test_true = validate_and_predict(
            model, test_loader, model_ctx, output_norm=output_norm
        )

        losses["train"].append(avg_train_total)
        losses["test"].append(avg_test_total)
        losses["train_fp"].append(avg_train_fp)
        losses["test_fp"].append(avg_test_fp)
        losses["train_bg"].append(avg_train_bg)
        losses["test_bg"].append(avg_test_bg)
        best_test_fp = min(best_test_fp, avg_test_fp)
        best_test_bg = min(best_test_bg, avg_test_bg)
        fp_ckpt.step(avg_test_fp, model, epoch)
        bg_ckpt.step(avg_test_bg, model, epoch)
        if sched.refit_ckpt is not None:
            sched.refit_ckpt.step(avg_test_bg, model, epoch)
        if bg_mae_denorm is not None:
            losses["test_bg_mae_denorm"].append(bg_mae_denorm)

        list_of_metrics = {}
        fp_mass = None  # mass term of the footprint loss ("loss_functions.fp_mass_loss"), if set
        if is_main:
            # --- Footprint-head evaluation (standard GATES metric pipeline) ---
            # input domain in mode "full": the model's grid is the larger input window; the metrics,
            # plots and exports are those of the footprint window (no-op otherwise)
            fp_test_out = gates_input_domain.crop_fp_predictions(fp_test_out, training_ctx.parameters)
            outputs_original_space = training_ctx.scalers["fp_scaler"].inverse_transform(fp_test_out)
            test_fp_dataset["fp_transformed_pred"] = (
                ("time", "lat", "lon"), fp_test_out.reshape(*test_fp_dataset.fp_original.shape))
            test_fp_dataset["fp_pred"] = (
                ("time", "lat", "lon"), outputs_original_space.reshape(*test_fp_dataset.fp_original.shape))

            losses, computed_metrics = gates_training.calculate_losses(losses, test_fp_dataset)

            list_of_metrics = {f"metrics_transformed-{k}": v for k, v in computed_metrics["transformed_eval_metrics"].items()}
            list_of_metrics.update({f"metrics_original-{k}": v for k, v in computed_metrics["eval_metrics"].items()})
            for flux_mode, metrics in computed_metrics["static_mf_eval_metrics"].items():
                list_of_metrics.update({f"metrics_fluxes_static/{flux_mode}/{k}": v for k, v in metrics.items()})

            # --- Mass term: epoch mean over the training batches, and the whole test set ---
            if getattr(model_ctx, "train_fp_mass", None) is not None:
                if fp_mass_targets is None:
                    fp_mass_targets = gates_training_dual.fp_mass_test_targets(test_fp_dataset, model_ctx.device)
                fp_mass = {"train_loss": model_ctx.train_fp_mass,
                           **gates_training_dual.fp_mass_test_metrics(
                               model_ctx.fp_criterion.mass, fp_test_out, *fp_mass_targets)}
                for k, v in fp_mass.items():
                    losses["fp_mass"].setdefault(k, []).append(v)
                list_of_metrics.update({f"fp_mass/{k}": v for k, v in fp_mass.items()})

        if model_ctx.use_wandb:
            logging_dict = {
                "epoch": epoch + 1,
                "train/loss": avg_train_total,
                "test/loss": avg_test_total,
                "train/loss_fp": avg_train_fp,
                "test/loss_fp": avg_test_fp,
                "train/loss_bg": avg_train_bg,
                "test/loss_bg": avg_test_bg,
                "best/test_loss_fp": best_test_fp,
                "best/test_loss_bg": best_test_bg,
                "best/objective": best_test_fp + objective_bg_weight * best_test_bg,
                "best/epoch_fp": fp_ckpt.best_epoch,
                "best/epoch_bg": bg_ckpt.best_epoch,
                "bg/frozen": int(sched.phase == "frozen"),
                "bg/phase": PHASE_CODES[sched.phase],
                "bg/warmup_scale": sched.warmup_scale,
                "lr/bg_current": next((g["lr"] for g in model_ctx.optimizer.param_groups
                                       if g.get("name") == "bg"), model_ctx.lr),
                "lr/trunk_current": next((g["lr"] for g in model_ctx.optimizer.param_groups
                                          if g.get("name") == "trunk"), model_ctx.lr),
                "lr/schedule_scale": lr_sched.scale,
                **list_of_metrics,
            }
            mirror = getattr(model_ctx, "augmentation", None)
            if mirror is not None:
                # share of this epoch's training samples that were mirrored (rank 0's shard)
                logging_dict["augment/mirror_fraction"] = mirror.fraction
            if bg_mae_denorm is not None:
                logging_dict["test/bg_mae_denorm"] = bg_mae_denorm
            if sched.refit_started_epoch is not None:
                logging_dict["refit/best_test_loss_bg"] = sched.refit_ckpt.best_loss
                logging_dict["refit/bg_gap_vs_pre_refit_best"] = (
                    sched.refit_ckpt.best_loss - sched.pre_refit_bg_best)
                if sched.fp_test_at_refit_start is not None:
                    logging_dict["refit/fp_drift"] = avg_test_fp - sched.fp_test_at_refit_start
            wandb.log(logging_dict, step=epoch)

        model_ctx.early_stopping(avg_test_total, model)
        if model_ctx.early_stopping.early_stop:
            print("Early stopping triggered. Ending training.")
            break

        # Patience-based freeze (as in train_dual_model) — only used when no fixed
        # freeze_epoch is configured and the schedule is still in the joint phase.
        if (sched.freeze_epoch is None and sched.phase == "joint"
                and model_ctx.bg_freeze_patience is not None
                and bg_ckpt.counter >= model_ctx.bg_freeze_patience):
            sched.freeze(model, model_ctx, epoch, paths_ctx,
                         f"no improvement for {bg_ckpt.counter} epochs "
                         f"(best {bg_ckpt.best_loss:.6f} at epoch {bg_ckpt.best_epoch})")

        log_text = (f"Epoch {epoch} ({sched.phase}), total {avg_train_total:.4f}/{avg_test_total:.4f}, "
                    f"fp {avg_train_fp:.4f}/{avg_test_fp:.4f}, bg {avg_train_bg:.4f}/{avg_test_bg:.4f}")
        if bg_mae_denorm is not None:
            log_text += f", bg MAE(denorm) {bg_mae_denorm:.4e}"
        if fp_mass is not None:
            log_text += f", fp mass {fp_mass['train_loss']:.4f}/{fp_mass['test_loss']:.4f}"
        write_to_file(log_text, paths_ctx.updates_path)

        if output_norm is not None and bg_test_out.shape[1] == 1:
            mean, std = output_norm
            bg_true_ppb = denormalize(bg_test_true[:, 0], mean, std) * 1e9
            bg_pred_ppb = denormalize(bg_test_out[:, 0], mean, std) * 1e9

        if is_main and epoch % model_ctx.epochs_visualise == 0:
            img_save_path = save_training_plots(epoch, test_fp_dataset, training_ctx, paths_ctx.model_path, paths_ctx.model_name)
            if model_ctx.use_wandb:
                wandb.log({f"fps_epoch_{epoch}": wandb.Image(img_save_path)}, step=epoch)

            if bg_true_ppb is not None:
                bg_img_path = save_bg_timeseries_plots(
                    epoch, bg_true_ppb, bg_pred_ppb,
                    paths_ctx.model_path, paths_ctx.model_name, detrended=bg_detrended,
                    n_windows=bg_plot_n_windows,
                )
                if model_ctx.use_wandb:
                    wandb.log({f"bg_timeseries_epoch_{epoch}": wandb.Image(str(bg_img_path))}, step=epoch)

        # >>> fixed-grid only (save_last: a checkpoint at the segment's last epoch) >>>
        if is_main and save_last and epoch_idx == model_ctx.epochs_num - 1 and epoch % model_ctx.epochs_save != 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': model_ctx.optimizer.state_dict(),
                'loss': losses,
                'learning_rate': model_ctx.lr,
                'head_learning_rates': getattr(model_ctx, "head_lrs", None),
            }, paths_ctx.model_path / f"{paths_ctx.model_name}_{epoch}.pt")
        # <<< fixed-grid only <<<
        if is_main and epoch % model_ctx.epochs_save == 0:
            checkpoint_path = paths_ctx.model_path / f"{paths_ctx.model_name}_{epoch}.pt"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': model_ctx.optimizer.state_dict(),
                'loss': losses,
                'learning_rate': model_ctx.lr,
                'head_learning_rates': getattr(model_ctx, "head_lrs", None),
            }, checkpoint_path)

    if is_main and bg_true_ppb is not None:
        test_fp_dataset["bg_true_ppb"] = (("time",), bg_true_ppb)
        test_fp_dataset["bg_pred_ppb"] = (("time",), bg_pred_ppb)
        test_fp_dataset["bg_true_ppb"].attrs["units"] = "ppb"
        test_fp_dataset["bg_pred_ppb"].attrs["units"] = "ppb"
        if bg_detrended:
            note = "detrended: relative to the south-boundary midpoint baseline"
            test_fp_dataset["bg_true_ppb"].attrs["note"] = note
            test_fp_dataset["bg_pred_ppb"].attrs["note"] = note

    # --- Run summary: per-head bests plus the schedule/refit outcome ---
    summary_msg = (f"Per-head bests: fp {fp_ckpt.best_loss:.6f} at epoch {fp_ckpt.best_epoch} "
                   f"-> {Path(fp_ckpt.path).name}; bg {bg_ckpt.best_loss:.6f} at epoch "
                   f"{bg_ckpt.best_epoch} -> {Path(bg_ckpt.path).name}")
    if sched.warmup_epochs:
        summary_msg += (f"; bg warm-up ({sched.warmup_mode}, {sched.warmup_shape}, "
                        f"start {sched.warmup_start:g}) over epochs 0-{sched.warmup_epochs}")
    if sched.bg_frozen_epoch is not None:
        summary_msg += f"; bg head frozen at epoch {sched.bg_frozen_epoch}"
    if sched.refit_started_epoch is not None:
        summary_msg += (f"; refit ({sched.refit_mode}) from epoch {sched.refit_started_epoch}: "
                        f"pre-refit bg best {sched.pre_refit_bg_best:.6f}, refit bg best "
                        f"{sched.refit_ckpt.best_loss:.6f} at epoch {sched.refit_ckpt.best_epoch} "
                        f"-> {Path(sched.refit_ckpt.path).name}")
        if sched.fp_test_at_refit_start is not None and losses["test_fp"]:
            summary_msg += (f"; fp test loss {sched.fp_test_at_refit_start:.6f} (refit start) -> "
                            f"{losses['test_fp'][-1]:.6f} (final)")
    print(summary_msg)
    write_to_file(summary_msg, paths_ctx.updates_path)

    if model_ctx.use_wandb:
        head_ckpts = [fp_ckpt, bg_ckpt]
        if sched.refit_ckpt is not None:
            head_ckpts.append(sched.refit_ckpt)
        for head_ckpt in head_ckpts:
            if head_ckpt.best_epoch is not None:
                save_wandb_artifact(
                    model_ctx.model_name, f"best_{head_ckpt.head_name}", "model",
                    f"Best {head_ckpt.head_name}-head checkpoint (test {head_ckpt.head_name} "
                    f"loss {head_ckpt.best_loss:.6f} at epoch {head_ckpt.best_epoch})",
                    str(head_ckpt.path),
                )
        summary_update = {
            "best/epoch_fp": fp_ckpt.best_epoch,
            "best/epoch_bg": bg_ckpt.best_epoch,
            "bg/frozen_epoch": sched.bg_frozen_epoch,
            "bg/warmup_epochs": sched.warmup_epochs,
            "bg/warmup_mode": sched.warmup_mode if sched.warmup_epochs else None,
            "refit/started_epoch": sched.refit_started_epoch,
            "refit/mode": sched.refit_mode if sched.refit_started_epoch is not None else None,
        }
        if sched.refit_started_epoch is not None:
            summary_update.update({
                "refit/best_test_loss_bg": sched.refit_ckpt.best_loss,
                "refit/best_epoch_bg": sched.refit_ckpt.best_epoch,
                "refit/pre_refit_best_test_loss_bg": sched.pre_refit_bg_best,
                "refit/fp_test_loss_at_start": sched.fp_test_at_refit_start,
                "refit/fp_test_loss_final": losses["test_fp"][-1] if losses["test_fp"] else None,
            })
        wandb.run.summary.update(summary_update)

    if is_main:
        export_results_to_netcdf(test_fp_dataset, paths_ctx.model_path, model_ctx.model_name, use_wandb=model_ctx.use_wandb)
    print("Finished Training.")


def _init_wandb(parameters, wandb_name):
    """W&B run of a fixed-grid training (the head-LR trainer's conventions: <job>_<name>_<suffix>)."""
    use_wandb = parameters.get("use_wandb", True)
    if use_wandb and wandb.run is not None:
        wandb.config.update(parameters, allow_val_change=True)
        return True
    if not use_wandb:
        return False
    cfg = parameters.get("wandb", {})
    if cfg.get("project") is None or cfg.get("entity") is None:
        print("Warning: use_wandb is True but no wandb.project/entity specified. W&B disabled.")
        parameters["use_wandb"] = False
        return False
    job_id = os.environ.get("SLURM_JOB_ID", "local")
    job_name = os.environ.get("SLURM_JOB_NAME", "run")
    suffix = wandb_name or f"bg{parameters.get('loss_functions', {}).get('bg_loss_weight')}"
    # as the other dual trainers: "wandb.mode" of the parameter file if set, else online where the account's key
    # can write and offline otherwise (init_wandb_run, How_Tos/HOW_TO_WandB.md)
    init_wandb_run(parameters, entity=cfg["entity"], project=cfg["project"], config=parameters, tags=cfg.get("tags", []),
                   name=f"{job_id}_{job_name}_{suffix}", group=cfg.get("group", None), notes=cfg.get("notes", None))
    return True


def _normalised_targets(parameters, bundle, background_params):
    """The summed background and the auxiliary CAMS channels of both splits, normalised as the dual
    trainers normalise them. Returns (train_bgs, test_bgs, train_aux, test_aux, norm_vals)."""
    train_bgs = bundle.train.background[["summed"]].to_dataarray().transpose("time", "variable")
    test_bgs = bundle.test.background[["summed"]].to_dataarray().transpose("time", "variable")
    train_aux = test_aux = None
    if background_params["use_auxiliary_bc"]:
        train_aux = format_aux_data(bundle.train.aux_data, time_coord=xr.DataArray(bundle.train.times, dims="time"))
        test_aux = format_aux_data(bundle.test.aux_data, time_coord=xr.DataArray(bundle.test.times, dims="time"))
    norm_train_bgs, norm_train_aux, norm_vals = normalize_boundary_data(train_bgs, aux_data=train_aux)
    norm_test_bgs, norm_test_aux, _ = normalize_boundary_data(test_bgs, aux_data=test_aux, norm_vals=norm_vals)
    return norm_train_bgs, norm_test_bgs, norm_train_aux, norm_test_aux, norm_vals


def dynamic_release_edges(parameters, settings):
    """Whether release edges are built per sample: ``fixed_grid.dynamic_release_edges``, and never
    with the transformer processor, which has no edges."""
    return bool(settings["dynamic_release_edges"]) and parameters["model_parameters"].get("processor_type", "gnn") == "gnn"


def _grid_and_resolved(parameters, bundle, prepared, settings):
    """Record the grid and the feature layout in the parameters (saved with the training settings)."""
    spec = bundle.spec
    parameters["grid_node_order"] = "latitude_major"
    parameters["grid_node_order_applied"] = "latitude_major"
    parameters["num_features"] = prepared["n_features"]
    parameters["fixed_grid_resolved"] = {
        **spec.to_dict(), "cells_per_bin_lat": [int(np.diff(spec.lat_edges).min()), int(np.diff(spec.lat_edges).max())],
        "cells_per_bin_lon": [int(np.diff(spec.lon_edges).min()), int(np.diff(spec.lon_edges).max())],
        "n_slots": int(len(bundle.slot_times)), "time_deltas": list(bundle.time_deltas),
        "met_channels": len(bundle.met_names), "static_names": list(bundle.static_names),
        "feature_names": [list(n) for n in prepared["feature_names"]], "marker_index": prepared["marker_index"],
        "aux_dim": prepared["aux_dim"], "dynamic_release_edges": dynamic_release_edges(parameters, settings),
        "footprint_targets": "bin means of the cells (mole fraction of a bin with a uniform flux = cells_per_bin x mean)",
    }
    if parameters["model_parameters"].get("processor_type", "gnn") == "transformer":
        parameters["fixed_grid_resolved"]["transformer"] = resolve_transformer(
            parameters, spec, settings, prepared["marker_index"])
    elif settings["dynamic_release_edges"]:
        parameters["model_parameters"]["dynamic_release_marker"] = prepared["marker_index"]
    return spec.lat_lons()


def train_and_save_model(parameters, model_save_dir, wandb_name=None, data_bundle=None):
    """Full fixed-grid training run (see the module docstring)."""
    settings = check_parameters(parameters)
    headlr.BgSchedule(parameters)
    head_lrs = headlr.resolve_head_learning_rates(parameters)
    parameters["head_learning_rates_resolved"] = dict(head_lrs)
    print(f"Per-head learning rates: {head_lrs}")
    num_gpus = gates_distributed.resolve_num_gpus(parameters)
    verbose = parameters.get("verbose", True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_name = f"{parameters['model_name']}_{timestamp}"
    model_path = Path(model_save_dir) / model_name
    print(f"Initialising fixed-grid dual run for model_name: {model_name}")
    paths_ctx = PathContext(model_save_dir=model_save_dir, model_name=model_name, model_path=model_path)
    resume = resolve_resume(parameters, model_save_dir)   # before the directory exists: "latest:" must not find it
    paths_ctx.make_dirs()
    set_reproducibility(parameters.get("seed", 34))
    enable_deterministic_algorithms(parameters)
    use_wandb = _init_wandb(parameters, wandb_name)
    parameters["use_wandb"] = use_wandb
    if resume is not None:
        print(f"resume: continuing {resume['run_dir']} from epoch {resume['epoch']} in {model_path}")
        parameters["resumed_from"] = dict(resume)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    write_to_file(f"using device {device}, starting at " + datetime.now().strftime("%d/%m/%y %H:%M:%S"), paths_ctx.updates_path)
    background_params = resolve_background_params(parameters)
    parameters["background_setup"] = background_params

    if data_bundle is None:
        print("Loading the fixed-grid data for model", model_name)
        bundle = load_dual_data(parameters, verbose=verbose)
    else:
        print("Reusing the pre-loaded fixed-grid bundle for model", model_name)
        bundle = data_bundle

    norm_train_bgs, norm_test_bgs, norm_train_aux, norm_test_aux, norm_vals = _normalised_targets(parameters, bundle, background_params)
    save_object(norm_vals, "norm_vals", paths_ctx.training_outputs_path, model_name, file_type="json",
                description=f"Background normalisation values for model {model_name}", use_wandb=use_wandb)
    prepared = fg_data.prepare_fixed_grid_training(parameters, bundle, norm_train_bgs, norm_test_bgs, norm_train_aux,
                                                   norm_test_aux, verbose=verbose)
    grid = _grid_and_resolved(parameters, bundle, prepared, settings)
    if resume is not None:
        # the continuation must see the data exactly as the earlier run did
        old = json.load(open(glob.glob(str(Path(resume["run_dir"]) / "training_outputs" / "training_settings_*.json"))[0]))
        for key in ("feature_names", "n_nodes", "n_slots", "time_deltas", "marker_index"):
            if old.get("fixed_grid_resolved", {}).get(key) != parameters["fixed_grid_resolved"].get(key):
                raise ValueError(f"resume: fixed_grid_resolved[{key!r}] differs from the earlier run's")
        if old.get("fixed_grid_trainer", {}).get("bundle_summary", {}).get("n_train_samples") != bundle.summary.get("n_train_samples"):
            raise ValueError("resume: the training set differs from the earlier run's")
        carry_history(resume, paths_ctx, verbose=verbose)
    aux_dim = prepared["aux_dim"]
    print("using num_features =", prepared["n_features"], "out of which aux_dim =", aux_dim,
          "| grid", bundle.spec.shape, "| release marker channel", prepared["marker_index"])
    scalers = {"inputs_scaler": prepared["scaler"], "fp_scaler": prepared["fp_dataset"].scaler}
    save_object(scalers, "scalers", paths_ctx.training_outputs_path, model_name,
                description=f"Input and footprint scaler objects used in model {model_name}", use_wandb=use_wandb)
    test_fp_dataset = prepared["test_fp_dataset"]
    image_plots = random.sample(list(range(test_fp_dataset.sizes["time"])), k=4)
    image_dates = np.datetime_as_string(test_fp_dataset.time.values[sorted(image_plots)])
    parameters["plotted_dates"] = image_dates.tolist()
    parameters["fixed_grid_trainer"] = {"script": Path(__file__).name, "bundle_summary": {
        k: v for k, v in bundle.summary.items() if k not in ("train_month_mins", "test_month_mins")}}
    save_object(parameters, "training_settings", paths_ctx.training_outputs_path, model_name, file_type="json",
                description=f"Training settings for model {model_name}", use_wandb=use_wandb)
    save_object(grid, "grid", paths_ctx.training_outputs_path, model_name, description="Grid object used during training",
                use_wandb=use_wandb)

    training_ctx = BoundaryTrainingContext(
        parameters, device, use_wandb, image_dates, image_plots, grid, prepared["fp_labels"], scalers,
        prepared["n_features"] - aux_dim, bundle.spec.n_lat, aux_dim,
        input_height=bundle.spec.n_lat, input_width=bundle.spec.n_lon, extra=prepared["shared"])
    print("Successfully set up the fixed-grid data!")
    run_kwargs = dict(output_norm=norm_vals["outputs"], epoch_so_far=0, bg_detrended=background_params["detrend"])
    if resume is not None:
        run_kwargs.update(epoch_so_far=int(resume["epoch"]) + 1, resume_from=resume["checkpoint_path"])
    train_tensors, test_tensors = prepared["train_tensors"], prepared["test_tensors"]
    if num_gpus > 1:
        dist_run, train_loader, test_loader = gates_distributed.start_workers(
            Path(__file__).stem, num_gpus, parameters, training_ctx, paths_ctx, train_tensors, test_tensors, run_kwargs)
    else:
        dist_run = None
        train_loader = gates_distributed.InMemoryBatchLoader(train_tensors)
        test_loader = gates_distributed.InMemoryBatchLoader(test_tensors)
    try:
        model, model_ctx = build_model_and_context(parameters, training_ctx, paths_ctx)
        gates_distributed.sync_model_from_main(model)
        write_to_file(f"per-head learning rates: {head_lrs}", paths_ctx.updates_path)
        write_to_file(f"fixed grid: {bundle.spec.describe()}; {prepared['n_features']} features; dynamic release edges "
                      f"{dynamic_release_edges(parameters, settings)}", paths_ctx.updates_path)
        if "transformer" in parameters["fixed_grid_resolved"]:
            write_to_file(f"fixed grid: transformer processor: {parameters['fixed_grid_resolved']['transformer']}",
                          paths_ctx.updates_path)
        if use_wandb:
            # no wandb.watch here: the parameter / gradient histograms every 100 steps that the window trainers log
            # would write ~13 GB of offline records for the 6.3 M parameters of the 357 x 190 grid (the unused
            # h3_nodes parameter alone is num_mesh x features); the per-epoch metrics are logged as usual
            wandb.log({f"lr/{k}": v for k, v in head_lrs.items()}, step=0)
        losses = gates_training_dual.initialise_dual_losses()
        run_full_training(model, model_ctx, training_ctx, paths_ctx, train_loader, test_loader, test_fp_dataset, losses, **run_kwargs)
    except BaseException:
        if dist_run is not None:
            dist_run.abort()
        raise
    if dist_run is not None:
        dist_run.finish()
    if use_wandb:
        wandb.finish()
    return paths_ctx.model_path


# ---------------------------------------------------------------
# Prediction with a trained run's checkpoint
# ---------------------------------------------------------------

def predict_run(run_dir, checkpoint="best_fp", out=None, verbose=True, test_years=None, test_freq=None):
    """Rebuild a fixed-grid run from its saved settings / scalers / grid, load a checkpoint and write the
    test-set predictions to ``<run_dir>/sample_predictions_test_<checkpoint>.nc`` (the trainer's export
    format: fp_original, fp_transformed, fp_pred, fp_transformed_pred, bg_true_ppb, bg_pred_ppb).

    ``test_years`` / ``test_freq`` (default None = the run's own test set) predict other years, or
    another sampling of them, with everything else as saved: for a run whose "test" year chose the
    checkpoints, a year that neither trained the model nor chose the checkpoint. The file is then
    ``sample_predictions_<years>_f<freq>_<checkpoint>.nc``. The months must be in the fixed-grid cache.
    """
    run_dir = Path(run_dir)
    settings_file = glob.glob(str(run_dir / "training_outputs" / "training_settings_*.json"))[0]
    parameters = json.load(open(settings_file))
    parameters["use_wandb"] = False
    other_test = None
    if test_years is not None or test_freq is not None:
        test_load = dict(parameters.get("test_load_data", {}))
        if test_years is not None:
            test_load["years"] = [str(y) for y in test_years]
        if test_freq is not None:
            test_load["freq"] = int(test_freq)
        overlap = sorted(set(test_load["years"]) & set(str(y) for y in parameters["train_load_data"]["years"]))
        if overlap:
            print(f"FLAG: the year(s) {overlap} are training years of this run: the predictions are not held out")
        parameters["test_load_data"] = test_load
        other_test = f"{'-'.join(test_load['years'])}_f{test_load.get('freq', parameters['train_load_data'].get('freq', 1))}"
    model_name = Path(settings_file).stem.replace("training_settings_", "")
    scalers = pickle.load(open(glob.glob(str(run_dir / "training_outputs" / "scalers_*.pickle"))[0], "rb"))
    grid = pickle.load(open(glob.glob(str(run_dir / "training_outputs" / "grid_*.pickle"))[0], "rb"))
    norm_vals = json.load(open(glob.glob(str(run_dir / "training_outputs" / "norm_vals_*.json"))[0]))
    ck_files = glob.glob(str(run_dir / f"*_{checkpoint}.pt"))
    if len(ck_files) != 1:
        raise FileNotFoundError(f"checkpoint {checkpoint!r}: found {ck_files} in {run_dir}")
    settings = check_parameters(parameters)
    set_reproducibility(parameters.get("seed", 34))
    enable_deterministic_algorithms(parameters)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    background_params = resolve_background_params(parameters)
    bundle = load_dual_data(parameters, verbose=verbose)
    norm_train_bgs, norm_test_bgs, norm_train_aux, norm_test_aux, _ = _normalised_targets(parameters, bundle, background_params)
    # the saved normalisation values (not recomputed) and the saved scalers
    bg_norm = tuple(norm_vals["outputs"])
    train_bgs = bundle.train.background[["summed"]].to_dataarray().transpose("time", "variable")
    test_bgs = bundle.test.background[["summed"]].to_dataarray().transpose("time", "variable")
    norm_train_bgs = (train_bgs - bg_norm[0]) / bg_norm[1]
    norm_test_bgs = (test_bgs - bg_norm[0]) / bg_norm[1]
    if norm_train_aux is not None:
        aux_norm = tuple(norm_vals["auxiliary"])
        train_aux = format_aux_data(bundle.train.aux_data, time_coord=xr.DataArray(bundle.train.times, dims="time"))
        test_aux = format_aux_data(bundle.test.aux_data, time_coord=xr.DataArray(bundle.test.times, dims="time"))
        norm_train_aux, norm_test_aux = (train_aux - aux_norm[0]) / aux_norm[1], (test_aux - aux_norm[0]) / aux_norm[1]
    from gates.training.training import setup_fp_dataset
    fp_dataset = setup_fp_dataset(parameters, xr.DataArray(np.asarray(bundle.train.fp[:8]), dims=("time", "lat", "lon")))
    fp_dataset.scaler = scalers["fp_scaler"]
    prepared = fg_data.prepare_fixed_grid_training(parameters, bundle, norm_train_bgs, norm_test_bgs, norm_train_aux,
                                                   norm_test_aux, scaler=scalers["inputs_scaler"], fp_dataset=fp_dataset,
                                                   verbose=verbose)
    if prepared["feature_names"] != [tuple(n) for n in parameters["fixed_grid_resolved"]["feature_names"]]:
        raise ValueError("the rebuilt feature layout differs from the run's")
    tmp_paths = PathContext(model_save_dir=run_dir, model_name=model_name, model_path=run_dir)
    tmp_paths.training_outputs_path = run_dir / "training_outputs"
    tmp_paths.updates_path = run_dir / f"{model_name}_predict_log.txt"
    training_ctx = BoundaryTrainingContext(
        parameters, device, False, [], [], grid, prepared["fp_labels"], scalers, prepared["n_features"] - prepared["aux_dim"],
        bundle.spec.n_lat, prepared["aux_dim"], input_height=bundle.spec.n_lat, input_width=bundle.spec.n_lon,
        extra=prepared["shared"])
    model, model_ctx = build_model_and_context(parameters, training_ctx, tmp_paths)
    state = torch.load(ck_files[0], map_location=device)
    model.load_state_dict(state["model_state_dict"] if "model_state_dict" in state else state)
    model.to(device).eval()
    assembler = FixedGridAssembler(prepared["shared"], device)
    loader = AssemblingLoader(gates_distributed.InMemoryBatchLoader(prepared["test_tensors"]), assembler)
    with torch.no_grad():
        total, fp_loss, bg_loss, bg_mae, fp_out, bg_out, bg_true = validate_and_predict(model, loader, model_ctx, output_norm=bg_norm)
    print(f"test losses from this checkpoint: total {total:.6f} fp {fp_loss:.6f} bg {bg_loss:.6f} bg MAE(denorm) {bg_mae:.4e}")
    ds = prepared["test_fp_dataset"]
    shape = ds.fp_original.shape
    ds["fp_transformed_pred"] = (("time", "lat", "lon"), fp_out.reshape(*shape))
    ds["fp_pred"] = (("time", "lat", "lon"), scalers["fp_scaler"].inverse_transform(fp_out).reshape(*shape))
    ds["bg_true_ppb"] = (("time",), denormalize(bg_true[:, 0], *bg_norm) * 1e9)
    ds["bg_pred_ppb"] = (("time",), denormalize(bg_out[:, 0], *bg_norm) * 1e9)
    ds.attrs.update({"model_name": model_name, "checkpoint": checkpoint, "creation_date": str(datetime.now()),
                     "test_loss_fp": fp_loss, "test_loss_bg": bg_loss, "bg_mae_ppb": bg_mae * 1e9,
                     "grid": json.dumps(bundle.spec.to_dict())})
    if other_test is not None:
        ds.attrs["test_set"] = other_test
    out_path = run_dir / (out or f"sample_predictions_{'test' if other_test is None else other_test}_{checkpoint}.nc")
    ds.to_netcdf(out_path)
    print("NetCDF file saved at path:", out_path)
    return out_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the dual-head model on a fixed grid of the whole LPDM domain, "
                                                 "or predict with a trained run's checkpoint.")
    parser.add_argument("file_name", nargs="?", help="Parameter file name")
    parser.add_argument("--file_path", help="Parameter file path. Defaults to config.yml's parameter_files_dir.", default=None)
    parser.add_argument("--predict", default=None, metavar="RUN_DIR", help="predict the test set with a trained run")
    parser.add_argument("--checkpoint", default="best_fp", help="checkpoint suffix for --predict: best_fp, best_bg, best or an epoch")
    parser.add_argument("--out", default=None, help="output file name inside the run dir (default sample_predictions_test_<checkpoint>.nc)")
    parser.add_argument("--test_years", nargs="+", default=None,
                        help="with --predict: predict these years instead of the run's test years")
    parser.add_argument("--test_freq", type=int, default=None, help="with --predict: sampling of the predicted years")
    args = parser.parse_args()
    if args.predict:
        predict_run(args.predict, checkpoint=args.checkpoint, out=args.out, test_years=args.test_years, test_freq=args.test_freq)
        sys.exit(0)
    if not args.file_name:
        parser.error("a parameter file (or --predict RUN_DIR) is needed")
    cfg = gates.config.get_config()
    file_path = args.file_path if args.file_path is not None else cfg.parameter_files_dir
    parameters = load_parameter_file(Path(file_path) / args.file_name)
    if parameters is None:
        print("Error loading parameters. Exiting.")
        sys.exit(1)
    print("PARAMETERS:")
    print(parameters)
    if parameters.get("use_wandb", False):
        ensure_usable_tmpdir()  # W&B's GPU-metrics sidecar needs a TMPDIR that exists inside the container
        wandb.login()
    model_saving_dir = cfg.save_models_dir if parameters.get("model_save_dir", None) is None else Path(parameters["model_save_dir"])
    train_and_save_model(parameters, model_save_dir=model_saving_dir)

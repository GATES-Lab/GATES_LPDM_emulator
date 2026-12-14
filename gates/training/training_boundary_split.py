"""Training and evaluation of the background-only model with a validation year.

Used by ``train_boundary_split_model.py``. Differences from ``train_boundary_model.py``:

* three splits: the model and its checkpoints are chosen on the VALIDATION split; the test split
  is read only by :func:`evaluate_run`, after training;
* the training samples are reshuffled every epoch (``train_boundary_model.py`` shuffles them once
  and then repeats the same batches);
* one output (summed background) or four (one per boundary), with the per-boundary targets of
  ``gates/data/boundary_targets.py`` (the four contributions directly, or the background and the
  share of each boundary in it); the scores are in ppb, for each output and for the sum;
* optional scalar inputs (position and time of year of the sounding, ``gates/data/scalar_inputs.py``);
* the data come from cached months (``gates/training/boundary_split_data.py``);
* the optimizer (AdamW, or Muon for the hidden weight matrices) and a learning-rate schedule are
  chosen in the parameter file (``gates/training/optimizers.py``);
* several GPUs of one node can be used (``"distributed": {"num_gpus": N}``): each optimizer step
  then uses ``N x dataloader.batch_size`` samples, ``batch_size`` of them on every GPU (see
  :func:`train_epoch`).

No footprint is predicted: the model is ``GraphSatelliteBackgroundPredictor``.
"""

import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import xarray as xr

from gates.data.boundary_targets import (
    BOUNDARIES, PER_BOUNDARY_DETREND, PPB, build_targets, describe_target, n_background_columns,
    n_target_columns, output_names, targets_to_mole_fractions,
)
from gates.data.grid import get_model_grid
from gates.data.scalar_inputs import build_scalar_inputs, check_scalar_inputs
from gates.evaluation.boundary_metrics import error_statistics, seasonal_statistics
from model.forecast import GraphSatelliteBackgroundPredictor

from . import boundary_split_data as split_data
from . import distributed
from .optimizers import build_optimizers, resolve_optimizer_settings, split_parameters_for_muon
from .training_background import denormalize, normalize_boundary_data
from .training_helperfuns import HeadCheckpoint, save_object, write_to_file

CHECKPOINTS = ("best", "best_total", "final")
_DEFAULT_BACKGROUND = {"detrend": True, "use_auxiliary_bc": True, "auxilary_bc_levels": [4, 5, 6, 7],
                       "per_boundary_detrend": "none", "scalar_inputs": []}
# Parameters of GraphSatelliteBackgroundPredictor with two or more dimensions that stay on AdamW
# in a Muon run (regular expressions of their names; ``optimizer.muon_adamw_parameters`` of the
# parameter file replaces the list). Muon is meant for hidden weight matrices, so these are the
# layers that read the inputs (the scaled channels of a mesh node; the static attributes of a mesh
# edge), the output layer, and the encoder's all-zero mesh placeholder, which the forward pass
# does not use (it never receives a gradient).
MUON_ADAMW_PARAMETERS = (
    r"encoder\.h3_nodes",
    r"encoder\.node_encoder\.model\.0\.weight",
    r"encoder\.mesh_edge_encoder\.model\.0\.weight",
    r"decoder\.linear_class\.weight",
)


# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------

def resolve_background_setup(parameters):
    """Fill the defaults of ``parameters["background_setup"]`` in place and return the block."""
    block = {**_DEFAULT_BACKGROUND, **(parameters.get("background_setup", None) or {})}
    unknown = set(block) - set(_DEFAULT_BACKGROUND)
    if unknown:
        raise ValueError(f"background_setup: unknown keys {sorted(unknown)}; allowed: {sorted(_DEFAULT_BACKGROUND)}")
    if block["per_boundary_detrend"] not in PER_BOUNDARY_DETREND:
        raise ValueError(f"background_setup.per_boundary_detrend must be one of {list(PER_BOUNDARY_DETREND)}")
    block["scalar_inputs"] = check_scalar_inputs(block["scalar_inputs"])
    parameters["background_setup"] = block
    return block


def target_settings(parameters):
    """``{"num_classes", "detrend", "per_boundary_detrend"}`` of a run (keyword arguments of the
    functions of ``gates/data/boundary_targets.py``)."""
    block = parameters["background_setup"]
    num_classes = int(parameters["model_parameters"].get("num_classes", 1))
    output_names(num_classes)  # raises for anything but 1 or 4
    return {"num_classes": num_classes, "detrend": bool(block["detrend"]),
            "per_boundary_detrend": block["per_boundary_detrend"]}


def resolve_criterion(name, params=None):
    """A ``torch.nn`` loss from its name in the parameter file (e.g. ``"torch.nn.MSELoss"``)."""
    short = str(name).replace("()", "").rsplit(".", 1)[-1]
    if not hasattr(torch.nn, short):
        raise ValueError(f"loss function {name!r} is not in torch.nn")
    return getattr(torch.nn, short)(**(params or {}))


def build_boundary_model(parameters, grid, feature_dim, aux_dim, n_lat, n_lon):
    """The background-only model of ``parameters["model_parameters"]`` (not moved to a device).

    It has one output per target column (``n_target_columns``): ``num_classes`` of them, or five
    for ``per_boundary_detrend = "share"`` (the background and one logit per boundary).
    """
    model_parameters = dict(parameters["model_parameters"])
    decoder = model_parameters.pop("decoder", "conv")
    num_classes = int(model_parameters.pop("num_classes", 1))
    per_boundary = (parameters.get("background_setup", None) or {}).get("per_boundary_detrend", "none")
    return GraphSatelliteBackgroundPredictor(
        grid, whole_world=False, feature_dim=feature_dim, aux_dim=aux_dim,
        num_classes=n_target_columns(num_classes, per_boundary),
        input_height=n_lat, input_width=n_lon, **model_parameters, decoder_type=decoder)


def parameter_counts(model, parameters):
    """``{"stored", "in_use"}``: all the parameters of the model, and those its forward pass uses.

    Two groups are built but never used, so they receive no gradient: the encoder's all-zero mesh
    placeholder (``encoder.h3_nodes``, mesh nodes x input width) and, with the conv decoder, the
    decoder's MLP (``decoder.node_decoder``; the conv decoder goes from the mesh to the grid with
    a distance-weighted mean). With ``processor_type = "transformer"`` the mesh edges are not used
    either, so the encoder's edge MLP (``encoder.mesh_edge_encoder``) is a third such group.
    """
    unused = ["encoder.h3_nodes"]
    if parameters["model_parameters"].get("decoder", "conv") == "conv":
        unused.append("decoder.node_decoder.")
    if parameters["model_parameters"].get("processor_type", "gnn") == "transformer":
        unused.append("encoder.mesh_edge_encoder.")
    stored = sum(p.numel() for p in model.parameters())
    idle = sum(p.numel() for name, p in model.named_parameters() if any(name.startswith(u) for u in unused))
    return {"stored": int(stored), "in_use": int(stored - idle)}


# ---------------------------------------------------------------
# Tensors and prediction
# ---------------------------------------------------------------

def normalise(values, mean_std):
    mean, std = mean_std
    return (np.asarray(values, dtype=np.float64) - mean) / std


def _n_background(settings):
    return n_background_columns(settings["num_classes"], settings.get("per_boundary_detrend", "none"))


def normalise_targets(targets, norm_vals, settings):
    """Targets as the network is trained on them: the columns that are mole fractions
    (``n_background_columns``) standardised with ``norm_vals["outputs"]``, shares left as they are."""
    out = np.array(targets, dtype=np.float64)
    k = _n_background(settings)
    out[:, :k] = normalise(out[:, :k], norm_vals["outputs"])
    return out


def scalar_inputs_of(parameters):
    """Names of the scalar inputs of a run (``background_setup.scalar_inputs``; none in runs
    saved before they existed)."""
    return check_scalar_inputs((parameters.get("background_setup", None) or {}).get("scalar_inputs", None))


def auxiliary_values(split, norm_vals, scalar_inputs=()):
    """The per-sounding values appended to the inputs of a split, normalised: the auxiliary CAMS
    mole fractions (``norm_vals["auxiliary"]``; as cached, i.e. not detrended: only the targets
    are) followed by the scalar inputs (``norm_vals["scalars"]``). Shape (n, n_aux), float64, or
    None when there are none."""
    parts = []
    if split.aux is not None:
        parts.append(normalise(split.aux, norm_vals["auxiliary"]))
    if scalar_inputs:
        parts.append(build_scalar_inputs(scalar_inputs, split.times, split.release_lat, split.release_lon,
                                         norm_vals=norm_vals.get("scalars", {}))[0])
    return np.concatenate(parts, axis=1) if parts else None


def split_tensors(split, norm_vals, settings, device=None, scalar_inputs=()):
    """Model tensors of a split with scaled inputs.

    Args:
        scalar_inputs (list[str]): Scalar inputs of the run (:func:`scalar_inputs_of`).

    Returns:
        dict: ``x`` (n, nodes, channels), ``aux`` (n, n_aux) or None and ``y`` (n, target columns),
        all float32 and normalised; ``x`` and ``aux`` are moved to ``device`` if one is given.
    """
    if not split.scaled:
        raise ValueError(f"the inputs of '{split.name}' are not scaled")
    targets = build_targets(split.contributions, split.reference, **settings)
    y = torch.from_numpy(normalise_targets(targets, norm_vals, settings).astype(np.float32))
    # inputs allocated in shared memory keep their tensor: from_numpy would give an unshared view
    x = split.inputs_tensor if split.inputs_tensor is not None else torch.from_numpy(split.inputs)
    aux = auxiliary_values(split, norm_vals, scalar_inputs)
    aux = None if aux is None else torch.from_numpy(aux.astype(np.float32))
    if not (torch.isfinite(y).all() and (aux is None or torch.isfinite(aux).all())):
        raise ValueError(f"'{split.name}': normalised targets or auxiliary values are not finite")
    if device is not None:
        x, y = x.to(device), y.to(device)
        aux = None if aux is None else aux.to(device)
    return {"x": x, "aux": aux, "y": y}


def assemble_batch(x, aux, index, device):
    """Model input of the samples ``index``: their inputs with the auxiliary values (CAMS mole
    fractions, scalar inputs) appended as channels that are constant over the window (as
    ``concat_auxiliary_to_inputs`` does)."""
    batch = x[index.to(x.device)].to(device, non_blocking=True)
    if aux is not None:
        values = aux[index.to(aux.device)].to(device, non_blocking=True)
        batch = torch.cat([batch, values[:, None, :].expand(-1, batch.shape[1], -1)], dim=-1)
    return batch


@torch.no_grad()
def predict_normalised(model, x, aux, batch_size, device):
    """Normalised model outputs for every sample, shape (n, num_classes), on the CPU."""
    model.eval()
    out = []
    for a in range(0, x.shape[0], batch_size):
        index = torch.arange(a, min(a + batch_size, x.shape[0]))
        out.append(model(assemble_batch(x, aux, index, device)).float().cpu())
    return torch.cat(out, dim=0)


def mole_fractions(pred_normalised, norm_vals, reference, settings):
    """Model outputs as mole fractions [mol/mol], shape (n, num_classes): the standardised columns
    are denormalised and, for ``per_boundary_detrend = "share"``, the four logits become shares
    (softmax) that divide the predicted background between the boundaries."""
    mean, std = norm_vals["outputs"]
    values = np.array(pred_normalised, dtype=np.float64)
    k = _n_background(settings)
    values[:, :k] = denormalize(values[:, :k], mean, std)
    if k < values.shape[1]:
        logits = values[:, k:] - values[:, k:].max(axis=1, keepdims=True)
        values[:, k:] = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return targets_to_mole_fractions(values, reference, **settings)


def true_mole_fractions(split, settings):
    """What the outputs should be [mol/mol]: the background (one output) or the four contributions."""
    if settings["num_classes"] == 1:
        return split.contributions.sum(axis=1, keepdims=True)
    return split.contributions


# ---------------------------------------------------------------
# Training
# ---------------------------------------------------------------

def _save_json(obj, path):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)


def share_divergence(logits, shares):
    """Mean over the samples of the Kullback-Leibler divergence KL(shares || softmax(logits)), in
    nats: 0 when the predicted shares equal the true ones. A true share of 0 contributes 0."""
    return torch.nn.functional.kl_div(torch.log_softmax(logits, dim=1), shares, reduction="batchmean")


def combined_loss(outputs, labels, criterion, sum_weight=0.0, share_weight=None):
    """The loss of a batch and its ``criterion`` part.

    * ``share_weight`` None (one output; four with ``"none"`` or ``"ratio"``):
      ``criterion(outputs, labels)`` on the normalised targets, plus, with ``sum_weight`` > 0,
      ``sum_weight x mean((sum of outputs - sum of targets)^2)``. The outputs share one
      normalisation, so that term is the squared error of the summed background in units of the
      output standard deviation.
    * ``share_weight`` given (``per_boundary_detrend = "share"``): column 0 is the normalised
      background and columns 1-4 are the share logits. The loss is ``criterion`` of column 0,
      which is the loss of the one-output model, plus ``share_weight x`` :func:`share_divergence`.

    Why a divergence and not a squared error for the shares (a choice of this trainer): its
    gradient with respect to a logit is (predicted share - true share), whatever the prediction,
    whereas a squared error through the softmax has a vanishing gradient when a share is predicted
    near 0 or 1, and such shares are common (for half of the BRAZIL soundings one boundary gives
    more than 80 % of the background).

    Returns:
        tuple: ``(loss, criterion part)``, two scalar tensors.
    """
    if share_weight is None:
        fit = criterion(outputs, labels)
        if sum_weight:
            return fit + sum_weight * torch.mean((outputs.sum(dim=1) - labels.sum(dim=1)) ** 2), fit
        return fit, fit
    fit = criterion(outputs[:, :1], labels[:, :1])
    return fit + share_weight * share_divergence(outputs[:, 1:], labels[:, 1:]), fit


def training_plan(parameters, settings, n_train, num_gpus=1):
    """The numbers every rank needs to run the same epochs.

    Returns:
        dict: ``batch_size`` (samples per GPU and step), ``n_batches`` (optimizer steps per
        epoch), ``n_epochs``, ``criterion``, ``sum_weight`` and ``share_weight`` (None unless the
        target is ``"share"``; ``loss_functions.share_weight``, default 1).
    """
    loss_cfg = parameters["loss_functions"]
    sum_weight = float(loss_cfg.get("sum_weight", 0.0) or 0.0)
    if sum_weight and settings["num_classes"] == 1:
        raise ValueError("loss_functions.sum_weight needs four outputs (num_classes = 4)")
    with_shares = _n_background(settings) < n_target_columns(settings["num_classes"], settings.get("per_boundary_detrend", "none"))
    share_weight = loss_cfg.get("share_weight", None)
    if with_shares:
        if sum_weight:
            raise ValueError('loss_functions.sum_weight is not used with per_boundary_detrend = "share": '
                             "the four contributions add up to the predicted background by construction")
        share_weight = 1.0 if share_weight is None else float(share_weight)
        if not share_weight > 0:
            raise ValueError("loss_functions.share_weight must be positive")
    elif share_weight is not None:
        raise ValueError('loss_functions.share_weight needs per_boundary_detrend = "share" (four outputs)')
    batch_size = int(parameters["dataloader"].get("batch_size", 5))
    n_batches = n_train // (batch_size * num_gpus)
    if n_batches == 0:
        raise ValueError(f"only {n_train} training samples for a batch size of {batch_size} on {num_gpus} GPU(s)")
    return {"batch_size": batch_size, "n_batches": n_batches, "n_epochs": int(parameters["epochs"]["training"]),
            "criterion": resolve_criterion(loss_cfg["criterion"], loss_cfg.get("criterion_params")),
            "sum_weight": sum_weight, "share_weight": share_weight}


def train_epoch(model, optimizer, train, order, plan, device, rank=0, world_size=1):
    """One pass over the training samples, on one rank.

    Optimizer step ``i`` uses the samples ``order[i * B * W:(i + 1) * B * W]`` (``B`` =
    ``plan["batch_size"]``, ``W`` = ``world_size``); rank ``r`` computes the loss of the ``r``-th
    ``B`` of them. The loss is a mean over the samples and the parts are equally large, so the
    gradient averaged over the ranks (``distributed.average_gradients``) is the gradient of the
    mean loss over all ``B x W`` samples: ``W`` GPUs with ``batch_size`` ``B`` take the steps of one
    GPU with ``batch_size`` ``B x W``. The last ``len(order) % (B x W)`` samples of ``order`` are
    not used in this epoch.

    Loss: :func:`combined_loss` (a mean over the samples in all its forms).

    Returns:
        tuple: This rank's mean loss and mean ``criterion`` over the steps of the epoch (floats).
    """
    model.train()
    batch_size, criterion, sum_weight = plan["batch_size"], plan["criterion"], plan["sum_weight"]
    share_weight = plan.get("share_weight", None)
    running = torch.zeros((), device=device)
    running_criterion = torch.zeros((), device=device)
    for i in range(plan["n_batches"]):
        first = (i * world_size + rank) * batch_size
        index = order[first:first + batch_size]
        labels = train["y"][index.to(train["y"].device)].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(assemble_batch(train["x"], train["aux"], index, device))
        loss, fit = combined_loss(outputs, labels, criterion, sum_weight, share_weight)
        loss.backward()
        distributed.average_gradients(model)    # no-op on one GPU
        optimizer.step()
        running += loss.detach()
        running_criterion += fit.detach()
    return float(running) / plan["n_batches"], float(running_criterion) / plan["n_batches"]


def _another_epoch(keep_going, device):
    """Multi-GPU: rank 0 tells the workers whether another epoch follows (they wait here while
    rank 0 validates and saves). Returns rank 0's ``keep_going`` on every rank."""
    if not distributed.is_distributed():
        return keep_going
    flag = torch.tensor([1 if keep_going else 0], device=device)
    dist.broadcast(flag, src=0)
    return bool(flag.item())


def _epoch_on_rank(model, optimizer, train, shuffle_rng, plan, device):
    """One training epoch as every rank runs it. Returns the mean losses over all ranks."""
    # every rank starts the epoch from rank 0's weights, which are the ones validated and saved
    distributed.sync_model_from_main(model)
    order = torch.randperm(train["x"].shape[0], generator=shuffle_rng)   # a new shuffle every epoch, the same on every rank
    losses = train_epoch(model, optimizer, train, order, plan, device,
                         rank=distributed.get_rank(), world_size=distributed.get_world_size())
    return distributed.all_reduce_mean(losses, device)


def _to_device(tensors, device):
    return {key: None if value is None else value.to(device) for key, value in tensors.items()}


def _train_worker(local_index, world_size, init_method, run_dir, train):
    """Entry point of the ranks 1..W-1 of a multi-GPU run: the training epochs of rank 0, no output.

    The model is rebuilt from the run's saved artifacts (settings and grid) and takes rank 0's
    weights at the start of every epoch; ``train`` are rank 0's training tensors, mapped from
    shared memory.
    """
    from .training_helperfuns import enable_deterministic_algorithms, set_reproducibility

    rank = local_index + 1
    sys.stdout = open(os.devnull, "w")   # rank 0 owns the log; errors still reach stderr
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    parameters, grid, _, _, _ = load_run(run_dir)
    seed = int(parameters.get("seed", 34))
    set_reproducibility(seed)
    enable_deterministic_algorithms(parameters)
    distributed.join_process_group(rank, world_size, init_method)

    if parameters["dataloader"].get("data_on_device", True):
        shared = train
        train = _to_device(shared, device)
        shared.clear()   # drop this process's mapping of the shared copy (the dict is held by the process arguments)
    resolved = parameters["resolved"]
    model = build_boundary_model(parameters, grid, resolved["n_input_channels"], resolved["aux_dim"],
                                 resolved["n_lat"], resolved["n_lon"]).to(device)
    torch.manual_seed(seed + rank)   # dropout masks differ between the ranks (the weights are synchronised)
    plan = training_plan(parameters, target_settings(parameters), train["x"].shape[0], world_size)
    optimizer = build_optimizers(parameters, model, plan["n_batches"], plan["n_epochs"], MUON_ADAMW_PARAMETERS)
    shuffle_rng = torch.Generator().manual_seed(seed)
    while _another_epoch(True, device):
        _epoch_on_rank(model, optimizer, train, shuffle_rng, plan, device)
    distributed.leave_process_group()


def train_model(parameters, model, train, val, val_split, norm_vals, settings, paths_ctx, device, use_wandb=False):
    """Train on ``train`` and choose checkpoints on ``val``.

    The loss is described in :func:`train_epoch`; the optimizer and the learning-rate schedule in
    ``gates/training/optimizers.py``. With ``distributed_resolved.num_gpus`` > 1 (set by
    ``distributed.resolve_num_gpus``) one worker process per extra GPU is started here; this
    process is rank 0 and does the validation and all the output.

    Checkpoints (bare state dicts, as ``EarlyStopping`` writes them):
    ``<model>_best.pt`` = lowest validation loss (``criterion_test``; for the ``"share"`` target
    that of the background plus ``share_weight x`` the share divergence, as in training);
    ``<model>_best_total.pt`` = lowest validation RMSE of the summed background;
    ``<model>_final.pt`` = last epoch. A full checkpoint
    ``<model>_<epoch>.pt`` (with the optimizer state, ``OptimizerSet.state_dict``) is written every
    ``epochs.model_save`` epochs and at the end. Training stops early when the validation loss has
    not improved for ``epochs.patience`` epochs.

    Args:
        train, val (dict): Tensors of :func:`split_tensors`. For several GPUs ``train`` is on the
            CPU, in shared memory (as :func:`prepare_run` returns it); with ``data_on_device`` the
            dict is emptied here once this rank has copied the tensors to its GPU.
        val_split (BoundarySplit): The validation split (times, reference and true contributions).

    Returns:
        dict: The history (one list per quantity, one entry per epoch) with the best epochs.
    """
    loss_cfg = parameters["loss_functions"]
    criterion_test = resolve_criterion(loss_cfg["criterion_test"], loss_cfg.get("criterion_test_params"))
    names = output_names(settings["num_classes"])
    num_gpus = int(parameters.get("distributed_resolved", {}).get("num_gpus", 1))
    plan = training_plan(parameters, settings, train["x"].shape[0], num_gpus)
    n_epochs = plan["n_epochs"]

    epochs_cfg = parameters["epochs"]
    patience = int(epochs_cfg.get("patience", n_epochs))
    save_every = int(epochs_cfg.get("model_save", 50))
    eval_batch_size = int(parameters["dataloader"].get("test_batch_size", 5))

    optimizer = build_optimizers(parameters, model, plan["n_batches"], n_epochs, MUON_ADAMW_PARAMETERS)
    shuffle_rng = torch.Generator().manual_seed(int(parameters.get("seed", 34)))
    samples_per_step = plan["batch_size"] * num_gpus
    print(f"Training: {plan['n_batches']} optimizer steps per epoch of {samples_per_step} samples "
          f"({num_gpus} GPU(s) x {plan['batch_size']}); optimizers "
          + ", ".join(f"{name} ({len(params)} parameter tensors, learning rate {optimizer.base_lrs[name][0]:g})"
                      for name, params in optimizer.parameter_names.items())
          + f"; schedule '{parameters['lr_schedule']['name']}' with {parameters['lr_schedule']['warmup_epochs']} warm-up epoch(s)")

    stem = str(paths_ctx.model_path / paths_ctx.model_name)
    best_loss = HeadCheckpoint("validation loss", f"{stem}_best.pt", verbose=False)
    best_total = HeadCheckpoint("validation RMSE of the summed background", f"{stem}_best_total.pt", verbose=False)
    history_path = paths_ctx.training_outputs_path / f"history_{paths_ctx.model_name}.json"
    history = {"train": [], "train_criterion": [], "val": [], "val_total_rmse_ppb": [], "val_total_bias_ppb": [],
               "epoch_seconds": [], "train_seconds": [], "optimizer_steps": []}
    share_weight = plan["share_weight"]
    if share_weight is not None:
        history["val_share_divergence"] = []
    for name in optimizer.optimizers:
        history[f"lr_{name}"] = []
    for name in names:
        history[f"val_rmse_ppb_{name}"] = []
    val_true = true_mole_fractions(val_split, settings)
    y_val = val["y"].cpu()

    dist_run = None
    if num_gpus > 1:
        dist_run = distributed.spawn_workers(_train_worker, num_gpus, (str(paths_ctx.model_path), train))
        if parameters["dataloader"].get("data_on_device", True):
            shared = train
            train = _to_device(shared, device)    # rank 0's own copy
            shared.clear()                        # the shared copy is freed once every rank has made its own
    try:
        for epoch in range(n_epochs):
            start = time.perf_counter()
            _another_epoch(True, device)
            learning_rates = optimizer.learning_rates()
            train_loss, train_criterion = _epoch_on_rank(model, optimizer, train, shuffle_rng, plan, device)
            if not np.isfinite(train_loss):
                raise RuntimeError(f"the training loss is {train_loss} in epoch {epoch}")
            train_seconds = time.perf_counter() - start

            pred = predict_normalised(model, val["x"], val["aux"], eval_batch_size, device)
            val_loss = float(combined_loss(pred, y_val, criterion_test, share_weight=share_weight)[0])
            pred_ppb = mole_fractions(pred.numpy(), norm_vals, val_split.reference, settings) * PPB
            true_ppb = val_true * PPB
            total = error_statistics(pred_ppb.sum(axis=1), true_ppb.sum(axis=1))

            history["train"].append(train_loss)
            history["train_criterion"].append(train_criterion)
            history["val"].append(val_loss)
            history["val_total_rmse_ppb"].append(total["rmse"])
            history["val_total_bias_ppb"].append(total["bias"])
            for c, name in enumerate(names):
                history[f"val_rmse_ppb_{name}"].append(error_statistics(pred_ppb[:, c], true_ppb[:, c])["rmse"])
            if share_weight is not None:
                history["val_share_divergence"].append(float(share_divergence(pred[:, 1:], y_val[:, 1:])))
            for name, lr in learning_rates.items():
                history[f"lr_{name}"].append(lr)
            history["optimizer_steps"].append(optimizer.n_steps)
            history["train_seconds"].append(train_seconds)
            history["epoch_seconds"].append(time.perf_counter() - start)

            best_loss.step(val_loss, model, epoch)
            best_total.step(total["rmse"], model, epoch)
            history["best_epoch"] = best_loss.best_epoch
            history["best_total_epoch"] = best_total.best_epoch
            history["final_epoch"] = epoch
            _save_json(history, history_path)

            message = (f"Epoch {epoch}, Loss: {train_loss:.5f}, Val Loss: {val_loss:.5f}, "
                       f"Val RMSE of the summed background: {total['rmse']:.3f} ppb (bias {total['bias']:+.3f})")
            if len(names) > 1:
                message += " | per boundary [ppb] " + ", ".join(
                    f"{name}: {history[f'val_rmse_ppb_{name}'][-1]:.2f}" for name in names)
            message += f" | {history['epoch_seconds'][-1]:.0f} s"
            print(message, flush=True)
            write_to_file(message, paths_ctx.updates_path)
            if use_wandb:
                import wandb
                log = {"epoch": epoch + 1, "train/loss": train_loss, "val/loss": val_loss,
                       "val/total_rmse_ppb": total["rmse"], "val/total_bias_ppb": total["bias"],
                       "train/optimizer_steps": optimizer.n_steps,
                       "time/epoch_seconds": history["epoch_seconds"][-1], "time/train_seconds": train_seconds,
                       "time/elapsed_minutes": float(np.sum(history["epoch_seconds"])) / 60.0}
                log.update({f"val/rmse_ppb_{name}": history[f"val_rmse_ppb_{name}"][-1] for name in names})
                if share_weight is not None:
                    log["val/share_divergence"] = history["val_share_divergence"][-1]
                log.update({f"train/lr_{name}": lr for name, lr in learning_rates.items()})
                wandb.log(log, step=epoch)

            stopping = epoch - best_loss.best_epoch >= patience
            if epoch % save_every == 0 or epoch == n_epochs - 1 or stopping:
                torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(), "loss": history,
                            "learning_rate": parameters["learning_rate"]}, f"{stem}_{epoch}.pt")
            if stopping:
                print(f"No improvement of the validation loss for {patience} epochs: stopping after epoch {epoch}.")
                break
        _another_epoch(False, device)
    except BaseException:
        if dist_run is not None:
            dist_run.abort()
        raise
    if dist_run is not None:
        dist_run.finish()

    torch.save(model.state_dict(), f"{stem}_final.pt")
    print(f"Finished training: best validation loss in epoch {best_loss.best_epoch}, best validation RMSE of "
          f"the summed background in epoch {best_total.best_epoch}, last epoch {history['final_epoch']}.")
    return history


# ---------------------------------------------------------------
# Evaluation of a saved run
# ---------------------------------------------------------------

def load_run(run_dir):
    """The saved artifacts of a run: ``(parameters, grid, scaler, norm_vals, history)``."""
    run_dir = Path(run_dir)
    name, outputs = run_dir.name, run_dir / "training_outputs"
    parameters = json.loads((outputs / f"training_settings_{name}.json").read_text())
    norm_vals = json.loads((outputs / f"norm_vals_{name}.json").read_text())
    with open(outputs / f"grid_{name}.pickle", "rb") as f:
        grid = pickle.load(f)
    with open(outputs / f"scalers_{name}.pickle", "rb") as f:
        scaler = pickle.load(f)["inputs_scaler"]
    history_path = outputs / f"history_{name}.json"
    history = json.loads(history_path.read_text()) if history_path.exists() else {}
    return parameters, grid, scaler, norm_vals, history


def score_outputs(times, pred_ppb, true_ppb, names):
    """Seasonal error statistics [ppb] of the summed background (``"total"``) and of each output."""
    scores = {"total": seasonal_statistics(times, pred_ppb.sum(axis=1), true_ppb.sum(axis=1))}
    if len(names) > 1:
        for c, name in enumerate(names):
            scores[name] = seasonal_statistics(times, pred_ppb[:, c], true_ppb[:, c])
    return scores


def evaluate_run(run_dir, splits=("val", "test"), checkpoints=CHECKPOINTS, device=None, threads=8):
    """Score the checkpoints of a saved run on whole splits, rebuilding everything from the run's
    saved artifacts (settings, grid, input scaler, normalisation values).

    Writes ``<run>/evaluation/predictions_<split>_<checkpoint>.nc`` (truth and prediction of every
    output and of their sum [mol/mol], reference, sounding positions) and
    ``<run>/evaluation/scores_<model>.json`` (error statistics in ppb).

    Returns:
        dict: The scores, ``scores[split][checkpoint][output][season]``.
    """
    run_dir = Path(run_dir)
    name = run_dir.name
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    parameters, grid, scaler, norm_vals, history = load_run(run_dir)
    settings = target_settings(parameters)
    names = output_names(settings["num_classes"])
    resolved = parameters["resolved"]
    specs = split_data.split_specs(parameters)
    rules = split_data.drop_rules(parameters)

    model = build_boundary_model(parameters, grid, resolved["n_input_channels"], resolved["aux_dim"],
                                 resolved["n_lat"], resolved["n_lon"]).to(device)
    states = {}
    for checkpoint in checkpoints:
        path = run_dir / f"{name}_{checkpoint}.pt"
        if not path.exists():
            raise FileNotFoundError(f"checkpoint {path} not found")
        states[checkpoint] = torch.load(path, map_location=device)
    epochs = {"best": history.get("best_epoch"), "best_total": history.get("best_total_epoch"),
              "final": history.get("final_epoch")}

    out_dir = run_dir / "evaluation"
    out_dir.mkdir(exist_ok=True)
    scores = {"model": name, "units": "ppb", "target": describe_target(**settings),
              "checkpoint_epochs": {c: epochs.get(c) for c in checkpoints}, "n_samples": {}}
    batch_size = int(parameters["dataloader"].get("test_batch_size", 5))
    for split_name in splits:
        split = split_data.load_split(split_name, specs[split_name], parameters["background_setup"], rules, threads=threads)
        if [tuple(v) for v in split.header.variable_name.values] != [tuple(v) for v in resolved["input_channels"]]:
            raise ValueError(f"'{split_name}': the cached input channels are not those the model was trained on")
        split_data.scale_inputs(scaler, split, threads=threads)
        tensors = split_tensors(split, norm_vals, settings, scalar_inputs=scalar_inputs_of(parameters))
        true = true_mole_fractions(split, settings)
        scores[split_name], scores["n_samples"][split_name] = {}, len(split)
        for checkpoint, state in states.items():
            model.load_state_dict(state)
            pred_norm = predict_normalised(model, tensors["x"], tensors["aux"], batch_size, device).numpy()
            pred = mole_fractions(pred_norm, norm_vals, split.reference, settings)
            scores[split_name][checkpoint] = score_outputs(split.times, pred * PPB, true * PPB, names)
            ds = xr.Dataset(
                {"truth": (("time", "output"), true), "prediction": (("time", "output"), pred),
                 "truth_total": ("time", true.sum(axis=1)), "prediction_total": ("time", pred.sum(axis=1)),
                 "reference": ("time", split.reference),
                 "release_lat": ("time", split.release_lat), "release_lon": ("time", split.release_lon)},
                coords={"time": split.times, "output": names},
                attrs={"model": name, "split": split_name, "checkpoint": checkpoint,
                       "checkpoint_epoch": -1 if epochs.get(checkpoint) is None else int(epochs[checkpoint]),
                       "units": "mol/mol", "target": describe_target(**settings),
                       "description": "truth / prediction: background (output 'summed') or the contribution of "
                                      "each boundary to it; *_total: their sum over the outputs, the background"})
            ds.to_netcdf(out_dir / f"predictions_{split_name}_{checkpoint}.nc", engine="h5netcdf")
            annual = scores[split_name][checkpoint]["total"]["annual"]
            print(f"{split_name} / {checkpoint} (epoch {epochs.get(checkpoint)}): summed background n = {annual['n']}, "
                  f"RMSE {annual['rmse']:.2f} ppb, bias {annual['bias']:+.2f} ppb, sigma {annual['sigma']:.2f} ppb")
        del split, tensors
    _save_json(scores, out_dir / f"scores_{name}.json")
    return scores


# ---------------------------------------------------------------
# A full run
# ---------------------------------------------------------------

def prepare_run(parameters, paths_ctx, device, threads=8, use_wandb=False):
    """Load and scale the training and validation splits, fit the normalisations, save the run's
    artifacts and build the model. The test split is not read.

    Returns:
        tuple: ``(model, train tensors, val tensors, val split, norm_vals, settings)``. The training
        tensors are on ``device`` (``dataloader.data_on_device``) or, for a multi-GPU run
        (``distributed_resolved.num_gpus`` > 1), on the CPU in shared memory: :func:`train_model`
        hands them to the worker processes.
    """
    background = resolve_background_setup(parameters)
    settings = target_settings(parameters)
    optimizer_settings, _ = resolve_optimizer_settings(parameters)   # a bad block fails before the data are read
    num_gpus = int(parameters.get("distributed_resolved", {}).get("num_gpus", 1))
    specs = split_data.split_specs(parameters)
    rules = split_data.drop_rules(parameters)
    print(f"Target: {describe_target(**settings)}; outputs {output_names(settings['num_classes'])}")

    # the loading configuration of all three splits is checked before anything is trained
    caches = {name: split_data.open_split_caches(specs[name]) for name in split_data.SPLITS}
    configs = {name: caches[name][0][1] for name in split_data.SPLITS}
    split_data.check_same_loading(configs)
    # a split read from several directories (cached_months.<split>.extra_dirs): their configurations
    extra_configs = {name: [config for _, config in caches[name][1:]] for name in split_data.SPLITS if len(caches[name]) > 1}

    # several GPUs: the training inputs are read straight into shared memory, which the worker
    # processes map (one copy of the inputs in host memory instead of two while they are shared)
    train = split_data.load_split("train", specs["train"], background, rules, threads=threads, shared=num_gpus > 1)
    val = split_data.load_split("val", specs["val"], background, rules, threads=threads)

    # normalisation of the targets, of the auxiliary CAMS values and of the scalar inputs: training
    # split only. The targets share one mean and standard deviation over their mole-fraction
    # columns (all of them, or the background alone for the "share" target).
    targets = build_targets(train.contributions, train.reference, **settings)
    _, _, fitted = normalize_boundary_data(targets[:, :_n_background(settings)], aux_data=train.aux)
    norm_vals = {key: [float(v) for v in value] for key, value in fitted.items()}
    scalar_inputs = background["scalar_inputs"]
    scalar_names = []
    if scalar_inputs:
        _, scalar_names, norm_vals["scalars"] = build_scalar_inputs(
            scalar_inputs, train.times, train.release_lat, train.release_lon)
        print(f"scalar inputs: {scalar_names}; standardised with {norm_vals['scalars']}")

    scaler, n_fit = split_data.fit_input_scaler(parameters, train, threads=threads)
    print(f"input scaler fitted on {n_fit} of the {len(train)} training soundings")
    split_data.scale_inputs(scaler, train, threads=threads)
    split_data.scale_inputs(scaler, val, threads=threads)

    grid, _ = get_model_grid(train.grid_fp, parameters)
    n_lat, n_lon = train.header.sizes["lat"], train.header.sizes["lon"]
    # auxiliary values of a sounding: the CAMS mole fractions, then the scalar inputs
    aux_dim = (0 if train.aux is None else train.aux.shape[1]) + len(scalar_names)
    parameters["resolved"] = {
        "target": describe_target(**settings),
        "output_names": output_names(settings["num_classes"]),
        "n_model_outputs": n_target_columns(settings["num_classes"], settings["per_boundary_detrend"]),
        "input_channels": [[str(v[0]), int(v[1]), int(v[2])] for v in train.header.variable_name.values],
        "n_input_channels": int(train.inputs.shape[2]), "aux_dim": int(aux_dim),
        "aux_labels": list(train.aux_labels if train.aux is not None else []) + scalar_names,
        "n_lat": int(n_lat), "n_lon": int(n_lon),
        "n_samples": {"train": len(train), "val": len(val)},
        "n_scaler_fit": int(n_fit),
        "months": {"train": train.months, "val": val.months},
        "cache_configs": configs,
    }
    if extra_configs:
        parameters["resolved"]["cache_configs_extra_dirs"] = extra_configs
    model = build_boundary_model(parameters, grid, parameters["resolved"]["n_input_channels"], aux_dim, n_lat, n_lon)
    parameters["resolved"]["n_parameters"] = parameter_counts(model, parameters)
    if optimizer_settings["name"] == "muon":
        patterns = optimizer_settings["muon_adamw_parameters"]
        muon, adamw = split_parameters_for_muon(model, MUON_ADAMW_PARAMETERS if patterns is None else patterns)
        parameters["resolved"]["optimizer_parameters"] = {"muon": [n for n, _ in muon], "adamw": [n for n, _ in adamw]}

    outputs = paths_ctx.training_outputs_path
    name = paths_ctx.model_name
    save_object(norm_vals, "norm_vals", outputs, name, file_type="json", use_wandb=use_wandb,
                description=f"Normalisation of the targets, the auxiliary CAMS values and the scalar inputs of model {name}")
    save_object({"inputs_scaler": scaler}, "scalers", outputs, name, use_wandb=use_wandb,
                description=f"Input scaler of model {name}")
    save_object(grid, "grid", outputs, name, use_wandb=use_wandb, description="Grid object used during training")
    save_object(parameters, "training_settings", outputs, name, file_type="json", use_wandb=use_wandb,
                description=f"Training settings for model {name}")

    data_device = device if parameters["dataloader"].get("data_on_device", True) else None
    if num_gpus > 1:
        # one copy in shared memory, which the worker processes map; every rank then moves its
        # own copy to its GPU (train_model)
        train_tensors = split_tensors(train, norm_vals, settings, scalar_inputs=scalar_inputs)
        for tensor in train_tensors.values():
            if tensor is not None:
                tensor.share_memory_()      # the inputs are in shared memory already
    else:
        train_tensors = split_tensors(train, norm_vals, settings, device=data_device, scalar_inputs=scalar_inputs)
    val_tensors = split_tensors(val, norm_vals, settings, device=data_device, scalar_inputs=scalar_inputs)
    train.inputs, train.inputs_tensor = None, None   # the tensors hold the data now
    return model.to(device), train_tensors, val_tensors, val, norm_vals, settings


def summarise_scores(scores, checkpoint="best"):
    """Lines of text: the annual scores [ppb] of one checkpoint on every evaluated split."""
    lines = []
    for split_name in (s for s in ("val", "test") if s in scores):
        for output, by_season in scores[split_name][checkpoint].items():
            a = by_season["annual"]
            lines.append(f"{split_name:5s} {output:6s} n {a['n']:6d}  RMSE {a['rmse']:8.2f}  bias {a['bias']:+8.2f}  "
                         f"sigma {a['sigma']:8.2f}  R2 {a['r2']:6.3f}  (truth SD {a['true_sd']:.2f})")
    return lines


__all__ = ["BOUNDARIES", "CHECKPOINTS", "MUON_ADAMW_PARAMETERS", "build_boundary_model", "combined_loss", "evaluate_run",
           "load_run", "parameter_counts", "prepare_run", "resolve_background_setup", "scalar_inputs_of", "share_divergence",
           "summarise_scores", "target_settings", "train_epoch", "train_model", "training_plan"]

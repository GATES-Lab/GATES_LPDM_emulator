
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
#import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import pickle
import random
import os
import tempfile
import xarray as xr
from pathlib import Path
import wandb

from .distributed import is_main_process



def write_to_file(message, file_path):
    """
    Appends a timestamped message to a model-specific log file.

    Args:
        message (str): The message to log.
        file_path (str): The path to the log file.

    Returns:
        None
    """
    if not is_main_process():
        return  # multi-GPU: rank 0 owns the log file
    file_path = Path(file_path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Log file not found at path: {file_path}")
    f = open(file_path, "a")
    f.write(datetime.now().strftime("%d/%m/%y %H:%M:%S") + " " + message + "\n")
    f.close()


def load_parameter_file(file_path):
    """Load and parse a JSON file from a given path.

    Args:
        file_path (str or Path): The path of the file to load (including extension).

    Returns:
        dict or list: The parsed JSON contents of the file, or None if the file was
        not found or an error occurred.
    """
    try:
        with open(file_path, 'r') as file:
            if str(file_path).endswith('.json'):
                data = json.load(file)
            else:
                data = file.read()
                data = json.loads(data)
        return data
    except FileNotFoundError:
        print(f"File not found: {file_path}")
        return None
    except Exception as e:
        print(f"An error occurred while loading the file: {str(e)}")
        return None
    
def ensure_usable_tmpdir(verbose=True):
    """Make ``TMPDIR`` name a directory that exists and is writable from this process, so that the helper
    processes W&B starts inherit a usable one. Call before the first ``wandb.init`` of the process (the entry
    points call it right before ``wandb.login``): wandb-core is started once per process and keeps the
    environment it was started with.

    Isambard sets ``TMPDIR=/local/user/<uid>``, a node-local directory that Apptainer does not bind into the
    container. Python's ``tempfile`` silently falls back to ``/tmp``, but W&B's helper processes take ``TMPDIR``
    literally: wandb-core cannot create the port file of its ``wandb-xpu`` sidecar (the process that reads GPU
    utilisation, memory, power and temperature through NVML), logs ``monitor: could not create portfile`` and
    the run records CPU, memory, disk and network metrics but no GPU metrics and no GPU metadata (every run
    before 2026-11-09). Returns the temporary directory in effect afterwards.
    """
    current = os.environ.get("TMPDIR")
    if current is None or (os.path.isdir(current) and os.access(current, os.W_OK)):
        return current or tempfile.gettempdir()
    usable = tempfile.gettempdir()  # the first usable of TMPDIR, TEMP, TMP, /tmp, /var/tmp, ... (TMPDIR is not)
    os.environ["TMPDIR"] = usable
    if verbose:
        print(f"TMPDIR={current!r} does not exist here (not bound into the container?); set TMPDIR={usable} so "
              f"that W&B's wandb-core / wandb-xpu helper processes can write their files (GPU system metrics).")
    return usable


WANDB_LOCAL_MODES = ("offline", "disabled", "dryrun")
_wandb_fallback = {}      # once a run could not be started as configured: {"reason": ..., "entity_ok": bool}


def init_wandb_run(parameters, **init_kwargs):
    """``wandb.init`` for a training job: online when it can be, and never the reason a job dies.

    The mode is ``"wandb": {"mode": ...}`` of the parameter file when that key is set (then it is
    passed on as it is and nothing is caught). Without the key W&B follows ``WANDB_MODE``, which the
    Isambard launchers set to ``online`` when the account has credentials and ``api.wandb.ai``
    answers. Credentials and a route are not enough, though: the key must also be allowed to write
    to the run's entity / project (a key without access to the team gets "the provided API key
    cannot access this resource", HTTP 403). So, in this order:

    1. the run is started online in the entity of the parameter file;
    2. if the server refuses that, online in the OWN entity of the account's key
       (``wandb.Api().default_entity``, same project), with a FLAG that says where the run went;
    3. if that fails too, offline (upload it later with ``scripts/sync_offline_wandb.sh``).

    The answer is remembered: the later runs of the process start where the first one could.

    Args:
        parameters (dict): Full parameter dict (reads ``wandb.mode``).
        **init_kwargs: Passed to ``wandb.init`` (entity, project, config, name, group, ...).

    Returns:
        The W&B run.
    """
    mode = (parameters.get("wandb") or {}).get("mode", None)
    if mode is not None or os.environ.get("WANDB_MODE") in WANDB_LOCAL_MODES:
        return wandb.init(mode=mode, **init_kwargs)
    where = f"{init_kwargs.get('entity')}/{init_kwargs.get('project')}"
    if not _wandb_fallback:
        try:
            return wandb.init(mode=None, **init_kwargs)
        except wandb.errors.Error as error:      # CommError (refused, unreachable, timed out), UsageError, ...
            _wandb_fallback.update(reason=f"{type(error).__name__}: {error}", entity_ok=init_kwargs.get("entity") is not None)
    if _wandb_fallback["entity_ok"]:
        try:
            # the key's own entity by NAME: with entity=None W&B may choose the user's default team again
            own_entity = {**init_kwargs, "entity": wandb.Api(timeout=30).default_entity}
            run = wandb.init(mode=None, **own_entity)
            print("**********************************************************************\n"
                  f"*** FLAG: W&B could not start this run in {where}:\n"
                  f"***   {_wandb_fallback['reason']}\n"
                  f"*** It is ONLINE in the own entity of this account's key instead: {run.entity}/{run.project}\n"
                  "**********************************************************************", flush=True)
            return run
        except wandb.errors.Error as error:
            _wandb_fallback.update(entity_ok=False, reason=f"{_wandb_fallback['reason']}; own entity: {type(error).__name__}: {error}")
    print("**********************************************************************\n"
          f"*** FLAG: W&B could not start this run ONLINE in {where}:\n"
          f"***   {_wandb_fallback['reason']}\n"
          "*** The run is recorded OFFLINE instead. Once this account's key can write to a project,\n"
          "*** upload it with scripts/sync_offline_wandb.sh.\n"
          "**********************************************************************", flush=True)
    return wandb.init(mode="offline", **init_kwargs)


# W&B refuses artifact names longer than this (wandb.sdk.artifacts._validators.validate_artifact_name)
WANDB_ARTIFACT_NAME_MAX = 128
_shortened_artifact_prefixes = set()


def wandb_artifact_name(model_name, name, max_length=WANDB_ARTIFACT_NAME_MAX):
    """The W&B artifact name ``<model_name>-<name>`` (underscores of ``name`` as hyphens), within W&B's
    length limit.

    Model names carry the base name, the experiment name and a timestamp and can exceed the limit
    (a run of summary section 36 failed on its first artifact with 133 characters). An over-long name
    keeps its full type suffix (``-training-settings``, ``-checkpoint-epoch-300``, ...), so that every
    artifact of a run stays distinguishable, and cuts the model-name part, appending the first eight
    hex digits of the SHA-1 of the full model name so that different runs keep different names.
    Names within the limit are unchanged (every earlier run's artifact names are untouched).
    """
    suffix = "-" + name.replace("_", "-")
    full = model_name + suffix
    if len(full) <= max_length:
        return full
    digest = hashlib.sha1(model_name.encode()).hexdigest()[:8]
    keep = max_length - len(suffix) - len(digest) - 1
    if keep < 1:
        raise ValueError(f"artifact suffix {suffix!r} leaves no room for the model name within "
                         f"W&B's {max_length}-character limit")
    return f"{model_name[:keep].rstrip('-_.')}-{digest}{suffix}"


def save_wandb_artifact(model_name, name, file_type, description, path):
    """Log a file to Weights & Biases as a versioned artifact.

    Args:
        model_name (str): Model name, used as a prefix for the artifact name (shortened to W&B's
            128-character limit if needed, see :func:`wandb_artifact_name`).
        name (str): Descriptive name for the artifact (underscores are replaced with
            hyphens in the final artifact name).
        file_type (str): W&B artifact "type" to tag the artifact with (e.g. "model",
            "dataset").
        description (str): Description attached to the W&B artifact.
        path (str or Path): Local path of the file to log.

    Returns:
        wandb.Artifact: The logged artifact.
    """
    artifact_name = wandb_artifact_name(model_name, name)
    if not artifact_name.startswith(model_name) and model_name not in _shortened_artifact_prefixes:
        _shortened_artifact_prefixes.add(model_name)
        print(f"W&B artifact names of {model_name!r} are shortened to {WANDB_ARTIFACT_NAME_MAX} characters, "
              f"e.g. {artifact_name!r}")
    artifact = wandb.Artifact(
        name=artifact_name,
        type=file_type,
        description=description
    )
    artifact.add_file(path)
    wandb.log_artifact(artifact)

    return artifact

def save_object(obj, name, folder, model_name, file_type="pickle", description="", use_wandb=True):
    """
    Serialises an object to disk as either a pickle or JSON file, then logs it to Weights & Biases as a versioned artifact.

    Args:
        obj (any): The Python object to save and log.
        name (str): A descriptive name for the artifact, used in both the filename and the W&B artifact name.
        folder (str): The local directory in which to save the file.
        model_name (str): The name of the model, included in the filename and W&B artifact name.
        file_type (str): Serialisation format — either "pickle" (default) or "json".
        description (str): An optional description string attached to the W&B artifact.
        use_wandb (bool): If True, logs the saved file to W&B as a versioned artifact. Defaults to True.

    Returns:
        str: The local file path where the object was saved.
    """
    allowed_file_types = ["pickle", "json"]
    if file_type not in allowed_file_types:
        raise ValueError(f"Invalid file_type '{file_type}'. Allowed values are: {allowed_file_types}")
    
    ext = file_type
    filename = f"{name}_{model_name}.{ext}"
    path = Path(folder) / filename

    if file_type == "pickle":
        with open(path, 'wb') as f:
            pickle.dump(obj, f)
    if file_type == "json":
        with open(path, 'w') as f:
            json.dump(obj, f, indent=2)

    if use_wandb:
        _ = save_wandb_artifact(model_name, name, file_type, description, path)

    return path



def set_reproducibility(seed=None):
    """
    Sets random seeds across Python, NumPy, and PyTorch to ensure reproducible training runs.
    If a GPU is available, CUDA seeds are also set and cuDNN is switched to deterministic mode.

    Args:
        seed (int): The seed value to use for reproducibility. Defaults to 34.

    Returns:
        int: The seed value that was applied.
    """
    if seed is None:
        seed = 34  # Default seed value if none provided

    # Standard CPU-based seeds
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # GPU-specific seeds and settings
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        
        # Forces cuDNN to use deterministic algorithms
        torch.backends.cudnn.deterministic = True
        # Disables the auto-tuner that selects the fastest (but non-deterministic) algorithms
        torch.backends.cudnn.benchmark = False
        print("CUDA seeds set and cuDNN configured to deterministic mode.")
    else:
        print("CUDA not available; skipping GPU seed initialization.")

    return seed


def enable_deterministic_algorithms(parameters):
    """Turn on strict deterministic kernels when ``parameters["deterministic"]`` is true.

    Bit-exact reproducibility on GPU within one process (verified:
    tests/gpu_determinism_test.py). Seeds + cuDNN alone leave the GNN's scatter atomics
    nondeterministic; this forces deterministic kernels (cuBLAS needs the workspace env set
    before its first call). Returns whether it was enabled.
    """
    if not parameters.get("deterministic", False):
        return False
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    print("deterministic=True: torch.use_deterministic_algorithms enabled")
    return True


class EarlyStopping:
    """
    Monitors validation loss during training and halts training when no improvement is seen
    for a given number of consecutive epochs. Also saves the best model checkpoint to disk,
    and optionally logs it to Weights & Biases as a versioned artifact.
    """
    def __init__(self, patience=20, verbose=False, delta=0, path='checkpoint.pt', use_wandb=True, model_name="model"):
        """
        Args:
            patience (int): Number of epochs with no improvement to wait before stopping. Defaults to 20.
            verbose (bool): If True, prints a message each time the counter increments or the model is saved. Defaults to False.
            delta (float): Minimum change in validation loss to qualify as an improvement. Defaults to 0.
            path (str): File path at which to save the best model checkpoint. Defaults to 'checkpoint.pt'.
            use_wandb (bool): If True, logs the best model checkpoint to W&B as a versioned artifact each time it improves. Defaults to True.
            model_name (str): The model name used for the W&B artifact name. Defaults to "model".
        """
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.delta = delta
        self.path = path
        self.use_wandb = use_wandb
        self.model_name = model_name

    def __call__(self, val_loss, model):
        """
        Evaluates the current validation loss and updates the early-stopping state.

        Args:
            val_loss (float): The validation loss for the current epoch.
            model (torch.nn.Module): The model to checkpoint if validation loss has improved.

        Returns:
            None
        """
        score = -val_loss

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        """
        Saves the model's state dict to disk when validation loss reaches a new minimum,
        and optionally logs it to W&B as a versioned artifact.

        Args:
            val_loss (float): The new best validation loss.
            model (torch.nn.Module): The model whose weights should be saved.

        Returns:
            None
        """
        if self.verbose:
            print(f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}). Saving model...')
        self.val_loss_min = val_loss
        if not is_main_process():
            return  # multi-GPU: every rank tracks the state, only rank 0 writes the file
        torch.save(model.state_dict(), self.path)

        if self.use_wandb:
            _ = save_wandb_artifact(self.model_name, f"checkpoint_epoch_{self.counter}", "model", f"Best model checkpoint at epoch {self.counter} with val_loss: {val_loss:.6f}", self.path)


class HeadCheckpoint:
    """
    Tracks the best validation loss of ONE head of a multi-head model. Saves a checkpoint
    whenever that head's own loss improves, and counts the epochs since the last improvement
    (``counter``), which the training loop can use to freeze an overfitting head.

    The heads share the encoder/processor trunk, so each checkpoint is the FULL model state
    dict (same bare format as ``EarlyStopping``'s ``*_best.pt``): at predict time, load the
    head's own file and use only that head's output. Unlike ``EarlyStopping`` this never
    stops training and does not log per-improvement W&B artifacts (the fp head improves
    most epochs, which would spam artifact versions) — upload the final file once instead.
    """

    def __init__(self, head_name, path, delta=0.0, verbose=True):
        """
        Args:
            head_name (str): Display name of the head (e.g. "fp", "bg").
            path (str or Path): File path at which to save the head's best checkpoint.
            delta (float): Minimum decrease in the head's loss to count as an improvement.
            verbose (bool): If True, prints a message on each improvement.
        """
        self.head_name = head_name
        self.path = path
        self.delta = delta
        self.verbose = verbose
        self.best_loss = np.inf
        self.best_epoch = None
        self.counter = 0  # epochs since the last improvement

    def step(self, val_loss, model, epoch):
        """Record this epoch's head validation loss; checkpoint the model on improvement.

        Args:
            val_loss (float): The head's validation loss for the current epoch.
            model (torch.nn.Module): The full model to checkpoint if the head improved.
            epoch (int): Current epoch number (stored as ``best_epoch`` on improvement).

        Returns:
            bool: True if the head improved (and the checkpoint was saved).
        """
        if val_loss < self.best_loss - self.delta:
            if self.verbose:
                print(f"{self.head_name} head loss decreased ({self.best_loss:.6f} --> {val_loss:.6f}). "
                      f"Saving {self.path}")
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.counter = 0
            if is_main_process():  # multi-GPU: only rank 0 writes the file
                torch.save(model.state_dict(), self.path)
            return True
        self.counter += 1
        return False


def save_training_plots(epoch, test_dataset, training_ctx, path, model_name, colorbar=True):
    """Generate and save a 4x4 grid of images comparing model predictions against ground truth.

    Plots a selection of test samples (transformed and original-space predictions vs.
    truth) for visual inspection during training.

    Args:
        epoch (int): The current epoch number, used in the output filename.
        test_dataset (xr.Dataset): Dataset with ``fp_transformed_pred``,
            ``fp_transformed``, ``fp_pred``, and ``fp_original`` variables, selectable
            by ``time``.
        training_ctx (TrainingContext): Training context; uses ``image_plots``,
            ``image_dates``, and ``size``.
        path (str or Path): The base directory path for saving output images (the
            image is saved under ``path/training_imgs/``).
        model_name (str): The model name, used to name the saved file.
        colorbar (bool, optional): If True, adds a shared colorbar per row, scaled to
            that row's min/max. Defaults to True.

    Returns:
        Path: The path the image was saved to.
    """
    import matplotlib.pyplot as plt

    image_plots = training_ctx.image_plots
    image_dates = training_ctx.image_dates
    size = training_ctx.size

    subset_fp = test_dataset.sel(time=image_dates, method="nearest").copy()

    rows = [
        ("fp_transformed_pred", "Trans Pred"),
        ("fp_transformed",      "Trans Truth"),
        ("fp_pred",             "Orig Pred"),
        ("fp_original",         "Orig Truth"),
    ]

    fig, ax = plt.subplots(
        4, 5, figsize=(11, 10),
        gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.05]}
    )

    for row, (var, label) in enumerate(rows):
        row_da = subset_fp[var]

        if colorbar:
            vmin = float(row_da.min())
            vmax = float(row_da.max())
        else:
            vmin, vmax = None, None

        for n in range(4):
            im = ax[row, n].imshow(row_da.isel(time=n).values, origin="lower", vmin=vmin, vmax=vmax)
            ax[row, n].set_xticks([])
            ax[row, n].set_yticks([])

            if row == 1:
                ax[row, n].set_title(f"{label}\n({str(image_dates[n][:10])})")
            else:
                ax[row, n].set_title(label)

        if colorbar:
            fig.colorbar(im, cax=ax[row, 4])
        else:
            ax[row, 4].set_visible(False)

    plt.tight_layout()
    save_path = Path(path) / f"training_imgs" / f"{model_name}_{epoch}.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    return save_path


def save_bg_timeseries_plots(epoch, bg_true, bg_pred, path, model_name,
                             n_windows=4, detrended=True):
    """
    Plot the single-class ('summed') denormalised background series (truth vs prediction,
    in ppb) against test-sample index, split into consecutive index windows, and save the figure.

    Args:
        epoch (int): Current epoch number, used in the output filename.
        bg_true (np.ndarray): Denormalised true backgrounds in ppb, shape (time,).
        bg_pred (np.ndarray): Denormalised predicted backgrounds in ppb, same shape as bg_true.
        path (str or Path): Base directory for saving output images.
        model_name (str): Model name used to name the saved file.
        n_windows (int): Number of consecutive index windows the samples are split into
            (default: 4). Together the windows cover every test sample.
        detrended (bool): If True, label the values as corrections relative to the south-boundary
            baseline; otherwise as absolute background mole fractions.

    Returns:
        Path: The path the figure was saved to.
    """
    import matplotlib.pyplot as plt  # local import, matching save_training_plots
    bg_true = np.asarray(bg_true).reshape(-1)
    bg_pred = np.asarray(bg_pred).reshape(-1)
    n = len(bg_true)
    idx = np.arange(n)
    edges = np.linspace(0, n, n_windows + 1, dtype=int)

    ylabel = ("background correction \nvs. south baseline (ppb)" if detrended
              else "background mole \nfraction (ppb)")

    fig, ax = plt.subplots(n_windows, 1, figsize=(9, 2.6 * n_windows), squeeze=False, sharey=True)

    for row in range(n_windows):
        a = ax[row, 0]
        lo, hi = edges[row], edges[row + 1]
        if lo == hi:
            a.set_visible(False)
            continue
        a.plot(idx[lo:hi], bg_true[lo:hi], c="k", lw=1.2, marker=".", ms=3, label="truth")
        a.plot(idx[lo:hi], bg_pred[lo:hi], c="tab:red", lw=1.2, marker=".", ms=3, label="prediction")
        a.set_ylabel(ylabel, fontsize=9)
        if row == n_windows - 1:
            a.set_xlabel("test sample index", fontsize=9)
        if row == 0:
            a.legend(fontsize=8)

    fig.suptitle(f"Background head: true vs predicted (denormalised, ppb) — epoch {epoch}", fontsize=11)
    plt.tight_layout()
    save_path = Path(path) / "training_imgs" / f"{model_name}_bg_timeseries_{epoch}.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close()
    return save_path



def export_results_to_netcdf(test_fp_dataset, path, model_name, use_wandb=True):
    """Write model predictions and ground truth to a NetCDF file, and log it to W&B.

    Args:
        test_fp_dataset (xr.Dataset): Dataset of predictions/ground truth with
            "time", "lat", and "lon" coordinates.
        path (str or Path): The base directory path for saving the NetCDF file (saved
            as ``path/sample_predictions_test.nc``).
        model_name (str): The model name, recorded in the dataset attrs and used to
            tag the W&B artifact.
        use_wandb (bool, optional): If True, logs the NetCDF file to W&B as a
            versioned artifact. Defaults to True.

    Raises:
        ValueError: If ``test_fp_dataset`` is not an ``xr.Dataset``.

    Note:
        <FILL IN> — the previous version of this docstring documented a very
        different signature (``test_out``, ``transformed_preds``, ``test_dataset``,
        ``test_data``, ``size``), which no longer matches this function; please
        confirm the description above is accurate.
    """

    if not isinstance(test_fp_dataset, xr.Dataset):
        raise ValueError("test_fp_dataset must be an xarray Dataset object.")
    # write this properly
    if not all(coord in test_fp_dataset.coords for coord in ["time", "lat", "lon"]):
        print("test_fp_dataset must have 'time', 'lat', and 'lon' coordinates.")

    # append attrs
    attrs={'creation_date': str(datetime.now()), "model_name": model_name}
    test_fp_dataset.attrs.update(attrs)

    netcdf_save_path = f"{path}/sample_predictions_test.nc"
    test_fp_dataset.to_netcdf(netcdf_save_path)
    print("NetCDF file saved at path:", netcdf_save_path)

    if use_wandb:
        save_wandb_artifact(model_name, "predictions", "dataset", f"Sample predictions saved during training for model {model_name}", netcdf_save_path)

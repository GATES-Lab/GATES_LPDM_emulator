"""Data of the background-only trainer with a validation year (``train_boundary_split_model.py``).

The samples are read from months of the on-disk month cache (``gates/data/month_cache.py``), which
``prepare_dual_data_cache.py`` builds. The parameter file names the cache directory of each split::

    "cached_months": {
        "train": {"dir": "<cache>/BRAZIL/<key>", "years": ["2013", "2014", "2015"], "every": 3},
        "val":   {"dir": "<cache>/BRAZIL/<key>", "years": ["2016"]},
        "test":  {"dir": "<cache>/BRAZIL/<key>", "years": ["2017"]}
    }

``<cache>/<REGION>/<key>`` holds one loading configuration (``config.json``: window size, met
variables and levels, lags, background settings, data directories). ``every`` keeps every k-th
cached sounding of each month, starting at ``offset``, as the loader's ``freq`` does; ``months``
defaults to all twelve. The three splits must share the loading configuration apart from ``freq``.

A split may be spread over several cache directories that differ only in WHICH soundings of a
month they hold::

    "train": {"dir": "<cache>/BRAZIL/<key of freq 2>", "extra_dirs": ["<cache>/BRAZIL/<key of freq 2, freq_offset 1>"],
              "years": ["2013", "2014", "2015"]}

The same ``years``, ``months``, ``every`` and ``offset`` are read from every directory and the
soundings are merged in time order (:func:`load_split`): the two halves of a ``freq`` 2 build
together are every sounding. A sounding that is in two of the directories is an error.

Why the directories are named instead of derived from the settings (as the dual trainers do): the
cache key hashes the data directories of ``config.yml``, so a cache built by another project
account is only found under that account's paths. Naming the directory reads exactly the months
that were built, and their ``config.json`` is saved with the run.

Not checked here: whether the footprint files changed since a month was cached
(``MonthCache.has`` does this, but needs read access to the archive the cache was built from).

Only months cached with ``detrend`` true are supported: the reference is recovered from them
(``gates/data/boundary_targets.py``), so no CAMS curtain file is read.
"""

import fnmatch
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import xarray as xr

from gates.data.boundary_targets import split_reference
from gates.data.month_cache import MonthCache

from .lean_dual_data import fit_input_scaler_from_store
from .training import build_input_dataset
from .training_background import check_unique_times, format_aux_data

GIB = 2 ** 30
SPLITS = ("train", "val", "test")
_SPEC_KEYS = {"dir", "extra_dirs", "years", "months", "every", "offset"}
_ALL_MONTHS = [f"{m:02d}" for m in range(1, 13)]
# entries of a cache's "load_data" that only decide WHICH soundings of a month are loaded
_SAMPLING_KEYS = ("freq", "freq_offset", "sampling_mode")
# soundings read from a cached month at a time
_READ_CHUNK = 256


@dataclass
class BoundarySplit:
    """One data split, in time order.

    Attributes:
        name (str): "train", "val" or "test".
        spec (dict): Its entry of ``cached_months``.
        config (dict): Loading configuration of its cache directory (``config.json``); that of
            ``dir`` if the split has ``extra_dirs``.
        months (list): ``[[year, month, samples used, samples cached], ...]``, summed over the
            cache directories of the split.
        times (np.ndarray): Sounding times, shape (n,), sorted and unique.
        contributions (np.ndarray): Contribution of each boundary to the background [mol/mol],
            shape (n, 4), in the order of ``gates.data.boundary_targets.BOUNDARIES``.
        reference (np.ndarray): Reference mole fraction [mol/mol], shape (n,).
        aux (np.ndarray or None): Auxiliary CAMS mole fractions [mol/mol], shape (n, n_aux).
        aux_labels (list): Names of the auxiliary values.
        release_lat, release_lon (np.ndarray): Position of each sounding [degrees], shape (n,).
        header (xr.DataArray): Zero-length inputs array with the dims, the lat / lon index
            coordinates and the channel names of ``inputs``.
        grid_fp (xr.Dataset): ``lat_coords`` / ``lon_coords`` of every sounding's window (what
            ``get_grid`` reads).
        inputs (np.ndarray or None): Shape (n, lat * lon, channels), float32, latitude-major.
        scaled (bool): Whether ``inputs`` have been through the input scaler.
        inputs_tensor (torch.Tensor or None): Set when ``inputs`` were allocated in shared memory
            (``load_split(shared=True)``): the tensor whose memory ``inputs`` is a view of.
    """
    name: str
    spec: dict
    config: dict
    months: list
    times: np.ndarray
    contributions: np.ndarray
    reference: np.ndarray
    aux: np.ndarray
    aux_labels: list
    release_lat: np.ndarray
    release_lon: np.ndarray
    header: xr.DataArray
    grid_fp: xr.Dataset
    inputs: np.ndarray = None
    scaled: bool = False
    inputs_tensor: torch.Tensor = None

    def __len__(self):
        return len(self.times)


# ---------------------------------------------------------------
# The parameter file
# ---------------------------------------------------------------

def split_specs(parameters):
    """Validated ``parameters["cached_months"]``: ``{split: spec}`` with the defaults filled in."""
    specs = parameters.get("cached_months", None)
    if not isinstance(specs, dict) or set(specs) != set(SPLITS):
        raise ValueError(f'the parameter file needs a "cached_months" block with exactly the splits {list(SPLITS)}')
    out = {}
    for name in SPLITS:
        spec = dict(specs[name])
        unknown = set(spec) - _SPEC_KEYS
        if unknown or "dir" not in spec or not spec.get("years"):
            raise ValueError(f"cached_months.{name}: needs 'dir' and 'years'; allowed keys {sorted(_SPEC_KEYS)}"
                             + (f", unknown {sorted(unknown)}" if unknown else ""))
        spec["years"] = [str(y) for y in spec["years"]]
        spec["months"] = [str(m).zfill(2) for m in spec.get("months", None) or _ALL_MONTHS]
        spec["every"], spec["offset"] = int(spec.get("every", 1)), int(spec.get("offset", 0))
        if spec["every"] < 1 or not 0 <= spec["offset"] < spec["every"]:
            raise ValueError(f"cached_months.{name}: need every >= 1 and 0 <= offset < every")
        extra = spec.get("extra_dirs", None) or []
        if isinstance(extra, (str, Path)) or not all(isinstance(d, (str, Path)) for d in extra):
            raise ValueError(f"cached_months.{name}.extra_dirs: a list of cache directories, got {extra!r}")
        spec["extra_dirs"] = [str(d) for d in extra]
        directories = [str(spec["dir"])] + spec["extra_dirs"]
        if len({str(Path(d)) for d in directories}) < len(directories):
            raise ValueError(f"cached_months.{name}: a cache directory is named twice in dir / extra_dirs")
        out[name] = spec
    train_years, val_years, test_years = (set(out[s]["years"]) for s in SPLITS)
    for a, b, years in (("train", "val", train_years & val_years), ("train", "test", train_years & test_years),
                        ("val", "test", val_years & test_years)):
        if years:
            raise ValueError(f"cached_months: the {a} and {b} splits share the year(s) {sorted(years)}")
    return out


def drop_rules(parameters):
    """Validated ``parameters["input_channels"]["drop"]``: ``[{"variable": str, "levels": [int] or None}]``.

    ``variable`` is a variable name or a shell-style pattern (``"ctx150_*"`` = every variable whose
    name starts with ``ctx150_``, i.e. one coarse context grid of ``input_domain``)."""
    block = parameters.get("input_channels", None) or {}
    unknown = set(block) - {"drop"}
    if unknown:
        raise ValueError(f"input_channels: unknown keys {sorted(unknown)}; allowed: ['drop']")
    rules = []
    for rule in block.get("drop", None) or []:
        if not isinstance(rule, dict) or "variable" not in rule or set(rule) - {"variable", "levels"}:
            raise ValueError(f"input_channels.drop: each entry is {{'variable': name, 'levels': [..]}}, got {rule!r}")
        levels = rule.get("levels", None)
        rules.append({"variable": str(rule["variable"]), "levels": None if levels is None else [int(v) for v in levels]})
    return rules


def kept_channels(variable_names, rules):
    """Positions of the input channels that ``rules`` do not drop.

    Args:
        variable_names (list[tuple]): ``(variable, level, time_delta)`` of every cached channel.
        rules (list[dict]): From :func:`drop_rules`; a rule without levels drops the variable(s)
            its name or pattern matches.

    Raises:
        ValueError: If a rule matches no channel, or no channel is left.
    """
    keep, used = [], [False] * len(rules)
    for k, name in enumerate(variable_names):
        dropped = False
        for i, rule in enumerate(rules):
            if fnmatch.fnmatchcase(str(name[0]), rule["variable"]) and (rule["levels"] is None or int(name[1]) in rule["levels"]):
                dropped, used[i] = True, True
        if not dropped:
            keep.append(k)
    unused = [rules[i] for i, hit in enumerate(used) if not hit]
    if unused:
        raise ValueError(f"input_channels.drop: no cached channel matches {unused}")
    if not keep:
        raise ValueError("input_channels.drop removes every input channel")
    return keep


# ---------------------------------------------------------------
# Reading cached months
# ---------------------------------------------------------------

def open_split_cache(spec, directory=None):
    """The month cache of a split's directory (``spec["dir"]``, or ``directory``) and its loading
    configuration."""
    directory = Path(spec["dir"] if directory is None else directory)
    config_path = directory / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"{directory} is not a month-cache directory (no config.json); "
                                "it should be <cache>/<REGION>/<key>")
    config = json.loads(config_path.read_text())
    cache = MonthCache(directory.parent.parent, config["region"], config)
    if cache.dir.name != directory.name or str(cache.region) != directory.parent.name:
        raise ValueError(f"{config_path} does not belong to its directory: it describes "
                         f"{cache.region}/{cache.key} (edited config.json, or a moved directory)")
    return cache, config


def open_split_caches(spec):
    """``[(cache, config), ...]`` of every cache directory of a split: ``dir``, then ``extra_dirs``.

    Raises:
        ValueError: If an extra directory was loaded differently from ``dir`` (anything but which
            soundings of a month it holds), or holds the same soundings (same ``freq`` and
            ``freq_offset``).
    """
    caches = [open_split_cache(spec)] + [open_split_cache(spec, d) for d in spec.get("extra_dirs", None) or []]
    first, sampling = comparable_config(caches[0][1]), [sampling_of(config) for _, config in caches]
    for (cache, config), own in zip(caches[1:], sampling[1:]):
        if config.get("region") != caches[0][1].get("region"):
            raise ValueError(f"{cache.dir}: region {config.get('region')}, but {caches[0][0].dir} holds {caches[0][1].get('region')}")
        other = comparable_config(config)
        different = [k for k in first if first[k] != other[k]]
        if different:
            raise ValueError(f"{cache.dir} was loaded differently from {caches[0][0].dir} (entries {different} of "
                             "their config.json): extra_dirs may only differ in which soundings of a month they hold")
    if len(set(sampling)) < len(sampling):
        raise ValueError(f"cache directories of one split hold the same soundings (freq, freq_offset, sampling_mode = "
                         f"{sampling}): {[str(cache.dir) for cache, _ in caches]}")
    return caches


def sampling_of(config):
    """``(freq, freq_offset, sampling_mode)`` of a loading configuration, with the loader's defaults."""
    load = config.get("load_data", {})
    return int(load.get("freq", 1)), int(load.get("freq_offset", 0)), str(load.get("sampling_mode", "regular"))


def comparable_config(config):
    """The part of a loading configuration that the splits must share (everything but which
    soundings of a month are loaded, and the region)."""
    load = {k: v for k, v in config.get("load_data", {}).items() if k not in _SAMPLING_KEYS}
    return {"load_data": load, "variables": config.get("variables"), "background": config.get("background"),
            "far_field": config.get("far_field"), "datapath_args": config.get("datapath_args"),
            "data_paths": config.get("data_paths")}


def check_same_loading(configs):
    """Raise if the loading configurations of the splits differ (``{split: config}``)."""
    names = list(configs)
    first = comparable_config(configs[names[0]])
    for name in names[1:]:
        other = comparable_config(configs[name])
        different = [k for k in first if first[k] != other[k]]
        if different:
            raise ValueError(f"the cached months of '{names[0]}' and '{name}' were loaded differently "
                             f"(entries {different} of their config.json): the splits would not be comparable")


def new_shared_array(shape):
    """A float32 array in shared memory: ``(tensor, array)``, the array a view of the tensor.

    For the training inputs of a multi-GPU run, which the worker processes map: filling shared
    memory directly needs the memory of the inputs once, where sharing a filled array afterwards
    (``tensor.share_memory_()``) holds two copies while it copies.
    """
    numel = int(np.prod(shape))
    empty = torch.empty(0, dtype=torch.float32)
    tensor = empty.new(empty._typed_storage()._new_shared(numel)).resize_(*[int(v) for v in shape])
    return tensor, tensor.numpy()


def load_split(name, spec, background_params, rules=(), read_inputs=True, threads=8, verbose=True, shared=False):
    """Read one split from its cached months.

    Args:
        name (str): "train", "val" or "test".
        spec (dict): Its entry of :func:`split_specs`.
        background_params (dict): Resolved ``background_setup`` (``use_auxiliary_bc``,
            ``auxilary_bc_levels``).
        rules (list[dict]): Input channels to drop (:func:`drop_rules`).
        read_inputs (bool): False reads the small data only (times, backgrounds, positions).
        threads (int): Months read at once.
        shared (bool): Allocate the inputs in shared memory (:func:`new_shared_array`).

    Returns:
        BoundarySplit: With the raw (unscaled) inputs, in time order. With ``extra_dirs`` the
        soundings of the directories are interleaved by their times.
    """
    start = time.perf_counter()
    caches = open_split_caches(spec)
    cache, config = caches[0]
    cached_bg = config.get("background", {})
    if not cached_bg.get("detrend", False):
        raise NotImplementedError(f"{cache.dir} was cached with detrend=false: this trainer recovers the "
                                  "reference from months cached with detrend=true")
    use_aux = bool(background_params["use_auxiliary_bc"])
    if use_aux and (not cached_bg.get("use_aux_bc", False)
                    or list(cached_bg.get("aux_indeces") or []) != list(background_params["auxilary_bc_levels"])):
        raise ValueError(f"{cache.dir} holds the auxiliary CAMS levels {cached_bg.get('aux_indeces')}, "
                         f"the parameter file asks for {background_params['auxilary_bc_levels']}")
    months = [(year, month) for year in spec["years"] for month in spec["months"]]
    for part_cache, _ in caches:
        missing = [f"{y}-{m}" for y, m in months if part_cache.read_meta(y, m) is None]
        if missing:
            raise FileNotFoundError(f"cached_months.{name}: {len(missing)} month(s) are not in {part_cache.dir}: {missing}. "
                                    "Build them with prepare_dual_data_cache.py or leave them out with 'months'.")
    rows = slice(spec["offset"], None, spec["every"])
    # one part = one month of one cache directory; month after month, so that the parts are
    # close to time order before the soundings of the directories are interleaved
    parts = [(part_cache, year, month) for year, month in months for part_cache, _ in caches]

    def read_small(part):
        cache, year, month = part
        small = cache.read_small(year, month)
        times = np.asarray(small["fp_time"])
        background, fp = small["background"], small["fp_xr"]
        if not (np.array_equal(background.time.values, times) and np.array_equal(fp.time.values, times)):
            raise ValueError(f"{cache.region} {year}-{month}: the backgrounds or footprints are not on the input times")
        try:
            contributions, reference = split_reference(background)
        except ValueError as e:
            raise ValueError(f"{cache.region} {year}-{month}: {e}") from e
        aux, labels = None, []
        if use_aux:
            aux_da = format_aux_data(small["aux_data"], time_coord=background.time).transpose("time", "aux")
            aux, labels = np.asarray(aux_da.values, dtype=np.float64)[rows], [str(v) for v in aux_da.aux.values]
            if not np.isfinite(aux).all():
                raise ValueError(f"{cache.region} {year}-{month}: no CAMS curtain within 32 days of some soundings")
        grid_fp = fp.drop_vars(list(fp.data_vars)).isel(time=rows)
        return {"times": times[rows], "n_cached": len(times), "contributions": contributions[rows],
                "reference": reference[rows], "aux": aux, "aux_labels": labels,
                "release_lat": np.asarray(fp["release_lat"].values, dtype=np.float64)[rows],
                "release_lon": np.asarray(fp["release_lon"].values, dtype=np.float64)[rows],
                "grid_fp": grid_fp, "header": small["inputs_header"]}

    with ThreadPoolExecutor(max(1, threads)) as pool:
        small = list(pool.map(read_small, parts))

    header = small[0]["header"]
    all_names = [tuple(v) for v in header.variable_name.values]
    for (part_cache, year, month), part in zip(parts, small):
        if [tuple(v) for v in part["header"].variable_name.values] != all_names or part["header"].shape[1:3] != header.shape[1:3]:
            raise ValueError(f"{part_cache.dir.name} {cache.region} {year}-{month}: input channels or window differ "
                             "from the first month")
    keep = kept_channels(all_names, list(rules))
    if len(keep) < len(all_names):
        header = header.isel(variable_name=keep)
    n_lat, n_lon, n_var = header.sizes["lat"], header.sizes["lon"], len(keep)

    counts = [len(part["times"]) for part in small]
    stops = np.cumsum(counts)
    starts = stops - counts
    times = np.concatenate([part["times"] for part in small])
    # several directories: ``order`` puts the soundings as read (part after part) into time order,
    # ``position`` is the row of each of them in the merged split
    order, position = None, None
    if len(caches) > 1:
        order = np.argsort(times, kind="stable")
        position = np.empty(len(order), dtype=np.int64)
        position[order] = np.arange(len(order))
        times = times[order]
    try:
        check_unique_times(times, [cache.region])
    except ValueError as e:
        if len(caches) > 1:
            raise ValueError(f"cached_months.{name}: {e} The directories of the split overlap: "
                             f"{[str(c.dir) for c, _ in caches]}") from e
        raise

    def in_time_order(key):
        values = np.concatenate([part[key] for part in small])
        return values if order is None else values[order]

    inputs, inputs_tensor = None, None
    if read_inputs:
        shape = (int(stops[-1]), n_lat * n_lon, n_var)
        if shared:
            inputs_tensor, inputs = new_shared_array(shape)
        else:
            inputs = np.empty(shape, dtype=np.float32)

        def fill(i):
            part_cache, year, month = parts[i]
            array = part_cache.read_inputs_array(year, month, mmap_mode="r")
            if array.dtype != np.float32 or array.shape != (small[i]["n_cached"], n_lat, n_lon, len(all_names)):
                raise ValueError(f"{part_cache.dir.name} {cache.region} {year}-{month}: inputs are {array.dtype} {array.shape}")
            selected = array[rows]          # still a view of the memory map: nothing is read yet
            # a few hundred soundings at a time: reading a whole month of every sounding and then
            # selecting its channels would hold two extra copies of the month per thread
            for a in range(0, counts[i], _READ_CHUNK):
                block = np.asarray(selected[a:a + _READ_CHUNK])
                if len(keep) < len(all_names):
                    block = block[..., keep]
                read = slice(starts[i] + a, starts[i] + a + len(block))
                inputs[read if position is None else position[read]] = block.reshape(len(block), n_lat * n_lon, n_var)

        with ThreadPoolExecutor(max(1, threads)) as pool:
            for _ in pool.map(fill, range(len(parts))):   # iterating re-raises a worker's exception
                pass

    grid_fp = xr.concat([part["grid_fp"] for part in small], dim="time")
    n_dirs = len(caches)   # the parts of a month are consecutive: one per directory
    split = BoundarySplit(
        name=name, spec=spec, config=config,
        months=[[y, m, int(sum(counts[k * n_dirs:(k + 1) * n_dirs])),
                 int(sum(part["n_cached"] for part in small[k * n_dirs:(k + 1) * n_dirs]))] for k, (y, m) in enumerate(months)],
        times=times,
        contributions=in_time_order("contributions"),
        reference=in_time_order("reference"),
        aux=in_time_order("aux") if use_aux else None,
        aux_labels=small[0]["aux_labels"],
        release_lat=in_time_order("release_lat"),
        release_lon=in_time_order("release_lon"),
        header=header,
        grid_fp=grid_fp if order is None else grid_fp.isel(time=order),
        inputs=inputs, inputs_tensor=inputs_tensor,
    )
    if verbose:
        size = "" if inputs is None else f", inputs {inputs.shape} = {inputs.nbytes / GIB:.1f} GiB"
        directories = "" if n_dirs == 1 else f" in {n_dirs} cache directories"
        print(f"{name}: {len(split)} soundings from {len(months)} cached months of {cache.region}{directories} "
              f"({spec['years'][0]}-{spec['years'][-1]}, every {spec['every']}){size}, "
              f"read in {time.perf_counter() - start:.0f} s")
    return split


# ---------------------------------------------------------------
# Input scaling (the scaler and the fitting code of the other trainers)
# ---------------------------------------------------------------

def fit_input_scaler(parameters, split, threads=8, fit_buffer_gib=48.0):
    """Fit the input scaler of ``parameters["input_scaler"]`` on the raw inputs of ``split``.

    Same random subsample (``fit_on_subsample``, seeded by ``parameters["seed"]``) and same
    fitting code as the other trainers (``fit_input_scaler_from_store``).

    Returns:
        scaler: The fitted scaler (``DefaultInputsScaler``).
        n_fit (int): Number of soundings it was fitted on.
    """
    if split.inputs is None or split.scaled:
        raise ValueError("the scaler is fitted on raw (unscaled) inputs")
    stand_in = xr.DataArray(np.zeros(len(split), dtype=np.float32), dims=("fp_time",), coords={"fp_time": split.times})
    input_dataset = build_input_dataset(parameters, stand_in)
    n_fit = fit_input_scaler_from_store(input_dataset, split.inputs, split.header, split.times,
                                        np.arange(len(split), dtype=np.int64),
                                        fit_buffer_gib=fit_buffer_gib, threads=threads)
    return input_dataset.scaler, n_fit


def scale_inputs(scaler, split, threads=8):
    """Scale the inputs of ``split`` in place with a fitted scaler, and check the result is finite.

    Every channel goes through the ``transform`` of its own fitted scaler (``scaler.scalers``),
    which is what ``DefaultInputsScaler.transform`` does channel by channel, so the values are the
    same (``tests/test_boundary_split.py``). It is done on the arrays instead of through
    ``DefaultInputsScaler.transform`` because that selects the channels by name on a pandas index
    shared between the threads, which failed on a full test year ("'variable' must have either an
    index or no index in all datasets"; the race described in ``populate_index_engine``).
    """
    if split.inputs is None or split.scaled:
        raise ValueError(f"the inputs of '{split.name}' are missing or already scaled")
    start = time.perf_counter()
    names = [tuple(v) for v in split.header.variable_name.values]
    missing = [name for name in names if name not in scaler.scalers]
    if missing:
        raise ValueError(f"the input scaler was not fitted on the channel(s) {missing[:5]} of '{split.name}'")

    def scale(k):
        values = np.asarray(scaler.scalers[names[k]].transform(split.inputs[:, :, k]), dtype=np.float32)
        bad = int((~np.isfinite(values)).sum())
        split.inputs[:, :, k] = values
        return bad

    with ThreadPoolExecutor(max(1, threads)) as pool:
        bad = sum(pool.map(scale, range(len(names))))
    if bad:
        raise ValueError(f"{bad} scaled input values of '{split.name}' are NaN or infinite")
    split.scaled = True
    print(f"{split.name}: inputs scaled in {time.perf_counter() - start:.0f} s")

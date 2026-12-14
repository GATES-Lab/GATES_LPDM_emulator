"""Month cache and training tensors of the fixed-grid dual model (``gates/data/fixed_grid.py``).

The cache stores, per region, grid (``fixed_grid.bin``) and loading configuration, one directory
per month (``<data_cache_dir>/fixed_grid/<REGION>/<key>/<YYYY>-<MM>/``):

    slots.npy      the meteorology of the whole grid at the month's distinct rounded times
                   (n_slots, n_lat, n_lon, C) float32 - the loader's variables / levels / wind
                   derivation / time rounding, on the bins (gates.data.fixed_grid.build_slots)
    fp.npy         the footprints on the grid, bin MEANS of the cells (n_samples, n_lat, n_lon) float32
    small.pickle   sample times, slot index per sample and time delta, release cell / bin / node,
                   the background and auxiliary CAMS Datasets (exactly as the window month cache
                   computes them), the binned topography, the grid description
    meta.json      sample / slot counts, footprint file stats, code fingerprint; written LAST

The samples of a month are the loader's (``LoadSquareSatelliteDataWithBCs``: the same frequency
subsampling, duplicate handling and bad-file workarounds as the window pipeline), minus the
samples whose rounded times fall outside the met archive (the window loader drops those too).

:func:`load_fixed_grid_bundle` assembles a training / test set from the cached months: ONE slot
table in shared memory (the months' slots merged by time; a slot shared by two months is stored
once), per-sample arrays, backgrounds and auxiliary data. :func:`prepare_fixed_grid_training`
scales the slots in place (``FixedGridScaler``), transforms the footprints (the usual
``fp_scaler``) and lays the per-sample tensors out in batch order (the same shuffle as the
window pipelines, ``lean_dual_data.batch_order``); the model inputs are assembled per batch on
the GPU (``FixedGridAssembler``).
"""

import copy
import datetime
import gc
import hashlib
import json
import os
import pickle
import shutil
import socket
import time
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
import xarray as xr

import gates
from gates.data.fixed_grid import (GRID_VARIABLES, FixedGridScaler, FixedGridShared, GridSpec, build_slots,
                                   feature_names, fixed_grid_settings, slot_times_for)
from gates.data.input_domain import RELEASE_VARIABLES
from gates.data.load_background_data import calculate_bg, load_cams_data
from gates.data.month_cache import config_key, footprint_file_stats, loading_config, source_fingerprint

from .lean_dual_data import batch_order, data_cache_settings, datapath_args_for, new_shared_tensor
from .training import make_cluster, setup_fp_dataset
from .training_background import (LoadSquareSatelliteDataWithBCs, MonthLoadError, calculate_detrending_factor,
                                  check_unique_times, get_auxiliary_bc_data, lag_margin_hours, month_key_for,
                                  resolve_month_loading)

GIB = 2 ** 30
CACHE_FORMAT_VERSION = 1
CACHE_SUBDIR = "fixed_grid"
STATIC_NAMES = ("topog",) + GRID_VARIABLES


# ---------------------------------------------------------------
# The cache
# ---------------------------------------------------------------

class FixedGridCache:
    """Months of one region, grid and loading configuration (see the module docstring)."""

    def __init__(self, cache_dir, region, config):
        self.region = region
        self.config = config
        self.key = config_key(config)
        self.dir = Path(cache_dir) / CACHE_SUBDIR / str(region) / self.key

    def month_dir(self, year, month):
        return self.dir / f"{year}-{str(month).zfill(2)}"

    def _ensure_dir(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        cfg_path = self.dir / "config.json"
        if cfg_path.exists():
            if json.loads(cfg_path.read_text()) != self.config:
                raise RuntimeError(f"fixed-grid cache {self.dir} holds another configuration with the same key")
            return
        tmp = cfg_path.with_name(f"config.json.tmp-{socket.gethostname()}-{os.getpid()}")
        tmp.write_text(json.dumps(self.config, indent=1, sort_keys=True))
        os.replace(tmp, cfg_path)

    def read_meta(self, year, month):
        path = self.month_dir(year, month) / "meta.json"
        return json.loads(path.read_text()) if path.exists() else None

    def has(self, year, month, verbose=True):
        meta = self.read_meta(year, month)
        if meta is None:
            return False
        tag = f"{self.region} {year}-{str(month).zfill(2)}"
        if meta.get("cache_format_version") != CACHE_FORMAT_VERSION:
            print(f"FLAG: fixed-grid cache {tag}: format version {meta.get('cache_format_version')} -> rebuilding")
            return False
        if footprint_file_stats(meta["fp_pattern"]) != meta["fp_files"]:
            print(f"FLAG: fixed-grid cache {tag}: the footprint files changed since it was built -> rebuilding")
            return False
        return True

    def read_small(self, year, month):
        with open(self.month_dir(year, month) / "small.pickle", "rb") as f:
            return pickle.load(f)

    def read_slots(self, year, month, mmap_mode="r"):
        return np.load(self.month_dir(year, month) / "slots.npy", mmap_mode=mmap_mode)

    def read_fp(self, year, month, mmap_mode="r"):
        return np.load(self.month_dir(year, month) / "fp.npy", mmap_mode=mmap_mode)

    def write(self, year, month, built, load_minutes=None):
        """Store a month built by :func:`build_month` (atomic: written under a temporary name, renamed)."""
        start = time.perf_counter()
        self._ensure_dir()
        final = self.month_dir(year, month)
        tmp = final.with_name(f"{final.name}.tmp-{socket.gethostname()}-{os.getpid()}")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        np.save(tmp / "slots.npy", np.ascontiguousarray(built["slots"], dtype=np.float32))
        np.save(tmp / "fp.npy", np.ascontiguousarray(built["fp"], dtype=np.float32))
        small = {k: built[k] for k in ("fp_time", "slot_times", "slot_index", "met_names", "time_deltas", "release",
                                       "background", "aux_data", "topog", "grid", "n_dropped", "dropped_times")}
        with open(tmp / "small.pickle", "wb") as f:
            pickle.dump(small, f, protocol=4)
        meta = {
            "cache_format_version": CACHE_FORMAT_VERSION,
            "region": self.region, "year": str(year), "month": str(month).zfill(2), "domain": built["info"]["domain"],
            "n_samples": int(len(built["fp_time"])), "n_slots": int(len(built["slot_times"])),
            "n_dropped": int(built["n_dropped"]),
            "slots_shape": [int(v) for v in built["slots"].shape], "fp_shape": [int(v) for v in built["fp"].shape],
            "slots_nan_count": int(np.isnan(built["slots"]).sum()), "fp_nan_count": int(np.isnan(built["fp"]).sum()),
            "grid": built["grid"],
            "time_first": str(built["fp_time"][0]) if len(built["fp_time"]) else None,
            "time_last": str(built["fp_time"][-1]) if len(built["fp_time"]) else None,
            "fp_pattern": str(built["info"]["fp_pattern"]), "fp_files": footprint_file_stats(built["info"]["fp_pattern"]),
            "source_fingerprint": source_fingerprint(),
            "versions": {"numpy": np.__version__, "xarray": xr.__version__, "pandas": pd.__version__},
            "load_minutes": load_minutes, "created": datetime.datetime.now().isoformat(timespec="seconds"),
            "created_by_job": os.environ.get("SLURM_JOB_ID"),
        }
        (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
        if final.exists():
            old = final.with_name(f"{final.name}.old-{socket.gethostname()}-{os.getpid()}")
            os.rename(final, old)
            os.rename(tmp, final)
            shutil.rmtree(old, ignore_errors=True)
        else:
            os.rename(tmp, final)
        print(f"fixed-grid cache: wrote {self.region} {year}-{str(month).zfill(2)} ({meta['n_samples']} samples, "
              f"{meta['n_slots']} slots, {built['slots'].nbytes / GIB:.2f} GiB, {time.perf_counter() - start:.0f} s) -> {final}")
        return meta


# ---------------------------------------------------------------
# Building a month
# ---------------------------------------------------------------

def _domain_topography(data, spec):
    """The loader's topography on the domain cells (``data.topog``, interpolated by the loader; the raw
    file when the loader did not build it), binned."""
    topo = getattr(data, "topog", None)
    if isinstance(topo, xr.Dataset) and "topog" in topo and "time" not in topo.dims:
        da = topo["topog"]
    else:
        da = data.topog_file["surface_altitude"]
    for dim in ("lat", "lon"):
        if not da.indexes[dim].is_monotonic_increasing:
            da = da.sortby(dim)
    cells = da.sel(lat=spec.cell_lats, lon=spec.cell_lons, method="nearest").transpose("lat", "lon").values
    return spec.bin_field(np.asarray(cells, dtype=np.float64))


def build_month(region, year, month, base_params, input_variables, datapath_args, background_params, bins,
                verbose=True):
    """Build one month of the fixed-grid data from the archive (no cache access).

    The arguments are those of ``load_GATES_month_with_bg`` plus ``bins`` (cells per bin, lat / lon).
    Returns the dict :meth:`FixedGridCache.write` stores. Raises ``MonthLoadError`` when the loader
    cannot be built for the month (a missing footprint file).
    """
    month_params = {**base_params, "region": region, "year": year, "month": month}
    margin = lag_margin_hours(input_variables)
    if margin:
        month_params["met_args"] = {**(month_params.get("met_args", None) or {}), "lag_margin_hours": margin}
    try:
        data = LoadSquareSatelliteDataWithBCs(**month_params, **datapath_args, verbose=verbose)
    except Exception as e:
        raise MonthLoadError(str(e)) from e

    fp_full = data.fp_data_full
    spec = GridSpec(fp_full.lat.values, fp_full.lon.values, *bins)
    if verbose:
        print(spec.describe())
    times = np.asarray(fp_full.time.values, dtype="datetime64[ns]")
    deltas = sorted({0} | {int(d) for d in (input_variables.get("time_deltas", None) or [])})
    slot_times, slot_index = slot_times_for(times, deltas, input_variables.get("interp_to", None))
    slots, met_names, missing = build_slots(
        data.met_file, spec, slot_times, list(input_variables["met_variables"]), list(input_variables["met_levels"]),
        add_wind_direction=bool(input_variables.get("add_wind_direction", False)), verbose=verbose)
    bad = missing[slot_index].any(axis=1)
    dropped_times = times[bad]
    if bad.any():
        print(f"FLAG: fixed grid {region} {year}-{month}: {int(bad.sum())} sample(s) have no meteorology for some time "
              f"delta and are dropped (first {dropped_times[0]})")
        keep = ~bad
        times, slot_index = times[keep], slot_index[keep]
        used = np.unique(slot_index)
        remap = np.full(len(slot_times), -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        slots, slot_times, slot_index = slots[used], slot_times[used], remap[slot_index]
    if not np.isfinite(slots).all():
        raise ValueError(f"fixed grid {region} {year}-{month}: the slot table holds non-finite values")

    fp = spec.bin_field(fp_full["fp"].sel(time=times).transpose("time", "lat", "lon").values)
    rel = fp_full[["release_lat", "release_lon"]].sel(time=times)
    i_cell, j_cell, i_bin, j_bin, node = spec.release_nodes(rel.release_lat.values, rel.release_lon.values)
    release = {"lat": rel.release_lat.values.astype(np.float32), "lon": rel.release_lon.values.astype(np.float32),
               "i_cell": i_cell.astype(np.int32), "j_cell": j_cell.astype(np.int32),
               "i_bin": i_bin.astype(np.int32), "j_bin": j_bin.astype(np.int32), "node": node.astype(np.int64)}

    # the background and the auxiliary CAMS data, exactly as load_GATES_month_with_bg computes them
    monthly_boundary = load_cams_data(data.domain, species="ch4", year=year, month=month)
    monthly_boundary.load()
    background = calculate_bg(fp_full.sel(time=times), monthly_boundary)
    if background_params["detrend"]:
        det_factor = calculate_detrending_factor(monthly_boundary)
        det_factor = det_factor.reindex(time=background.time, method="ffill", tolerance=pd.Timedelta("32D"))
        background = background - det_factor
    background = background.load()
    aux_data = None
    if background_params["use_auxiliary_bc"]:
        aux_data = get_auxiliary_bc_data(monthly_boundary, height_indeces=background_params["auxilary_bc_levels"],
                                         verbose=verbose).load()
    topog = _domain_topography(data, spec)
    grid = {**spec.to_dict(), "lat": spec.lat.tolist(), "lon": spec.lon.tolist(),
            "lat_edges": spec.lat_edges.tolist(), "lon_edges": spec.lon_edges.tolist()}
    if verbose:
        print(f"fixed grid {region} {year}-{month}: {len(times)} samples, {len(slot_times)} slots, {len(met_names)} met "
              f"channels, releases in {len(np.unique(node))} distinct nodes; footprint mass per sample "
              f"{float((fp * spec.cells_per_bin[None]).sum(axis=(1, 2)).mean()):.3e} (mean over the month)")
    return {"fp_time": times, "slot_times": slot_times, "slot_index": slot_index, "slots": slots, "met_names": met_names,
            "time_deltas": deltas, "fp": fp, "release": release, "background": background, "aux_data": aux_data,
            "topog": topog.astype(np.float32), "grid": grid, "n_dropped": int(bad.sum()), "dropped_times": dropped_times,
            "info": {"domain": data.domain, "fp_pattern": str(data.fp_datadir)}}


# ---------------------------------------------------------------
# The months of a data split
# ---------------------------------------------------------------

class MonthEntry(NamedTuple):
    cache: FixedGridCache
    region: str
    year: str
    month: str
    n_samples: int


def list_fixed_grid_months(data_parameters, input_variables, datapath_args, background_params, cache_dir, bins):
    resolved = resolve_month_loading(copy.deepcopy(data_parameters), input_variables, datapath_args)
    regions, years, months, base_params, input_vars, far_field_cfg, dp_args = resolved
    if far_field_cfg:
        raise ValueError("fixed_grid cannot be combined with variables.far_field")
    data_paths = getattr(gates.config.get_config(), "data_paths", None)
    out = []
    for region in regions:
        config = loading_config(region, base_params, input_vars, None, dp_args, background_params["detrend"],
                                background_params["use_auxiliary_bc"], background_params["auxilary_bc_levels"],
                                data_paths=data_paths)
        config = {**config, "fixed_grid": {"bin": [int(b) for b in bins], "cache_format_version": CACHE_FORMAT_VERSION}}
        cache = FixedGridCache(cache_dir, region, config)
        out.extend((cache, region, str(year), str(month).zfill(2)) for year in years for month in months)
    return out, resolved


def ensure_fixed_grid_months(data_parameters, input_variables, datapath_args, background_params, cache_dir, bins,
                             rebuild=False, verbose=True, shard=None, loading_times_out=None, cluster=None):
    """Make sure every month of a data split is cached, building the missing ones (``shard`` = (i, n):
    only the months at position i modulo n). Returns ``(entries, failed)``."""
    months, resolved = list_fixed_grid_months(data_parameters, input_variables, datapath_args, background_params,
                                              cache_dir, bins)
    regions, _, _, base_params, input_vars, _, dp_args = resolved
    entries, failed = [], []
    for position, (cache, region, year, month) in enumerate(months):
        key = month_key_for(region, year, month, regions)
        mine = shard is None or position % shard[1] == shard[0]
        if (rebuild and mine) or not cache.has(year, month, verbose=verbose):
            if not mine:
                continue
            if cluster is not None and "cluster" not in cluster:
                cluster["client"], cluster["cluster"] = make_cluster()
            start = time.perf_counter()
            if verbose:
                print(f"fixed-grid cache: building {region} {year}-{month} from the archive")
            try:
                built = build_month(region, year, month, base_params, input_vars, dp_args, background_params, bins,
                                    verbose=verbose)
            except MonthLoadError as e:
                print(f"Error loading data for {year}-{month}: {e}")
                print(f"FLAG: {key} could not be loaded and is SKIPPED (not part of the data set)")
                failed.append(key)
                continue
            minutes = (time.perf_counter() - start) / 60
            cache.write(year, month, built, load_minutes=minutes)
            if loading_times_out is not None:
                loading_times_out[key] = minutes
            del built
            gc.collect()
        entries.append(MonthEntry(cache, region, year, month, cache.read_meta(year, month)["n_samples"]))
    return entries, failed


# ---------------------------------------------------------------
# A data split assembled from the cache
# ---------------------------------------------------------------

class FixedGridSplit:
    """The per-sample arrays of a training or test set, sorted by time."""

    def __init__(self, times, slot_index, release_node, release_latlon, fp, background, aux_data):
        self.times = times                  # (n,) datetime64
        self.slot_index = slot_index        # (n, D) int64 into the bundle's slot table
        self.release_node = release_node    # (n,) int64
        self.release_latlon = release_latlon  # (n, 2) float32
        self.fp = fp                        # (n, n_lat, n_lon) float32 (numpy, possibly shared memory)
        self.background = background        # xr.Dataset (north, south, east, west, summed) on time
        self.aux_data = aux_data            # xr.Dataset or None

    def __len__(self):
        return len(self.times)


class FixedGridBundle:
    """The fixed-grid data of a run (see the module docstring); ``slots`` is RAW until
    :func:`prepare_fixed_grid_training` scales it (``scaled_params`` then holds the scaler's params)."""

    def __init__(self, spec, slot_times, slots, met_names, time_deltas, static_raw, train, test, entries, summary):
        self.spec = spec
        self.slot_times = slot_times
        self.slots = slots
        self.met_names = met_names
        self.time_deltas = time_deltas
        self.static_raw = static_raw          # (nodes, S) float32: topog, grid_x, grid_y
        self.static_names = list(STATIC_NAMES)
        self.train = train
        self.test = test
        self.entries = entries                # {"train": [MonthEntry], "test": [MonthEntry]}
        self.summary = summary
        self.scaled_params = None
        self._prepared = None

    def reload_slots(self):
        """Re-read the RAW slot table from the cache (after it was scaled for another scaler configuration)."""
        slots, _ = _merged_slots(self.entries["train"] + self.entries["test"], self.slot_times, self.slots)
        self.slots = slots
        self.scaled_params = None


def _read_small_all(entries):
    return [e.cache.read_small(e.year, e.month) for e in entries]


def _merged_slots(entries, slot_times=None, into=None):
    """One slot table of all the months' slots, merged by time (a slot stored by two months is kept
    once; the values are identical by construction). Returns ``(slots (n_slots, nodes, C) shared
    tensor, slot_times)``; with ``slot_times`` / ``into`` given the table is refilled in place."""
    smalls = _read_small_all(entries)
    if slot_times is None:
        slot_times = np.unique(np.concatenate([s["slot_times"] for s in smalls]))
    shape = None
    for e in entries:
        meta = e.cache.read_meta(e.year, e.month)
        shape = tuple(meta["slots_shape"][1:]) if shape is None else shape
        if tuple(meta["slots_shape"][1:]) != shape:
            raise ValueError(f"{e.region} {e.year}-{e.month}: slot shape {meta['slots_shape']} differs from {shape}")
    n_nodes, n_ch = shape[0] * shape[1], shape[2]
    slots = into if into is not None else new_shared_tensor((len(slot_times), n_nodes, n_ch), torch.float32)
    store = slots.numpy()
    filled = np.zeros(len(slot_times), dtype=bool)
    for e, s in zip(entries, smalls):
        pos = np.searchsorted(slot_times, s["slot_times"])
        new = ~filled[pos]
        if new.any():
            arr = e.cache.read_slots(e.year, e.month)
            store[pos[new]] = np.asarray(arr[np.flatnonzero(new)]).reshape(-1, n_nodes, n_ch)
            filled[pos[new]] = True
    if not filled.all():
        raise RuntimeError("fixed grid: some slots were not filled")
    return slots, slot_times


def _split_from_months(entries, smalls, slot_times, spec, shared_fp=False):
    """The per-sample arrays of a split, time-sorted (as ``concat_months`` sorts the window pipeline)."""
    times = np.concatenate([s["fp_time"] for s in smalls])
    order = np.argsort(times, kind="stable")
    times = times[order]
    slot_index = np.concatenate([np.searchsorted(slot_times, s["slot_times"])[s["slot_index"]] for s in smalls])[order]
    release_node = np.concatenate([s["release"]["node"] for s in smalls])[order].astype(np.int64)
    release_latlon = np.stack([np.concatenate([s["release"]["lat"] for s in smalls]),
                               np.concatenate([s["release"]["lon"] for s in smalls])], axis=1)[order].astype(np.float32)
    n = len(times)
    if shared_fp:
        fp_t = new_shared_tensor((n, spec.n_lat, spec.n_lon), torch.float32)
        fp = fp_t.numpy()
    else:
        fp = np.empty((n, spec.n_lat, spec.n_lon), dtype=np.float32)
    inverse = np.empty(n, dtype=np.int64)
    inverse[order] = np.arange(n)          # original position -> sorted position
    start = 0
    for e, s in zip(entries, smalls):
        arr = e.cache.read_fp(e.year, e.month)
        k = len(s["fp_time"])
        fp[inverse[start:start + k]] = np.asarray(arr)
        start += k
    background = xr.concat([s["background"] for s in smalls], dim="time").sortby("time")
    seen, aux_parts = set(), []
    for e, s in zip(entries, smalls):
        if (e.year, e.month) not in seen and s["aux_data"] is not None:
            seen.add((e.year, e.month))
            aux_parts.append(s["aux_data"])
    aux_data = xr.concat(aux_parts, dim="time").sortby("time") if aux_parts else None
    if not np.array_equal(background.time.values, times):
        raise ValueError("fixed grid: the backgrounds do not have the times of the samples")
    return FixedGridSplit(times, slot_index, release_node, release_latlon, fp, background, aux_data)


def load_fixed_grid_bundle(parameters, verbose=True):
    """Load (building the missing months) the fixed-grid data of a parameter file.

    Returns ``(FixedGridBundle, summary dict)``. Needs ``"fixed_grid": {"enabled": true, ...}`` and
    ``"data_cache": {"enabled": true}`` (the cache directory); ``train_load_data.extra_sources`` is not
    supported.
    """
    from train_dual_model import resolve_background_params   # (lives with the dual trainer)
    settings = fixed_grid_settings(parameters)
    if settings is None:
        raise ValueError("load_fixed_grid_bundle needs \"fixed_grid\": {\"enabled\": true}")
    parameters.setdefault("data_cache", {})["enabled"] = True
    cache_settings = data_cache_settings(parameters)
    if parameters["train_load_data"].get("extra_sources"):
        raise NotImplementedError("fixed_grid: train_load_data.extra_sources is not supported")
    background_params = resolve_background_params(parameters)
    from .training_dataclasses import PathContext
    datapath_args = PathContext(model_save_dir=".", model_name="_dataload", model_path=Path(".")).resolve_datapath_args(parameters)
    train_params = copy.deepcopy(parameters["train_load_data"])
    test_params = copy.deepcopy(parameters["train_load_data"])
    test_params.update(parameters["test_load_data"])
    train_params, train_args = datapath_args_for(train_params, datapath_args)
    test_params, test_args = datapath_args_for(test_params, datapath_args)
    bins = settings["bin"]
    print(f"fixed-grid cache: {cache_settings['dir']}/{CACHE_SUBDIR} (bins {bins}, rebuild={cache_settings['rebuild']})")

    cluster, mins = {}, {"train": {}, "test": {}}
    start = time.perf_counter()
    train_entries, train_failed = ensure_fixed_grid_months(
        train_params, parameters["variables"], train_args, background_params, cache_settings["dir"], bins,
        rebuild=cache_settings["rebuild"], verbose=verbose, loading_times_out=mins["train"], cluster=cluster)
    test_entries, test_failed = ensure_fixed_grid_months(
        test_params, parameters["variables"], test_args, background_params, cache_settings["dir"], bins,
        rebuild=cache_settings["rebuild"], verbose=verbose, loading_times_out=mins["test"], cluster=cluster)
    load_mins = (time.perf_counter() - start) / 60
    if cluster.get("cluster") is not None:
        cluster["cluster"].close()
        cluster["client"].close()
    for name, failed in (("training", train_failed), ("test", test_failed)):
        if failed:
            print(f"FLAG: {len(failed)} {name} month(s) could not be loaded and are missing: {failed}")
    if not train_entries or not test_entries:
        raise RuntimeError("fixed grid: no training or no test month could be loaded")

    start = time.perf_counter()
    first = train_entries[0].cache.read_small(train_entries[0].year, train_entries[0].month)
    g = first["grid"]
    spec = GridSpec(np.linspace(g["domain_lat"][0], g["domain_lat"][1], g["domain_cells"][0]),
                    np.linspace(g["domain_lon"][0], g["domain_lon"][1], g["domain_cells"][1]), *g["bin"])
    # the exact centres come from the cache (the cell coordinates above are only used for the bins)
    spec.lat, spec.lon = np.asarray(g["lat"]), np.asarray(g["lon"])
    spec.lat_edges, spec.lon_edges = np.asarray(g["lat_edges"]), np.asarray(g["lon_edges"])
    for e in train_entries + test_entries:
        s = e.cache.read_small(e.year, e.month) if e is not train_entries[0] else first
        if s["grid"]["n_lat"] != spec.n_lat or s["grid"]["n_lon"] != spec.n_lon or s["met_names"] != first["met_names"] \
                or s["time_deltas"] != first["time_deltas"]:
            raise ValueError(f"{e.region} {e.year}-{e.month}: grid / channels differ from the first month")
    all_entries = train_entries + test_entries
    slots, slot_times = _merged_slots(all_entries)
    train_small, test_small = _read_small_all(train_entries), _read_small_all(test_entries)
    train = _split_from_months(train_entries, train_small, slot_times, spec, shared_fp=True)
    test = _split_from_months(test_entries, test_small, slot_times, spec, shared_fp=False)
    regions = sorted({e.region for e in all_entries})
    check_unique_times(train.times, regions)
    static_raw = np.concatenate([first["topog"].reshape(-1, 1), spec.grid_channels().reshape(-1, 2)], axis=1).astype(np.float32)
    n_dropped = sum(e.cache.read_meta(e.year, e.month)["n_dropped"] for e in all_entries)
    summary = {
        "n_train_samples": int(len(train)), "n_test_samples": int(len(test)), "n_slots": int(len(slot_times)),
        "slot_table_gib": slots.numel() * slots.element_size() / GIB,
        "n_train_months": len(train_entries), "n_test_months": len(test_entries), "n_dropped_samples": int(n_dropped),
        "total_load_mins": load_mins, "assemble_s": time.perf_counter() - start,
        "train_month_mins": mins["train"], "test_month_mins": mins["test"], "grid": spec.to_dict(),
    }
    print(f"fixed grid: {spec.describe()}")
    print(f"fixed grid: {len(train)} training samples ({len(train_entries)} months), {len(test)} test samples "
          f"({len(test_entries)} months), {len(slot_times)} slots x {spec.n_nodes} nodes x {slots.shape[-1]} channels = "
          f"{summary['slot_table_gib']:.1f} GiB in shared memory (assembled in {summary['assemble_s']:.0f} s); "
          f"{n_dropped} sample(s) dropped for missing meteorology")
    parameters["data_cache_resolved"] = {
        "dir": cache_settings["dir"], "fixed_grid_caches": sorted({str(e.cache.dir) for e in all_entries}),
        "n_train_months": len(train_entries), "n_test_months": len(test_entries), "failed_months": train_failed + test_failed}
    bundle = FixedGridBundle(spec, slot_times, slots, first["met_names"], first["time_deltas"], static_raw, train, test,
                             {"train": train_entries, "test": test_entries}, summary)
    return bundle, summary


# ---------------------------------------------------------------
# Training tensors
# ---------------------------------------------------------------

def _prepared_key(parameters, train_bgs, train_aux):
    hasher = hashlib.sha1()
    settings = {k: parameters.get(k) for k in ("input_scaler", "fp_scaler", "seed", "dataloader", "fixed_grid")}
    settings["use_auxiliary_bc"] = parameters.get("background_setup", {}).get("use_auxiliary_bc", False)
    hasher.update(json.dumps(settings, sort_keys=True, default=str).encode())
    hasher.update(np.ascontiguousarray(train_bgs.values).tobytes())
    if train_aux is not None:
        hasher.update(np.ascontiguousarray(train_aux.values).tobytes())
    return hasher.hexdigest()


def _fp_tensor(fp_dataset, fp, rows, n_rows, spec, chunk=1024):
    """(n_rows, nodes, 2) shared tensor [fp_transformed, fp_original] of the samples whose row is < n_rows."""
    out = new_shared_tensor((n_rows, spec.n_nodes, 2), torch.float32)
    store = out.numpy()
    coords = {"lat": spec.lat, "lon": spec.lon}
    for a in range(0, len(fp), chunk):
        b = min(a + chunk, len(fp))
        da = xr.DataArray(np.asarray(fp[a:b]), dims=("time", "lat", "lon"), coords={"time": np.arange(a, b), **coords})
        ds = fp_dataset.transform(da, chunk=False)
        r = rows[a:b]
        keep = r < n_rows
        store[r[keep], :, 0] = ds["fp_transformed"].values[keep].reshape(-1, spec.n_nodes)
        store[r[keep], :, 1] = ds["fp_original"].values[keep].reshape(-1, spec.n_nodes)
    return out


def prepare_fixed_grid_training(parameters, bundle, norm_train_bgs, norm_test_bgs, norm_train_aux, norm_test_aux,
                                scaler=None, fp_dataset=None, verbose=True):
    """Scale the inputs and lay the training / test tensors out in batch order.

    ``norm_*_bgs``: (time, variable) DataArrays of the normalised background (one class); ``norm_*_aux``:
    (time, aux) DataArrays or None. ``scaler`` / ``fp_dataset``: fitted objects to REUSE (prediction with
    a trained run's scalers); None = fit on the training set.

    Returns a dict: ``train_tensors`` (slot_idx, release_node, aux, fp, bg), each (n_batches, batch, ...),
    ``test_tensors`` (the same with the test batch size, time order), ``test_fp_dataset`` (xr.Dataset of
    the test footprints on the grid, trimmed to the test batches), ``fp_labels``, ``scaler``,
    ``fp_dataset``, ``shared`` (FixedGridShared), ``feature_names``, ``n_features``, ``aux_dim``,
    ``marker_index``.
    """
    from .training_dual import _dual_dataloader_settings
    settings = fixed_grid_settings(parameters)
    batch_size, test_batch_size, _ = _dual_dataloader_settings(parameters)
    key = _prepared_key(parameters, norm_train_bgs, norm_train_aux)
    if bundle._prepared is not None and bundle._prepared["key"] == key and scaler is None:
        print("fixed grid: reusing the training tensors of the previous experiment (same data preparation)")
        batch_order(bundle.train.times, batch_size)
        return bundle._prepared
    spec = bundle.spec
    start = time.perf_counter()

    # --- 1. the input scaler, and the slot table scaled in place ---
    if scaler is None:
        if bundle.scaled_params is not None:
            print("fixed grid: the slot table was scaled for another configuration: reloading the raw slots")
            bundle.reload_slots()
        used = np.zeros(len(bundle.slot_times), dtype=bool)
        used[np.unique(bundle.train.slot_index)] = True
        scaler = FixedGridScaler(bundle.met_names, bundle.static_names).fit(bundle.slots, bundle.static_raw, used)
    if bundle.scaled_params != scaler.get_params():
        if bundle.scaled_params is not None:
            bundle.reload_slots()
        scaler.transform_slots_(bundle.slots)
        bundle.scaled_params = scaler.get_params()
    static = scaler.transform_static(bundle.static_raw)
    if verbose:
        print(f"fixed grid: inputs scaled in place ({time.perf_counter() - start:.0f} s; statistics of "
              f"{scaler.get_params()['n_fit_slots']} training slots)")

    # --- 2. feature layout ---
    aux_names = [] if norm_train_aux is None else [str(v) for v in norm_train_aux.aux.values]
    names = feature_names(bundle.met_names, bundle.time_deltas, bundle.static_names, aux_names)
    marker_index = [n[0] for n in names].index("release_marker")
    shared = FixedGridShared(bundle.slots, static, spec.n_lat, spec.n_lon, len(bundle.time_deltas),
                             slots_on_device=settings["slots_on_device"])
    n_features = shared.n_features + len(aux_names)
    if n_features != len(names):
        raise RuntimeError("fixed grid: feature count mismatch")

    # --- 3. footprints (the usual fp_scaler) ---
    if fp_dataset is None:
        fit_da = xr.DataArray(np.asarray(bundle.train.fp[:min(len(bundle.train.fp), 256)]), dims=("time", "lat", "lon"))
        fp_dataset = setup_fp_dataset(parameters, fit_da)       # LogAndShift scalers need no data to fit
    if parameters.get("dataloader", {}).get("nans_to_zeros", True):
        raise ValueError("fixed_grid runs need dataloader.nans_to_zeros false: the whole-domain footprints have no "
                         "out-of-domain cells, and the tensors carry fp_transformed / fp_original only")
    fp_labels = ["fp_transformed", "fp_original"]

    # --- 4. training tensors in batch order ---
    train = bundle.train
    n_used, sorted_to_slot = batch_order(train.times, batch_size)
    n_batches = n_used // batch_size

    def place(values, dtype):
        values = np.asarray(values)
        t = new_shared_tensor((n_used,) + values.shape[1:], dtype)
        keep = sorted_to_slot < n_used
        t.numpy()[sorted_to_slot[keep]] = values[keep]
        return t

    aux_train = None if norm_train_aux is None else norm_train_aux.transpose("time", "aux").values.astype(np.float32)
    if aux_train is not None and not np.array_equal(norm_train_aux.time.values, train.times):
        raise ValueError("fixed grid: the auxiliary data do not have the training sample times")
    if not np.array_equal(norm_train_bgs.time.values, train.times):
        raise ValueError("fixed grid: the backgrounds do not have the training sample times")
    bg_train = norm_train_bgs.transpose("time", "variable").values.astype(np.float32)
    train_tensors = (
        place(train.slot_index, torch.int64).view(n_batches, batch_size, -1),
        place(train.release_node, torch.int64).view(n_batches, batch_size),
        place(aux_train if aux_train is not None else np.zeros((len(train), 0), np.float32), torch.float32).view(n_batches, batch_size, -1),
        _fp_tensor(fp_dataset, train.fp, sorted_to_slot, n_used, spec).view(n_batches, batch_size, spec.n_nodes, 2),
        place(bg_train, torch.float32).view(n_batches, batch_size, -1),
    )

    # --- 5. test tensors in time order, trimmed to whole batches (as _trim_dual_to_batch_size) ---
    test = bundle.test
    n_test = len(test) - len(test) % test_batch_size
    nb_test = n_test // test_batch_size
    rows_test = np.arange(len(test))
    aux_test = None if norm_test_aux is None else norm_test_aux.transpose("time", "aux").values.astype(np.float32)
    if not np.array_equal(norm_test_bgs.time.values, test.times):
        raise ValueError("fixed grid: the backgrounds do not have the test sample times")
    bg_test = norm_test_bgs.transpose("time", "variable").values.astype(np.float32)
    test_tensors = (
        torch.as_tensor(test.slot_index[:n_test]).view(nb_test, test_batch_size, -1),
        torch.as_tensor(test.release_node[:n_test]).view(nb_test, test_batch_size),
        torch.as_tensor(aux_test[:n_test] if aux_test is not None else np.zeros((n_test, 0), np.float32)).view(nb_test, test_batch_size, -1),
        _fp_tensor(fp_dataset, test.fp[:n_test], rows_test[:n_test], n_test, spec).view(nb_test, test_batch_size, spec.n_nodes, 2),
        torch.as_tensor(bg_test[:n_test]).view(nb_test, test_batch_size, -1),
    )
    test_da = xr.DataArray(np.asarray(test.fp[:n_test]), dims=("time", "lat", "lon"),
                           coords={"time": test.times[:n_test], "lat": spec.lat, "lon": spec.lon})
    test_fp_dataset = fp_dataset.transform(test_da, chunk=False)
    test_fp_dataset = test_fp_dataset.assign_coords(release_lat=("time", test.release_latlon[:n_test, 0]),
                                                    release_lon=("time", test.release_latlon[:n_test, 1]),
                                                    release_node=("time", test.release_node[:n_test]))

    total = sum(t.numel() * t.element_size() for t in train_tensors + test_tensors) / GIB
    print(f"fixed grid: {n_batches} training batches of {batch_size} and {nb_test} test batches of {test_batch_size} "
          f"({total:.1f} GiB of per-sample tensors besides the slot table, {time.perf_counter() - start:.0f} s); "
          f"{len(train) - n_used} trailing training / {len(test) - n_test} test sample(s) dropped to fill the batches; "
          f"{n_features} features = {len(bundle.time_deltas)} x {len(bundle.met_names)} met + {len(bundle.static_names)} static "
          f"+ {len(RELEASE_VARIABLES)} release + {len(aux_names)} aux")
    prepared = {"key": key, "train_tensors": train_tensors, "test_tensors": test_tensors, "test_fp_dataset": test_fp_dataset,
                "fp_labels": fp_labels, "scaler": scaler, "fp_dataset": fp_dataset, "shared": shared, "feature_names": names,
                "n_features": n_features, "aux_dim": len(aux_names), "marker_index": marker_index}
    bundle._prepared = prepared
    return prepared

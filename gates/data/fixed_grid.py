"""A FIXED grid of the whole LPDM domain as the model's grid (the fixed-grid dual model, 2026-10-30).

The window models move a ``size`` x ``size`` window with the release point: node ``k`` of the model
is "the cell ``k`` steps from the release", and the meteorology is stored once per sample. On a
fixed grid the model's nodes are the cells of the footprint domain itself (357 x 190 cells for
SOUTHAMERICA) or that domain in BINS of whole cells (``bin`` = [2, 2] -> 179 x 95 nodes), the same
for every sample; the release point is marked by four channels (``release_marker`` one-hot,
``release_dx`` / ``release_dy`` offsets from the release node in -1..1, ``release_distance``) and,
optionally, by release edges built per sample from the marker (``model.layers.encoder``,
``dynamic_release_marker``). The model's grid, graph and mesh are built once from the bin centres.

Inputs of a node: the meteorology of its bin at t, t-6, t-12 h (the window loader's variables,
levels, time rounding (``interp_to``) and wind direction / speed, computed from the bin-mean wind
components), the binned topography, the node's place in the grid (``grid_x``, ``grid_y`` in -1..1),
the release channels and the CAMS auxiliary channels (the same for every node of a sample).
Targets: the footprint on the grid (bin MEANS of the cells, so the value range is that of the
cells and the window models' footprint scaler and loss apply unchanged; the mole fraction of a bin
with a uniform flux is cells-per-bin times the mean) and the background.

Storage. The meteorology depends on the TIME only, not on the release, so it is kept once per
distinct 3-hour slot (``slots``: (n_slots, n_lat, n_lon, channels) float32) and gathered per
sample on the GPU: 33,000 BRAZIL samples at freq 2 need 7,800 slots instead of 33,000 x 3 fields.
The month cache of the slots, the footprints and the backgrounds lives in
``gates/training/fixed_grid_data.py``; this module holds the grid, the slot construction, the
release channels, the input scaler and the batch assembly (no training imports).

Parameter block (validated by :func:`fixed_grid_settings`)::

    "fixed_grid": {"enabled": true,
                   "bin": [2, 2],                   # cells per bin (lat, lon); [1, 1] = the cells themselves
                   "dynamic_release_edges": true,   # release edges per sample from release_marker
                   "slots_on_device": "auto",       # keep the slot table on each GPU when it fits
                   "transformer_release_positions": true}   # processor_type "transformer" only: every mesh
                                                    # node gets its offset from the release of the sample
"""

import numpy as np
import pandas as pd
import torch
import xarray as xr

from gates.data.datasets import _stack_and_label_variables
from gates.data.input_domain import RELEASE_VARIABLES
from gates.data.load_data_helper_funs import select_met_levels, select_met_variables
from gates.data.whole_domain import bin_centres, bin_dataset, bin_means, cell_to_bin

GRID_VARIABLES = ("grid_x", "grid_y")      # the node's place in the fixed grid, -1..1 (east / north positive)
_ALLOWED_KEYS = {"enabled", "bin", "dynamic_release_edges", "slots_on_device", "transformer_release_positions"}
_INDEX_NAMES = ["variable", "levels", "time_delta"]


# ---------------------------------------------------------------
# Settings
# ---------------------------------------------------------------

def fixed_grid_settings(parameters):
    """Validated ``parameters["fixed_grid"]`` with defaults, or None when absent / disabled."""
    cfg = parameters.get("fixed_grid", None)
    if not cfg or not cfg.get("enabled", False):
        return None
    unknown = set(cfg) - _ALLOWED_KEYS
    if unknown:
        raise ValueError(f"fixed_grid: unknown keys {sorted(unknown)}; allowed: {sorted(_ALLOWED_KEYS)}")
    bins = list(cfg.get("bin", [1, 1]))
    if len(bins) != 2 or any(int(b) != b or int(b) < 1 for b in bins):
        raise ValueError(f"fixed_grid.bin must be two integers >= 1 (cells per bin along lat, lon), got {bins}")
    on_device = cfg.get("slots_on_device", "auto")
    if on_device not in ("auto", True, False):
        raise ValueError(f"fixed_grid.slots_on_device must be 'auto', true or false, got {on_device!r}")
    settings = {"enabled": True, "bin": [int(bins[0]), int(bins[1])],
                "dynamic_release_edges": bool(cfg.get("dynamic_release_edges", True)), "slots_on_device": on_device}
    # read by the trainer for model_parameters.processor_type "transformer" only (default on); the key
    # appears in the settings only when the parameter file names it
    if "transformer_release_positions" in cfg:
        if not isinstance(cfg["transformer_release_positions"], bool):
            raise ValueError("fixed_grid.transformer_release_positions must be true or false, got "
                             f"{cfg['transformer_release_positions']!r}")
        settings["transformer_release_positions"] = cfg["transformer_release_positions"]
    return settings


# ---------------------------------------------------------------
# The grid
# ---------------------------------------------------------------

def block_edges(n_cells, block):
    """Start indices of bins of ``block`` whole cells over ``n_cells`` cells, plus ``n_cells``: bins
    0..block-1, block..2 block-1, ...; the last bin is shorter when ``block`` does not divide ``n_cells``."""
    n_cells, block = int(n_cells), int(block)
    if block < 1 or n_cells < 1:
        raise ValueError(f"cannot cut {n_cells} cells into bins of {block}")
    edges = np.arange(0, n_cells, block, dtype=np.int64)
    return np.append(edges, n_cells)


class GridSpec:
    """The fixed grid: bins of whole cells of the footprint domain, node k = (k // n_lon, k % n_lon)
    (latitude-major, the order of a flattened (lat, lon) field)."""

    def __init__(self, cell_lats, cell_lons, bin_lat=1, bin_lon=1):
        self.cell_lats = np.asarray(cell_lats, dtype=np.float64)
        self.cell_lons = np.asarray(cell_lons, dtype=np.float64)
        if np.any(np.diff(self.cell_lats) <= 0) or np.any(np.diff(self.cell_lons) <= 0):
            raise ValueError("the domain's cell latitudes / longitudes must increase")
        self.bin = (int(bin_lat), int(bin_lon))
        self.lat_edges = block_edges(len(self.cell_lats), bin_lat)
        self.lon_edges = block_edges(len(self.cell_lons), bin_lon)
        self.lat = bin_centres(self.cell_lats, self.lat_edges)
        self.lon = bin_centres(self.cell_lons, self.lon_edges)
        self.n_lat, self.n_lon = len(self.lat), len(self.lon)
        self.cell_to_lat_bin = cell_to_bin(self.lat_edges)
        self.cell_to_lon_bin = cell_to_bin(self.lon_edges)
        # cells in every bin (n_lat, n_lon): the factor between a bin's mean footprint and its sum
        self.cells_per_bin = (np.diff(self.lat_edges)[:, None] * np.diff(self.lon_edges)[None, :]).astype(np.int64)

    @property
    def n_nodes(self):
        return self.n_lat * self.n_lon

    @property
    def shape(self):
        return (self.n_lat, self.n_lon)

    def describe(self):
        dlat = float(np.abs(np.diff(self.cell_lats)).mean())
        dlon = float(np.abs(np.diff(self.cell_lons)).mean())
        return (f"fixed grid: {len(self.cell_lats)} x {len(self.cell_lons)} cells (lat {self.cell_lats.min():.1f}.."
                f"{self.cell_lats.max():.1f}, lon {self.cell_lons.min():.1f}..{self.cell_lons.max():.1f}) in bins of "
                f"{self.bin[0]} x {self.bin[1]} cells -> {self.n_lat} x {self.n_lon} = {self.n_nodes} nodes of "
                f"{self.bin[0] * dlat:.2f} x {self.bin[1] * dlon:.2f} deg"
                + (f" (last bins: {np.diff(self.lat_edges)[-1]} x {np.diff(self.lon_edges)[-1]} cells)"
                   if self.bin != (1, 1) else ""))

    def lat_lons(self):
        """[(lat, lon)] of the nodes, latitude-major (the ``grid`` handed to the model)."""
        return [(float(a), float(b)) for a in self.lat for b in self.lon]

    def idx_latlons(self):
        """[(lon offset, lat offset)] of the nodes from the grid's central node (as ``get_grid`` lists them)."""
        return [(int(j - self.n_lon // 2), int(i - self.n_lat // 2)) for i in range(self.n_lat) for j in range(self.n_lon)]

    def node_index(self, i_bin, j_bin):
        return np.asarray(i_bin, dtype=np.int64) * self.n_lon + np.asarray(j_bin, dtype=np.int64)

    def nearest_cells(self, lats, lons):
        """Cell indices (i, j) of points, by nearest cell centre (as the loader places the release)."""
        i = np.argmin(np.abs(self.cell_lats[:, None] - np.asarray(lats, dtype=np.float64)[None, :]), axis=0)
        j = np.argmin(np.abs(self.cell_lons[:, None] - np.asarray(lons, dtype=np.float64)[None, :]), axis=0)
        return i, j

    def release_nodes(self, release_lat, release_lon):
        """(cell i, cell j, bin i, bin j, node index) of release points."""
        i_cell, j_cell = self.nearest_cells(release_lat, release_lon)
        i_bin, j_bin = self.cell_to_lat_bin[i_cell], self.cell_to_lon_bin[j_cell]
        return i_cell, j_cell, i_bin, j_bin, self.node_index(i_bin, j_bin)

    def bin_field(self, values):
        """Bin MEANS over the last two (lat, lon) axes of a cell field (identity for 1 x 1 bins)."""
        values = np.asarray(values)
        if self.bin == (1, 1):
            return values.astype(np.float32, copy=False)
        return bin_means(values, self.lat_edges, self.lon_edges)

    def grid_channels(self):
        """(n_lat, n_lon, 2) float32: ``grid_x`` (east positive) and ``grid_y`` (north positive) in -1..1."""
        gx = np.linspace(-1.0, 1.0, self.n_lon) if self.n_lon > 1 else np.zeros(1)
        gy = np.linspace(-1.0, 1.0, self.n_lat) if self.n_lat > 1 else np.zeros(1)
        return np.stack(np.meshgrid(gx, gy, indexing="xy"), axis=-1).astype(np.float32)   # (n_lat, n_lon, 2)

    def to_dict(self):
        return {"bin": list(self.bin), "n_lat": self.n_lat, "n_lon": self.n_lon, "n_nodes": self.n_nodes,
                "domain_cells": [int(len(self.cell_lats)), int(len(self.cell_lons))],
                "domain_lat": [float(self.cell_lats.min()), float(self.cell_lats.max())],
                "domain_lon": [float(self.cell_lons.min()), float(self.cell_lons.max())]}


# ---------------------------------------------------------------
# Slots: the meteorology of the whole grid at distinct rounded times
# ---------------------------------------------------------------

def slot_times_for(sample_times, time_deltas, interp_to="3h"):
    """Distinct rounded times ``round(t - delta, interp_to)`` of the samples.

    Returns ``(slot_times (n_slots,) datetime64[ns] sorted, slot_index (n_samples, n_deltas) int64)``;
    ``time_deltas`` are hours (0 = the sample time itself), used in the given order. With
    ``interp_to`` None the times are not rounded (one slot per distinct target time).
    """
    times = pd.DatetimeIndex(np.asarray(sample_times, dtype="datetime64[ns]"))
    targets = []
    for delta in time_deltas:
        t = times - pd.Timedelta(hours=int(delta))
        targets.append((t.round(interp_to) if interp_to else t).values.astype("datetime64[ns]"))
    all_targets = np.concatenate(targets) if targets else np.array([], dtype="datetime64[ns]")
    slots = np.unique(all_targets)
    index = np.stack([np.searchsorted(slots, t) for t in targets], axis=1) if targets else np.zeros((len(times), 0), np.int64)
    return slots, index.astype(np.int64)


def bracket_times(met_times, slot_times):
    """For every slot the archive time steps around it: ``(floor, ceil, weight, missing)`` with
    ``value = (1 - weight) * met[floor] + weight * met[ceil]`` (weight 0 when the slot is an archive
    step); ``missing`` marks slots outside the archive (as the loader drops such samples)."""
    index = pd.DatetimeIndex(np.asarray(met_times, dtype="datetime64[ns]"))
    slots = pd.DatetimeIndex(np.asarray(slot_times, dtype="datetime64[ns]"))
    floor = index.get_indexer(slots, method="ffill")
    ceil = index.get_indexer(slots, method="bfill")
    missing = (floor == -1) | (ceil == -1)
    floor_safe, ceil_safe = np.where(missing, 0, floor), np.where(missing, 0, ceil)
    span = (index.values[ceil_safe] - index.values[floor_safe]).astype("timedelta64[ns]").astype(np.float64)
    offset = (slots.values - index.values[floor_safe]).astype("timedelta64[ns]").astype(np.float64)
    weight = np.where(span > 0, offset / np.where(span > 0, span, 1.0), 0.0)
    weight[missing] = 0.0
    return floor_safe, ceil_safe, weight, missing


def build_slots(met, spec, slot_times, met_variables, met_levels, add_wind_direction=True, verbose=True):
    """The meteorology of the whole grid at every slot.

    The archive (lazy, selected to the requested levels / variables as the loader does) is put on
    the domain's cells by nearest neighbour (where the archive is short of the domain the nearest
    row / column is repeated, as the loader pads a window there), averaged over the bins, read
    for the archive steps around the slots and linearly interpolated in time to the slots (exact
    at archive steps); wind direction / speed come from the bin-mean components, as the loader
    derives them from the window's components. The channels are stacked with the loader's own
    ``_stack_and_label_variables`` (variables with levels first, then surface variables), so they
    carry the loader's ``(variable, level, time_delta)`` labels, with time_delta 0.

    Returns:
        values (n_slots, n_lat, n_lon, C) float32 (NaN where a slot is missing), names
        [(variable, level, 0)], missing (n_slots,) bool.
    """
    met = select_met_levels(met, levels=list(met_levels))
    met = select_met_variables(met, variables=list(met_variables))
    first_var = list(met.data_vars)[0]
    if met[first_var].dtype != "float32":
        met = met.astype("float32")
    for dim in ("lat", "lon"):
        if not met.indexes[dim].is_monotonic_increasing:
            met = met.sortby(dim)
    met = met.sel(lat=spec.cell_lats, lon=spec.cell_lons, method="nearest").assign_coords(lat=spec.cell_lats, lon=spec.cell_lons)
    coarse = bin_dataset(met, spec.lat_edges, spec.lon_edges, spec.lat, spec.lon)

    floor, ceil, weight, missing = bracket_times(coarse.time.values, slot_times)
    needed = np.unique(np.concatenate([floor[~missing], ceil[~missing]])) if (~missing).any() else np.array([], dtype=np.int64)
    if verbose:
        print(f"fixed grid: {len(slot_times)} slots ({str(slot_times[0])[:16]} .. {str(slot_times[-1])[:16]}), "
              f"{len(needed)} archive steps to read, {int(missing.sum())} slot(s) outside the archive")
    if len(needed) == 0:
        raise ValueError("fixed grid: no slot lies inside the met archive")
    sub = coarse.isel(time=needed).compute()
    pos = {int(t): k for k, t in enumerate(needed)}
    # (missing slots point at the first read step; their values are set to NaN below)
    f_pos = np.array([pos.get(int(t), 0) for t in floor]); c_pos = np.array([pos.get(int(t), 0) for t in ceil])
    w = xr.DataArray(weight.astype(np.float32), dims=("time",))
    # the time labels are dropped before the arithmetic: two slots may bracket to the same archive step
    # (xarray would refuse to align duplicate labels); the slots' own times are put back afterwards
    lower = sub.isel(time=f_pos).drop_vars("time")
    upper = sub.isel(time=c_pos).drop_vars("time")
    interp = lower * (1 - w) + upper * w                                     # (slot, ...) in slot order
    interp = interp.assign_coords(time=np.asarray(slot_times, dtype="datetime64[ns]"))
    for v in interp.data_vars:
        interp[v] = interp[v].astype("float32", copy=False)
    if add_wind_direction and "x_wind" in interp.data_vars and "y_wind" in interp.data_vars:
        interp["wind_angle"] = np.arctan2(-interp.x_wind, -interp.y_wind)
        interp["wind_speed"] = np.sqrt(interp.x_wind ** 2 + interp.y_wind ** 2)
    interp = interp.rename({"time": "fp_time"}).expand_dims(time_delta=[0]).transpose("fp_time", "lat", "lon", ..., "time_delta")
    levels_vars = [v for v in interp.data_vars if "levels" in interp[v].dims]
    surface_vars = [v for v in met_variables if v in interp.data_vars and "levels" not in interp[v].dims]
    for v in ("wind_speed", "wind_angle"):
        if v in interp.data_vars and v not in levels_vars and v not in surface_vars:
            surface_vars.append(v)
    arrays = []
    stacked = _stack_and_label_variables(interp, levels_vars, "met_with_levels", met_variables_dict={v: list(met_levels) for v in levels_vars})
    if stacked is not None:
        arrays.append(stacked)
    stacked = _stack_and_label_variables(interp, surface_vars, "surface_met")
    if stacked is not None:
        arrays.append(stacked)
    if not arrays:
        raise ValueError("fixed grid: no met channel could be built from the requested variables")
    out = xr.concat(arrays, dim="variable_name").transpose("fp_time", "lat", "lon", "variable_name")
    values = np.ascontiguousarray(out.values, dtype=np.float32)
    values[missing] = np.nan
    names = [(str(v), int(level), 0) for v, level, _ in out.variable_name.values]
    return values, names, missing


# ---------------------------------------------------------------
# Channels of a sample
# ---------------------------------------------------------------

def release_channels_np(release_node, n_lat, n_lon):
    """(n, n_lat, n_lon, 4) float32: release_marker, release_dx, release_dy, release_distance (the
    conventions of ``gates.data.whole_domain.release_channels``: offsets in nodes / (n - 1), east
    and north positive)."""
    node = np.asarray(release_node, dtype=np.int64)
    i_rel, j_rel = node // n_lon, node % n_lon
    n = len(node)
    out = np.zeros((n, n_lat, n_lon, 4), dtype=np.float32)
    out[np.arange(n), i_rel, j_rel, 0] = 1.0
    dy = (np.arange(n_lat)[None, :, None] - i_rel[:, None, None]) / max(n_lat - 1, 1)
    dx = (np.arange(n_lon)[None, None, :] - j_rel[:, None, None]) / max(n_lon - 1, 1)
    out[..., 1] = dx
    out[..., 2] = dy
    out[..., 3] = np.sqrt(dx ** 2 + dy ** 2)
    return out


def release_channels_torch(release_node, n_lat, n_lon):
    """Torch twin of :func:`release_channels_np`: (B, n_lat * n_lon, 4) on the device of ``release_node``."""
    device = release_node.device
    node = release_node.long()
    i_rel, j_rel = node // n_lon, node % n_lon
    b = node.shape[0]
    ii = torch.arange(n_lat, device=device, dtype=torch.float32)
    jj = torch.arange(n_lon, device=device, dtype=torch.float32)
    dy = (ii[None, :, None] - i_rel[:, None, None].float()) / max(n_lat - 1, 1)     # (b, n_lat, 1)
    dx = (jj[None, None, :] - j_rel[:, None, None].float()) / max(n_lon - 1, 1)     # (b, 1, n_lon)
    dy = dy.expand(b, n_lat, n_lon)
    dx = dx.expand(b, n_lat, n_lon)
    marker = torch.zeros(b, n_lat * n_lon, device=device, dtype=torch.float32)
    marker[torch.arange(b, device=device), node] = 1.0
    out = torch.stack([marker, dx.reshape(b, -1), dy.reshape(b, -1), torch.sqrt(dx ** 2 + dy ** 2).reshape(b, -1)], dim=-1)
    return out


def feature_names(met_names, time_deltas, static_names, aux_names):
    """The ``(variable, level, time_delta)`` labels of the assembled features, in their order: the
    met channels delta by delta (``time_deltas`` order), the static channels, the release
    channels, the auxiliary channels."""
    names = []
    for delta in time_deltas:
        names.extend((v, int(level), int(delta)) for v, level, _ in met_names)
    names.extend((v, 0, 0) for v in static_names)
    names.extend((v, 0, 0) for v in RELEASE_VARIABLES)
    names.extend((v, 0, 0) for v in aux_names)
    return names


# ---------------------------------------------------------------
# Input scaler
# ---------------------------------------------------------------

class FixedGridScaler:
    """Per-channel scaling of the fixed-grid inputs, with the conventions of ``DefaultInputsScaler``:
    met channels standardised per (variable, level) with statistics over the TRAINING slots and all
    nodes (one slot = one time step; the statistics of a (variable, level) apply to all its time
    deltas); ``topog`` min-max scaled to 0..1; the grid, release and auxiliary channels untouched
    (the auxiliary channels are normalised by the background pipeline). ``params`` holds everything
    needed to rebuild the scaler (saved with the run)."""

    scaler_name = "FixedGridScaler"
    MINMAX = ("topog",)

    def __init__(self, met_names, static_names, params=None):
        self.met_names = [tuple(n) for n in met_names]
        self.static_names = list(static_names)
        self.params = params

    def fit(self, slots, static, train_slot_mask=None, chunk=256):
        """``slots`` (n_slots, nodes, C) tensor (raw), ``static`` (nodes, S) array; ``train_slot_mask``
        (n_slots,) bool = the slots the training samples use (None = all)."""
        n_slots, _, n_ch = slots.shape
        rows = np.arange(n_slots) if train_slot_mask is None else np.flatnonzero(np.asarray(train_slot_mask))
        total = torch.zeros(n_ch, dtype=torch.float64)
        total_sq = torch.zeros(n_ch, dtype=torch.float64)
        count = 0
        for a in range(0, len(rows), chunk):
            block = slots[torch.as_tensor(rows[a:a + chunk])].double()
            total += block.sum(dim=(0, 1))
            total_sq += (block ** 2).sum(dim=(0, 1))
            count += block.shape[0] * block.shape[1]
        mean = total / count
        var = torch.clamp(total_sq / count - mean ** 2, min=0.0)
        std = torch.sqrt(var)
        std = torch.where(std > 0, std, torch.ones_like(std))     # a constant channel is left centred
        met = {}
        for k, name in enumerate(self.met_names):
            met[str(name)] = {"variable": name[0], "level": int(name[1]), "mean": float(mean[k]), "std": float(std[k])}
        static_params = {}
        static = np.asarray(static)
        for k, name in enumerate(self.static_names):
            if name in self.MINMAX:
                lo, hi = float(np.nanmin(static[:, k])), float(np.nanmax(static[:, k]))
                static_params[name] = {"kind": "minmax", "min": lo, "max": hi if hi > lo else lo + 1.0}
            else:
                static_params[name] = {"kind": "identity"}
        self.params = {"scaler": self.scaler_name, "n_fit_slots": int(len(rows)), "n_fit_values": int(count),
                       "met": met, "static": static_params}
        return self

    def _check(self):
        if self.params is None:
            raise ValueError("FixedGridScaler is not fitted")

    def met_mean_std(self):
        """(C,) tensors of the met channels' means and stds, in slot-channel order."""
        self._check()
        mean = torch.tensor([self.params["met"][str(n)]["mean"] for n in self.met_names], dtype=torch.float32)
        std = torch.tensor([self.params["met"][str(n)]["std"] for n in self.met_names], dtype=torch.float32)
        return mean, std

    def transform_slots_(self, slots, chunk=256):
        """Standardise the slot table IN PLACE (chunked)."""
        mean, std = self.met_mean_std()
        for a in range(0, slots.shape[0], chunk):
            slots[a:a + chunk].sub_(mean).div_(std)
        return slots

    def transform_static(self, static):
        """Scaled copy of the (nodes, S) static channels."""
        self._check()
        out = np.array(static, dtype=np.float32, copy=True)
        for k, name in enumerate(self.static_names):
            p = self.params["static"][name]
            if p["kind"] == "minmax":
                out[:, k] = (out[:, k] - p["min"]) / (p["max"] - p["min"])
        return out

    def get_params(self):
        self._check()
        return self.params


# ---------------------------------------------------------------
# Batch assembly
# ---------------------------------------------------------------

class FixedGridShared:
    """What every rank needs to assemble a batch: the SCALED slot table (shared memory), the scaled
    static channels, the grid shape, the number of time deltas and the device policy. Picklable
    across processes (torch shares the tensors by handle)."""

    def __init__(self, slots, static, n_lat, n_lon, n_deltas, slots_on_device="auto"):
        self.slots = slots              # (n_slots, nodes, C) float32, scaled
        self.static = static            # (nodes, S) float32, scaled
        self.n_lat, self.n_lon, self.n_deltas = int(n_lat), int(n_lon), int(n_deltas)
        self.slots_on_device = slots_on_device

    @property
    def n_features(self):
        return self.n_deltas * self.slots.shape[-1] + self.static.shape[-1] + len(RELEASE_VARIABLES)


class FixedGridAssembler:
    """Builds the model input (B, nodes, features) of a batch on the device from the per-sample
    (slot indices, release node, auxiliary channels)."""

    def __init__(self, shared, device):
        self.shared = shared
        self.device = torch.device(device)
        on_device = shared.slots_on_device
        if on_device == "auto":
            on_device = False
            if self.device.type == "cuda":
                total = torch.cuda.get_device_properties(self.device).total_memory
                on_device = shared.slots.numel() * shared.slots.element_size() < 0.45 * total
        self.on_device = bool(on_device) and self.device.type == "cuda"
        self.slots = shared.slots.to(self.device) if self.on_device else shared.slots
        self.static = torch.as_tensor(shared.static).to(self.device)
        self.n_slots, self.n_nodes, self.n_met = self.slots.shape

    def describe(self):
        gib = self.slots.numel() * self.slots.element_size() / 2 ** 30
        return (f"fixed grid: slot table {self.n_slots} x {self.n_nodes} x {self.n_met} ({gib:.1f} GiB) "
                f"{'on the GPU' if self.on_device else 'in host memory (gathered per batch)'}; "
                f"{self.shared.n_deltas} time deltas, {self.static.shape[-1]} static channels")

    def features(self, slot_idx, release_node, aux):
        """slot_idx (B, D) long, release_node (B,) long, aux (B, A) float32 -> (B, nodes, F) on the device."""
        b, d = slot_idx.shape
        if self.on_device:
            met = self.slots[slot_idx.to(self.device)]                                   # (B, D, N, C)
        else:
            met = self.slots.index_select(0, slot_idx.reshape(-1).cpu()).to(self.device, non_blocking=True)
            met = met.view(b, d, self.n_nodes, self.n_met)
        met = met.permute(0, 2, 1, 3).reshape(b, self.n_nodes, d * self.n_met)             # delta-major channels
        static = self.static[None].expand(b, -1, -1)
        release = release_channels_torch(release_node.to(self.device), self.shared.n_lat, self.shared.n_lon)
        auxb = aux.to(self.device)[:, None, :].expand(b, self.n_nodes, -1)
        return torch.cat([met, static, release, auxb], dim=-1)


class AssemblingLoader:
    """Wraps a loader of ``(slot_idx, release_node, aux, fp, bg)`` batches into the trainer's
    ``(features, fp, bg)`` batches; ``n_total`` (the number of batches before sharding) is kept for
    the multi-GPU validation."""

    def __init__(self, inner, assembler):
        self.inner = inner
        self.assembler = assembler
        self.n_total = getattr(inner, "n_total", len(inner))

    def __len__(self):
        return len(self.inner)

    def __iter__(self):
        for slot_idx, release_node, aux, fp, bg in self.inner:
            yield self.assembler.features(slot_idx, release_node, aux), fp, bg

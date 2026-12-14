"""The WHOLE LPDM domain as an input grid, next to or instead of the footprint window.

The dual model sees the meteorology of a ``size`` x ``size`` window (50 x 50 cells) around the
release point, while the background it predicts is set by where the particles LEAVE the LPDM
domain (357 x 190 cells for SOUTHAMERICA): the boundary curtains lie far outside the window.
Coarse context windows (``input_domain`` modes "coarse" / "native_and_coarse",
``gates/data/input_domain.py``) lowered the background error (summary sections 31, 36, 48). This
module goes to the limit of that idea: the meteorology of the ENTIRE footprint domain, binned to a
footprint-sized grid, with the release point marked, as the model's input grid.

Configured inside ``train_load_data`` (``gates/data/input_domain.py`` validates it)::

    "input_domain": {"mode": "domain"}               # the whole domain REPLACES the window inputs
    "input_domain": {"mode": "native_and_domain"}    # the window inputs PLUS the whole domain
    "input_domain": {"size": 100, "mode": "native_and_coarse", "whole_domain": true}   # + coarse grids

How the whole domain becomes channels (``domain_channels``, applied by the month cache
``gates/training/lean_dual_data.py`` through the loader's ``inputs_hook``):

1. The footprint domain (the lat / lon grid of the footprint files, ``data.fp_data_full``) is cut
   into ``size`` x ``size`` BINS of whole cells (``bin_edges``): 357 lat cells in 50 bins = bins of
   7 or 8 cells (1.6-1.9 deg), 190 lon cells in 50 bins = bins of 3 or 4 cells (1.1-1.4 deg). Every
   cell belongs to exactly one bin, no cell is dropped or padded. The bin grid is the same for
   every sample of the domain, so node ``k`` of the model always holds the same piece of the
   domain (in the coarse modes it holds the block ``2 d`` cells from the release point instead).
2. The met archive is put on the footprint domain's cells by nearest neighbour, as the loader does
   for the window (where the archive is short of the domain - the SOUTHAMERICA archive ends 2.1 deg
   north of the domain's southern edge - the nearest row is repeated, i.e. edge padding), and
   averaged over the bins (``bin_dataset``). The binned archive then goes through the SAME code as
   the window inputs (``gates.data.datasets._cut_satellite_met_multi_delta`` on a stand-in
   "footprint" whose window is the whole bin grid): same time deltas, same rounding and linear
   interpolation in time (``interp_to``), same wind direction / speed from the bin-mean wind
   components, same float32 channels in the same order. The topography is binned the same way.
3. The release point is given to the model as four static channels on the bin grid:
   ``release_marker`` (1 in the bin that holds the release cell, 0 elsewhere), ``release_dx`` and
   ``release_dy`` (the bin's offset from the release bin in bins / (size - 1), east and north
   positive, so -1..1, like the window's ``x_coords`` / ``y_coords`` are offsets from the release
   cell) and ``release_distance`` (sqrt(dx^2 + dy^2)). They are meant to stay as they are: list
   them in ``input_scaler.scaler_params.ignore_variables`` (a standardised one-hot channel would
   peak at ~50).

The met and topography channels carry the prefix ``dom_`` (``dom_x_wind``, ``dom_topog``, ...)
next to the window's channels; in mode "domain" the window's met / topography channels are dropped
and the prefix is removed, so the channel names are the usual ones (as in mode "coarse"), while the
window's own position channels (``x_coords``, ``y_coords``) are kept: they are the same for every
sample and mark the node's place in the bin grid. The model, its graph and mesh are unchanged: the
mesh is built on the window coordinates of the reference footprint as always, which is a fixed
graph over 50 x 50 nodes; the geography of the bins enters through the channels only (the "release
edges" of the enlarged trunk connect the grid's central node, which in a domain grid is the centre
of the domain, not the release point).

Everything here is derived from the footprint domain of the region: a joint training set of
several domains gets each domain's own bins.
"""

import numpy as np
import pandas as pd
import xarray as xr

from gates.data.datasets import _cut_satellite_met_multi_delta, _stack_and_label_variables
from gates.data.load_data_helper_funs import select_met_levels, select_met_variables
# the channel-name conventions and the composition with the window inputs live in input_domain.py
# (no heavy imports there); this module builds the channels
from gates.data.input_domain import DOMAIN_PREFIX, RELEASE_VARIABLES, check_domain, strip_prefix  # noqa: F401

_INPUT_DIMS = ("fp_time", "lat", "lon", "variable_name")
_INDEX_NAMES = ["variable", "levels", "time_delta"]


# ---------------------------------------------------------------
# Bins of whole cells
# ---------------------------------------------------------------

def bin_edges(n_cells, n_bins):
    """Start indices of ``n_bins`` bins of whole cells over ``n_cells`` cells, plus ``n_cells``:
    an int array of length ``n_bins + 1``; the bins hold floor or ceil(n_cells / n_bins) cells."""
    n_cells, n_bins = int(n_cells), int(n_bins)
    if n_bins < 1 or n_cells < n_bins:
        raise ValueError(f"cannot cut {n_cells} cells into {n_bins} bins of at least one cell")
    return np.round(np.linspace(0, n_cells, n_bins + 1)).astype(np.int64)


def cell_to_bin(edges):
    """For every cell, the index of its bin (``edges`` from :func:`bin_edges`)."""
    return np.repeat(np.arange(len(edges) - 1), np.diff(edges))


def bin_centres(coordinate, edges):
    """Mean coordinate of the cells of every bin."""
    coordinate = np.asarray(coordinate, dtype=np.float64)
    return np.array([coordinate[a:b].mean() for a, b in zip(edges[:-1], edges[1:])])


def bin_means(values, lat_edges, lon_edges):
    """Means over the bins of a (..., lat, lon) array (float64 sums, float32 result)."""
    values = np.asarray(values)
    if values.shape[-2] != lat_edges[-1] or values.shape[-1] != lon_edges[-1]:
        raise ValueError(f"an array of {values.shape[-2]} x {values.shape[-1]} cells does not match bins over "
                         f"{lat_edges[-1]} x {lon_edges[-1]} cells")
    sums = np.add.reduceat(values.astype(np.float64, copy=False), lat_edges[:-1], axis=-2)
    sums = np.add.reduceat(sums, lon_edges[:-1], axis=-1)
    counts = np.diff(lat_edges)[:, None] * np.diff(lon_edges)[None, :]
    return (sums / counts).astype(np.float32)


def bin_dataset(ds, lat_edges, lon_edges, lat_centres, lon_centres):
    """Bin every variable of a (..., lat, lon) Dataset (lazy / dask-backed is fine: one task per
    chunk); the result has ``lat`` / ``lon`` = the bin centres."""
    n_lat, n_lon = len(lat_edges) - 1, len(lon_edges) - 1
    out = {}
    for name, da in ds.data_vars.items():
        if da.chunks is not None:
            da = da.chunk({"lat": -1, "lon": -1})
        out[name] = xr.apply_ufunc(
            bin_means, da, kwargs={"lat_edges": lat_edges, "lon_edges": lon_edges},
            input_core_dims=[["lat", "lon"]], output_core_dims=[["lat", "lon"]], exclude_dims={"lat", "lon"},
            dask="parallelized", output_dtypes=[np.float32],
            dask_gufunc_kwargs={"output_sizes": {"lat": n_lat, "lon": n_lon}}, keep_attrs=True)
    binned = xr.Dataset(out, attrs=dict(ds.attrs))
    return binned.assign_coords(lat=np.asarray(lat_centres), lon=np.asarray(lon_centres))


# ---------------------------------------------------------------
# The channels of a month
# ---------------------------------------------------------------

def _nearest_index(grid, points):
    """Index of the nearest grid value for every point (as ``_get_release_idxs`` matches releases)."""
    grid, points = np.asarray(grid, dtype=np.float64), np.asarray(points, dtype=np.float64)
    return np.argmin(np.abs(grid[:, None] - points[None, :]), axis=0)


def release_channels(release_lat, release_lon, lats, lons, lat_edges, lon_edges):
    """The four release channels on the bin grid for every sample.

    Returns ``(values, names)``: values (n, n_lat_bins, n_lon_bins, 4) float32, names the
    ``(variable, 0, 0)`` labels of :data:`RELEASE_VARIABLES`; and the bins of the releases.
    """
    i_bin = cell_to_bin(lat_edges)[_nearest_index(lats, release_lat)]
    j_bin = cell_to_bin(lon_edges)[_nearest_index(lons, release_lon)]
    n, n_lat, n_lon = len(i_bin), len(lat_edges) - 1, len(lon_edges) - 1
    values = np.zeros((n, n_lat, n_lon, len(RELEASE_VARIABLES)), dtype=np.float32)
    values[np.arange(n), i_bin, j_bin, 0] = 1.0
    dy = (np.arange(n_lat)[None, :, None] - i_bin[:, None, None]) / max(n_lat - 1, 1)
    dx = (np.arange(n_lon)[None, None, :] - j_bin[:, None, None]) / max(n_lon - 1, 1)
    values[..., 1] = dx
    values[..., 2] = dy
    values[..., 3] = np.sqrt(dx ** 2 + dy ** 2)
    return values, [(v, 0, 0) for v in RELEASE_VARIABLES], np.stack([i_bin, j_bin], axis=1)


def _stand_in_footprint(fp_times, lat_centres, lon_centres):
    """A "footprint" dataset whose window is the whole bin grid, for ``_cut_satellite_met_multi_delta``:
    its release point is the central bin, so no padding is needed and the "window" is the grid."""
    n, n_lat, n_lon = len(fp_times), len(lat_centres), len(lon_centres)
    return xr.Dataset(
        {"release_lat": ("time", np.full(n, lat_centres[n_lat // 2])),
         "release_lon": ("time", np.full(n, lon_centres[n_lon // 2]))},
        coords={"time": fp_times,
                "lat_coords": (("time", "lat"), np.tile(np.asarray(lat_centres, dtype=np.float64), (n, 1))),
                "lon_coords": (("time", "lon"), np.tile(np.asarray(lon_centres, dtype=np.float64), (n, 1)))})


def _as_inputs(values, names, fp_times, attrs=None, name="stacked_whole_domain"):
    index = pd.MultiIndex.from_tuples([tuple(n) for n in names], names=_INDEX_NAMES)
    da = xr.DataArray(np.asarray(values, dtype=np.float32), dims=_INPUT_DIMS,
                      coords={"fp_time": np.asarray(fp_times), "lat": np.arange(values.shape[1]),
                              "lon": np.arange(values.shape[2])}, name=name, attrs=dict(attrs or {}))
    return da.assign_coords(xr.Coordinates.from_pandas_multiindex(index, "variable_name"))


def domain_channels(data, fp_times, settings, input_variables, verbose=True):
    """The whole-domain channels of one loaded month.

    Args:
        data: The month's loader object (``LoadSquareSatelliteData``): ``met_file`` (the archive,
            lazy), ``fp_data_full`` (the footprint domain grid), ``fp_xr`` (the windows, with
            ``release_lat`` / ``release_lon``), ``topog_file`` (topography on the padded domain).
        fp_times (array-like of datetime64): The samples to serve (``inputs.fp_time`` of the
            window inputs, i.e. after failed interpolations were dropped).
        settings (dict): ``input_domain_settings(...)["whole_domain"]``: ``{"bins", "prefix"}``.
        input_variables (dict): The ``variables`` block (met variables / levels / time deltas /
            interp_to / add_wind_direction / static_variables), as the loader gets it.

    Returns:
        xr.DataArray: (fp_time, lat, lon, variable_name) on the ``bins`` x ``bins`` grid, float32,
        NaN-free: the met channels ``(<prefix><variable>, level, time_delta)`` in the loader's
        order, ``(<prefix>topog, 0, 0)`` when the window has a topography channel, then the
        release channels of :func:`release_channels` (no prefix).
    """
    n_bins, prefix = int(settings["bins"]), settings.get("prefix", DOMAIN_PREFIX)
    fp_times = np.asarray(fp_times)
    met_variables = list(input_variables["met_variables"])
    met_levels = list(input_variables["met_levels"])
    time_deltas = sorted({int(d) for d in (input_variables.get("time_deltas", None) or [])} | {0})
    add_wind = bool(input_variables.get("add_wind_direction", False))
    interp_to = input_variables.get("interp_to", None)
    static_variables = list(input_variables.get("static_variables", None) or [])

    # 1. the footprint domain in bins
    lats, lons = np.asarray(data.fp_data_full.lat.values), np.asarray(data.fp_data_full.lon.values)
    lat_edges, lon_edges = bin_edges(len(lats), n_bins), bin_edges(len(lons), n_bins)
    lat_centres, lon_centres = bin_centres(lats, lat_edges), bin_centres(lons, lon_edges)

    # 2. the met archive on the domain's cells (nearest cell; the nearest row / column where the
    #    archive ends before the domain does), binned, then through the loader's own time matching
    met = select_met_levels(data.met_file, levels=list(met_levels))
    met = select_met_variables(met, variables=list(met_variables))
    first_var = list(met.data_vars)[0]
    if met[first_var].dtype != "float32":
        met = met.astype("float32")
    for dim in ("lat", "lon"):
        if not met.indexes[dim].is_monotonic_increasing:
            met = met.sortby(dim)
    met = met.sel(lat=lats, lon=lons, method="nearest").assign_coords(lat=lats, lon=lons)
    coarse = bin_dataset(met, lat_edges, lon_edges, lat_centres, lon_centres)
    stand_in = _stand_in_footprint(fp_times, lat_centres, lon_centres)
    results, nan_idxs = _cut_satellite_met_multi_delta(
        coarse, stand_in, metsize=n_bins, time_deltas=time_deltas, pad_mode="edge",
        add_wind_direction=add_wind, verbose=verbose, load_into_memory=True, interp_to=interp_to)
    failed = np.unique(np.concatenate([np.atleast_1d(v) for v in nan_idxs.values()])) if nan_idxs else []
    if len(failed):
        raise ValueError(f"whole domain: {len(failed)} footprint times have no meteorology for some time delta "
                         f"(first {failed[0]}); the window inputs of these samples exist, so the archive "
                         "selection differs from the loader's")

    parts = []
    for delta in time_deltas:
        ds = results[delta].drop_vars(["lat_coords", "lon_coords"], errors="ignore")
        parts.append(ds.expand_dims(dim={"time_delta": [delta]}))
    full = xr.concat(parts, dim="time_delta") if len(parts) > 1 else parts[0]
    for v in full.data_vars:
        full[v] = full[v].astype("float32", copy=False)
    full = full.transpose("fp_time", "lat", "lon", ..., "time_delta")
    levels_vars = [v for v in full.data_vars if "levels" in full[v].dims]
    surface_vars = [v for v in met_variables if v in full.data_vars and "levels" not in full[v].dims]
    for v in ("wind_speed", "wind_angle"):
        if v in full.data_vars and v not in levels_vars and v not in surface_vars:
            surface_vars.append(v)
    arrays = []
    stacked = _stack_and_label_variables(full, levels_vars, "met_with_levels",
                                         met_variables_dict={v: met_levels for v in levels_vars})
    if stacked is not None:
        arrays.append(stacked)
    stacked = _stack_and_label_variables(full, surface_vars, "surface_met")
    if stacked is not None:
        arrays.append(stacked)

    # 3. topography of the domain, binned (the loader's static "topog" channel of the window)
    if "topog" in static_variables:
        topo = data.topog_file["surface_altitude"]
        for dim in ("lat", "lon"):
            if not topo.indexes[dim].is_monotonic_increasing:
                topo = topo.sortby(dim)
        topo = topo.sel(lat=lats, lon=lons, method="nearest").transpose("lat", "lon").values
        binned = bin_means(topo, lat_edges, lon_edges)
        static = xr.Dataset({"topog": (("fp_time", "lat", "lon"), np.broadcast_to(binned, (len(fp_times),) + binned.shape))},
                            coords={"fp_time": fp_times, "lat": np.arange(n_bins), "lon": np.arange(n_bins)})
        arrays.append(_stack_and_label_variables(static, ["topog"], "static"))
    if not arrays:
        raise ValueError("whole domain: no channel could be built from the requested variables")
    met_inputs = xr.concat(arrays, dim="variable_name").transpose(*_INPUT_DIMS)
    if not np.array_equal(met_inputs.fp_time.values, fp_times):
        raise ValueError("whole domain: the binned met does not have the requested footprint times")
    met_values = np.ascontiguousarray(met_inputs.values, dtype=np.float32)
    met_names = [(prefix + str(v), int(level), int(delta)) for v, level, delta in met_inputs.variable_name.values]

    # 4. the release point on the bin grid
    fp_xr = data.fp_xr.sel(time=fp_times)
    rel_values, rel_names, bins = release_channels(
        fp_xr.release_lat.values, fp_xr.release_lon.values, lats, lons, lat_edges, lon_edges)

    values = np.concatenate([met_values, rel_values], axis=-1)
    if not np.isfinite(values).all():
        raise ValueError("whole domain: the channels hold non-finite values")
    attrs = {"source": "whole_domain", "domain_cells": [int(len(lats)), int(len(lons))],
             "domain_lat": [float(lats.min()), float(lats.max())], "domain_lon": [float(lons.min()), float(lons.max())],
             "bins": [n_bins, n_bins], "cells_per_bin_lat": [int(np.diff(lat_edges).min()), int(np.diff(lat_edges).max())],
             "cells_per_bin_lon": [int(np.diff(lon_edges).min()), int(np.diff(lon_edges).max())],
             "time_deltas": time_deltas}
    if verbose:
        dlat, dlon = float(np.abs(np.diff(lats)).mean()), float(np.abs(np.diff(lons)).mean())
        print(f"whole domain: {len(lats)} x {len(lons)} cells (lat {lats.min():.1f}..{lats.max():.1f}, lon "
              f"{lons.min():.1f}..{lons.max():.1f}) in {n_bins} x {n_bins} bins of "
              f"{attrs['cells_per_bin_lat'][0]}-{attrs['cells_per_bin_lat'][1]} x "
              f"{attrs['cells_per_bin_lon'][0]}-{attrs['cells_per_bin_lon'][1]} cells "
              f"({attrs['cells_per_bin_lat'][0] * dlat:.2f}-{attrs['cells_per_bin_lat'][1] * dlat:.2f} deg x "
              f"{attrs['cells_per_bin_lon'][0] * dlon:.2f}-{attrs['cells_per_bin_lon'][1] * dlon:.2f} deg): "
              f"{len(met_names)} met / topography channels + {len(rel_names)} release channels for "
              f"{len(fp_times)} samples; releases in {len(np.unique(bins, axis=0))} distinct bins")
    return _as_inputs(values, met_names + rel_names, fp_times, attrs=attrs)


class DomainGridHook:
    """``inputs_hook`` of ``load_GATES_month_with_bg``: builds the whole-domain channels of the
    month from the loader object and keeps them (``take``) for ``apply_input_domain``; the window
    inputs are returned unchanged (the domain grid may not have the loaded window's size)."""

    def __init__(self, settings, input_variables, verbose=True):
        self.settings = dict(settings)
        self.input_variables = dict(input_variables)
        self.verbose = verbose
        self.domain = None

    def __call__(self, inputs, data):
        self.domain = domain_channels(data, inputs.fp_time.values, self.settings, self.input_variables,
                                      verbose=self.verbose)
        return inputs

    def take(self):
        """The channels of the last loaded month (once)."""
        if self.domain is None:
            raise RuntimeError("whole domain: the loader did not call the inputs hook for this month")
        domain, self.domain = self.domain, None
        return domain

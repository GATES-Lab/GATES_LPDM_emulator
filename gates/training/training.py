#from pyexpat import model

#from model.forecast import GraphSatelliteForecaster


import torch.optim as optim
import time
import traceback
import warnings
# from datetime import datetime
# import json
# import argparse
# from pathlib import Path

# import random
# import yaml

# import sys
# import pickle
# import random

import numpy as np
import torch
import os
os.environ["HDF5_USE_FILE_LOCKING"] = "FALSE"


import xarray as xr

from pathlib import Path

import wandb

from gates.model.forecast import GraphSatelliteForecaster


from gates import LoadSquareSatelliteData
import gates.data.datasets as gates_datasets
from gates.data.datasets import get_square_satellite_inputs_v2
import gates.evaluation.metrics as gates_metrics
import gates.evaluation.loss_functions as gates_losses

from .training_helperfuns import EarlyStopping, write_to_file #save_wandb_artifact, 

from .training_dataclasses import ModelContext

def _merge_datapath_args(data_parameters, datapath_args):
    """Merge the ``data_dirs`` path overrides into the data-loading parameters.

    Paths can be set both in the load block (e.g. ``train_load_data``) and in the
    top-level ``data_dirs`` (via ``PathContext.resolve_datapath_args``). Passing both
    to ``LoadSquareSatelliteData`` would give it the same keyword twice, so they are
    merged here. ``met_args`` and ``topog_args`` are merged key by key, and
    ``fp_datadir`` is replaced; in all cases ``datapath_args`` wins.

    Args:
        data_parameters (dict): Data-loading parameters. Not modified.
        datapath_args (dict): Path overrides from ``resolve_datapath_args``, with any
            of "fp_datadir", "met_args" and "topog_args". Not modified.

    Returns:
        dict: A copy of ``data_parameters`` with the path overrides merged in.
    """
    merged = dict(data_parameters)
    for key in ("met_args", "topog_args"):
        if key in datapath_args:
            merged[key] = {**merged.get(key, {}), **datapath_args[key]}
    if "fp_datadir" in datapath_args:
        merged["fp_datadir"] = datapath_args["fp_datadir"]
    return merged


def load_GATES_data(data_parameters, input_variables, datapath_args = {}, verbose=True):
    """Load a satellite dataset and its met inputs for the GATES model.

    Args:
        data_parameters (dict): Parameters forwarded to ``LoadSquareSatelliteData``
            for loading a single year/month of data.
        input_variables (dict): Variable extraction settings forwarded to
            ``get_square_satellite_inputs_v2``.
        datapath_args (dict, optional): Additional arguments required for data
            loading, such as file paths; merged into ``data_parameters`` (see
            ``_merge_datapath_args``). Defaults to {}.
        verbose (bool, optional): If True, prints verbose output during data loading.
            Defaults to True.

    Returns:
        tuple:
            - data (LoadSquareSatelliteData): The loaded data object.
            - inputs (xr.DataArray): Met inputs of shape (fp_time, lat, lon, variable_name).
    """
    data_parameters = _merge_datapath_args(data_parameters, datapath_args)

    data = LoadSquareSatelliteData(**data_parameters, verbose=verbose)

    inputs, data = get_square_satellite_inputs_v2(data, **input_variables, verbose=verbose)

    return data, inputs

def _normalise_month(m):
    """Convert int or str month to zero-padded two-character string, e.g. 1 -> '01'.

    Args:
        m (int or str): Month to normalise.

    Returns:
        str: Zero-padded two-character month string.
    """
    return f"{int(m):02d}"


def _resolve_years_months(data_parameters):
    """Extract year/years and month/months from data_parameters.

    Args:
        data_parameters (dict): Recognised keys:

            - year (int or str): Single year.
            - years (list[int or str]): Multiple years (alternative to ``year``).
            - month (int, str, or None): Single month, or None meaning all 12.
            - months (list[int or str]): Explicit list of months (alternative to ``month``).

    Returns:
        tuple: ``(years_list, months_list)`` with months as zero-padded strings.

    Raises:
        ValueError: If ``data_parameters`` contains neither "year" nor "years".
    """
    if "years" in data_parameters:
        years = data_parameters["years"]
        years = list(years) if isinstance(years, (list, tuple)) else [years]
    elif "year" in data_parameters:
        year = data_parameters["year"]
        years = list(year) if isinstance(year, (list, tuple)) else [year]
    else:
        raise ValueError("data_parameters must contain 'year' or 'years'")

    if "months" in data_parameters:
        months = [_normalise_month(m) for m in data_parameters["months"]]
    elif data_parameters.get("month") is not None:
        m = data_parameters["month"]
        months = [_normalise_month(mm) for mm in m] if isinstance(m, (list, tuple)) else [_normalise_month(m)]
    else:
        months = [f"{m:02d}" for m in range(1, 13)]

    return years, months

def setup_dynamic_edges(dynamic_wind=True, dynamic_latlon=False, wind_tuples=None, latlon_tuples=None, input_names=None, dynamic_earthdistance=False):
    """Prepare the input dictionary to pass to GraphSatelliteForecaster relating to the mesh edges attributes.

    Args:
        dynamic_wind (bool, optional): Whether to include dynamic wind-based edges in
            the graph. If True, looks for wind feature tuples in ``input_names``
            based on ``wind_tuples``. Defaults to True.
        dynamic_latlon (bool, optional): Whether to include dynamic lat/lon-based
            edges in the graph. If True, looks for lat/lon feature tuples in
            ``input_names`` based on ``latlon_tuples``. Defaults to False.
        wind_tuples (list[tuple], optional): List of tuples specifying the names and
            positions of wind features in ``input_names``. Each tuple should be
            ``(feature_name, feature_dim, time_lag)``. If None, defaults to
            ``[("x_wind", 3, 0), ("y_wind", 3, 0)]``. Defaults to None.
        latlon_tuples (list[tuple], optional): List of tuples specifying the names
            and positions of lat/lon features in ``input_names``. Each tuple should
            be ``(feature_name, feature_dim, time_lag)``. If None, defaults to
            ``[("lat_coords", 0, 0), ("lon_coords", 0, 0)]``. Defaults to None.
        input_names (list[str], optional): Feature names corresponding to the input
            variables, used to identify the indices of wind and lat/lon features
            based on the provided tuples. Required if ``dynamic_wind`` and/or
            ``dynamic_latlon`` is enabled. Defaults to None.
        dynamic_earthdistance (bool, optional): Whether to compute dynamic earth
            distance edges based on lat/lon coordinates. Requires ``dynamic_latlon``
            to be True (if ``dynamic_latlon`` is False, this is set to False and a
            warning is printed). Defaults to False.

    Returns:
        dict: Parameters to pass to ``GraphSatelliteForecaster`` for configuring
        dynamic edges, e.g.::

            {
                "wind_mesh_edges": True,
                "wind_indices": [3, 4],
                "latlon_mesh_edges": True,
                "latlon_indices": [0, 1],
                "dynamic_earthdistance": True
            }

    Raises:
        ValueError: If ``input_names`` is None while ``dynamic_wind`` and/or
            ``dynamic_latlon`` is enabled, or if the number of resolved lat/lon
            indices is not exactly 2.
    """
    
    if (dynamic_wind or dynamic_latlon) and input_names is None:
        raise ValueError("input_names must be provided when dynamic_wind and/or dynamic_latlon is enabled")

    dynamic_edge_params = {}

    if dynamic_wind:
        if wind_tuples is None:
            wind_tuples = [("x_wind", 3, 0), ("y_wind", 3, 0)]
        elif type(wind_tuples[0]) == list:
            wind_tuples = [tuple(t) for t in wind_tuples]
        wind_indices = [i for i, name in enumerate(input_names) if name in wind_tuples]
        dynamic_edge_params["wind_mesh_edges"] = True
        dynamic_edge_params["wind_indices"] = wind_indices
    else:
        dynamic_edge_params["wind_mesh_edges"] = False

    if dynamic_earthdistance and not dynamic_latlon:
        print("Warning: dynamic_earthdistance is True but dynamic_latlon is False - earth distance edges will not be computed because lat/lon coordinates are required for this. Setting dynamic_earthdistance to False.")
        dynamic_earthdistance = False
        dynamic_edge_params["dynamic_earthdistance"] = False

    if dynamic_latlon:
        if latlon_tuples is None:
            latlon_tuples = [("lat_coords", 0, 0), ("lon_coords", 0, 0)]
        elif type(latlon_tuples[0]) == list:
            latlon_tuples = [tuple(t) for t in latlon_tuples]
        if len(latlon_tuples) != 2:
            raise ValueError(
                f"Expected exactly 2 latlon tuples [lat, lon], got {len(latlon_tuples)}: {latlon_tuples}."
            )
        # Resolve each tuple explicitly and IN ORDER so latlon_indices[0] is always
        # the lat feature and [1] the lon feature, regardless of where lat/lon sit in
        # input_names. The encoder's dynamic_earthdistance haversine (encoder.py, C2 fix)
        # reads src/dst lat from [0] and lon from [1] and silently mislabels them if the
        # order here follows input_names instead of latlon_tuples.
        name_to_idx = {}
        for i, name in enumerate(input_names):
            name_to_idx.setdefault(name, i)  # first occurrence wins
        latlon_indices = []
        for tup in latlon_tuples:
            if tup not in name_to_idx:
                raise ValueError(
                    f"latlon feature {tup} not found in input_names. "
                    f"Check that lat/lon coords are included in the inputs."
                )
            latlon_indices.append(name_to_idx[tup])
        dynamic_edge_params["latlon_mesh_edges"] = True
        dynamic_edge_params["latlon_indices"] = latlon_indices
    else:
        dynamic_edge_params["latlon_mesh_edges"] = False

    if dynamic_earthdistance:
        dynamic_edge_params["dynamic_earthdistance"] = True

    return dynamic_edge_params


def initialise_wandb_loading():
    """
    Set up W&B for logging data-loading metrics and return the shared state that
    carries the running counter/totals across multiple load_GATES_data_v2 calls.

    Call this once (after wandb.init) before loading any data, then pass the
    returned dict as `wandb_state` to every load_GATES_data_v2 call (train, test,
    each region...). Because the same dict is reused and mutated in place, the
    'loading/loaded_year' step and the running totals keep increasing instead of
    restarting at 1 on each call, so the metrics form one continuous series.

    Returns:
        dict: {"year_counter": int, "total_time": float, "total_samples": int}.
    """
    wandb.define_metric("loading/loaded_year")
    wandb.define_metric("loading/*", step_metric="loading/loaded_year")
    return {"year_counter": 1, "total_time": 0.0, "total_samples": 0}


def load_GATES_data_v2(data_parameters, input_variables, datapath_args={}, flux_args=None, verbose=True, load_into_memory=False, use_wandb=False, wandb_state=None):
    """
    Loads footprints and inputs one whole year at a time for the years specified in
    data_parameters, returning them as concatenated xarrays rather than a
    LoadSquareSatelliteData object. Meteorology is read once per year from its yearly
    Zarr store; footprints (still monthly NetCDF) are concatenated across the year.

    Args:
        data_parameters (dict): Controls which data to load. Recognised keys:
            - year  (int | str)        — single year
            - years (list[int | str])  — multiple years (alternative to year)
            - month (int | str | None) — optional single month to keep from each year
            - months (list[int | str]) — optional explicit list of months to keep
            When a single year and a single explicit month are requested, only that
            month is loaded (a fast path for month-by-month prediction; note met is
            then loaded for that month alone, so time_deltas reaching into the
            previous month are not resolved across the boundary). Otherwise the whole
            year is still loaded (so met time_deltas across month boundaries resolve)
            and then footprints/inputs are filtered to the requested months, if any.
            All other keys are forwarded to LoadSquareSatelliteData.
        input_variables (dict): Variable extraction settings forwarded to
            get_square_satellite_inputs_v2. Its 'met_variables'/'met_levels' are also
            used to populate met_args so they need not be duplicated there.
        datapath_args (dict): Path overrides merged into data_parameters before each
            yearly load (see ``_merge_datapath_args``); datapath_args takes precedence.
        verbose (bool): Print per-year progress messages. Defaults to True.
        load_into_memory (bool): If True, materialise each year's inputs and footprints
            into memory before concatenating, avoiding large cross-year Dask task graphs.
            Defaults to False.
        use_wandb (bool): If True, log per-year loading metrics (time, sample count) to
            W&B under the 'loading/*' namespace. Defaults to False.
        wandb_state (dict | None): Shared loading state from initialise_wandb_loading()
            holding the running 'year_counter' and cumulative 'total_time'/'total_samples'.
            Pass the same dict to every load call (train, test, each region) so metrics
            form one continuous series rather than restarting at 1. Mutated in place. If
            None while use_wandb is True, one is created here (metrics start from 1), so a
            standalone call still logs correctly.

    Returns:
        fp_xr (xr.Dataset): Concatenated footprints with shape (time, lat, lon).
        inputs (xr.DataArray): Concatenated met inputs with shape (fp_time, lat, lon, variable_name).
    """
    data_parameters = _merge_datapath_args(data_parameters, datapath_args)

    #load_into_memory = data_parameters.get("load_into_memory", False)
    years, months = _resolve_years_months(data_parameters)

    # A real month subset was requested only when month/months was given
    # explicitly; otherwise _resolve_years_months returns all 12 as a default and
    # we load whole years without filtering.
    requested_months = (
        [int(m) for m in months]
        if ("months" in data_parameters or data_parameters.get("month") is not None)
        else None
    )

    # Fast path: when exactly one year and one explicit month are requested (e.g.
    # month-by-month prediction), load just that month instead of the whole year.
    # Note that met is then loaded for that month alone, so time_deltas reaching
    # into the previous month are not resolved across the month boundary.
    single_month = requested_months is not None and len(years) == 1 and len(months) == 1

    base_params = {
        k: v for k, v in data_parameters.items()
        if k not in ("year", "years", "month", "months", "load_into_memory")
    }

    # Meteorology is now one Zarr store per year, so open it once per year rather
    # than once per month. Feed the met variable/level selection from the
    # `variables` section (input_variables) into met_args so it no longer has to
    # be duplicated in train_load_data.met_args; an explicit met_args entry still
    # wins. Derived vars (wind_speed/wind_angle) passed here are ignored by the
    # tolerant selection in load_meteorology and computed later downstream.
    met_args = dict(base_params.get("met_args", {}))
    met_args.setdefault("met_variables", input_variables.get("met_variables", []))
    met_args.setdefault("met_levels", input_variables.get("met_levels", []))
    base_params["met_args"] = met_args

    all_inputs = []
    all_fp_xr = []
    loading_times = {}
    failed_years = []

    # W&B loading metrics accumulate across calls (train then test, or across
    # regions) via the shared wandb_state from initialise_wandb_loading(). If the
    # caller didn't provide one, self-initialise so a standalone call still logs.
    if use_wandb and wandb_state is None:
        wandb_state = initialise_wandb_loading()

    for year in years:
        year_start = time.perf_counter()
        year_key = f"{year}"
        load_month = months[0] if single_month else None
        if verbose:
            if single_month:
                print(f"Loading year={year}, month={load_month} (single-month pass)")
            else:
                print(f"Loading year={year} (whole year in one pass)")
        year_params = {**base_params, "year": year, "month": load_month}
        try:
            data = LoadSquareSatelliteData(**year_params, verbose=verbose)

            if flux_args is not None and len(flux_args) > 0:
                # Copy so we don't mutate the caller's dict (it's the same object as
                # parameters["flux"], reused for the test load).
                flux_kwargs = dict(flux_args)
                get_flux = flux_kwargs.pop("get_flux", True)
                if get_flux:
                    try:
                        data.get_flux(**flux_kwargs)
                    except FileNotFoundError as e:
                        # A missing flux file shouldn't stop training: warn and use NaN flux,
                        # so every year still has a "flux" variable to concatenate.
                        warnings.warn(f"No flux for region '{year_params.get('region')}', year {year}: {e}\n"
                                      f"Continuing with NaN flux.")
                        data.fp_xr["flux"] = xr.full_like(data.fp_xr["fp"], np.nan, dtype="float32")

            inputs, data = get_square_satellite_inputs_v2(data, **input_variables, verbose=verbose)

            # Filter to the requested months, if any (met stays whole-year, so
            # cross-month-boundary time_deltas are already resolved).
            if requested_months is not None:
                inputs = inputs.sel(fp_time=np.isin(inputs.fp_time.dt.month, requested_months))
                data.fp_xr = data.fp_xr.sel(time=np.isin(data.fp_xr.time.dt.month, requested_months))
                selected_months = sorted(np.unique(inputs.fp_time.dt.month.values).tolist())
                print(
                    f"Filtered {year} to requested months {requested_months}; "
                    f"months present after filtering: {selected_months} "
                    f"({inputs.sizes['fp_time']} timesteps)"
                )

            if load_into_memory:
                print(f"Loading data into memory for {year} before concatenation...")
                inputs = inputs.load()
                inputs.close()
                print("and footprints...")
                data.fp_xr = data.fp_xr.load()
                data.fp_xr.close()
            all_inputs.append(inputs)
            all_fp_xr.append(data.fp_xr)

            # Close the source file handles so they don't accumulate across years.
            if hasattr(data, "met_file") and data.met_file is not None:
                data.met_file.close()
            if hasattr(data, "fp_data_full") and data.fp_data_full is not None:
                data.fp_data_full.close()

            loaded_samples = len(data.fp_xr.fp.time)

        except Exception as e:
            # Record the failure and keep going so every year's error surfaces in
            # one run, then raise after the loop (finding C5). Silently continuing
            # with loaded_samples=0 would either train on fewer years than asked
            # for, or blow up later in an opaque `xr.concat([])`.
            print(f"Error loading data for {year}: {e}")
            traceback.print_exc()
            loaded_samples = 0
            failed_years.append((year_key, repr(e)))

        elapsed_mins = (time.perf_counter() - year_start) / 60
        loading_times[year_key] = f"{elapsed_mins:.2f}mins"

        print(f"{year_key} : {loading_times[year_key]}")

        if use_wandb:
            # Running totals live in the shared state so they keep climbing across
            # calls instead of resetting; the counter drives the metric's x-axis.
            wandb_state["total_samples"] += loaded_samples
            wandb_state["total_time"] += elapsed_mins
            wandb.log({
                "loading/loaded_year": wandb_state["year_counter"],
                "loading/train_time": elapsed_mins,
                "loading/total_time": wandb_state["total_time"],
                "loading/samples_loaded": loaded_samples,
                "loading/total_samples": wandb_state["total_samples"],
            })
            wandb_state["year_counter"] += 1

    print("")
    print("")
    print("----- Loading times for each year -----")
    print("\n".join(f"{k} : {v}" for k, v in loading_times.items()))
    print("")

    if failed_years:
        summary = "; ".join(f"{yr}: {err}" for yr, err in failed_years)
        raise RuntimeError(
            f"Data loading failed for {len(failed_years)} year(s) and was not "
            f"silently skipped: {summary}"
        )

    fp_xr = xr.concat(all_fp_xr, dim="time").sortby("time")
    inputs = xr.concat(all_inputs, dim="fp_time").sortby("fp_time")

    return fp_xr, inputs


def _get_scaler(scaler_name, scaler_module=None):
    """Dynamically retrieve a scaler class from a specified module based on its name.

    Args:
        scaler_name (str): The name of the scaler class to retrieve (e.g., "XarrayScaler").
        scaler_module (module, optional): The module from which to retrieve the
            scaler class. If None, defaults to ``gates.data.datasets``. Defaults to None.

    Returns:
        type: The scaler class.

    Raises:
        ValueError: If ``scaler_name`` is not found in ``scaler_module``.
    """
    if scaler_module is None:
        scaler_module = gates_datasets

    if hasattr(scaler_module, scaler_name):
        return getattr(scaler_module, scaler_name)
    else:
        raise ValueError(f"Scaler '{scaler_name}' not found in module '{scaler_module.__name__}'")
    

def setup_input_dataset(parameters, train_inputs):
    """Build and fit an InputsDataset (scaler wrapper) for the training inputs.

    Args:
        parameters (dict): Training parameters; uses ``parameters["input_scaler"]``
            (with an optional "scaler" key naming the scaler class) and
            ``parameters["verbose"]``.
        train_inputs (xr.DataArray): Training inputs to fit/wrap.

    Returns:
        gates.data.datasets.InputsDataset: Fitted input dataset wrapper.
    """
    train_inputs = train_inputs.astype('float32')

    input_scaler_params = parameters.get("input_scaler", {})
    if input_scaler_params:
        if "scaler" in input_scaler_params:
            inputs_scaler = _get_scaler(input_scaler_params["scaler"], gates_datasets)
            # remove scaler from input_scaler_params
            input_scaler_params.pop("scaler")
        else:
            inputs_scaler = None

    input_dataset = gates_datasets.InputsDataset(train_inputs, inputs_scaler, **input_scaler_params, verbose=parameters.get("verbose", True), seed=parameters.get("seed", 34))
    input_dataset.fit()

    return input_dataset

def setup_fp_dataset(parameters, train_fps):
    """Build and fit a FootprintDataset (scaler wrapper) for the training footprints.

    Args:
        parameters (dict): Training parameters; uses ``parameters["fp_scaler"]``
            (with an optional "scaler" key naming the scaler class) and
            ``parameters["dataloader"]["nans_to_zeros"]`` (whether to add a NaN mask).
        train_fps (xr.DataArray or xr.Dataset): Training footprints to fit/wrap.

    Returns:
        gates.data.datasets.FootprintDataset: Fitted footprint dataset wrapper.
    """
    fp_scaler_params = parameters.get("fp_scaler", {})
    if fp_scaler_params:
        if "scaler" in fp_scaler_params:
            fp_scaler = _get_scaler(fp_scaler_params["scaler"], gates_datasets)
            # remove scaler from fp_scaler_params
            fp_scaler_params.pop("scaler")
        else:
            fp_scaler = None

    ## TODO add add_nan_mask option to parameter file, maybe with an alias nan_to_zero

    fp_dataset = gates_datasets.FootprintDataset(train_fps, scaler=fp_scaler, **fp_scaler_params, add_nan_mask=parameters["dataloader"].get("nans_to_zeros", True))
    fp_dataset.fit()

    return fp_dataset

def setup_GATES_dataloaders(parameters, train_inputs, train_fps, test_inputs, test_fps):
    """Scale inputs/footprints and build the train and test PyTorch dataloaders.

    Args:
        parameters (dict): Training parameters; uses ``input_scaler``, ``fp_scaler``,
            ``dataloader`` (with ``batch_size``, ``test_batch_size``,
            ``dataloader_params``, ``nans_to_zeros``), and ``verbose``.
        train_inputs (xr.DataArray): Training met inputs.
        train_fps (xr.DataArray or xr.Dataset): Training footprints.
        test_inputs (xr.DataArray): Test met inputs.
        test_fps (xr.DataArray or xr.Dataset): Test footprints.

    Returns:
        tuple:
            - train_loader (torch.utils.data.DataLoader): Training dataloader.
            - test_loader (torch.utils.data.DataLoader): Test dataloader.
            - fp_labels (list): Footprint variable labels.
            - test_scaled_fp (xr.DataArray or xr.Dataset): Scaled (and trimmed) test footprints.
            - scalers (dict): ``{"inputs_scaler", "input_names", "fp_scaler"}``.

    Raises:
        ValueError: If the footprint labels differ between the train and test sets.
    """
    if parameters.get("verbose", True):
        print(parameters.get("input_scaler"))
    input_dataset = setup_input_dataset(parameters, train_inputs)

    train_scaled_inputs = input_dataset.transform(train_inputs)
    test_scaled_inputs = input_dataset.transform(test_inputs)

    fp_dataset = setup_fp_dataset(parameters, train_fps)
    train_scaled_fp = fp_dataset.transform(train_fps)
    test_scaled_fp = fp_dataset.transform(test_fps)

    dataloader_info = parameters.get("dataloader", {})
    batch_size = dataloader_info.get("batch_size", 5)
    test_batch_size = dataloader_info.get("test_batch_size", 5)
    dataloader_params = dataloader_info.get("dataloader_params", {})
    if "prefetch_factor" in dataloader_params and dataloader_params["prefetch_factor"] == 0:
        dataloader_params["prefetch_factor"] = None 

    train_scaled_inputs, train_scaled_fp = gates_datasets.trim_to_batch_size(train_scaled_inputs, train_scaled_fp, batch_size)
    test_scaled_inputs, test_scaled_fp = gates_datasets.trim_to_batch_size(test_scaled_inputs, test_scaled_fp, test_batch_size)

    # C3 / review P2 (behind review_fixes.use_tensor_loader, default False): swap the
    # xbatcher train loader for an in-memory torch TensorDataset whose DataLoader shuffles
    # batch *composition* every epoch. Test loader stays on xbatcher for now.
    use_tensor_loader = parameters.get("review_fixes", {}).get("use_tensor_loader", False)
    # Shuffle seed for the train loader: dataloader.seed overrides the run-wide seed, so
    # shuffling randomness can be varied independently of model randomness.
    seed = dataloader_info.get("seed", parameters.get("seed", 34))
    if use_tensor_loader:
        # Resolve the requested dataloader_params into the set the tensor loader will
        # actually use, print requested-vs-used, and write it back into parameters so the
        # saved training_settings (and any re-run) reflect the real config directly.
        requested_dl_params = dict(dataloader_params)
        used_dl_params = gates_datasets.resolve_tensor_loader_params(requested_dl_params)
        print(f"[review_fixes] tensor-loader dataloader_params REQUESTED: {requested_dl_params}")
        print(f"[review_fixes] tensor-loader dataloader_params USED:      {used_dl_params}")
        print(f"[review_fixes] (batch_size={batch_size}, shuffle=True, drop_last=True, "
              f"generator_seed={seed} are set by the tensor loader itself, not via dataloader_params)")
        parameters.setdefault("dataloader", {})["dataloader_params"] = used_dl_params
        train_loader, fp_labels = gates_datasets.make_tensor_dataloader(
            train_scaled_inputs, train_scaled_fp, batch_size, shuffle=True,
            random_seed=seed, dataloader_params=used_dl_params, flatten=True)
    else:
        train_loader, fp_labels = gates_datasets.make_dataloader(train_scaled_inputs, train_scaled_fp, batch_size, randomize=True, random_seed=seed, dataloader_params=dataloader_params, flatten=True)

    #print("WAAAAAAAAAAAARNING")
    #print("Loading inputs and footprints for test set into memory!!!")
    #test_scaled_inputs.load()
    #test_scaled_fp.load()

    # num_workers=0 avoids a deadlock: the train_loader's persistent forkserver workers
    # are still alive when validation starts, and xarray's internal threading locks
    # cannot safely cross the forkserver process boundary on the first batch fetch.
    
    test_dataloader_params = {"num_workers": 0, "persistent_workers": False, "prefetch_factor": None}
    print("SPECIAL TEST PARAMS", test_dataloader_params)
    # test_dataloader_params = {**dataloader_params, "persistent_workers": False}
    test_loader, fp_labels_test = gates_datasets.make_dataloader(test_scaled_inputs, test_scaled_fp, test_batch_size, randomize=False, dataloader_params=test_dataloader_params, flatten=True)

    if fp_labels != fp_labels_test:
        raise ValueError("The labels for the training and test datasets do not match - something went wrong. Please check the data loading and scaling steps to ensure consistency between train and test sets.")  

    scalers = {"inputs_scaler": input_dataset.scaler, "input_names": list(train_scaled_inputs.variable_name.values), "fp_scaler": fp_dataset.scaler}

    return train_loader, test_loader, fp_labels, test_scaled_fp, scalers


def initialise_losses():
    """Build an empty dictionary to store losses and metrics during training and evaluation.

    Returns:
        dict: Dictionary with keys "train", "test", "test_criterion",
        "metrics_transformed", "metrics_original", "metrics_fluxes_static", and
        "metrics_fluxes" (metrics against the loaded flux, appended when a "flux"
        variable is present), each initialised to empty lists/dicts ready to be
        appended to.
    """
    # Build a fresh dict with brand-new lists on every call. A shallow
    # ``metrics_dict.copy()`` would share the same list objects across keys
    # (e.g. metrics_transformed["mse"] is metrics_original["mse"]), so appends
    # through one key would corrupt the other series (finding C4).
    def new_metrics():
        return {"nmae": [], "nmae_median": [], "mse": [], "bias": [], "mae": [], "iou": [],
                "corrcoef": [],
                "iou_q25": [], "iou_q50": [], "iou_q90": [], "iou_q99": []}

    def new_flux_metrics():
        return {"corrcoef": [], "mae": [], "mean_bias": [], "r2_score": []}

    losses = {
        "train": [],
        "test": [],
        "test_criterion": {"train": [], "test": []},
        "metrics_transformed": new_metrics(),
        "metrics_original": new_metrics(),
        "metrics_fluxes_static": {
            "uniform": new_flux_metrics(),
            "checkerboard": new_flux_metrics(),
            "checkerboard_10": new_flux_metrics(),
        },
        "metrics_fluxes": new_flux_metrics(),
    }
    return losses

def calculate_losses(losses, test_outputs_xr):
    """Calculate evaluation metrics for the test outputs and store them in the losses dictionary.

    Args:
        losses (dict): Dictionary to store losses and metrics during training and
            evaluation. Generate it with ``initialise_losses()``.
        test_outputs_xr (xr.Dataset): Dataset containing the original and predicted
            footprints for the test set (``fp_original``, ``fp_pred``,
            ``fp_transformed``, ``fp_transformed_pred``), as well as any relevant
            masks (e.g. ``fp_nan_mask``) if needed for ignoring certain values in the
            metric calculations.

    Returns:
        tuple:
            - losses (dict): Copy of ``losses`` with the new metrics appended. If a
              "flux" variable is present in ``test_outputs_xr``, flux metrics are also
              appended under ``metrics_fluxes``, computed only over the timestamps
              whose flux is not all NaN. If every timestamp's flux is NaN, nothing
              is appended.
            - computed_metrics (dict): ``{"eval_metrics", "transformed_eval_metrics", "static_mf_eval_metrics"}``
              for this call only, plus ``"flux_eval_metrics"`` when flux metrics were
              computed (see above).
    """

    losses = losses.copy()  # make a copy of the losses dict to avoid modifying the original

    if "fp_nan_mask" in test_outputs_xr:
        fp_mask = test_outputs_xr.fp_nan_mask
    else:
        fp_mask = None

    computed_metrics = {}

    eval_metrics = gates_metrics.compute_footprint_metrics(
        test_outputs_xr.fp_original, test_outputs_xr.fp_pred, metrics=["iou", "mae", "mse","bias", "nmae", "nmae_median", "corrcoef", "corrcoef_log"], nonzero=False, ignore_mask=fp_mask, threshold=1e-5)

    transformed_eval_metrics = gates_metrics.compute_footprint_metrics(
        test_outputs_xr.fp_transformed, test_outputs_xr.fp_transformed_pred, metrics=["iou", "mae", "mse","bias", "nmae", "nmae_median", "corrcoef"], ignore_mask=fp_mask, threshold=0, nonzero=False)

    # quantile-thresholded IoU: whole-field IoU at a low threshold saturates on the
    # trivially-predicted footprint extent; thresholding at high quantiles of the
    # true field isolates the core, where de-blurring actually shows up.
    eval_metrics.update(gates_metrics.iou_at_quantiles(
        test_outputs_xr.fp_original, test_outputs_xr.fp_pred, ignore_mask=fp_mask))
    transformed_eval_metrics.update(gates_metrics.iou_at_quantiles(
        test_outputs_xr.fp_transformed, test_outputs_xr.fp_transformed_pred, ignore_mask=fp_mask))

    static_mf_eval_metrics = gates_metrics.compute_static_mf_metrics(test_outputs_xr.fp_original, test_outputs_xr.fp_pred)

    for metric_name, metric_value in transformed_eval_metrics.items():
        if metric_name in losses["metrics_transformed"]:
            losses["metrics_transformed"][metric_name].append(metric_value)   

    for metric_name, metric_value in eval_metrics.items():
        if metric_name in losses["metrics_original"]:
            losses["metrics_original"][metric_name].append(metric_value) 

    for flux_type, metrics in static_mf_eval_metrics.items():
        if flux_type in losses["metrics_fluxes_static"]:
            for metric_name, metric_value in metrics.items():
                if metric_name in losses["metrics_fluxes_static"][flux_type]:
                    losses["metrics_fluxes_static"][flux_type][metric_name].append(metric_value)

    flux_eval_metrics = None
    if "flux" in test_outputs_xr:
        # Flux is NaN for footprints with no flux (missing file or month). calculate_mfs
        # uses nansum, so NaN flux would silently act as zero flux: only use the
        # timestamps that have flux, and skip flux metrics if none do.
        flux = test_outputs_xr.flux
        has_flux = flux.notnull().any([d for d in flux.dims if d != "time"]).values
        if has_flux.any():
            valid_idx = np.flatnonzero(has_flux)
            flux_eval_metrics = gates_metrics.compute_flux_metrics(
                test_outputs_xr.fp_original.isel(time=valid_idx),
                test_outputs_xr.fp_pred.isel(time=valid_idx),
                flux.isel(time=valid_idx))
            for metric_name, metric_value in flux_eval_metrics.items():
                if metric_name in losses["metrics_fluxes"]:
                    losses["metrics_fluxes"][metric_name].append(metric_value)

    computed_metrics["eval_metrics"] = eval_metrics
    computed_metrics["transformed_eval_metrics"] = transformed_eval_metrics
    computed_metrics["static_mf_eval_metrics"] = static_mf_eval_metrics

    if flux_eval_metrics is not None:
        computed_metrics["flux_eval_metrics"] = flux_eval_metrics

    return losses, computed_metrics
"""
def evaluate_outputs(test_outpts, true_fp, fp_mask):
    eval_metrics = gates_metrics.compute_footprint_metrics(
    true_fp, test_outpts,
    spatial_shape=(H, W),
    ignore_mask=nan_mask,
    threshold=1e-4,   # forwarded to iou
    nonzero=False,
)"""

def loss_uses_flux(parameters):
    """Check whether the training or test loss is weighted by flux.

    Args:
        parameters (dict): Training parameters; uses ``loss_functions.criterion_params``
            and ``loss_functions.criterion_test_params``.

    Returns:
        bool: True if either has ``weight_label == "flux"``.
    """
    loss_cfg = parameters.get("loss_functions", {})
    return any((loss_cfg.get(k) or {}).get("weight_label") == "flux"
               for k in ("criterion_params", "criterion_test_params"))


def check_train_flux_for_loss(parameters, train_fps):
    """Raise if the loss is flux-weighted but some training footprints have no flux.

    A missing flux is only a warning for metrics, but a flux-weighted loss needs flux
    for every training sample. A footprint counts as having no flux when its flux is
    NaN everywhere (missing file or month, see ``load_GATES_data_v2``); NaNs in only
    some cells (e.g. out-of-domain padding) are allowed.

    Args:
        parameters (dict): Training parameters (see ``loss_uses_flux``).
        train_fps (xr.Dataset): Training footprints, dims (time, lat, lon).

    Raises:
        ValueError: If ``loss_uses_flux(parameters)`` and ``train_fps`` has no "flux"
            variable, or some timestamps have all-NaN flux.
    """
    if not loss_uses_flux(parameters):
        return
    if not isinstance(train_fps, xr.Dataset) or "flux" not in train_fps:
        raise ValueError("The loss is flux-weighted (weight_label='flux'), but the training data has no "
                         "'flux' variable. Set \"get_flux\": true in the \"flux\" block (for every region, "
                         "in multiregion training).")
    flux = train_fps["flux"]
    no_flux = flux.isnull().all([d for d in flux.dims if d != "time"])
    n_missing = int(no_flux.sum())
    if n_missing > 0:
        missing_times = train_fps.time.values[no_flux.values]
        raise ValueError(f"The loss is flux-weighted (weight_label='flux'), but {n_missing} of "
                         f"{flux.sizes['time']} training footprints have no flux (all NaN), e.g. "
                         f"{[str(t)[:10] for t in missing_times[:5]]}. Flux-weighted losses need flux "
                         f"for every training sample: check the flux files for the training years, or "
                         f"use a fixed \"flux_time\".")


def setup_GATES_model(parameters, training_ctx, paths_ctx):
    """Build the GraphSatelliteForecaster model, losses, optimizer, and early stopping for training.

    Args:
        parameters (dict): Training parameters; uses ``learning_rate``,
            ``model_parameters``, ``loss_functions`` (with ``criterion``,
            ``criterion_test``, and optional ``criterion_params``/
            ``criterion_test_params``), ``dataloader.nans_to_zeros``, ``epochs``
            (with ``patience``, ``training``, ``visualize``, ``model_save``),
            ``verbose``, ``use_wandb``, and ``model_name``.
        training_ctx (TrainingContext): Training context; uses ``grid``,
            ``n_variables``, ``dynamic_edges_params``, ``fp_labels``, and ``device``.
        paths_ctx (PathContext): Path context; uses ``model_path`` and ``model_name``
            to build the early-stopping checkpoint path.

    Returns:
        tuple:
            - model (GraphSatelliteForecaster): The (possibly CUDA-moved) model.
            - model_ctx (ModelContext): Bundled model/training objects (optimizer,
              criterion, criterion_test, early_stopping, epoch settings, etc.).
    """
    lr = parameters["learning_rate"]

    model = GraphSatelliteForecaster(training_ctx.grid, whole_world=False, feature_dim=training_ctx.n_variables, **parameters["model_parameters"], **training_ctx.dynamic_edges_params, verbose=parameters.get("verbose", False))

    loss_fn = eval(parameters["loss_functions"]["criterion"])

    if parameters["dataloader"].get("nans_to_zeros", True):
        # if nans are being converted to zeros in the dataloader, we need to pass the fp_nan_mask to the loss function so it can ignore those values in the loss calculation
        nan_mask_label = "fp_nan_mask"
    else:
        nan_mask_label = None

    criterion = loss_fn(fp_labels=training_ctx.fp_labels, nan_mask_label=nan_mask_label, **parameters["loss_functions"].get("criterion_params", {}))

    loss_fn_test = eval(parameters["loss_functions"]["criterion_test"])
    criterion_test = loss_fn_test(fp_labels=training_ctx.fp_labels, nan_mask_label=nan_mask_label, **parameters["loss_functions"].get("criterion_test_params", {}))

    optimizer = optim.AdamW(model.parameters(), lr=lr)

    early_stopping = EarlyStopping(patience=parameters["epochs"]["patience"], verbose=parameters.get("verbose", True), path=paths_ctx.model_path/f"{paths_ctx.model_name}_best.pt", use_wandb=parameters["use_wandb"], model_name=paths_ctx.model_name)

    if torch.cuda.is_available():
        model.cuda()
    
    model_ctx = ModelContext(
        model_name=parameters["model_name"],
        use_wandb=parameters["use_wandb"],
        device=training_ctx.device,
        optimizer=optimizer,
        criterion=criterion,
        criterion_test=criterion_test,
        lr=lr,
        early_stopping=early_stopping,
        epochs_num=parameters["epochs"]["training"],
        epochs_visualise=parameters["epochs"]["visualize"],
        epochs_save=parameters["epochs"]["model_save"],
        epochs_patience=parameters["epochs"]["patience"]
    )



    return model, model_ctx
    

import os
from dask.distributed import Client, LocalCluster

def make_cluster():
    """Start a local Dask cluster sized from SLURM environment variables, if enough CPUs are available.

    Reads ``SLURM_CPUS_PER_TASK`` and ``SLURM_MEM_PER_NODE`` to size the cluster,
    reserving 2 CPUs and using 80% of memory split across workers. Skips creating a
    cluster (falling back to the synchronous scheduler) if fewer than 4 CPUs are available.

    Returns:
        tuple: ``(client, cluster)`` — a ``dask.distributed.Client`` and
        ``LocalCluster``, or ``(None, None)`` if fewer than 4 CPUs are available.
    """
    n_cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", 1))
    mem_gb = int(os.environ.get("SLURM_MEM_PER_NODE", 8000)) / 1024  # MB → GB

    if n_cpus < 4:
        print("Fewer than 4 CPUs — skipping Dask cluster, using synchronous scheduler")
        return None, None

    
    n_workers = max(1, n_cpus - 2)
    mem_per_worker = f"{0.8 * mem_gb / n_workers:.1f}GB"

    print(f"{n_cpus} CPUs detected — setting up Dask cluster with {n_workers} workers")
    print(f"Memory: {mem_gb:.0f}GB total, allocating 80% → {mem_per_worker} per worker")

    cluster = LocalCluster(
        n_workers=n_workers,
        threads_per_worker=1,
        memory_limit=mem_per_worker,
        local_directory="/tmp",
    )
    client = Client(cluster)
    print(f"Dask cluster: {n_workers} workers | Dashboard: {client.dashboard_link}")
    return client, cluster
    



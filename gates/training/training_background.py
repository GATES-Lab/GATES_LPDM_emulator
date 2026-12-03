from .training import _resolve_years_months, setup_input_dataset
import time
from gates import LoadSquareSatelliteData
from gates.data.datasets import get_square_satellite_inputs_v2
import xarray as xr
import pandas as pd
import numpy as np
from gates.data.load_background_data import load_cams_data, calculate_bg
import gates.data.datasets as gates_datasets

import torch
from .training_helperfuns import EarlyStopping
import torch.optim as optim
from .training_dataclasses import ModelContext
from model.forecast import GraphSatelliteBackgroundPredictor
# gates/data/far_field.py (the optional "far_field" input block) is imported where it is used, in
# load_GATES_month_with_bg: the file is not part of this branch, and importing it here made this
# whole module (and every trainer that uses it) fail to import.


class LoadSquareSatelliteDataWithBCs(LoadSquareSatelliteData):
    """LoadSquareSatelliteData that also loads the boundary-condition
    particle_locations_* variables from the footprint files, via the
    ``load_bcs`` instance attribute checked in ``_load_footprints``."""

    def __init__(self, *args, **kwargs):
        self.load_bcs = True
        super().__init__(*args, **kwargs)


def calculate_detrending_factor(bc_file, boundary="south", height_index=1):
    """
    Compute the mean boundary condition value at a given height index, used to detrend background corrections.

    Args:
        bc_file (xarray.Dataset): CAMS boundary condition dataset containing variables 'vmr_<direction>'.
        boundary (str): Boundary direction to use (default: "south"). One of "north", "south", "east", "west".
        height_index (int): Index along the height dimension to select (default: 1).
    Returns:
        xarray.DataArray: Mean VMR value at the specified height, indexed by time.
    """
    var_name = f"vmr_{boundary[0]}"
    mean_dim = "lat" if boundary in ["east", "west"] else "lon"
    detrending_factor = bc_file[var_name].isel(height=height_index).mean(dim=mean_dim)

    return detrending_factor

def get_auxiliary_bc_data(bc_file, height_indeces=[4], verbose=True):
    """
    Extract boundary condition values at the spatial midpoint for each domain boundary at specified height indices.

    Args:
        bc_file (xarray.Dataset): CAMS boundary condition dataset containing variables 'vmr_n/s/e/w'.
        height_indeces (list[int]): Height indices to extract (default: [4]).
        verbose (bool): If True, print the extracted height levels (default: True).
    Returns:
        xarray.Dataset: Variables 'north', 'south', 'east', 'west' with coordinates 'time' and 'height_index'.
            Attribute 'heights' lists the actual height values at the selected indices.
    """
    bc_auxiliary_dict = {}
    for height_index in height_indeces:
        bc_auxiliary_dict[height_index] = {}
        var_names_dict = {"n":"north", "s":"south", "e":"east", "w":"west"}
        for direction in ["n", "s", "e", "w"]:
            var_name = f"vmr_{direction}"
            mid_index = bc_file[var_name].shape[-1] // 2
            if direction in ["n", "s"]:
                bc_auxiliary_dict[height_index][var_names_dict[direction]] = bc_file[var_name].isel(height=height_index, lon=mid_index)
            else:
                bc_auxiliary_dict[height_index][var_names_dict[direction]] = bc_file[var_name].isel(height=height_index, lat=mid_index)
    
            ## join the dict into an xarray dataset
    
        bc_auxiliary_here = xr.Dataset(bc_auxiliary_dict[height_index])
        # add height as a coordinate to the dataset
        bc_auxiliary_here = bc_auxiliary_here.assign_coords(height_index=height_index)
        bc_auxiliary_dict[height_index] = bc_auxiliary_here

    bc_auxiliary = xr.concat([bc_auxiliary_dict[height_index] for height_index in height_indeces], dim="height_index")

    bc_auxiliary.attrs["heights"] = [bc_file.height.values[height_index] for height_index in height_indeces]

    if verbose:
        print(f"Extracted boundary condition information at the midpoint of the lat and lon, for heights: {bc_auxiliary.attrs['heights']}")
    return bc_auxiliary 



class MonthLoadError(Exception):
    """The footprint / met loader could not be built for a month: the month is skipped (and reported)."""


def resolve_month_loading(data_parameters, input_variables, datapath_args={}):
    """Shared prelude of the month-by-month loaders (:func:`load_GATES_data_with_bg` and the on-disk
    month cache, ``gates/data/month_cache.py``).

    Returns:
        regions (list[str]): ``data_parameters["region"]`` as a list. More than one region (e.g.
            ``["BRAZIL", "SOUTHAMERICA"]``) loads every month once per region; all regions must
            belong to the SAME domain, because the auxiliary CAMS data is per domain and month.
        years, months (list): As resolved by ``_resolve_years_months``.
        base_params (dict): ``data_parameters`` without the year / month / region keys.
        input_variables (dict): Copy of ``input_variables`` without the "far_field" block.
        far_field_cfg (dict or None): The "far_field" block.
        datapath_args (dict): Copy of ``datapath_args`` with "met_args" merged into
            ``base_params["met_args"]``.
    """
    # Copy before the merge/pop below: callers reuse the same datapath_args for the
    # train and test loads, and popping "met_args" from the shared dict would drop
    # any met_datadir override for the second call.
    datapath_args = dict(datapath_args)
    if "met_args" in data_parameters and "met_args" in datapath_args:
        merged_met_args = {**data_parameters["met_args"], **datapath_args["met_args"]}
        data_parameters["met_args"] = merged_met_args
        datapath_args.pop("met_args")

    #load_into_memory = data_parameters.get("load_into_memory", False)
    years, months = _resolve_years_months(data_parameters)

    base_params = {
        k: v for k, v in data_parameters.items()
        if k not in ("year", "years", "month", "months", "load_into_memory", "region")
    }
    region = data_parameters.get("region", "BRAZIL")  # same default as LoadSquareSatelliteData
    regions = list(region) if isinstance(region, (list, tuple)) else [region]
    if len(set(regions)) != len(regions):
        raise ValueError(f"region lists the same region twice: {regions}")

    # Split the far-field config off ONCE, before the month loop (popping it from a copy inside
    # the loop left every month after the first without the far-field channels, and the
    # cross-month concat then filled them with NaN: jobs 6723986).
    input_variables = dict(input_variables)
    far_field_cfg = input_variables.pop("far_field", None)
    return regions, years, months, base_params, input_variables, far_field_cfg, datapath_args


# hours of meteorology to load before the first of a month on top of the largest lag: the lagged
# time is rounded to the met grid (interp_to, 3 h) and bracketed by two time stamps
LAG_MARGIN_SLACK_HOURS = 6


def lag_margin_hours(input_variables):
    """Hours of meteorology to load before the first of a month so that the lagged inputs
    (``variables.time_deltas``, hours before the footprint time) exist for the month's first
    footprints: the largest lag plus :data:`LAG_MARGIN_SLACK_HOURS`; 0 without lags. Before
    2026-10-06 a month was loaded with its own meteorology only and such footprints were dropped
    (summary sections 24 and 37)."""
    deltas = [int(d) for d in ((input_variables or {}).get("time_deltas", None) or [])]
    return max(deltas) + LAG_MARGIN_SLACK_HOURS if deltas else 0


def load_GATES_month_with_bg(region, year, month, base_params, input_variables, far_field_cfg=None,
                             datapath_args={}, detrend=True, verbose=True, load_into_memory=True,
                             use_aux_bc=True, aux_indeces=[4], inputs_hook=None):
    """Load ONE month of one region: met inputs, footprints, background and auxiliary CAMS data.

    The arguments are the outputs of :func:`resolve_month_loading`. Raises :class:`MonthLoadError`
    if the footprint / met loader cannot be built for this month; any later failure propagates.
    ``inputs_hook`` (optional): a callable ``(inputs, data) -> inputs`` run once the inputs are
    built, with the month's loader object (the whole-domain grid of ``gates/data/whole_domain.py``
    derives its channels from it); None = nothing changes.

    Returns:
        inputs (xr.DataArray): Met inputs, shape (fp_time, lat, lon, variable_name).
        fp_xr (xr.Dataset): Footprints, shape (time, lat, lon).
        background (xr.Dataset): Background corrections, shape (time,).
        aux_data (xr.Dataset or None): Auxiliary CAMS boundary data of the month.
        info (dict): ``{"domain": domain of the region (the CAMS data is per domain),
            "fp_pattern": glob pattern of the footprint files that were loaded}``.
    """
    month_params = {**base_params, "region": region, "year": year, "month": month}
    margin = lag_margin_hours(input_variables)
    if margin:
        # the loader reads this margin of meteorology before the month (gates/data/load_data.py,
        # select_month_met); not part of base_params, so the month-cache key is unchanged
        month_params["met_args"] = {**(month_params.get("met_args", None) or {}), "lag_margin_hours": margin}
    try:
        data = LoadSquareSatelliteDataWithBCs(**month_params, **datapath_args, verbose=verbose)
    except Exception as e:
        raise MonthLoadError(str(e)) from e

    # set up the inputs ("far_field" is not an argument of the inputs builder: it is
    # handled below, see gates/data/far_field.py)
    inputs, data = get_square_satellite_inputs_v2(data, **input_variables, verbose=verbose)
    if far_field_cfg:
        try:
            from gates.data.far_field import far_field_context, append_far_field_to_inputs
        except ImportError as e:
            raise ImportError('the "far_field" block of "variables" needs gates/data/far_field.py, '
                              "which is missing from this checkout") from e
        context = far_field_context(data.met_file, inputs.fp_time.values, far_field_cfg,
                                    interp_to=input_variables.get("interp_to"), verbose=verbose)
        inputs = append_far_field_to_inputs(inputs, context)
    if inputs_hook is not None:
        inputs = inputs_hook(inputs, data)


    ### load the boundary condition data for this month
    monthly_boundary = load_cams_data(data.domain, species="ch4", year=year, month=month)
    monthly_boundary.load()

    # calculate the convolution between the boundary conditions and the boundary footprints to get the background contribution to the concentrations for this month
    background = calculate_bg(data.fp_data_full, monthly_boundary)

    if detrend:
        # extract the monthly boundary condition information at the midpoint of the south domain to use as a detrending factor, and reindex to the time coordinate of the background data using forward fill
        det_factor = calculate_detrending_factor(monthly_boundary)
        det_factor_reindexed = det_factor.reindex(time=background.time, method="ffill", tolerance=pd.Timedelta("32D") )

        background = background - det_factor_reindexed

    if use_aux_bc:
        print("Getting auxiliary cams data for month")
        aux_data = get_auxiliary_bc_data(monthly_boundary, height_indeces=aux_indeces, verbose=verbose)
    else:
        aux_data = None


    if load_into_memory:
        print(f"Loading data into memory for {year}-{month} before concatenation...")
        inputs = inputs.load()
        data.fp_xr = data.fp_xr.load()
        background = background.load()
        if aux_data is not None:
            aux_data = aux_data.load()

    return inputs, data.fp_xr, background, aux_data, {"domain": data.domain, "fp_pattern": str(data.fp_datadir)}


def month_key_for(region, year, month, regions):
    """Key of a month in the loading-time summaries: "YYYY-MM", prefixed by the region only when
    several regions are loaded (single-region keys are unchanged)."""
    return f"{year}-{month}" if len(regions) == 1 else f"{region}:{year}-{month}"


def check_unique_times(times, regions):
    """Refuse a data set in which a time stamp occurs twice (the samples are identified by
    their time). Happens when the regions of a region list overlap: e.g. every footprint of the
    GOSAT-BRAZIL series is also part of the GOSAT-SOUTHAMERICA series.

    Args:
        times (np.ndarray): Time stamps of the samples, sorted.
        regions (list[str]): The regions that were loaded (for the message).
    """
    times = np.asarray(times)
    if len(times) < 2:
        return
    repeated = times[1:][np.diff(times) == np.timedelta64(0)]
    if len(repeated):
        hint = (f" The regions {list(regions)} overlap: load the one that contains the others."
                if len(regions) > 1 else "")
        raise ValueError(f"{len(repeated)} of the {len(times)} footprints have a time stamp that occurs more "
                         f"than once (first: {repeated[0]}).{hint}")
    if not np.all(np.diff(times) > np.timedelta64(0)):
        raise ValueError("the footprint times are not sorted")


def concat_months(all_inputs, all_fp_xr, all_bgs, all_aux_data):
    """Concatenate the per-month outputs of :func:`load_GATES_month_with_bg` and sort them by time.

    ``all_inputs`` may be None (the month cache assembles the inputs itself, without building the
    concatenated array). Auxiliary CAMS data is per month and domain: months that were loaded for
    several regions must be passed ONCE in ``all_aux_data``.
    """
    fp_xr = xr.concat(all_fp_xr, dim="time").sortby("time")
    inputs = None if all_inputs is None else xr.concat(all_inputs, dim="fp_time").sortby("fp_time")
    bgs = xr.concat(all_bgs, dim="time").sortby("time")
    if all_aux_data and all_aux_data[0] is not None:
        aux_data = xr.concat(all_aux_data, dim="time").sortby("time")
    else:
        aux_data = None
    return fp_xr, inputs, bgs, aux_data


def load_GATES_data_with_bg(data_parameters, input_variables, datapath_args={}, detrend=True, verbose=True, load_into_memory=True, use_aux_bc=True, aux_indeces=[4], loading_times_out=None):
    """
    Load footprints, met inputs, and background data for each year-month pair in data_parameters.

    Args:
        data_parameters (dict): Data loading parameters, must include 'years'/'year' and 'months'/'month'.
            'region' may be a list of regions of the same domain (every month is then loaded once per region).
        input_variables (dict): Keyword arguments forwarded to get_square_satellite_inputs_v2.
        datapath_args (dict): Additional kwargs forwarded to LoadSquareSatelliteData (default: {}).
        detrend (bool): If True, subtract the southern boundary midpoint value from background corrections (default: True).
        verbose (bool): If True, print loading progress (default: True).
        load_into_memory (bool): If True, materialise each month before concatenating (default: True).
        use_aux_bc (bool): If True, extract and return auxiliary boundary condition data (default: True).
        aux_indeces (list[int]): Height indices for auxiliary boundary condition extraction (default: [4]).
        loading_times_out (dict, optional): If given, filled with the per-month loading time in
            minutes as floats ({"YYYY-M": mins}), so callers can log the loading summary.
    Returns:
        fp_xr (xr.Dataset): Concatenated footprints, shape (time, lat, lon).
        inputs (xr.DataArray): Concatenated met inputs, shape (fp_time, lat, lon, variable_name).
        bgs (xr.Dataset): Concatenated background corrections, shape (time,).
        aux_data (xr.Dataset or None): Auxiliary CAMS boundary data, or None if use_aux_bc is False.
    """
    regions, years, months, base_params, input_variables, far_field_cfg, datapath_args = resolve_month_loading(
        data_parameters, input_variables, datapath_args)

    all_inputs = []
    all_fp_xr = []
    all_bgs = []
    all_aux_data = []
    loading_times = {}
    domains = set()
    aux_months = set()

    for region in regions:
        for year in years:
            for month in months:
                month_start = time.perf_counter()
                month_key = month_key_for(region, year, month, regions)
                if verbose:
                    print(f"Loading year={year}, month={month}" + (f", region={region}" if len(regions) > 1 else ""))
                try:
                    inputs, fp_xr, background, aux_data, info = load_GATES_month_with_bg(
                        region, year, month, base_params, input_variables, far_field_cfg, datapath_args,
                        detrend=detrend, verbose=verbose, load_into_memory=load_into_memory,
                        use_aux_bc=use_aux_bc, aux_indeces=aux_indeces)
                except MonthLoadError as e:
                    print(f"Error loading data for {year}-{month}: {e}")
                    elapsed_mins = (time.perf_counter() - month_start) / 60
                    loading_times[month_key] = f"{elapsed_mins:.2f}mins"
                    if loading_times_out is not None:
                        loading_times_out[month_key] = elapsed_mins
                    print(f"{month_key} : {loading_times[month_key]}")
                    continue

                domains.add(info["domain"])
                if len(domains) > 1:
                    raise ValueError(f"regions {regions} belong to different domains {sorted(domains)}: "
                                     "the auxiliary CAMS data is per domain, load them separately")

                all_inputs.append(inputs)
                all_fp_xr.append(fp_xr)
                all_bgs.append(background)
                # the auxiliary CAMS data is per (domain, month): keep it once per month
                if (year, month) not in aux_months:
                    aux_months.add((year, month))
                    all_aux_data.append(aux_data)



                elapsed_mins = (time.perf_counter() - month_start) / 60
                loading_times[month_key] = f"{elapsed_mins:.2f}mins"
                if loading_times_out is not None:
                    loading_times_out[month_key] = elapsed_mins
                print(f"{month_key} : {loading_times[month_key]}")

    print("")
    print("")
    print("----- Loading times for each month -----")
    print("\n".join(f"{k} : {v}" for k, v in loading_times.items()))
    print("")


    fp_xr, inputs, bgs, aux_data = concat_months(all_inputs, all_fp_xr, all_bgs, all_aux_data)
    if len(regions) > 1:
        check_unique_times(fp_xr.time.values, regions)
    return fp_xr, inputs, bgs, aux_data

# ---------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------

def normalize_data(outputs, norm_vals=None):
    """
    Normalise an array or xarray DataArray using provided or computed mean and std.

    Args:
        outputs (np.ndarray or xr.DataArray): Array to normalise.
        outputs_norm_vals (tuple, optional): (mean, std) to reuse from training.
            If None, mean and std are computed from outputs.

    Returns:
        normalized (np.ndarray or xr.DataArray): Normalised array, same type as input.
        norm_vals (tuple): (mean, std) used for normalisation.
    """
    if norm_vals is None:
        if isinstance(outputs, xr.DataArray):
            outputs_mean = float(outputs.mean())
            outputs_std = float(outputs.std())
        else:
            outputs_mean = np.mean(outputs)
            outputs_std = np.std(outputs)
        norm_vals = (outputs_mean, outputs_std)

    outputs_mean, outputs_std = norm_vals
    normalized_outputs = (outputs - outputs_mean) / outputs_std

    return normalized_outputs, norm_vals


def denormalize(array, mean, std):
    """
    Reverse normalisation.

    Args:
        array (np.ndarray): Normalised array.
        mean (float or np.ndarray): Mean used during normalisation.
        std (float or np.ndarray): Std used during normalisation.

    Returns:
        np.ndarray: Denormalised array.
    """
    return (array * std) + mean

def format_aux_data(auxiliary_cams, time_coord):
    """
    Reindex auxiliary CAMS data to a target time coordinate and reshape into a flat (time, aux) DataArray.

    Args:
        auxiliary_cams (xr.Dataset): Dataset with variables per boundary direction and coordinate 'height_index'.
        time_coord (xr.DataArray): Target time coordinate for forward-fill reindexing.
    Returns:
        xr.DataArray: Shape (time, aux) with aux coordinate labels formatted as 'cams_aux_<height_index>'.
    """
    auxiliary_cams = auxiliary_cams.reindex(time=time_coord, method="ffill", tolerance=pd.Timedelta("32D") )

    aux_labels = [
    f"cams_aux_{h_idx}"
    for var in auxiliary_cams.data_vars
    for h_idx in auxiliary_cams.height_index.values
    ]

    auxiliary_cams = auxiliary_cams.to_array(dim="variable")

    auxiliary_cams = auxiliary_cams.stack(aux=("variable", "height_index"))
    auxiliary_cams = auxiliary_cams.drop_vars(['aux', 'variable', 'height_index', "height", "lat","lon"])
    auxiliary_cams["aux"] = ("aux", aux_labels)

    return auxiliary_cams


def concat_auxiliary_to_inputs(scaled_inputs, auxiliary_cams):
    """
    Concatenate auxiliary CAMS features onto scaled inputs along the variable_name dimension,
    broadcasting the auxiliary values across all lat/lon grid cells.

    Args:
        scaled_inputs (xr.DataArray): Shape (fp_time, lat, lon, variable_name).
        auxiliary_cams (xr.DataArray): Shape (time, aux) with aux coordinate names.

    Returns:
        xr.DataArray: Concatenated inputs of shape (fp_time, lat, lon, variable_name)
            with aux features appended along variable_name.
    """

    

    aux_names = list(auxiliary_cams.aux.values)
    lat_size = scaled_inputs.sizes["lat"]
    lon_size = scaled_inputs.sizes["lon"]
    n_aux = len(aux_names)

    # Rename 'time' to 'fp_time' to match scaled_inputs
    aux_fp_time = auxiliary_cams.rename({"time": "fp_time"})

    # Expand (fp_time, aux) -> (fp_time, lat, lon, aux) by broadcasting
    # Use expand_dims then broadcast_to via xarray
    aux_expanded = aux_fp_time.expand_dims(
        dim={"lat": scaled_inputs.lat, "lon": scaled_inputs.lon},
    )
    # Reorder to match scaled_inputs dim order
    aux_expanded = aux_expanded.transpose("fp_time", "lat", "lon", "aux")

    # Build a MultiIndex compatible with the variable_name MultiIndex on scaled_inputs
    aux_multiindex = pd.MultiIndex.from_arrays(
        [aux_names,
         [0] * n_aux,   # levels — no pressure level for auxiliary
         [0] * n_aux],  # time_delta — no time shift for auxiliary
        names=["variable", "levels", "time_delta"]
    )
    
    # Rename aux dim to variable_name and assign the MultiIndex coordinate
    aux_expanded = aux_expanded.rename({"aux": "variable_name"})
    aux_expanded = aux_expanded.assign_coords(
       xr.Coordinates.from_pandas_multiindex(aux_multiindex, "variable_name")
    )

    return xr.concat([scaled_inputs, aux_expanded], dim="variable_name")

def normalize_boundary_data(bgs, aux_data=None, norm_vals=None):
    """
    Normalize background and auxiliary CAMS data using provided or computed mean and std.

    Args:
        bgs (xr.Dataset or np.ndarray): Background concentration data to normalize.
        aux_data (xr.DataArray or None): Auxiliary CAMS data to normalize, or None (default: None).
        norm_vals (dict or None): Dict with keys 'outputs' and optionally 'auxiliary', each a (mean, std) tuple.
            If None, statistics are computed from the data (default: None).
    Returns:
        norm_bgs: Normalized background data.
        norm_aux_data: Normalized auxiliary data, or None.
        norm_vals_out (dict): Normalization values used, with keys 'outputs' and 'auxiliary'.
    """
    if norm_vals is None:
        norm_bgs, bg_norm = normalize_data(bgs)
        if aux_data is not None:
            norm_aux_data, aux_norm = normalize_data(aux_data)
        else:
            norm_aux_data, aux_norm = None, None
    
    else:
        norm_bgs, bg_norm = normalize_data(bgs, norm_vals=norm_vals["outputs"])
        if aux_data is not None:
            norm_aux_data, aux_norm = normalize_data(aux_data, norm_vals=norm_vals["auxiliary"])
        else:
            norm_aux_data, aux_norm = None, None
        
    norm_vals_out = {"outputs": bg_norm}
    if aux_data is not None:
        norm_vals_out["auxiliary"] = aux_norm

    return norm_bgs, norm_aux_data, norm_vals_out


def setup_boundary_dataloaders(parameters, train_inputs, train_outputs, test_inputs, test_outputs,
                                train_auxiliary_cams=None, test_auxiliary_cams=None):
    """
    Scale inputs, optionally append auxiliary CAMS features, and build train/test DataLoaders.

    Args:
        parameters (dict): Full parameter dict; must include 'background_setup' and 'dataloader' keys.
        train_inputs (xr.DataArray): Training met inputs, shape (fp_time, lat, lon, variable_name).
        train_outputs (xr.DataArray): Training background targets.
        test_inputs (xr.DataArray): Test met inputs.
        test_outputs (xr.DataArray): Test background targets.
        train_auxiliary_cams (xr.DataArray or None): Auxiliary CAMS features for training (default: None).
        test_auxiliary_cams (xr.DataArray or None): Auxiliary CAMS features for test (default: None).
    Returns:
        train_loader (DataLoader): Training DataLoader with randomized batches.
        test_loader (DataLoader): Test DataLoader with fixed single-worker settings.
        scalers (dict): Dict with key 'inputs_scaler' containing the fitted input scaler.
    """
    # Scale inputs using training statistics
    
    input_dataset = setup_input_dataset(parameters, train_inputs)
    train_scaled_inputs = input_dataset.transform(train_inputs)
    test_scaled_inputs = input_dataset.transform(test_inputs)

    '''
    # Force compute after scaling — scaler may return dask-backed xarray
    print("Computing scaled inputs into memory...")
    train_scaled_inputs = train_scaled_inputs.compute() if hasattr(train_scaled_inputs, 'compute') else train_scaled_inputs
    test_scaled_inputs = test_scaled_inputs.compute() if hasattr(test_scaled_inputs, 'compute') else test_scaled_inputs
    '''
    # Append pre-normalised auxiliary CAMS features to inputs if use_baselines is True
    # the parameter file should have been updated to include the background_setup dict
    use_auxiliary_bc = parameters.get("background_setup").get("use_auxiliary_bc")

    if use_auxiliary_bc:
        train_auxiliary_cams.load()
        test_auxiliary_cams.load()
        
        print("Concatenating inputs and auxiliary cams")
        train_scaled_inputs = concat_auxiliary_to_inputs(train_scaled_inputs, train_auxiliary_cams)
        test_scaled_inputs = concat_auxiliary_to_inputs(test_scaled_inputs, test_auxiliary_cams)


    dataloader_info = parameters.get("dataloader", {})
    batch_size = dataloader_info.get("batch_size", 5)
    test_batch_size = dataloader_info.get("test_batch_size", 5)
    dataloader_params = dataloader_info.get("dataloader_params", {})

    if "prefetch_factor" in dataloader_params and dataloader_params["prefetch_factor"] == 0:
        dataloader_params["prefetch_factor"] = None
    
    # Trim to batch size
    train_scaled_inputs, train_outputs = gates_datasets.trim_to_batch_size(
        train_scaled_inputs, train_outputs, batch_size
    )
    test_scaled_inputs, test_outputs = gates_datasets.trim_to_batch_size(
        test_scaled_inputs, test_outputs, test_batch_size
    )

    train_loader = gates_datasets.make_boundary_dataloader(
        train_scaled_inputs, train_outputs,
        batch_size=batch_size,
        randomize=True,
        dataloader_params=dataloader_params,
        flatten=True
    )

    test_dataloader_params = {
        "num_workers": 0,
        "persistent_workers": False,
        "prefetch_factor": None
    }
    print("SPECIAL TEST PARAMS", test_dataloader_params)

    test_loader = gates_datasets.make_boundary_dataloader(
        test_scaled_inputs, test_outputs,
        batch_size=test_batch_size,
        randomize=False,
        dataloader_params=test_dataloader_params,
        flatten=True
    )

    # if boundary_labels_train != boundary_labels_test:
    #     raise ValueError(
    #         "The labels for the training and test boundary datasets do not match. "
    #         "Check that train and test outputs have the same structure and number of columns."
    #     )

    scalers = {"inputs_scaler": input_dataset.scaler}

    return train_loader, test_loader, scalers


def setup_boundary_model(parameters, training_ctx, paths_ctx):
    """
    Instantiate and configure the boundary model, optimizer, loss functions, and early stopping.

    Args:
        parameters (dict): Full parameter dict; must include 'model_parameters', 'loss_functions', 'epochs', and 'learning_rate'.
        training_ctx: Object with attributes grid, n_variables, aux_dim, size, and device.
        paths_ctx: Object with attributes model_path and model_name for checkpoint saving.
    Returns:
        model (nn.Module): Instantiated model, moved to CUDA if available.
        model_ctx (ModelContext): Training context with optimizer, criteria, and scheduling parameters.
    """
    lr = parameters["learning_rate"]
    
    decoder = parameters["model_parameters"].get("decoder", "conv")
    parameters["model_parameters"].pop("decoder", None)

    num_classes = parameters["model_parameters"].get("num_classes", 1)
    parameters["model_parameters"].pop("num_classes", None)
    

    model = GraphSatelliteBackgroundPredictor(
            training_ctx.grid,
            whole_world=False,
            feature_dim=training_ctx.n_variables,
            aux_dim=training_ctx.aux_dim, # this will be soon be deprecated
            num_classes=num_classes,
            input_height=training_ctx.size,
            input_width=training_ctx.size,
            **parameters["model_parameters"], decoder_type=decoder
        )

    criterion_params = parameters["loss_functions"].get("criterion_params", {})
    criterion_test_params = parameters["loss_functions"].get("criterion_test_params", {})

    loss_fn = eval(parameters["loss_functions"]["criterion"])
    loss_fn_test = eval(parameters["loss_functions"]["criterion_test"])

    
    # Simple loss like MSELoss with no spatial weighting
    criterion = loss_fn(**criterion_params)
    criterion_test = loss_fn_test(**criterion_test_params)

    optimizer = optim.AdamW(model.parameters(), lr=lr)

    early_stopping = EarlyStopping(
        patience=parameters["epochs"]["patience"],
        verbose=parameters.get("verbose", True),
        path=paths_ctx.model_path / f"{paths_ctx.model_name}_best.pt",
        use_wandb=parameters["use_wandb"],
        model_name=paths_ctx.model_name
    )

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
        epochs_visualise=parameters["epochs"].get("visualize", 5),
        epochs_save=parameters["epochs"]["model_save"],
        epochs_patience=parameters["epochs"]["patience"]
    )

    return model, model_ctx


def initialise_boundary_losses():
    """
    Initialize the loss tracking dictionary for training and evaluation.

    Returns:
        losses (dict): Dict with keys 'train' and 'test', each mapping to an empty list.
    """
    losses = {
        "train": [],
        "test": [],

    }
    return losses

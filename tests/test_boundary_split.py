"""Unit tests of the background-only trainer with a validation year (CPU, seconds):
targets (gates/data/boundary_targets.py), scalar inputs (gates/data/scalar_inputs.py), scores
(gates/evaluation/boundary_metrics.py), the parameter-file checks of
gates/training/boundary_split_data.py and the losses and epochs of
gates/training/training_boundary_split.py."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from gates.data.boundary_targets import (
    BOUNDARIES, build_targets, describe_target, n_background_columns, n_target_columns, output_names,
    split_reference, targets_to_mole_fractions,
)
from gates.evaluation.boundary_metrics import SEASONS, error_statistics, seasonal_statistics


def _contributions(n=200, seed=0):
    """Synthetic boundary contributions [mol/mol]: shares of the sensitivity x ~1800 ppb."""
    rng = np.random.default_rng(seed)
    shares = rng.dirichlet([0.3, 0.3, 2.0, 2.0], size=n) * 0.957
    mole_fraction = 1.8e-6 + rng.normal(0, 2e-8, size=(n, 4))
    return shares * mole_fraction


def _detrended_dataset(contributions, reference, dtype=np.float32):
    """What load_GATES_month_with_bg(detrend=True) returns: the reference subtracted from all five."""
    time = pd.date_range("2017-07-01", periods=len(contributions), freq="h")
    data = {b: ("time", (contributions[:, i] - reference).astype(dtype)) for i, b in enumerate(BOUNDARIES)}
    data["summed"] = ("time", (contributions.sum(axis=1) - reference).astype(dtype))
    return xr.Dataset(data, coords={"time": time})


def test_split_reference_recovers_contributions_and_reference():
    contributions, reference = _contributions(), 1.8098809e-6
    recovered, ref = split_reference(_detrended_dataset(contributions, reference))
    assert recovered.shape == contributions.shape and ref.shape == (len(contributions),)
    # float32 storage of values near 1.8e-6 mol/mol: errors of ~1e-4 ppb
    np.testing.assert_allclose(ref, reference, atol=1e-12)
    np.testing.assert_allclose(recovered, contributions, atol=1e-12)
    np.testing.assert_allclose(recovered.sum(axis=1), contributions.sum(axis=1), atol=2e-12)


def test_split_reference_rejects_backgrounds_that_are_not_detrended():
    contributions = _contributions()
    with pytest.raises(ValueError):
        split_reference(_detrended_dataset(contributions, 0.0))          # raw values: no reference
    two_months = np.where(np.arange(len(contributions)) < 100, 1.80e-6, 1.81e-6)
    ds = _detrended_dataset(contributions, 0.0)
    for b in BOUNDARIES + ("summed",):
        ds[b] = ds[b] - two_months.astype(np.float32)
    with pytest.raises(ValueError, match="varies"):
        split_reference(ds)                                              # two references in one call
    with pytest.raises(ValueError, match="no variable"):
        split_reference(_detrended_dataset(contributions, 1.8e-6).drop_vars("west"))


@pytest.mark.parametrize("num_classes, detrend, per_boundary", [
    (1, True, "none"), (1, False, "none"), (4, True, "none"), (4, True, "ratio"), (4, True, "share"), (4, False, "share"),
])
def test_targets_round_trip_and_sum(num_classes, detrend, per_boundary):
    contributions = _contributions()
    reference = np.full(len(contributions), 1.8e-6)
    kwargs = {"num_classes": num_classes, "detrend": detrend, "per_boundary_detrend": per_boundary}
    targets = build_targets(contributions, reference, **kwargs)
    assert targets.shape == (len(contributions), n_target_columns(num_classes, per_boundary))
    back = targets_to_mole_fractions(targets, reference, **kwargs)
    assert back.shape == (len(contributions), num_classes) == (len(contributions), len(output_names(num_classes)))
    # whatever the target, the outputs in mol/mol add up to the background of the sounding
    np.testing.assert_allclose(back.sum(axis=1), contributions.sum(axis=1), rtol=1e-12)
    if num_classes == 4:
        np.testing.assert_allclose(back, contributions, rtol=1e-12)
    assert isinstance(describe_target(**kwargs), str)


def test_target_definitions():
    contributions = _contributions(5)
    reference = np.full(5, 1.8e-6)
    np.testing.assert_allclose(build_targets(contributions, reference, 1, detrend=True)[:, 0],
                               contributions.sum(axis=1) - reference)
    ratio = build_targets(contributions, reference, 4, per_boundary_detrend="ratio")
    np.testing.assert_allclose(ratio, contributions / 1.8e-6)
    # the ratio targets do not change when methane grows uniformly, the raw contributions do
    grown = build_targets(contributions * 1.02, reference * 1.02, 4, per_boundary_detrend="ratio")
    np.testing.assert_allclose(grown, ratio)
    with pytest.raises(ValueError):
        build_targets(contributions, reference, 3)
    with pytest.raises(ValueError):
        build_targets(contributions, reference, 4, per_boundary_detrend="subtract")


def test_share_targets():
    """"share": the one-output target and the shares of the four boundaries in the background."""
    contributions = _contributions(50)
    reference = np.full(50, 1.8e-6)
    targets = build_targets(contributions, reference, 4, detrend=True, per_boundary_detrend="share")
    assert n_target_columns(4, "share") == 5 and n_background_columns(4, "share") == 1
    assert n_target_columns(1) == n_background_columns(1) == 1
    assert n_target_columns(4, "ratio") == n_background_columns(4, "ratio") == 4
    # column 0 is the target of the one-output model; the others are the shares
    np.testing.assert_array_equal(targets[:, :1], build_targets(contributions, reference, 1, detrend=True))
    shares = targets[:, 1:]
    assert shares.min() >= 0
    np.testing.assert_allclose(shares.sum(axis=1), 1.0, rtol=1e-12)
    np.testing.assert_allclose(shares, contributions / contributions.sum(axis=1, keepdims=True))
    # the shares do not change when methane grows uniformly
    grown = build_targets(contributions * 1.02, reference * 1.02, 4, per_boundary_detrend="share")
    np.testing.assert_allclose(grown[:, 1:], shares)
    # whatever the shares, the four outputs add up to the predicted background
    other = np.random.default_rng(5).dirichlet([1, 1, 1, 1], size=50)
    back = targets_to_mole_fractions(np.concatenate([targets[:, :1] + 3e-9, other], axis=1), reference, 4,
                                     per_boundary_detrend="share")
    np.testing.assert_allclose(back.sum(axis=1), contributions.sum(axis=1) + 3e-9, rtol=1e-12)
    np.testing.assert_allclose(back, (contributions.sum(axis=1) + 3e-9)[:, None] * other, rtol=1e-12)
    # float32 noise below zero is not a share
    noisy = contributions.copy()
    noisy[0, 0] = -1e-13
    assert build_targets(noisy, reference, 4, per_boundary_detrend="share")[0, 1] == 0.0
    # logits are refused: the softmax belongs before targets_to_mole_fractions
    with pytest.raises(ValueError, match="shares"):
        targets_to_mole_fractions(np.concatenate([targets[:, :1], np.log(shares)], axis=1), reference, 4,
                                  per_boundary_detrend="share")
    with pytest.raises(ValueError, match="no background"):
        build_targets(np.zeros((2, 4)), reference[:2], 4, per_boundary_detrend="share")


def test_year_fraction_and_scalar_inputs():
    from gates.data.scalar_inputs import build_scalar_inputs, check_scalar_inputs, scalar_labels, year_fraction

    times = np.array(["2015-01-01T00:00", "2015-07-02T12:00", "2016-07-02T00:00", "2016-12-31T23:59:59"],
                     dtype="datetime64[ns]")
    fraction = year_fraction(times)
    # the middle of 2015 (365 days) is 2 July 12:00, that of 2016 (366 days) is 2 July 00:00
    assert fraction[0] == 0.0 and fraction[1] == pytest.approx(0.5) and fraction[2] == pytest.approx(0.5)
    assert 0.9999 < fraction[3] < 1.0

    lat, lon = np.array([-30.0, -10.0, 0.0, 5.0]), np.array([-70.0, -60.0, -50.0, -40.0])
    names = ["release_lat", "release_lon", "day_of_year"]
    values, labels, norm = build_scalar_inputs(names, times, lat, lon)
    assert labels == scalar_labels(names) == ["release_lat", "release_lon", "sin_day_of_year", "cos_day_of_year"]
    assert values.shape == (4, 4)
    np.testing.assert_allclose(values[:, :2].mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(values[:, :2].std(axis=0), 1.0)
    np.testing.assert_allclose(values[:, 2:], np.column_stack([np.sin(2 * np.pi * fraction), np.cos(2 * np.pi * fraction)]))
    assert values[0, 2] == 0.0 and values[0, 3] == 1.0                      # 1 January
    assert norm == {"release_lat": [pytest.approx(lat.mean()), pytest.approx(lat.std())],
                    "release_lon": [pytest.approx(lon.mean()), pytest.approx(lon.std())]}
    # another split is standardised with the values fitted on the training split
    other, _, used = build_scalar_inputs(names, times[:2], lat[:2] + 1.0, lon[:2], norm_vals=norm)
    np.testing.assert_allclose(other[:, 0], (lat[:2] + 1.0 - lat.mean()) / lat.std())
    assert used == norm
    season, season_labels, season_norm = build_scalar_inputs(["day_of_year"], times, lat, lon)
    assert season_labels == ["sin_day_of_year", "cos_day_of_year"] and season_norm == {} and season.shape == (4, 2)
    assert build_scalar_inputs([], times, lat, lon)[0].shape == (4, 0)

    for bad in (["latitude"], ["release_lat", "release_lat"], "release_lat"):
        with pytest.raises(ValueError):
            check_scalar_inputs(bad)
    with pytest.raises(ValueError, match="no normalisation"):
        build_scalar_inputs(names, times, lat, lon, norm_vals={"release_lat": [0.0, 1.0]})
    with pytest.raises(ValueError, match="does not vary"):
        build_scalar_inputs(["release_lat"], times, np.zeros(4), lon)
    with pytest.raises(ValueError, match="finite"):
        build_scalar_inputs(["release_lat"], times, np.array([np.nan, 0.0, 0.0, 1.0]), lon)


def test_error_statistics_identities():
    rng = np.random.default_rng(1)
    true = rng.normal(0, 20, 1000)
    pred = true + rng.normal(-1.5, 6, 1000)
    s = error_statistics(pred, true)
    assert s["n"] == 1000
    assert s["rmse"] ** 2 == pytest.approx(s["bias"] ** 2 + s["sigma"] ** 2)
    assert s["bias"] == pytest.approx(np.mean(pred - true))
    assert 0 < s["r2"] < 1
    assert error_statistics(true, true)["rmse"] == 0 and error_statistics(true, true)["r2"] == 1
    assert error_statistics([], [])["n"] == 0
    with pytest.raises(ValueError):
        error_statistics([np.nan], [1.0])


def test_seasonal_statistics_covers_every_sample_once():
    times = pd.date_range("2017-01-01", "2017-12-31", freq="6h").values
    rng = np.random.default_rng(2)
    true = rng.normal(size=len(times))
    out = seasonal_statistics(times, true + 1.0, true)
    assert set(out) == {"annual", *SEASONS}
    assert sum(out[s]["n"] for s in SEASONS) == out["annual"]["n"] == len(times)
    assert all(out[s]["bias"] == pytest.approx(1.0) for s in out)


def test_parameter_file_checks():
    from gates.training.boundary_split_data import drop_rules, kept_channels, split_specs

    names = [("x_wind", 3, 0), ("wind_speed", 3, 0), ("wind_speed", 9, 0), ("wind_speed", 9, 6), ("topog", 0, 0)]
    rules = drop_rules({"input_channels": {"drop": [{"variable": "wind_speed", "levels": [9]}]}})
    assert kept_channels(names, rules) == [0, 1, 4]
    assert kept_channels(names, drop_rules({})) == [0, 1, 2, 3, 4]
    assert kept_channels(names, [{"variable": "wind_speed", "levels": None}]) == [0, 4]
    with pytest.raises(ValueError, match="no cached channel"):
        kept_channels(names, [{"variable": "wind_angle", "levels": None}])
    # a pattern drops every variable it matches: one coarse context grid of input_domain
    grids = names + [("ctx100_x_wind", 3, 0), ("ctx100_topog", 0, 0), ("ctx150_x_wind", 3, 0), ("ctx150_x_wind", 9, 0)]
    assert kept_channels(grids, drop_rules({"input_channels": {"drop": [{"variable": "ctx150_*"}]}})) == [0, 1, 2, 3, 4, 5, 6]
    assert kept_channels(grids, drop_rules({"input_channels": {"drop": [{"variable": "ctx*"}]}})) == [0, 1, 2, 3, 4]
    assert kept_channels(grids, [{"variable": "ctx1?0_x_wind", "levels": [3]}]) == [0, 1, 2, 3, 4, 6, 8]
    with pytest.raises(ValueError, match="no cached channel"):
        kept_channels(grids, [{"variable": "ctx200_*", "levels": None}])

    def specs(val_years):
        return {"cached_months": {"train": {"dir": "a", "years": ["2013", 2014], "every": 3},
                                  "val": {"dir": "b", "years": val_years}, "test": {"dir": "a", "years": ["2017"]}}}
    out = split_specs(specs(["2016"]))
    assert out["train"]["years"] == ["2013", "2014"] and out["train"]["every"] == 3 and out["val"]["every"] == 1
    assert out["test"]["months"] == [f"{m:02d}" for m in range(1, 13)]
    with pytest.raises(ValueError, match="share the year"):
        split_specs(specs(["2014"]))            # a validation year that is also a training year
    with pytest.raises(ValueError):
        split_specs({"cached_months": {"train": {"dir": "a", "years": ["2013"]}}})
    # extra_dirs: other cache directories of the same split
    assert out["train"]["extra_dirs"] == []
    two = specs(["2016"])
    two["cached_months"]["train"]["extra_dirs"] = ["c"]
    assert split_specs(two)["train"]["extra_dirs"] == ["c"]
    two["cached_months"]["train"]["extra_dirs"] = ["c", "a"]
    with pytest.raises(ValueError, match="named twice"):
        split_specs(two)
    two["cached_months"]["train"]["extra_dirs"] = "c"
    with pytest.raises(ValueError, match="a list of cache directories"):
        split_specs(two)


def _write_test_cache(cache_dir, data, freq=1, freq_offset=0, time_deltas=(6,)):
    """A month cache with the soundings ``[freq_offset::freq]`` of each month of ``data`` (what the
    loader keeps of a month), written with MonthCache.write. Returns its directory."""
    from gates.data.month_cache import MonthCache

    load = {"freq": freq, "size": 3}
    if freq_offset:
        load["freq_offset"] = freq_offset
    config = {"region": "TESTREGION", "load_data": load, "variables": {"time_deltas": list(time_deltas)},
              "background": {"detrend": True, "use_aux_bc": False, "aux_indeces": None}}
    cache = MonthCache(cache_dir, "TESTREGION", config)
    index = pd.MultiIndex.from_tuples([("x_wind", 3, 0), ("x_wind", 3, 6), ("ctx150_x_wind", 3, 0), ("topog", 0, 0)],
                                      names=["variable", "levels", "time_delta"])
    months = pd.DatetimeIndex(data["times"]).month
    for month in sorted(set(months)):
        rows = np.flatnonzero(months == month)[freq_offset::freq]
        times = data["times"][rows]
        inputs = xr.DataArray(data["inputs"][rows], dims=("fp_time", "lat", "lon", "variable_name"),
                              coords={"fp_time": times, "lat": np.arange(3), "lon": np.arange(3)})
        inputs = inputs.assign_coords(xr.Coordinates.from_pandas_multiindex(index, "variable_name"))
        fp = xr.Dataset({"fp": (("time", "lat", "lon"), np.zeros((len(rows), 3, 3), dtype=np.float32))},
                        coords={"time": times, "release_lat": ("time", data["lat"][rows]), "release_lon": ("time", data["lon"][rows]),
                                "lat_coords": (("time", "lat"), data["lat"][rows, None] + np.arange(-1, 2) * 0.25),
                                "lon_coords": (("time", "lon"), data["lon"][rows, None] + np.arange(-1, 2) * 0.35)})
        reference = data["reference"][rows]         # one reference per month
        background = {b: ("time", (data["contributions"][rows, i] - reference).astype(np.float32)) for i, b in enumerate(BOUNDARIES)}
        background["summed"] = ("time", (data["contributions"][rows].sum(axis=1) - reference).astype(np.float32))
        cache.write("2015", f"{month:02d}", inputs, fp, xr.Dataset(background, coords={"time": times}), None,
                    {"domain": "TEST", "fp_pattern": str(cache_dir / "no_footprint_file*.nc")})
    return cache.dir


def test_a_split_merged_from_two_cache_directories_is_the_split_of_every_sounding(tmp_path):
    """cached_months.<split>.extra_dirs: the two halves of a freq 2 build (freq_offset 0 and 1)
    give the split of the freq 1 build, sounding for sounding and in time order."""
    from gates.training.boundary_split_data import load_split, open_split_caches, split_specs

    rng = np.random.default_rng(11)
    n = 23                                              # odd, and an odd number in January
    times = np.sort(np.datetime64("2015-01-01T00:00") + rng.choice(59 * 24 * 60, size=n, replace=False).astype("timedelta64[m]"))
    times = times.astype("datetime64[ns]")
    january = pd.DatetimeIndex(times).month == 1
    data = {"times": times, "inputs": rng.normal(size=(n, 3, 3, 4)).astype(np.float32),
            "contributions": _contributions(n, seed=3), "reference": np.where(january, 1.80e-6, 1.81e-6),
            "lat": rng.uniform(-35, 7, n), "lon": rng.uniform(-75, -33, n)}
    full = _write_test_cache(tmp_path, data)
    even = _write_test_cache(tmp_path, data, freq=2)
    odd = _write_test_cache(tmp_path, data, freq=2, freq_offset=1)
    assert len({full, even, odd}) == 3

    def spec(directory, extra=None):
        train = {"dir": str(directory), "years": ["2015"], "months": ["01", "02"]}
        if extra is not None:
            train["extra_dirs"] = [str(d) for d in extra]
        return split_specs({"cached_months": {"train": train, "val": {"dir": "v", "years": ["2016"]},
                                              "test": {"dir": "t", "years": ["2017"]}}})["train"]

    background = {"use_auxiliary_bc": False, "auxilary_bc_levels": [4, 5, 6, 7]}
    whole = load_split("train", spec(full), background, verbose=False)
    half = load_split("train", spec(even), background, verbose=False)
    assert len(whole) == n and len(half) == int(january.sum() + 1) // 2 + int((~january).sum() + 1) // 2
    np.testing.assert_array_equal(whole.inputs, data["inputs"].reshape(n, 9, 4))

    for extra, shared in (([odd], False), ([odd], True)):
        merged = load_split("train", spec(even, extra), background, verbose=False, shared=shared)
        np.testing.assert_array_equal(merged.times, whole.times)
        np.testing.assert_array_equal(merged.inputs, whole.inputs)
        np.testing.assert_array_equal(merged.release_lat, whole.release_lat)
        np.testing.assert_array_equal(merged.release_lon, whole.release_lon)
        np.testing.assert_array_equal(merged.grid_fp.lat_coords.values, whole.grid_fp.lat_coords.values)
        np.testing.assert_array_equal(merged.grid_fp.time.values, whole.times)
        # the reference of a month is recovered from the float32 values of the soundings of one
        # cached month, so the two halves and the whole month agree to rounding only
        # (1e-12 mol/mol = 0.001 ppb; the test found 1.4e-14)
        np.testing.assert_allclose(merged.contributions, whole.contributions, rtol=0, atol=1e-12)
        np.testing.assert_allclose(merged.reference, whole.reference, rtol=0, atol=1e-12)
        assert merged.months == whole.months == [["2015", "01", int(january.sum()), int(january.sum())],
                                                  ["2015", "02", int((~january).sum()), int((~january).sum())]]
        assert (merged.inputs_tensor is not None) == shared
    # the order of the directories does not matter, and the channels are still chosen by name
    swapped = load_split("train", spec(odd, [even]), background, rules=[{"variable": "ctx150_*", "levels": None}], verbose=False)
    np.testing.assert_array_equal(swapped.times, whole.times)
    np.testing.assert_array_equal(swapped.inputs, whole.inputs[:, :, [0, 1, 3]])

    # a sounding in two directories, and directories that were loaded differently, are refused
    with pytest.raises(ValueError, match="overlap"):
        load_split("train", spec(full, [even]), background, verbose=False)
    other = _write_test_cache(tmp_path, data, freq=2, freq_offset=1, time_deltas=(6, 12))
    with pytest.raises(ValueError, match="loaded differently"):
        open_split_caches(spec(even, [other]))


def test_scale_inputs_matches_the_scaler_transform():
    """The in-place, per-channel scaling of the trainer gives the values of DefaultInputsScaler.transform."""
    import gates.data.datasets as gates_datasets
    from gates.training.boundary_split_data import BoundarySplit, scale_inputs

    rng = np.random.default_rng(3)
    names = [("x_wind", 3, 0), ("x_wind", 3, 6), ("x_wind", 9, 0), ("x_wind", 9, 6),
             ("air_pressure", 3, 0), ("air_pressure", 3, 6), ("topog", 0, 0), ("lat_coords", 0, 0)]
    n, n_lat, n_lon = 37, 4, 5
    data = (rng.normal(size=(n, n_lat, n_lon, len(names))) * [3, 3, 8, 8, 5e3, 5e3, 900, 20]
            + [1, 1, -2, -2, 9e4, 9e4, 400, -15]).astype(np.float32)
    times = pd.date_range("2014-01-01", periods=n, freq="h").values
    mindex = pd.MultiIndex.from_tuples(names, names=["variable", "levels", "time_delta"])
    inputs = xr.DataArray(data, dims=("fp_time", "lat", "lon", "variable_name"),
                          coords={"fp_time": times, "lat": np.arange(n_lat), "lon": np.arange(n_lon)})
    inputs = inputs.assign_coords(xr.Coordinates.from_pandas_multiindex(mindex, "variable_name"))

    scaler = gates_datasets.DefaultInputsScaler(verbose=False)
    scaler.fit(inputs)
    expected = scaler.transform(inputs).transpose("fp_time", "lat", "lon", "variable_name").values.astype(np.float32)

    split = BoundarySplit(name="train", spec={}, config={}, months=[], times=times, contributions=None, reference=None,
                          aux=None, aux_labels=[], release_lat=None, release_lon=None,
                          header=inputs.isel(fp_time=slice(0, 0)), grid_fp=None,
                          inputs=data.reshape(n, n_lat * n_lon, len(names)).copy())
    scale_inputs(scaler, split, threads=3)
    assert split.scaled
    np.testing.assert_array_equal(split.inputs.reshape(expected.shape), expected)
    assert abs(float(split.inputs[..., 0].mean())) < 0.3 and 0.0 <= split.inputs[..., 6].min() <= split.inputs[..., 6].max() <= 1.0
    with pytest.raises(ValueError, match="already scaled"):
        scale_inputs(scaler, split)


# ---------------------------------------------------------------
# Scalar inputs and the "share" target in the trainer
# ---------------------------------------------------------------

def _small_split(n=6, with_aux=True):
    from gates.training.boundary_split_data import BoundarySplit

    rng = np.random.default_rng(8)
    return BoundarySplit(
        name="val", spec={}, config={}, months=[], times=pd.date_range("2016-03-01", periods=n, freq="37D").values,
        contributions=_contributions(n), reference=np.full(n, 1.8e-6),
        aux=1.8e-6 + rng.normal(0, 2e-8, size=(n, 3)) if with_aux else None, aux_labels=["a", "b", "c"] if with_aux else [],
        release_lat=rng.uniform(-35, 7, n), release_lon=rng.uniform(-75, -33, n), header=None, grid_fp=None)


def test_inputs_in_shared_memory():
    import torch
    from gates.training.boundary_split_data import new_shared_array
    from gates.training.training_boundary_split import split_tensors

    tensor, array = new_shared_array((7, 6, 3))
    assert tensor.is_shared() and tensor.dtype == torch.float32 and array.shape == (7, 6, 3)
    array[...] = np.arange(7 * 6 * 3, dtype=np.float32).reshape(7, 6, 3)
    assert float(tensor[6, 5, 2]) == 7 * 6 * 3 - 1                            # the array is a view of the tensor

    # split_tensors hands on the shared tensor of the inputs instead of an unshared view of it
    split = _small_split()
    split.inputs_tensor, split.inputs = new_shared_array((6, 4, 2))
    split.inputs[...] = 0.5
    split.scaled = True
    norm_vals = {"outputs": [-5e-8, 2e-8], "auxiliary": [1.8e-6, 2e-8]}
    tensors = split_tensors(split, norm_vals, {"num_classes": 1, "detrend": True, "per_boundary_detrend": "none"})
    assert tensors["x"] is split.inputs_tensor and tensors["x"].is_shared()
    # the auxiliary CAMS values are standardised as cached (only the targets are detrended)
    assert torch.allclose(tensors["aux"], torch.from_numpy(((split.aux - 1.8e-6) / 2e-8).astype(np.float32)))


def test_auxiliary_values_append_the_scalar_inputs():
    from gates.data.scalar_inputs import build_scalar_inputs
    from gates.training.training_boundary_split import auxiliary_values, resolve_background_setup, scalar_inputs_of

    split = _small_split()
    names = ["release_lat", "day_of_year"]
    scalars, _, fitted = build_scalar_inputs(names, split.times, split.release_lat, split.release_lon)
    norm_vals = {"auxiliary": [1.8e-6, 2e-8], "scalars": fitted}
    out = auxiliary_values(split, norm_vals, names)
    assert out.shape == (6, 3 + 1 + 2)
    np.testing.assert_allclose(out[:, :3], (split.aux - 1.8e-6) / 2e-8)          # CAMS values first, as before
    np.testing.assert_allclose(out[:, 3:], scalars)
    np.testing.assert_allclose(auxiliary_values(split, norm_vals), (split.aux - 1.8e-6) / 2e-8)
    without = _small_split(with_aux=False)
    assert auxiliary_values(without, norm_vals) is None
    assert auxiliary_values(without, norm_vals, ["day_of_year"]).shape == (6, 2)
    with pytest.raises(ValueError, match="no normalisation"):
        auxiliary_values(split, {"auxiliary": [1.8e-6, 2e-8]}, names)        # fitted values are required

    parameters = {"background_setup": {"scalar_inputs": ["release_lon"]}}
    assert resolve_background_setup(parameters)["scalar_inputs"] == ["release_lon"]
    assert scalar_inputs_of(parameters) == ["release_lon"]
    assert resolve_background_setup({})["scalar_inputs"] == []
    assert scalar_inputs_of({"background_setup": {"detrend": True}}) == []     # a run saved before they existed
    with pytest.raises(ValueError):
        resolve_background_setup({"background_setup": {"scalar_inputs": ["doy"]}})


def test_share_outputs_become_contributions_that_add_up_to_the_background():
    from gates.training.training_boundary_split import mole_fractions, normalise_targets

    contributions = _contributions(40)
    reference = np.full(40, 1.8e-6)
    settings = {"num_classes": 4, "detrend": True, "per_boundary_detrend": "share"}
    targets = build_targets(contributions, reference, **settings)
    norm_vals = {"outputs": [float(targets[:, 0].mean()), float(targets[:, 0].std())]}
    y = normalise_targets(targets, norm_vals, settings)
    assert abs(y[:, 0].mean()) < 1e-9 and y[:, 0].std() == pytest.approx(1.0)
    np.testing.assert_array_equal(y[:, 1:], targets[:, 1:])                    # shares are not standardised
    # a network that returns the normalised background and logits = log(shares) + any constant
    perfect = np.concatenate([y[:, :1], np.log(targets[:, 1:]) + 0.7], axis=1)
    np.testing.assert_allclose(mole_fractions(perfect, norm_vals, reference, settings), contributions, rtol=1e-9)
    # whatever the logits, the four outputs add up to the predicted background
    rng = np.random.default_rng(4)
    wild = np.concatenate([y[:, :1], rng.normal(size=(40, 4)) * 50.0], axis=1)
    np.testing.assert_allclose(mole_fractions(wild, norm_vals, reference, settings).sum(axis=1),
                               contributions.sum(axis=1), rtol=1e-12)
    # "ratio": every column is standardised and denormalised, as before
    ratio = {"num_classes": 4, "detrend": True, "per_boundary_detrend": "ratio"}
    targets = build_targets(contributions, reference, **ratio)
    norm_vals = {"outputs": [float(targets.mean()), float(targets.std())]}
    np.testing.assert_allclose(normalise_targets(targets, norm_vals, ratio), (targets - targets.mean()) / targets.std())
    np.testing.assert_allclose(mole_fractions(normalise_targets(targets, norm_vals, ratio), norm_vals, reference, ratio),
                               contributions, rtol=1e-9)


def test_share_loss_and_plan():
    import torch
    from gates.training.training_boundary_split import combined_loss, share_divergence, training_plan

    torch.manual_seed(0)
    shares = torch.tensor([[0.0, 0.1, 0.6, 0.3], [0.25, 0.25, 0.25, 0.25], [0.0, 0.0, 1.0, 0.0]])
    logits = torch.randn(3, 4)
    # KL(shares || softmax(logits)) per sample, with 0 log 0 = 0, averaged over the samples
    log_p = torch.log_softmax(logits, dim=1).numpy()
    expected = np.mean([sum(s * (np.log(s) - lp) for s, lp in zip(row, lp_row) if s > 0)
                        for row, lp_row in zip(shares.numpy(), log_p)])
    assert float(share_divergence(logits, shares)) == pytest.approx(expected, rel=1e-5)
    positive = torch.tensor([[0.05, 0.05, 0.6, 0.3]])
    assert float(share_divergence(torch.log(positive) + 2.5, positive)) == pytest.approx(0.0, abs=1e-6)
    # its gradient with respect to the logits is (predicted share - true share) / n
    logits.requires_grad_(True)
    share_divergence(logits, shares).backward()
    assert torch.allclose(logits.grad, (torch.softmax(logits.detach(), dim=1) - shares) / 3, atol=1e-6)

    mse = torch.nn.MSELoss()
    outputs, labels = torch.randn(3, 5), torch.cat([torch.randn(3, 1), shares], dim=1)
    loss, fit = combined_loss(outputs, labels, mse, share_weight=2.0)
    assert float(fit) == pytest.approx(float(mse(outputs[:, :1], labels[:, :1])))     # the one-output loss
    assert float(loss) == pytest.approx(float(fit) + 2.0 * float(share_divergence(outputs[:, 1:], shares)), rel=1e-6)
    four, four_labels = torch.randn(3, 4), torch.randn(3, 4)
    loss, fit = combined_loss(four, four_labels, mse, sum_weight=1.5)
    assert float(fit) == pytest.approx(float(mse(four, four_labels)))
    assert float(loss) == pytest.approx(float(fit) + 1.5 * float(torch.mean((four.sum(1) - four_labels.sum(1)) ** 2)))
    plain_loss, plain_fit = combined_loss(four, four_labels, mse)
    assert plain_loss is plain_fit                                             # no extra term

    def plan(settings, **loss):
        return training_plan({"dataloader": {"batch_size": 8}, "epochs": {"training": 1},
                              "loss_functions": {"criterion": "torch.nn.MSELoss", **loss}}, settings, 96)
    share = {"num_classes": 4, "detrend": True, "per_boundary_detrend": "share"}
    assert plan(share)["share_weight"] == 1.0 and plan(share, share_weight=0.5)["share_weight"] == 0.5
    assert plan({"num_classes": 4, "per_boundary_detrend": "ratio"})["share_weight"] is None
    assert plan({"num_classes": 1})["share_weight"] is None
    with pytest.raises(ValueError, match="by construction"):
        plan(share, sum_weight=10.0)
    with pytest.raises(ValueError, match="share_weight needs"):
        plan({"num_classes": 1}, share_weight=1.0)
    with pytest.raises(ValueError, match="positive"):
        plan(share, share_weight=0.0)


def test_background_model_with_residual_blocks_release_edges_and_share_outputs():
    """residuals=True used to fail in the first forward pass of the background-only model; the
    parameters counted as unused are exactly those that receive no gradient."""
    import torch
    from gates.training.training_boundary_split import build_boundary_model, parameter_counts

    side = 8
    mg = np.meshgrid(np.linspace(-5.0, 5.0, side), np.linspace(-65.0, -55.0, side))
    grid = [(mg[0][i, j], mg[1][i, j]) for i in range(side) for j in range(side)]
    base = {"num_classes": 4, "node_dim": 16, "edge_dim": 16, "num_blocks": 2, "hidden_dim_processor_node": 16,
            "hidden_dim_processor_edge": 16, "hidden_dim_decoder": 16, "hidden_layers_decoder": 1, "output_dim": 8,
            "resolution": 4}
    torch.manual_seed(1)
    x = torch.randn(3, side * side, 5 + 4)
    for decoder in ("conv", "dense"):
        for extra, per_boundary, n_outputs in (({}, "ratio", 4),
                                               ({"residuals": True, "release_edges": "both"}, "ratio", 4),
                                               ({"residuals": True}, "share", 5)):
            parameters = {"model_parameters": {**base, **extra, "decoder": decoder},
                          "background_setup": {"per_boundary_detrend": per_boundary}}
            model = build_boundary_model(parameters, grid, 5, 4, side, side)
            out = model(x)
            assert out.shape == (3, n_outputs) and torch.isfinite(out).all()
            out.sum().backward()
            counts = parameter_counts(model, parameters)
            without_gradient = sum(p.numel() for p in model.parameters() if p.grad is None)
            assert counts["stored"] - counts["in_use"] == without_gradient > 0


# ---------------------------------------------------------------
# Training epochs: batches, the sum term of the loss, several ranks
# ---------------------------------------------------------------

def _toy_training(n=96, seed=7):
    """A small model and training tensors in the layout of ``split_tensors`` (x, aux, y)."""
    import torch

    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(5 * (3 + 2), 12), torch.nn.Tanh(),
                                torch.nn.Linear(12, 4))
    train = {"x": torch.randn(n, 5, 3), "aux": torch.randn(n, 2), "y": torch.randn(n, 4)}
    return model, train


def _toy_plan(batch_size, n_train, num_gpus=1, sum_weight=0.0):
    from gates.training.training_boundary_split import training_plan

    parameters = {"dataloader": {"batch_size": batch_size}, "epochs": {"training": 3},
                  "loss_functions": {"criterion": "torch.nn.MSELoss", "sum_weight": sum_weight}}
    return training_plan(parameters, {"num_classes": 4}, n_train, num_gpus)


def test_training_plan_and_epoch_batches():
    import torch
    from gates.training.training_boundary_split import train_epoch, training_plan

    model, train = _toy_training()
    plan = _toy_plan(10, 96)
    assert plan["n_batches"] == 9 and plan["batch_size"] == 10 and plan["n_epochs"] == 3
    assert _toy_plan(10, 96, num_gpus=4)["n_batches"] == 2          # steps of 40 samples
    with pytest.raises(ValueError, match="only 96 training samples"):
        _toy_plan(64, 96, num_gpus=2)
    with pytest.raises(ValueError, match="four outputs"):
        training_plan({"dataloader": {}, "epochs": {"training": 1},
                       "loss_functions": {"criterion": "torch.nn.MSELoss", "sum_weight": 1.0}}, {"num_classes": 1}, 96)

    # one epoch is the plain loop over consecutive batches of the shuffled order
    reference = __import__("copy").deepcopy(model)
    order = torch.randperm(96, generator=torch.Generator().manual_seed(0))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    loss, fit = train_epoch(model, optimizer, train, order, _toy_plan(10, 96, sum_weight=2.0), torch.device("cpu"))
    plain = torch.optim.SGD(reference.parameters(), lr=0.05)
    losses = []
    for i in range(9):
        index = order[i * 10:(i + 1) * 10]
        x = torch.cat([train["x"][index], train["aux"][index][:, None, :].expand(-1, 5, -1)], dim=-1)
        out = reference(x)
        value = torch.nn.functional.mse_loss(out, train["y"][index]) \
            + 2.0 * torch.mean((out.sum(dim=1) - train["y"][index].sum(dim=1)) ** 2)
        plain.zero_grad()
        value.backward()
        plain.step()
        losses.append(float(value.detach()))
    assert loss == pytest.approx(np.mean(losses), rel=1e-6) and fit < loss
    for p, q in zip(model.parameters(), reference.parameters()):
        assert torch.allclose(p, q, atol=1e-7)


def _rank_epochs(rank, world_size, port, batch_size, out_path):
    """Two epochs of ``train_epoch`` on one rank of a CPU (gloo) process group; rank 0 saves its weights."""
    import torch
    import torch.distributed as dist
    from gates.training.training_boundary_split import _epoch_on_rank

    dist.init_process_group("gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size)
    model, train = _toy_training()
    plan = _toy_plan(batch_size, train["x"].shape[0], num_gpus=world_size, sum_weight=1.5)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.5)
    shuffle = torch.Generator().manual_seed(11)
    losses = [_epoch_on_rank(model, optimizer, train, shuffle, plan, torch.device("cpu")) for _ in range(2)]
    if rank == 0:
        torch.save({"state": model.state_dict(), "losses": losses}, out_path)
    dist.destroy_process_group()


def test_two_ranks_take_the_steps_of_one_rank_with_twice_the_batch(tmp_path):
    """Gradient averaging over ranks = one process on the combined batches (same order, same losses)."""
    import socket
    import torch
    import torch.distributed as dist
    import torch.multiprocessing as mp

    if not dist.is_available() or not dist.is_gloo_available():
        pytest.skip("torch.distributed with the gloo backend is not available")
    from gates.training.training_boundary_split import _epoch_on_rank

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    out_path = tmp_path / "rank0.pt"
    context = mp.get_context("spawn")
    processes = [context.Process(target=_rank_epochs, args=(rank, 2, port, 8, str(out_path))) for rank in range(2)]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=300)
        assert process.exitcode == 0
    two_ranks = torch.load(out_path)

    model, train = _toy_training()
    plan = _toy_plan(16, train["x"].shape[0], sum_weight=1.5)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.5)
    shuffle = torch.Generator().manual_seed(11)
    losses = [_epoch_on_rank(model, optimizer, train, shuffle, plan, torch.device("cpu")) for _ in range(2)]

    np.testing.assert_allclose(np.asarray(two_ranks["losses"]), np.asarray(losses), rtol=1e-5)
    for name, value in model.state_dict().items():
        assert torch.allclose(two_ranks["state"][name], value, atol=1e-6), name

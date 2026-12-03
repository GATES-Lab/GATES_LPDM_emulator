"""Scalar inputs of the background-only model: values known for a sounding as a whole.

The network takes them as the auxiliary CAMS mole fractions are taken: appended to the input
channels, constant over the window (``assemble_batch`` of
``gates/training/training_boundary_split.py``).

Available (``background_setup.scalar_inputs`` of the parameter file, any subset):

``"release_lat"``, ``"release_lon"``
    Position of the sounding in degrees north / degrees east (``release_lat`` / ``release_lon`` of
    the footprint file), one column each, standardised with the mean and standard deviation of the
    TRAINING split. They tell the network where the sounding is in the domain, i.e. how far each
    boundary is; the input window itself is centred on the sounding and, without the position
    channels (``lat_coords`` ...), looks the same wherever it is.
``"day_of_year"``
    Time of year, as two columns: ``sin`` and ``cos`` of ``2 pi x`` (fraction of the calendar year
    elapsed at the sounding time, UTC). Not standardised (already within [-1, 1]).

Why they exist: gradient-boosted trees on latitude, longitude and day of year alone reach an
RMSE of 11 ppb for the BRAZIL background (``scripts/boundary_split_baselines.py``), so position
and season carry much of the signal. Both are known at prediction time.
"""

import numpy as np

SCALAR_INPUTS = ("release_lat", "release_lon", "day_of_year")


def check_scalar_inputs(names):
    """The validated list of scalar-input names (order kept)."""
    if names is None:
        return []
    if isinstance(names, str) or not all(isinstance(n, str) for n in names):
        raise ValueError(f"scalar_inputs must be a list of names from {list(SCALAR_INPUTS)}, got {names!r}")
    names = list(names)
    unknown = [n for n in names if n not in SCALAR_INPUTS]
    if unknown or len(set(names)) != len(names):
        raise ValueError(f"scalar_inputs: unknown or repeated names in {names}; allowed: {list(SCALAR_INPUTS)}")
    return names


def scalar_labels(names):
    """Names of the columns that ``names`` give (``day_of_year`` gives two)."""
    labels = []
    for name in check_scalar_inputs(names):
        labels += ["sin_day_of_year", "cos_day_of_year"] if name == "day_of_year" else [name]
    return labels


def year_fraction(times):
    """Fraction of the calendar year elapsed at each time, in [0, 1) (leap years have 366 days).

    Args:
        times (array of numpy.datetime64): Sounding times (UTC).
    """
    times = np.asarray(times, dtype="datetime64[ns]")
    if np.isnat(times).any():
        raise ValueError("a sounding time is missing (NaT)")
    years = times.astype("datetime64[Y]")
    start = years.astype("datetime64[ns]")
    length = (years + 1).astype("datetime64[ns]") - start
    return (times - start) / length


def build_scalar_inputs(names, times, release_lat, release_lon, norm_vals=None):
    """The scalar-input columns of a split, ready for the network.

    Args:
        names (list[str]): From :data:`SCALAR_INPUTS`.
        times (np.ndarray): Sounding times, shape (n,).
        release_lat, release_lon (np.ndarray): Sounding positions [degrees], shape (n,).
        norm_vals (dict or None): ``{name: [mean, std]}`` of the standardised columns, as fitted
            on the training split. None fits them on these samples (the training split only).

    Returns:
        values (np.ndarray): Shape (n, len(labels)), float64.
        labels (list[str]): Column names (:func:`scalar_labels`).
        norm_vals (dict): The ``{name: [mean, std]}`` used.
    """
    names = check_scalar_inputs(names)
    raw = {"release_lat": release_lat, "release_lon": release_lon}
    used, columns = {}, []
    for name in names:
        if name == "day_of_year":
            phase = 2.0 * np.pi * year_fraction(times)
            columns += [np.sin(phase), np.cos(phase)]
            continue
        values = np.asarray(raw[name], dtype=np.float64)
        if values.shape != np.shape(times) or not np.isfinite(values).all():
            raise ValueError(f"scalar input '{name}': expected one finite value per sounding, got shape {values.shape}")
        if norm_vals is None:
            mean, std = float(values.mean()), float(values.std())
        elif name in norm_vals:
            mean, std = (float(v) for v in norm_vals[name])
        else:
            raise ValueError(f"no normalisation values for the scalar input '{name}' (have {sorted(norm_vals)})")
        if not std > 0:
            raise ValueError(f"scalar input '{name}' does not vary over the samples it was fitted on")
        used[name] = [mean, std]
        columns.append((values - mean) / std)
    values = np.column_stack(columns) if columns else np.empty((len(np.atleast_1d(times)), 0))
    return values, scalar_labels(names), used


__all__ = ["SCALAR_INPUTS", "build_scalar_inputs", "check_scalar_inputs", "scalar_labels", "year_fraction"]

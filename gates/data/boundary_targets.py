"""Targets of the background-only model: the summed background, or one value per domain boundary.

What the numbers are
--------------------
``calculate_bg`` (``gates/data/load_background_data.py``) gives, for every sounding, the
contribution of each domain boundary to the background mole fraction [mol/mol]::

    contribution_b = sum over the cells of curtain b of (boundary sensitivity x CAMS mole fraction)

for b = north, south, east, west, and ``summed``, their sum (the background of the sounding).

The reference is the mean of the southern CAMS curtain at 1.5 km, one value per CAMS time step
(``calculate_detrending_factor``). With ``detrend`` the month loader
(``load_GATES_month_with_bg``) subtracts it from ALL FIVE variables, so a month loaded with
``detrend`` holds ``contribution_b - reference`` for each boundary and ``summed - reference`` for
the sum. For the sum that is the target of the one-output model. For a boundary it is not a
detrended contribution: the four values then add up to ``summed - 4 x reference``.
:func:`split_reference` undoes it and returns the contributions and the reference.

Targets
-------
``num_classes = 1``
    ``summed - reference`` (``detrend`` true, the one-output model of the paper) or ``summed``.
``num_classes = 4``
    one value per boundary, chosen by ``per_boundary_detrend``:

    * ``"none"``: the contributions themselves [mol/mol];
    * ``"ratio"``: ``contribution_b / reference`` (dimensionless);
    * ``"share"``: five values, the target of the one-output model (``summed - reference``, or
      ``summed`` without ``detrend``) and ``share_b = contribution_b / summed`` for the four
      boundaries. The network predicts the first value and four logits; the shares are their
      softmax, and ``contribution_b = summed x share_b``.

Assumption behind ``"ratio"`` (a choice of this module, not of the paper): a boundary's
contribution is close to (share of the sensitivity that leaves through that boundary) x (mole
fraction there), so the growth of atmospheric methane multiplies it instead of adding to it.
Dividing by the reference removes that growth from all four targets, and the prediction is
turned back into mol/mol with the reference alone, which is known from the CAMS curtain at
prediction time. Subtracting the trend from one boundary exactly would need that boundary's
share of the sensitivity, which the emulator does not have.

Reasoning behind ``"share"`` (also a choice of this module): with ``"none"`` and ``"ratio"`` the
background is the sum of four predictions whose errors are each about ten times the error wanted
for the sum, so the sum is only good if those errors cancel. With ``"share"`` the background is
predicted directly, exactly as by the one-output model, and the four contributions add up to it
by construction; what is learnt per boundary is how the background divides between them. The
shares are fractions of the background mole fraction, not of the sensitivity: the two differ by
the ratio of a boundary's mean mole fraction to the background (a few per cent).
"""

import numpy as np

BOUNDARIES = ("north", "south", "east", "west")
PER_BOUNDARY_DETREND = ("none", "ratio", "share")
PPB = 1e9  # mol/mol -> ppb

# the reference is one number per CAMS time step: a larger spread inside a month [mol/mol] means
# the cached values are not "contribution - reference" (0.01 ppb; float32 noise is ~1e-4 ppb)
_MAX_REFERENCE_SPREAD = 1e-11
# a contribution is a sum of non-negative products: anything below this [mol/mol] is an error
_MIN_CONTRIBUTION = -1e-11
# shares handed to targets_to_mole_fractions must add up to 1 within this (a float32 softmax does, to ~1e-7)
_MAX_SHARE_SUM_ERROR = 1e-4


def split_reference(background):
    """Contributions of the four boundaries and the reference, from backgrounds loaded with ``detrend``.

    Args:
        background (xr.Dataset): Variables ``north``, ``south``, ``east``, ``west`` and ``summed``
            over ``time``, each with the reference subtracted (see the module docstring). All
            samples must share one reference (one CAMS time step, i.e. one month of monthly curtains).

    Returns:
        contributions (np.ndarray): Shape (time, 4), float64 [mol/mol], in the order of
            :data:`BOUNDARIES`.
        reference (np.ndarray): Shape (time,), float64 [mol/mol].

    Raises:
        ValueError: If the values are not ``contribution - reference`` with one reference.
    """
    missing = [v for v in BOUNDARIES + ("summed",) if v not in background]
    if missing:
        raise ValueError(f"the background data has no variable(s) {missing}")
    shifted = np.stack([np.asarray(background[b].values, dtype=np.float64) for b in BOUNDARIES], axis=1)
    summed = np.asarray(background["summed"].values, dtype=np.float64)
    if shifted.ndim != 2 or summed.shape != shifted.shape[:1]:
        raise ValueError(f"backgrounds should be one value per time, got shapes {shifted.shape[:-1]} and {summed.shape}")
    if not (np.isfinite(shifted).all() and np.isfinite(summed).all()):
        raise ValueError("the background data contains NaN or infinite values")
    if len(summed) == 0:
        return shifted, summed
    # (summed - r) - sum_b (c_b - r) = 3 r
    implied = (summed - shifted.sum(axis=1)) / 3.0
    spread = float(implied.max() - implied.min())
    if spread > _MAX_REFERENCE_SPREAD:
        raise ValueError(
            f"the reference implied by the backgrounds varies by {spread * PPB:.3g} ppb between the samples: "
            "they were not loaded with detrend=true, or they span more than one CAMS time step")
    reference = np.full(len(summed), float(np.median(implied)))
    contributions = shifted + reference[:, None]
    # The background is (share of the sensitivity that reaches a boundary, at most 1) x (a mole
    # fraction close to the reference). Values that were never detrended give a reference near 0.
    typical = float(np.median(contributions.sum(axis=1)))
    if not (reference[0] > 0 and 0.5 * reference[0] < typical < 2.0 * reference[0]):
        raise ValueError(f"the reference implied by the backgrounds ({reference[0]:.3e} mol/mol) does not fit "
                         f"their size ({typical:.3e} mol/mol): they were not loaded with detrend=true")
    if contributions.min() < _MIN_CONTRIBUTION:
        raise ValueError(f"negative boundary contribution ({contributions.min():.3e} mol/mol) after adding the "
                         "reference back: the backgrounds were not loaded with detrend=true")
    return contributions, reference


def output_names(num_classes):
    """Names of the model outputs: ``["summed"]`` or the four boundaries."""
    if num_classes == 1:
        return ["summed"]
    if num_classes == 4:
        return list(BOUNDARIES)
    raise ValueError(f"num_classes must be 1 (summed background) or 4 (one value per boundary), got {num_classes}")


def _check_per_boundary_detrend(per_boundary_detrend):
    if per_boundary_detrend not in PER_BOUNDARY_DETREND:
        raise ValueError(f"per_boundary_detrend must be one of {list(PER_BOUNDARY_DETREND)}, got {per_boundary_detrend!r}")


def n_target_columns(num_classes, per_boundary_detrend="none"):
    """Number of target columns, which is the number of values the network predicts: 1, 4, or 5
    for ``"share"`` (the background and one logit per boundary)."""
    if len(output_names(num_classes)) == 1:
        return 1
    _check_per_boundary_detrend(per_boundary_detrend)
    return 1 + len(BOUNDARIES) if per_boundary_detrend == "share" else len(BOUNDARIES)


def n_background_columns(num_classes, per_boundary_detrend="none"):
    """Number of leading target columns that are mole fractions (or mole fractions over the
    reference): the columns a trainer standardises. All of them, except for ``"share"``, where it
    is the first only and the other four are shares."""
    n_columns = n_target_columns(num_classes, per_boundary_detrend)
    return 1 if n_columns == 1 + len(BOUNDARIES) else n_columns


def build_targets(contributions, reference, num_classes, detrend=True, per_boundary_detrend="none"):
    """Model targets (before normalisation) from the contributions of the four boundaries.

    Args:
        contributions (np.ndarray): Shape (time, 4) [mol/mol], order of :data:`BOUNDARIES`.
        reference (np.ndarray): Shape (time,) [mol/mol].
        num_classes (int): 1 or 4.
        detrend (bool): Subtract the reference from the summed background (``num_classes = 1``,
            and the first column of ``"share"``).
        per_boundary_detrend (str): ``num_classes = 4`` only: ``"none"``, ``"ratio"`` or ``"share"``.

    Returns:
        np.ndarray: Shape (time, :func:`n_target_columns`), float64. For ``"share"``: column 0 is
        the one-output target and columns 1-4 are the shares (each >= 0, adding up to 1).
    """
    contributions = np.asarray(contributions, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if contributions.ndim != 2 or contributions.shape[1] != len(BOUNDARIES) or reference.shape != contributions.shape[:1]:
        raise ValueError(f"expected contributions (time, 4) and reference (time,), got {contributions.shape} and {reference.shape}")
    names = output_names(num_classes)
    if len(names) == 1:
        total = contributions.sum(axis=1, keepdims=True)
        return total - reference[:, None] if detrend else total
    _check_per_boundary_detrend(per_boundary_detrend)
    if per_boundary_detrend == "ratio":
        return contributions / reference[:, None]
    if per_boundary_detrend == "share":
        total = contributions.sum(axis=1, keepdims=True)
        # contributions read back from float32 can be below zero by ~1e-13 mol/mol: a share is not
        non_negative = np.clip(contributions, 0.0, None)
        positive_total = non_negative.sum(axis=1, keepdims=True)
        if not (positive_total > 0).all():
            raise ValueError("a sounding has no background (the four contributions add up to zero): it has no shares")
        return np.concatenate([total - reference[:, None] if detrend else total, non_negative / positive_total], axis=1)
    return contributions.copy()


def targets_to_mole_fractions(values, reference, num_classes, detrend=True, per_boundary_detrend="none"):
    """Inverse of :func:`build_targets`: model outputs (denormalised) in mol/mol.

    Args:
        values (np.ndarray): Shape (time, :func:`n_target_columns`), in the units of
            :func:`build_targets`. For ``"share"``: the background column and four SHARES (the
            softmax of the network's logits, not the logits).

    Returns:
        np.ndarray: Shape (time, num_classes) [mol/mol]: the background (one output) or the
        contribution of each boundary (four outputs). Their sum over the outputs is the background.
    """
    values = np.asarray(values, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    names = output_names(num_classes)
    n_columns = n_target_columns(num_classes, per_boundary_detrend)
    if values.ndim != 2 or values.shape[1] != n_columns or reference.shape != values.shape[:1]:
        raise ValueError(f"expected values (time, {n_columns}) and reference (time,), got {values.shape} and {reference.shape}")
    if len(names) == 1:
        return values + reference[:, None] if detrend else values.copy()
    if per_boundary_detrend == "ratio":
        return values * reference[:, None]
    if per_boundary_detrend == "share":
        total, shares = values[:, :1], values[:, 1:]
        if len(shares) and (shares.min() < 0 or np.abs(shares.sum(axis=1) - 1.0).max() > _MAX_SHARE_SUM_ERROR):
            raise ValueError("the last four columns should be shares (each >= 0, adding up to 1): "
                             "apply the softmax to the network's logits first")
        return (total + reference[:, None] if detrend else total) * shares
    return values.copy()


def describe_target(num_classes, detrend=True, per_boundary_detrend="none"):
    """One line saying what the model predicts (for the logs and the saved settings)."""
    if len(output_names(num_classes)) == 1:
        return ("summed background minus the reference [mol/mol]" if detrend
                else "summed background [mol/mol], not detrended")
    _check_per_boundary_detrend(per_boundary_detrend)
    if per_boundary_detrend == "ratio":
        return "contribution of each boundary divided by the reference [dimensionless]"
    if per_boundary_detrend == "share":
        return (("summed background minus the reference [mol/mol]" if detrend else "summed background [mol/mol]")
                + " and the share of each boundary in the background [dimensionless]; contribution = background x share")
    return "contribution of each boundary [mol/mol], not detrended"

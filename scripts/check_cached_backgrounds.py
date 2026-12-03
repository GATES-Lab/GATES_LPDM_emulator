"""Check the backgrounds of cached months against the footprint and CAMS curtain files.

For each month the contribution of every boundary (boundary sensitivity x CAMS mole fraction,
summed over the curtain) and the reference (mean of the southern curtain at 1.5 km) are computed
directly from the archive files of ``config.yml`` and compared with what
``gates.data.boundary_targets.split_reference`` recovers from the month cache. Also printed: how
the sensitivity is shared between the boundaries. Read-only.

Usage::

    python scripts/check_cached_backgrounds.py <cache>/BRAZIL/<key> 2017-07 2014-03 [--tolerance_ppb 0.01]

Exit code 1 if a month differs by more than the tolerance.
"""

import argparse
import json
import pickle
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import gates  # noqa: E402
from gates.data.boundary_targets import BOUNDARIES, PPB, split_reference  # noqa: E402


def direct_backgrounds(fp_file, bc_file):
    """``(times, contributions (n, 4), shares (n, 4), reference)`` from one month's archive files [mol/mol]."""
    with xr.open_dataset(fp_file) as fp, xr.open_dataset(bc_file) as bc:
        if "time" in bc.dims:
            if bc.sizes["time"] != 1:
                raise ValueError(f"{bc_file} has {bc.sizes['time']} time steps: this check expects monthly curtains")
            bc = bc.isel(time=0)
        contributions, shares = [], []
        for b in BOUNDARIES:
            sensitivity, curtain = fp[f"particle_locations_{b[0]}"], bc[f"vmr_{b[0]}"]
            dims = [d for d in sensitivity.dims if d != "time"]
            contributions.append((sensitivity * curtain).sum(dims).values.astype(np.float64))
            shares.append(sensitivity.sum(dims).values.astype(np.float64))
        reference = float(bc["vmr_s"].isel(height=1).mean("lon"))   # calculate_detrending_factor
        return pd.DatetimeIndex(fp.time.values), np.stack(contributions, axis=1), np.stack(shares, axis=1), reference


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cache_dir", help="Month-cache directory <cache>/<REGION>/<key>")
    ap.add_argument("months", nargs="+", help="Months to check, YYYY-MM")
    ap.add_argument("--tolerance_ppb", type=float, default=0.01)
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    region = json.loads((cache_dir / "config.json").read_text())["region"]
    cfg = gates.config.get_config()
    domain = cfg.domains[region]["domain_name"]
    fp_template = re.sub(r"\d{6}\.nc$", "{ym}.nc", cfg.domains[region]["footprint"])
    worst = 0.0
    for month in args.months:
        ym = month.replace("-", "")
        times, direct, shares, reference = direct_backgrounds(
            cfg.fp_datadir / domain / fp_template.format(ym=ym),
            cfg.bc_datadir / domain / f"ch4_{domain}_{ym}_CAMS-inversion.nc")
        with open(cache_dir / month / "small.pickle", "rb") as f:
            small = pickle.load(f)
        cached, cached_reference = split_reference(small["background"])
        position = times.get_indexer(pd.DatetimeIndex(small["fp_time"]))
        if (position < 0).any():
            raise ValueError(f"{month}: {int((position < 0).sum())} cached soundings are not in the footprint file")
        difference = np.abs(cached - direct[position]).max(axis=0) * PPB
        reference_difference = abs(cached_reference[0] - reference) * PPB
        worst = max(worst, float(difference.max()), reference_difference)
        share = shares[position]
        total = direct[position].sum(axis=1) * PPB
        print(f"{month}: {len(position)} cached of {len(times)} soundings | reference {reference * PPB:.3f} ppb "
              f"(cache differs by {reference_difference:.1e}) | largest difference of a contribution [ppb]: "
              + ", ".join(f"{b} {d:.4f}" for b, d in zip(BOUNDARIES, difference)))
        print(f"   share of the sensitivity: " + ", ".join(f"{b} {share[:, i].mean():.3f} (SD {share[:, i].std():.3f})"
                                                           for i, b in enumerate(BOUNDARIES))
              + f"; their sum {share.sum(axis=1).mean():.4f} (SD {share.sum(axis=1).std():.4f})")
        print(f"   contribution [ppb]: " + ", ".join(f"{b} {direct[position][:, i].mean() * PPB:.0f} (SD {direct[position][:, i].std() * PPB:.0f})"
                                                     for i, b in enumerate(BOUNDARIES))
              + f"; background {total.mean():.1f} (SD {total.std():.2f})")
    print(f"largest difference between the cache and the archive files: {worst:.4f} ppb (tolerance {args.tolerance_ppb})")
    sys.exit(0 if worst <= args.tolerance_ppb else 1)


if __name__ == "__main__":
    main()

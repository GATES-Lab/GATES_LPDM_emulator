"""Build (or complete) the fixed-grid month cache of a parameter file, without training.

The fixed-grid trainer (``train_fixed_grid_model.py``) builds the months it misses itself; this
script does the same ahead of time and can split the work over several jobs::

    python prepare_fixed_grid_cache.py parameter_fixed_grid_bin2_brazil4yr_f2_2013-14-15-17_test2016.json
    python prepare_fixed_grid_cache.py <file> --shard 0/6          # job 1 of 6 (months 0, 6, 12, ...)
    python prepare_fixed_grid_cache.py <file> --split test --rebuild

Months that are already cached (and whose footprint files did not change) are skipped. The cache is
keyed by the loading configuration AND the grid (``fixed_grid.bin``); see
``gates/training/fixed_grid_data.py`` and How_Tos/HOW_TO_FIXED_GRID.md.
"""

import argparse
import copy
import sys
import time
from pathlib import Path

import gates
import gates.training.fixed_grid_data as fg_data
from gates.data.fixed_grid import fixed_grid_settings
from gates.training.lean_dual_data import data_cache_settings, datapath_args_for
from gates.training.training_dataclasses import PathContext
from gates.training.training_helperfuns import load_parameter_file
from train_dual_model import resolve_background_params


def main():
    parser = argparse.ArgumentParser(description="Build the fixed-grid month cache of a parameter file.")
    parser.add_argument("file_name", help="Parameter file name")
    parser.add_argument("--file_path", default=None, help="Parameter file path. Defaults to config.yml's parameter_files_dir.")
    parser.add_argument("--split", choices=("train", "test", "both"), default="both")
    parser.add_argument("--shard", default=None, metavar="I/N", help="build only the months at position I modulo N")
    parser.add_argument("--rebuild", action="store_true", help="rebuild months that are already cached")
    parser.add_argument("--quiet", action="store_true", help="less loader output")
    args = parser.parse_args()

    cfg = gates.config.get_config()
    file_path = args.file_path if args.file_path is not None else cfg.parameter_files_dir
    parameters = load_parameter_file(Path(file_path) / args.file_name)
    if parameters is None:
        print("Error loading parameters. Exiting.")
        sys.exit(1)
    settings = fixed_grid_settings(parameters)
    if settings is None:
        sys.exit("the parameter file has no enabled \"fixed_grid\" block")
    parameters.setdefault("data_cache", {})["enabled"] = True
    cache_settings = data_cache_settings(parameters)
    shard = None
    if args.shard is not None:
        i, n = (int(v) for v in args.shard.split("/"))
        if not 0 <= i < n:
            parser.error(f"--shard {args.shard}: need 0 <= I < N")
        shard = (i, n)

    datapath_args = PathContext(model_save_dir=".", model_name="_dataload", model_path=Path(".")).resolve_datapath_args(parameters)
    background_params = resolve_background_params(parameters)
    train_params = copy.deepcopy(parameters["train_load_data"])
    test_params = copy.deepcopy(parameters["train_load_data"])
    test_params.update(parameters["test_load_data"])
    verbose = not args.quiet and parameters.get("verbose", True)
    print(f"fixed-grid cache: {cache_settings['dir']}/{fg_data.CACHE_SUBDIR}, bins {settings['bin']} "
          f"(split {args.split}, shard {args.shard}, rebuild {args.rebuild})")
    cluster, failed_all = {}, []
    for name, params in (("train", train_params), ("test", test_params)):
        if args.split not in (name, "both"):
            continue
        params, source_args = datapath_args_for(params, datapath_args)
        start, minutes = time.perf_counter(), {}
        entries, failed = fg_data.ensure_fixed_grid_months(
            params, parameters["variables"], source_args, background_params, cache_settings["dir"], settings["bin"],
            rebuild=args.rebuild or cache_settings["rebuild"], verbose=verbose, shard=shard,
            loading_times_out=minutes, cluster=cluster)
        failed_all += failed
        print(f"{name}: {len(entries)} months cached = {sum(e.n_samples for e in entries)} samples; "
              f"{len(minutes)} built now in {(time.perf_counter() - start) / 60:.1f} min "
              f"({', '.join(f'{k} {v:.1f}' for k, v in minutes.items())}); failed: {failed}")
    if cluster.get("cluster") is not None:
        cluster["cluster"].close()
        cluster["client"].close()
    if failed_all:
        print(f"FLAG: {len(failed_all)} month(s) could not be loaded: {failed_all}")


if __name__ == "__main__":
    main()

# How-To: Parameter File Reference

## Overview

The parameter file is a JSON configuration that controls every aspect of a GATES training run — data loading, variable selection, model architecture, scaling, training schedule, and logging. It is passed to `train_GATES_model.py` at runtime:

```bash
python train_GATES_model.py parameter_file.json
```
If your parameter file is not in the `parameter_files_dir` in `config.yml`, you can pass the path as an argument `--file_path /path/to/folder/where/file/is`.

A copy of the resolved parameters is saved to the folder `save_models_dir` in `config.yml`, `save_models_dir/<model_name>_<timestamp>/training_settings_<model_name>_<timestamp>.json` alongside the checkpoint, so each run is fully reproducible.

---

## Top-Level Fields

```json
{
    "model_name": "gatesimports2_SAHARA_dynamic_wind_test",
    "verbose": true,
    "load_before_training": true,
    "notes": "...",
}
```

| Field | Description |
|-------|-------------|
| `model_name` | Unique identifier for this experiment. |
| `verbose` | If `true`, enables verbose logging output during data loading and training. |
| `load_before_training` | If `true` (default), materialises the inputs/footprints into memory before the dataloader is built (crop happens once; each epoch reads RAM). If `false`, data stays lazy and is re-cropped every epoch. The former name `load_into_memory` is still accepted at the top level and treated as `load_before_training`. Not to be confused with `variables.load_into_memory`. |
| `notes` | Free-text field for experiment notes. Saved alongside model artefacts. |
| `grid_node_order` | Order of the nodes in the grid that is handed to the model. `"legacy"` (default, also when the key is absent): the list of `get_grid`, which is longitude-major, while the batches are flattened latitude-major. The model then places the data of cell (lat i, lon j) at the position of cell (lat j, lon i): the window reflected in its diagonal. Every model trained before 2026-09-29 has this geometry, and its saved settings rebuild it. `"latitude_major"`: the same positions in the order of the batches, so every cell's data sits at its own position and the mesh distances and latitude / longitude offsets are the true ones. Applied by `train_dual_headlr_model.py` and `predict_dual_model.py`; `train_dual_model.py` and `train_dual_refit_model.py` stop with an error when it is set; the boundary, pretraining and footprint-only trainers do not read it. Details: `gates/data/grid.py`; tests: `tests/test_grid_node_order.py`. |


> **Note:** Fields prefixed with `_ignore_` (e.g. `_ignore_model_save_dir`) are read but not used by the training script. They can be used to store alternative values without activating them.

---

## `train_load_data`

Controls which data is loaded for training.

```json
"train_load_data": {
    "years": ["2014", "2015"],
    "freq": 3,
    "region": "SAHARA",
    "size": 50,
    "crop_met": false
}
```

| Field | Description |
|-------|-------------|
| `years` | (required) List of years to include in the training dataset. Must be a list of strings or ints |
| `months` | (optional) List of months to include in the training dataset. By default, it loads all months in a year |
| `freq` | (recommended) Controls sampling frequency by loading every nth sample. Must be a positive int. If not present, `freq` defaults to 1, which might lead to very large data. Increase the frequency to run a smaller subset of the data.|
| `region` | (required) Geographic domain name. Must match a known domain in `config.yml`. For the dual-head trainers it may also be a **list of regions of the same domain** that share no footprints: every month is then loaded once per region. Note that the GOSAT-BRAZIL series is part of the GOSAT-SOUTHAMERICA series (`"region": "SOUTHAMERICA"` contains every BRAZIL footprint, see [HOW_TO_LARGE_DATASETS.md](HOW_TO_LARGE_DATASETS.md)). `test_load_data` inherits the training region unless it sets its own `region`. |
| `size` | (required) Side length (in grid cells) of the square patch cut around each satellite release point. Must be a positive, *even* int. The window also sets the model's grid / mesh and the background head's final layer, so a trained model is tied to its `size` (`predict_dual_model.py --override train_load_data.size=... --use-saved-scalers --allow-grid-mismatch` applies a model to another window; only the footprint head transfers). Windows that leave the LPDM domain are padded (footprint NaN → zeroed and masked, met edge values, topography zeros): at 50 x 50 about 1.5 % of the SOUTHAMERICA/BRAZIL windows are affected by ≤ 2 cells, at 100 x 100 22–32 % by up to 27 cells. Host memory of the data pipeline scales with `size`² x samples (≈ 11.7 GiB per 1,000 samples at 50 x 50, i.e. ~4x that at 100 x 100 — see `smoke_tests_dataload/`), so larger windows need a thinner `freq`.|
| `met_args.met_path` | (recommended) Vertical model levels to load from the meteorological data files. |
| `crop_met` | Controls whether to `crop_met` during data loading, which is redundant when running the training pipeline (ie leave as false during training). If you want to crop the data when interacting with it manually, pass as true. |
| `input_domain` | (optional, dual-head trainers with `data_cache` only) Give the model the meteorology of a LARGER window than the footprint it predicts: `{"size": 100, "mode": "full"}`. `size` (even, > the footprint `size`) is the input window in grid cells, centred on the same release point. `mode` `"full"`: every cell of the input window is a node of the model (4x the nodes for 100 x 100; the footprint loss, metrics, plots and exports stay those of the central footprint window, the background head reads the whole input window); `"coarse"`: the input window averaged in (`size` / footprint `size`)² blocks down to the footprint grid replaces the usual inputs (same node count; the node `d` cells from the release point holds the block `2 d` cells away); `"native_and_coarse"`: the usual inputs plus the block-averaged window as extra `ctx_` channels; with `"coarse_sizes": [100, 150]` (this mode only) one block-mean grid per listed window instead — the central 100 x 100 window in 2 x 2 blocks as `ctx100_` channels and the 150 x 150 window in 3 x 3 blocks as `ctx150_` channels (`size` must be the largest entry; entries are multiples of the footprint `size`, strictly increasing). Block wind direction / speed are recomputed from the block-mean components. Inherited by `test_load_data`, part of the month-cache key. Not combinable with `augmentation.mirror_ew`; `"full"` not with `loss_functions.fp_mass_loss`. Details: `gates/data/input_domain.py`; tests `tests/test_input_domain.py`. |

> **Note:  Adding custom paths**: Add your own paths with `"met_args" :{"met_datadir": "/path/to/filename_"}`, `"fp_datadi":"/path/to/filename_"` and `"topog_args":{"topog_path": /path/to/file.nc, "landcover_path": /path/to/file.nc}`


---

## `test_load_data`

Controls which data is loaded for evaluation. Uses the same field names as `train_load_data` but typically a held-out year and different `freq`.

```json
"test_load_data": {
    "years": ["2016"],
    "freq": 100
}
```

| Field | Description |
|-------|-------------|
| `years` | List of years to use as the test/evaluation set. |
| `months` | As above |
| `freq` | Same as in `train_load_data`|

---

## `variables`

Selects which variables are assembled into the model inputs.

```json
"variables": {
    "met_variables": ["x_wind", "y_wind", ..., "wind_speed", "wind_angle"],
    "met_levels": [3, 9, 15, 21, 30, 42, 51],
    "static_variables": ["sin_lat_coords", ..., "topog", "landcover"],
    "time_deltas": [6, 12],
    "add_wind_direction": true,
    "load_into_memory": false,
    "chunk_size": 64
}
```

| Field | Description |
|-------|-------------|
| `met_variables` | (required) Meteorological variables included in the model input array. Can include derived variables such as `wind_speed` and `wind_angle` if `add_wind_direction` is enabled. |
| `met_levels` | (required)  Vertical levels at which meteorological variables are extracted for the input array. Each variable × level combination becomes a separate input channel. |
| `static_variables` | (required) Time-invariant input features appended to each node. Includes coordinate encodings, topography, and land cover. |
| `time_deltas` | (optional) List of time offsets (in hours) for which lagged meteorological fields are included (e.g. `[6, 12]` adds met at t−6h and t−12h alongside t; `[6, 12, 24, 48]` was used in experiment summary section 37, `[6, 12, 24, 48, 72]` in section 38). Each lag adds one set of met channels (51 for the usual seven variables at seven levels). The month loader reads a margin of meteorology before the first of the month (largest lag + 6 h; December of the previous year's store for January), so the first footprints of a month keep their lagged inputs; before 2026-10-06 they were dropped (2 % of the data at t−18 h, section 24). The lags are part of the month-cache key. |
| `add_wind_direction` | (recommended) If `true`, computes `wind_speed` and `wind_angle` from `x_wind`/`y_wind` and adds them to the input array. |
| `load_into_memory` | Controls how the met is cropped (see note below). If `true`, the **full** meteorology for the **needed timestamps** (whole domain) is loaded into memory before cropping — fast, but high peak memory. If `false`, the met is kept lazy (dask) during cropping: set `chunk_size` (below) to crop in memory-bounded blocks — otherwise the crop is left as a single lazy chunk, which builds a large dask graph and triggers a "large chunk" warning (not recommended)!! |
| `chunk_size` | (recommended when `load_into_memory: false`) Number of footprint samples to crop and load per block. When set (and `load_into_memory` is `false`), the met is read and cropped in blocks of this many samples instead of all at once, keeping peak memory low and avoiding a large-graph warning. Ignored when `load_into_memory` is `true`. Omit to leave the crop fully lazy (currently produces a "large chunk" warning — not recommended). |
---

## `input_scaler`

Configures normalisation of meteorological and static input features.

```json
"input_scaler": {
    "scaler": "DefaultInputsScaler",
    "fit_on_subsample": 1,
    "scaler_params": {}
}
```

| Field | Description |
|-------|-------------|
| `scaler` | (optional) Class name of the input scaler to use. The default scaler `DefaultInputsScaler` applies `StandardScaler` to met variables and `MinMaxScaler` to static fields. |
| `fit_on_subsample` | Fraction of the training data used to fit the scaler. Fraction is selected at random. Speeds up scaler fitting on large datasets. Defaults to 1 (use the whole dataset) |
| `scaler_params` | Additional keyword arguments passed to the scaler constructor. |

Within `DefaultInputsScaler`, the variables that are standardised vs min-max vs no transform can be specified by passing `scaler_params:{"ignore_variables": ["lat_coords", "lon_coords"], "minmax_variables":["land_cover", "topog", "xy_distance_centre, ..."]}`. Currently, the default is that static variables are transformed through minmax, and met variables standardised.


---

## `fp_scaler`

Configures transformation of the footprint (target) values.

```json
"fp_scaler": {
    "scaler": "LogAndShiftFpScaler",
    "scaler_params": {}
}
```

| Field | Description |
|-------|-------------|
| `scaler` | Class name of the footprint scaler. Options are `LogAndShiftFpScaler` (applies a log₁₀ transform to non-zero values followed by a shift) and `LogAndShiftMeanFpScaler` (which applies the same log-transform and shifts by the mean of the log) |
| `scaler_params` | Additional keyword arguments passed to the footprint scaler constructor. |

**TODO**: add info on scalers
---

## `flux`

Controls whether gridded flux/emissions data is loaded and cropped alongside the footprints. When enabled, the cropped flux is appended as a `"flux"` variable on the footprint dataset, making it available to flux-weighted loss functions (e.g. `weight_label: "flux"`) and to flux-based evaluation metrics. Omit this section (or set `get_flux: false`) to skip flux loading entirely.

```json
"flux": {
    "get_flux": true,
    "convert_units": true,
    "convert_units_args": {"unit_multiplier": 1e9}
}
```

| Field | Description |
|-------|-------------|
| `get_flux` | If `true`, loads the flux/emissions data for the domain and years, crops it to match each footprint, and appends it as a `"flux"` variable on the footprint dataset. Defaults to `true` when the `flux` section is present. |
| `convert_units` | If `true`, rescales the flux field via `transform_flux` so its units match the footprint units. If `true` but no `convert_units_args` are passed, a warning is raised and no conversion occurs. Defaults to `false`. |
| `convert_units_args.unit_multiplier` | Constant multiplier applied to the flux field when `convert_units` is `true` (e.g. `1e9`). Defaults to `1` (no change). |

> **Note:** The same `flux` block is reused for both the train and test data loads. A `"flux"` variable on the test outputs is what triggers the extra flux-weighted evaluation metrics.

---

## `dataloader`

Configures the PyTorch `DataLoader` used during training and evaluation.

```json
"dataloader": {
    "batch_size": 5,
    "test_batch_size": 5,
    "nans_to_zeros": true,
    "dataloader_params": {
        "prefetch_factor": 3,
        "num_workers": 2,
        "pin_memory": true,
        "persistent_workers": true,
        "multiprocessing_context": "forkserver",
        "shuffle": true
    }
}
```

| Field | Description |
|-------|-------------|
| `batch_size` | Number of samples per training batch. |
| `test_batch_size` | Number of samples per evaluation/test batch. |
| `nans_to_zeros` | (do not change) If `true`, replaces NaN values in the input tensor with zeros before passing to the model. |
| `dataloader_params.prefetch_factor` | Number of batches loaded in advance by each worker. |
| `dataloader_params.num_workers` | Number of parallel worker processes for data loading. |
| `dataloader_params.pin_memory` | If `true`, pins loaded tensors to page-locked memory for faster CPU→GPU transfer. |
| `dataloader_params.persistent_workers` | If `true`, worker processes persist between epochs rather than being respawned. |
| `dataloader_params.multiprocessing_context` | Multiprocessing start method (e.g. `"forkserver"`). [PLACEHOLDER — describe when to change this] |
| `dataloader_params.shuffle` | If `true`, shuffles the training data each epoch. |

The dataloader params above are set up for cluster runs with multiple workers. When running without them (e.g. in terminal, or in a single CPU node), use
```
        "dataloader_params": {
            "prefetch_factor": 0,
            "num_workers": 0}
```

---

## `data_cache`

Optional, dual-head trainers only. Loads every month once, keeps it on disk and builds the
training batches month by month in shared memory, so large training sets fit in memory and
jobs start within minutes. The data are identical to those of the standard pipeline. Full
description: [HOW_TO_LARGE_DATASETS.md](HOW_TO_LARGE_DATASETS.md).

```json
"data_cache": { "enabled": true }
```

| Field | Description |
|-------|-------------|
| `enabled` | If `true`, use the month cache. Default `false` (standard pipeline, unchanged). |
| `dir` | Root directory of the cache. Default: `user_paths.data_cache_dir` of `config.yml`. |
| `rebuild` | If `true`, reload every month from the archive and overwrite the cache. Default `false`. |
| `threads` | Threads for reading / scaling. Default: min(8, CPUs of the job). |
| `fit_buffer_gib` | Working memory (GiB) of the scaler fit. Default 48. |

---

## `sample_selection`

Which footprints of the loaded pool the model trains on (dual-head trainers with `data_cache` only; `gates/training/sample_selection.py`, experiment summary section 53). The loader's `freq` thins the soundings regularly along the time axis; this block chooses a subset of a given size from the loaded pool by a rule. It is a TOP-LEVEL key (not inside `train_load_data`), so the month cache of the pool is reused and the arms of one `run_dual_experiments_shared_data.py` job may differ in their selection (the pool is loaded once, the training tensors are rebuilt per arm).

```json
"sample_selection": {"mode": "coverage", "n_samples": 2048, "seed": 1, "clusters": 64, "temper": 0.5,
                     "descriptors": ["footprint", "season", "position"], "far_radius": 15}
"sample_selection": {"mode": "month", "n_samples": 8192}
"sample_selection": {"mode": "direction", "n_samples": 8192}
"sample_selection": {"mode": "stride", "n_samples": 8192, "offset": 0.33}
```

| key | values | meaning |
|-----|--------|---------|
| `mode` | `"random"`, `"stride"`, `"coverage"`, `"month"`, `"direction"` | (required) `random`: a seeded uniform draw of the budget. `stride`: evenly spaced samples of the time-sorted pool (the regular thinning at a given budget; position `round(i * (n_pool - 1) / (n_samples - 1))`, so the first and the last sample of the pool are always taken and the months keep the pool's shares). `coverage`: tempered inverse-density coverage ("purposeful" sampling): every sample is described by region-free numbers, the descriptors are standardised and clustered (k-means, `clusters`), the budget is split over the clusters in proportion to `n_cluster ** temper`, and inside a cluster the samples are taken evenly spaced in time, so the near-duplicates of one satellite overpass fill the budget last. `month`: the twelve CALENDAR months equally represented (experiment summary section 54): the budget is split over the calendar months in proportion to `n_month ** temper` (default 0 = the same number from every month) and, inside a month, the samples of all years are taken evenly spaced in time; a month with fewer samples than its share is taken whole and the rest is shared out among the others. `direction`: the same with nine TRANSPORT-DIRECTION groups instead of the months (experiment summary section 56): the compass sector (N, NE, E, SE, S, SW, W, NW; 45 degrees each) in which the mass-weighted centre of the training footprint lies as seen from the release point, i.e. where the air came from, and "near release" for a centre within two cells; the orientation of the window is read from the footprints' `lat_coords` / `lon_coords`. It is the "transport direction" grouping of `scripts/worst_case_error.py`. It needs the footprints of the pool, so it cannot be applied to soundings without an LPDM run. |
| `offset` | 0 <= x < 1 (default 0) | `stride` / `month` / `direction` / `coverage`: moves every evenly spaced pick by `round(offset * spacing)` positions (a pick moved past the end re-enters at the start). The same rule on other, (almost) disjoint samples: a replicate of a rule that has no seed. Refused for `random` (use another `seed`). |
| `n_samples` / `fraction` | positive int / 0 < f <= 1 | (exactly one) The budget: a number of samples or a fraction of the pool. Use a multiple of the (effective) batch size: the batches drop the trailing samples. |
| `seed` | int | Seed of the draw (`random`) or of the k-means initialisation (`coverage`); its own NumPy Generator, the run's global RNG (batch shuffle, scaler-fit subsample) is not touched. Default: the run's `seed`. Two `random` arms with different seeds give the selection spread, the yardstick for the other modes. |
| `clusters` | int (default 64) | `coverage`: number of k-means clusters (reduced to the pool size if larger). |
| `temper` | 0..1 (default 0.5; `month` / `direction`: 0) | `coverage` / `month` / `direction`: 1 = the pool's own proportions (like `random` on average), 0 = the same number of samples from every cluster / calendar month / transport direction, 0.5 = the square-root compromise. |
| `descriptors` | subset of `["footprint", "season", "position"]` (default all) | `coverage`: `footprint` = log10 total mass, far-field mass share (cells beyond `far_radius` from the release point), mass-weighted centroid offset (dx, dy) and extent (rms distance of the mass) of the window footprint; `season` = sin / cos of the day of the year; `position` = release latitude / longitude (skipped with a FLAG if the footprints carry none). |
| `far_radius` | > 0 (default 15) | `coverage`: the far-field radius in cells (15 = the far ring of the near / mid / far split of `scripts/compare_footprints.py`). |
| `kmeans_iterations` | int (default 100) | `coverage`: upper bound of Lloyd iterations. |

What it changes and what it does not. The selection runs on the small cached data (footprints, times, release points) before any input array is read, so the training tensor is allocated for the selected samples only; the input and footprint scalers are fitted on the selected samples; the background and auxiliary normalisation (`norm_vals`) is fitted by the trainer on the WHOLE pool before the selection (an affine map, saved with the run). The test set is never touched. The selection is deterministic given the pool and `seed`, recorded in `training_settings_*.json` as `sample_selection_resolved` (mode, counts, fingerprint of the selected times, cluster, month or direction sizes and allocation, the offset if any, month shares of pool and selection) and written to `training_outputs/sample_selection_<model>.csv` (time, position in the time-sorted pool, and `cluster` = the group label: the k-means cluster in `coverage` mode, the calendar month minus one in `month` mode, the index into N, NE, E, SE, S, SW, W, NW, near release in `direction` mode) by `train_dual_headlr_model.py`. `predict_dual_model.py` applies the saved scalers (no rebuild needed). The standard pipeline (no `data_cache`) stops with an error when the block is set. Tests: `tests/test_sample_selection.py`.

## `exit_target` / `exit_loss` (exit-curtain model)

Read by `train_exit_model.py` only (ignored by the dual trainers). The exit-curtain model predicts
the particles' exit distribution over the domain boundary instead of a footprint and a background
value; full description: [HOW_TO_EXIT_CURTAINS.md](HOW_TO_EXIT_CURTAINS.md).

```json
"background_setup": {"detrend": true, "use_auxiliary_bc": false},
"exit_target": {"height_factor": 2, "edge_factor": 10, "remainder_bin": true},
"exit_loss": {"bg_weight": 0.0},
"head_learning_rates": {"trunk": 5e-5, "exit": 5e-5}
```

| Field | Description |
|-------|-------------|
| `exit_target.height_factor` | Pool the 20 curtain height levels in blocks of this many levels (default 1). |
| `exit_target.edge_factor` | Pool the along-edge cells (190 north / south, 357 east / west) in blocks of this many cells (default 1); the last block may be short. |
| `exit_target.remainder_bin` | Must be `true`: one extra bin for the particles that never leave the domain, so the target is a probability vector. |
| `exit_loss.bg_weight` | Weight of the implied-background term `((bg_implied - bg_exact) / std(bg))^2` added to the cross-entropy. Default 0 = the training never uses CAMS. |
| `head_learning_rates` | For this trainer the groups are `trunk` and `exit` (not `fp` / `bg`). `head_weight_decay` likewise. |
| `background_setup.use_auxiliary_bc` | Must be `false` for the exit model (no CAMS input channels); part of the month-cache key. |

---

## `augmentation`

Optional; applied by `train_dual_headlr_model.py` only (the other dual trainers stop with an
error if the block is present, instead of ignoring it). Off when the block is absent.

```json
"augmentation": { "mirror_ew": { "probability": 0.5 } }
```

| Field | Description |
|-------|-------------|
| `mirror_ew.probability` | Probability (0–1) with which a training sample is shown **mirrored east–west** about the meridian of the release point. Drawn afresh every epoch from the run's `seed`, the GPU rank, the epoch and the batch number, so a run is reproducible. `0` = off. Test data are never mirrored. |

What is mirrored (details and assumptions: `gates/training/augmentation.py`):

- inputs **and** targets together: every met / static map and every footprint variable is
  reflected along longitude, so the pair is still a valid example;
- `x_wind` and `wind_angle` change sign in physical units (through the fitted scaler);
- `x_coords` / `y_coords` are kept (they describe the grid cell), the east and west auxiliary
  boundary channels are exchanged, the summed background is unchanged;
- the release point is at index `size // 2`, so the window has one more column to the west than
  to the east: the westernmost column of a mirrored sample has no partner, is filled from its
  neighbour and excluded from the footprint loss through `fp_nan_mask` (needs
  `dataloader.nans_to_zeros: true`).

Requirements: inputs **without** absolute longitude channels (`lon_coords`, `sin_lon_coords`,
`cos_lon_coords`), `DefaultInputsScaler`, an even window size. The mirror is exact for the
transport through a given wind field; it is *not* a symmetry of the atmosphere (the turning of
the wind with height, the sense of rotation of weather systems, the position of mountains and
coasts), so it can also take information away. The resolved channel positions and constants are
saved with the run (`augmentation_resolved` in `training_settings_*.json`). Tests:
`tests/test_mirror_augmentation.py`.

---
## `dynamic_edges`

**TODO**
Controls the features that get addded to the mesh graph edges. 

```json
"dynamic_edges": {"dynamic_wind": true, "wind_tuples": [["x_wind", 3, 0],["y_wind", 3, 0]], "dynamic_latlon":true, "dynamic_earthdistance":true}
```

| Field | Description |
|-------|-------------|
| `dynamic_wind` | bool, whether to incorporate wind features to the edges |
| `wind_tuples` | list of lists, with the name of each wind-related feature to be added as features to the edges. Each feature has name in format `(variable_name, level, time_delta)`. By default, the x- and y- wind at level three are appended if `dynamic_wind=True` |
| `dynamic_latlon` | bool, whether to replace the static mesh edge attributes with delta-lat and delta-lon features calculated from the data. Control the name of the lat/lon coords with `latlon_tuples`|
| `dynamic_earthdistance` | bool, only valid `dynamic_latlon=True`. Whether to append the distance between two mesh nodes as attribute. |

---


## `model_parameters`

Defines the GNN architecture. 

```json
"model_parameters": {
    "num_blocks": 4,
    "node_dim": 64,
    "edge_dim": 64,
    "hidden_layers_processor_node": 2,
    "hidden_layers_processor_edge": 2,
    "hidden_layers_decoder": 1,
    "hidden_dim_processor_node": 16,
    "hidden_dim_processor_edge": 16,
    "hidden_dim_decoder": 16,
    "resolution": 4,
    "output_dim": 1,
    "residuals": false,
    "attention": false,
    "release_edges": false
}
```

| Field | Description |
|-------|-------------|
| `num_blocks` | Number of message-passing rounds in the Processor stage. |
| `node_dim` | Feature dimensionality of mesh nodes in the Processor. |
| `edge_dim` | Feature dimensionality of mesh edges in the Processor. |
| `hidden_layers_processor_node` | Number of hidden layers in the node-update MLP within each Processor block. |
| `hidden_layers_processor_edge` | Number of hidden layers in the edge-update MLP within each Processor block. |
| `hidden_layers_decoder` | Number of hidden layers in the Decoder MLP. |
| `hidden_dim_processor_node` | Hidden dimension of the node-update MLP in the Processor. |
| `hidden_dim_processor_edge` | Hidden dimension of the edge-update MLP in the Processor. |
| `hidden_dim_decoder` | Hidden dimension of the Decoder MLP. |
| `resolution` | H3 mesh resolution controlling hexagon granularity. Resolution 4 is standard (~1–3 grid nodes per hexagon). Lower = coarser. |
| `output_dim` | Number of output values per grid node. `1` for a single footprint value. |
| `residuals` | If `true`, each Processor block applies a residual connection: the mesh-node MLP output is added back to the node's own features (`out = node_mlp(...) + x`). Otherwise, the mesh features are completely replaced by the output of the next MLP. Default: `false`. Available in both model packages since 2026-09-26: the runtime `model/` package used by `train_dual_*` / `train_boundary_model` got the same residual update (branch `dual_pred_model_changes`; before that its `residuals: true` enlarged the footprint decoder's expected input and failed with a shape mismatch). Recommended whenever `num_blocks` is raised above 4 (experiment summary section 17). |
| `attention` | If `true`, replaces scatter-mean message aggregation in the Processor with multi-head self-attention over mesh nodes. Default: `false`. NEEDS TESTING|
| `release_edges` | If `true`, adds a directed edge from the release mesh node (the h3 cell containing the satellite measurement point) to every non-adjacent mesh node. This lets all nodes receive a direct message from the release node's encoded met state (BLH, wind, stability) in the first Processor block, without waiting for multi-hop propagation. A binary `is_release_edge` flag is appended to edge features so the MLP can distinguish these long-range edges from regular k-ring-1 edges. When `dynamic_latlon=True` in `dynamic_edges`, release edge distances and lat/lon offsets are recomputed from actual input coordinates rather than fixed h3 grid geometry. Compatible with all `dynamic_edges` settings. Default: `false`. Runtime `model/` package (dual trainers): implemented in `SatelliteEncoder.create_mesh_graph` since 2026-09-26 with the same semantics (directed edges from the release mesh node to every non-adjacent mesh node, `[distance, dlat, dlon, is_release_edge]` attributes, so the mesh edge encoder input grows from 3 to 4); the earlier version pointed the edges into the release node with wrong attributes. |
| `num_mesh_levels` | Dual-head / runtime `model/` package (since 2026-10-04). `1` (default): the single H3 mesh as before. `k > 1` adds GraphCast-style long-range edges: for each of the `k-1` coarser H3 levels (resolution-1, resolution-2, ...), one mesh node represents each coarse cell (the fine node nearest its centre) and the representatives of adjacent coarse cells are connected, with the usual edge attributes. The node set, the grid-to-mesh edges and the parameter count are unchanged; a processor block can then pass information ~104 km (level 2) or ~274 km (level 3) per hop instead of ~39 km (resolution 4). Cannot be combined with `higher_mesh_res`. Experiment summary section 32. |
| `initial_enc` | If `true`, applies an initial encoding MLP to each grid node's raw input features *before* they are aggregated onto the mesh nodes, instead of encoding only after aggregation. Cannot be combined with `dynamic_edges`. Default: `false`. |
| `initial_enc_dim` | Output width of the initial encoding MLP (only used when `initial_enc=true`). When unset, it matches the encoder's node-encoder output (the mesh latent dimension), reproducing the previous behaviour. Setting it to a different value gives the two MLPs distinct roles: the initial MLP compresses/transforms each grid node's raw features (`input_dim → initial_enc_dim`) before spatial aggregation, and the node encoder then maps the aggregated mesh-node representation to the final latent space (`initial_enc_dim → node latent dim`). Default: `null` (i.e. matches the node-encoder output). |
| `decoder_skip` | Dual-head model only (runtime `model/` package, since 2026-09-29). Grid-level skip connection into the **footprint** decoder. `false` (default): every lat/lon cell is decoded from the blend of its three nearest mesh nodes alone, so the output cannot hold detail finer than the mesh (at resolution 4 there are about half as many mesh nodes as grid cells). `"encoded"` (or `true`): the cell's own met / static input features are passed through an MLP of the decoder's size and joined to that blend before the decoder MLP. `"inputs"`: the features are joined as they are. The auxiliary boundary channels are not part of the skip (they are the same for every cell of a sample); the background head is unchanged. Not available with `concat_decoder_neighbours`. Tests: `tests/test_decoder_skip.py`. |
| `processor_type` | Dual-head, background-only and exit-curtain models (runtime `model/` package, since 2026-12-03). `"gnn"` (default): the message-passing Processor described above; a parameter file without the key builds the same model as before, with the same parameter names (earlier checkpoints load). `"transformer"`: `num_blocks` blocks of **global self-attention over the mesh nodes** of each sample instead, so every mesh node sees the whole window in every block (a message-passing block reaches one mesh hop, about 39 km at resolution 4). See [the section below](#processor_type-transformer-global-attention-over-the-mesh). |
| `transformer_heads` | `processor_type: "transformer"` only. Attention heads; must divide `node_dim`. Default: `4`. |
| `transformer_mlp_ratio` | `processor_type: "transformer"` only. Hidden width of each block's MLP as a multiple of `node_dim`. Default: `4.0`. |
| `transformer_relative_bias` | `processor_type: "transformer"` only. If `true` (default), the attention between two mesh nodes gets a learned bias that depends on the offset between them (east, north, distance), one value per block and head. `false` leaves it out: the nodes then know where they are only through their position relative to the release point. |
| `transformer_release_marker` | Dual-head model with `processor_type: "transformer"` on a fixed whole-domain grid only (since 2026-12-06); not set by hand: `train_fixed_grid_model.py` writes it (the index of the release-marker input channel) together with `release_coords` (the centre of the grid) unless `fixed_grid.transformer_release_positions` is `false`. The position features then say where a mesh node lies in the domain, and every mesh node also gets its offset from the release of its sample. Default: `null` (the window models, whose release is the centre of the window). See [HOW_TO_FIXED_GRID.md](HOW_TO_FIXED_GRID.md), section 6. |
| `trunk_type` | Dual-head model only (runtime `model/` package, since 2026-12-04). `"mesh"` (default): the encoder, Processor and decoders on the H3 mesh, as described above; a parameter file without the key builds the same model as before. `"grid_vit"` / `"grid_unet"`: a trunk that works on the lat/lon window as an image, **without the mesh**: a patch-based vision transformer, or a hierarchical (U-shaped) trunk with convolutions and global attention at its coarsest level. See [the section below](#trunk_type-grid-native-trunks-without-the-mesh). |
| `grid_patch_size` | `trunk_type: "grid_vit"` only. Cells per side of a patch; must divide the window. `2` (default): 625 tokens for a 50 x 50 window. `1`: one token per cell. |
| `grid_unet_levels` | `trunk_type: "grid_unet"` only. Number of times the resolution is halved before the attention. Default `2`: 50 x 50, 25 x 25, attention at 13 x 13. |
| `grid_unet_blocks` | `trunk_type: "grid_unet"` only. Convolution blocks per level, on the way down and on the way up. Default `1`. |
| `grid_conv_kernel` | `trunk_type: "grid_unet"` only. Side of the depthwise convolutions in cells (odd). Default `5`. |
| `exit_head_hidden_dim` | Exit-curtain model only (`train_exit_model.py`, since 2026-10-05). `0` (default): the head's flattened feature map is mapped to the output logits by one linear layer, as in the dual model's background head. `> 0`: a hidden layer of this width is inserted (`flattened -> exit_head_hidden_dim -> n_outputs`). See [HOW_TO_EXIT_CURTAINS.md](HOW_TO_EXIT_CURTAINS.md). |

### `processor_type: "transformer"`: global attention over the mesh

```json
"model_parameters": {"processor_type": "transformer", "num_blocks": 4, "node_dim": 64, "transformer_heads": 4, ...}
```

Code: `model/layers/transformer_processor.py`; tests: `python -m pytest tests/test_transformer_processor.py`.
The encoder (grid to mesh) and the decoder heads (mesh to grid) are unchanged; only the part between
them is replaced.

- **What it uses.** `num_blocks`, `node_dim` (the width of the blocks) and `dropout`, plus the three
  `transformer_*` keys. Each block is pre-norm: LayerNorm, self-attention over all mesh nodes of the
  sample, LayerNorm, an MLP with GELU, both with a residual connection.
- **What it ignores.** The mesh edges, and with them `edge_dim`, `hidden_dim_processor_*`,
  `hidden_layers_processor_*`, `residuals`, `scatter`, `release_edges`, `num_mesh_levels` and
  `dynamic_edges` (wind edges): they may stay in the parameter file and have no effect on the
  processor. `hidden_dim_processor_node` / `hidden_layers_processor_node` still size the
  encoder's node MLP. The encoder still builds its edge MLP (`encoder.mesh_edge_encoder`, 8,832
  values at width 64 with two-way release edges), which then receives no gradient. `attention: true` (the older,
  neighbour-masked single-head option) cannot be combined with it.
- **How a node knows where it is.** Each mesh node gets its position relative to the release
  point (east and north offsets in km on the tangent plane at the release point, as Fourier
  features through a small MLP), added to its state before the first block. The release point is
  the central cell of the window, as for `release_edges`. With `transformer_relative_bias` the
  attention also gets a bias from the offset between the two nodes; its last layer starts at
  zero, so training starts from unbiased attention.
- **Geometry (assumption, principle 1).** The node positions are the centres of the H3 cells the
  encoder built from the grid it was given. With `grid_node_order: "legacy"` (the default) that
  grid is the window reflected in its diagonal (`gates/data/grid.py`), so "east" and "north" are
  swapped and scaled as they are for the mesh edges of the message-passing model. The model
  trains and predicts consistently either way.
- **Cost.** The attention is dense: 1,261 mesh nodes for the 50 x 50 BRAZIL window are 1.6 million
  node pairs per head, block and sample. Measured on one GH200 with the recent dual configuration
  (309 + 16 channels, width 64, 4 blocks; synthetic batches):

  | processor | parameters in use | per-GPU batch 32, deterministic | per-GPU batch 128 |
  |---|---:|---|---|
  | `"gnn"` (4 residual blocks, release edges both ways) | 285,490 | 116 ms / step, 6.4 GiB | 185 ms / step, 19.4 GiB |
  | `"transformer"` | 265,986 | 83 ms / step, 7.1 GiB | 222 ms / step, 27.0 GiB |
  | `"transformer"`, `transformer_relative_bias: false` | 265,330 | 67 ms / step, 2.4 GiB | 131 ms / step, 4.8 GiB |
  | `"transformer"`, `num_blocks: 8` | 466,450 | not measured | 423 ms / step, 43.1 GiB |

  The cost grows with the square of the number of mesh nodes: the option is meant for
  window-sized meshes, not for a mesh of the whole LPDM domain (`input_domain` mode `"full"` at
  100 x 100 has about 5,000 mesh nodes, 16 times the pairs).
- **Reproducibility.** A run's saved settings rebuild the model (`predict_dual_model.py`,
  `train_boundary_split_model.py --evaluate`); with `"deterministic": true` two runs give the same
  losses. The geometry buffers follow from the grid and are not stored in the checkpoints.
- **Not available** in the footprint-only trainers (`scripts/train_GATES_model*.py`), which use the
  `gates/model/` package.

Experiment files: `parameter_dual_brazil4yr_f2_nolatlon_td24_48_72_2013-14-15-17_test2016.json` with
`experiments_dual_transformer_processor_300ep_gpu4_brazil4yr_f2.json` (control and transformer arms,
two seeds, and three sensitivity arms, two of them with their own control).

**Results (2026-12-04), dual-head model.** BRAZIL, trained on 2013-15 and 2017, tested on 2016
(2,170 footprints on 353 days); 300 epochs on 4 GPUs; learning rates 5e-5 (trunk, footprint head)
and 5e-6 (background head). The control with seed 34 is the b5bn run of 2026-10-08
(`dual_brazil4yr_f2_nopos_td24_48_72_zarr_met_t0_t6_t12_t24_t48_t72_300ep_20261008_182855`): a rerun
in this checkout gave the same log, line for line, over the 264 epochs it ran. The controls
with seed 35 and with 8 blocks were run twice, because their first attempts stopped at epochs
243 and 123 when the home quota filled; the reruns gave the same logs over those epochs. **This
configuration has no validation year, so `_best_fp.pt` is chosen on the test year**: "lowest" is
optimistic for every arm, and the columns without a choice (means over fixed epochs, fixed epochs)
are the ones to read. Evidence (tables, scripts, attention statistics; not in git):
`/lus/lfs1aip2/projects/public/u6za/Nawid/recent_config_study/transformer_processor/`.

Test footprint loss (MSE of the transformed footprint), mean over the epochs of a window:

| arm | seed | s / epoch | 50-100 | 100-150 | 150-200 | 200-250 | 250-300 | lowest (epoch) | epoch 300 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gnn` (control) | 34 | 34 | 0.2686 | 0.2605 | 0.2627 | 0.2577 | 0.2562 | 0.2435 (228) | 0.2594 |
| `gnn` (control) | 35 | 33 | 0.2803 | 0.2697 | 0.2630 | 0.2536 | 0.2516 | 0.2459 (247) | 0.2509 |
| `transformer` | 34 | 24 | 0.2335 | 0.2327 | 0.2339 | 0.2404 | 0.2436 | 0.2324 (85) | 0.2519 |
| `transformer` | 35 | 24 | 0.2346 | 0.2347 | 0.2356 | 0.2363 | 0.2378 | 0.2333 (76) | 0.2351 |
| `transformer`, `transformer_relative_bias: false` | 34 | 20 | 0.2377 | 0.2336 | 0.2334 | 0.2336 | 0.2368 | 0.2299 (217) | 0.2378 |
| `transformer`, `num_blocks: 8` | 34 | 37 | 0.2379 | 0.2454 | 0.2433 | 0.2543 | 0.2548 | 0.2364 (61) | 0.2644 |
| `gnn`, `num_blocks: 8` | 34 | 55 | 0.2772 | 0.2726 | 0.2659 | 0.2678 | 0.2737 | 0.2520 (190) | 0.2903 |
| `transformer`, learning rates x 4 | 34 | 24 | 0.2336 | 0.2412 | 0.2509 | 0.2500 | 0.2526 | 0.2268 (31) | 0.2506 |
| `gnn`, learning rates x 4 | 34 | 33 | 0.2566 | 0.2490 | 0.2555 | 0.2696 | 0.2628 | 0.2397 (69) | 0.2627 |

The two main arms at the same epoch, mean of the two seeds' statistics; "difference" is
transformer minus control with the 95 % interval of a paired bootstrap over the test days.
Footprint loss by distance from the release point in grid cells; the enhancement is the footprint
times the prior flux map (`ch4_SOUTHAMERICA_2016_SWAMPS-v32-5_Saunois-Annual-Mean.nc`, the part
inside the window; truth: mean 3.2 ppb, standard deviation 4.2), i.e. what an inversion sees;
the background has a standard deviation of 20.5 ppb.

| epoch | arm | footprint loss | within 5 cells | 5 to 15 | beyond 15 | enhancement RMSE [ppb] | background RMSE [ppb] |
|---|---|---:|---:|---:|---:|---:|---:|
| 100 | `gnn` | 0.2674 | 0.586 | 0.305 | 0.240 | 2.26 | 6.12 |
| | `transformer` | 0.2336 | 0.439 | 0.267 | 0.213 | 1.86 | 5.87 |
| | difference | -0.034 [-0.038, -0.030] | -0.147 [-0.160, -0.136] | -0.038 [-0.044, -0.033] | -0.027 [-0.031, -0.024] | -0.40 [-0.53, -0.27] | -0.24 [-0.42, -0.08] |
| 200 | `gnn` | 0.2624 | 0.498 | 0.296 | 0.240 | 2.16 | 6.06 |
| | `transformer` | 0.2351 | 0.410 | 0.267 | 0.216 | 1.97 | 6.10 |
| | difference | -0.027 [-0.032, -0.023] | -0.088 [-0.099, -0.078] | -0.030 [-0.036, -0.023] | -0.024 [-0.029, -0.019] | -0.19 [-0.34, -0.04] | +0.04 [-0.14, +0.20] |
| 300 | `gnn` | 0.2552 | 0.443 | 0.287 | 0.236 | 2.01 | 6.07 |
| | `transformer` | 0.2435 | 0.412 | 0.275 | 0.225 | 2.02 | 6.48 |
| | difference | -0.012 [-0.016, -0.006] | -0.031 [-0.042, -0.022] | -0.012 [-0.019, -0.005] | -0.011 [-0.015, -0.006] | +0.02 [-0.15, +0.17] | +0.41 [+0.21, +0.60] |
| lowest footprint loss | `gnn` (epochs 228 and 247) | 0.2447 | 0.432 | 0.275 | 0.226 | 2.04 | 6.22 |
| | `transformer` (epochs 85 and 76) | 0.2329 | 0.445 | 0.267 | 0.211 | 1.83 | 5.88 |
| | difference | -0.012 [-0.016, -0.008] | +0.013 [+0.003, +0.022] | -0.008 [-0.015, -0.002] | -0.014 [-0.018, -0.011] | -0.20 [-0.39, -0.02] | -0.35 [-0.53, -0.18] |

What the runs show:

- **The footprint head is better with the transformer: the test loss is 10 to 13 % lower at
  epochs 100 and 200, and about 5 % lower at epoch 300 and when each arm is taken at its lowest
  epoch.** It reaches 0.233 to 0.235 by epoch 50 to 80 and both seeds agree to 0.002. The control
  converges slowly: 0.26 to 0.27 over epochs 100 to 200, then roughly level at 0.25 to 0.26 from
  about epoch 225, and below 0.25 in short dips only (15 of the 300 epochs with seed 34, 33 with
  seed 35). The gap therefore narrows late in training from both sides; whether the control
  would gain more beyond 300 epochs was not run. An epoch also takes 24 s instead of 33 to 34.
- **It overfits later in training, so 300 epochs are too many for it.** The training loss keeps
  falling while the test loss of seed 34 rises from 0.2326 (epoch 100) to 0.2519 (epoch 300), and
  the background error of both seeds rises after epoch 150 (MAE 4.4 to 4.7 ppb at epoch 100, 5.0
  to 5.2 at epoch 300; the control's stays between 4.5 and 4.9 and is 4.6 to 4.7 at epoch 300).
  At the last epoch the enhancement is no better than the control's and the background is 0.4
  ppb worse. Train it for 100 to 150 epochs, or choose the checkpoint on a validation year.
- **Where it helps.** At equal epochs at every distance, most near the release point, where the
  control converges slowest (within 3 cells 27 % lower at epoch 100, 19 % at 200, 7 % at 300).
  At each arm's lowest epoch only beyond about 9 cells (4 to 7 % lower from 9 to 36 cells);
  within 3 cells it is 5 % worse with the relative bias and 10 % better without it (one seed).
  The cells above 1e-4 overlap more (intersection over union 0.53 to 0.54 against 0.50 to 0.51),
  and the error of a footprint's total mass has a 5 to 12 % smaller spread.
- **What an inversion sees.** The RMSE of the prior-flux enhancement is 0.4 ppb lower at epoch
  100 and about 0.2 ppb lower (of 2.0 to 2.2) at epoch 200 and at the lowest epoch; at epoch 300
  there is no difference. The background head is not consistently better or worse (0.24 ppb
  lower at epoch 100, the same at 200, 0.41 higher at 300), and the error of enhancement plus
  background is set by the background (6.5 ppb for both arms at epoch 200).
- **Sensitivity arms (one seed each).** Without the relative bias the loss is the same or lower,
  it overfits least and the cost is lowest (20 s per epoch, a third of the memory): the position
  relative to the release point is enough. (A second seed of this arm, run later on 2026-12-04,
  is higher: lowest test loss 0.2366 against 0.2299, 0.239 to 0.242 in every window. With two seeds
  the arm without the bias is THE SAME as the arm with it, 0.2333 against 0.2329 at the lowest
  epoch, and not lower; it does overfit less, 0.2396 against 0.2435 at epoch 300. See the
  `trunk_type` results below.) Eight blocks are worse than four for both processors,
  at 1.5 to 1.6 times the time per epoch (test loss at epochs 100 / 300: transformer 0.2408 /
  0.2644 against 0.2326 / 0.2519, control 0.2659 / 0.2903 against 0.2595 / 0.2594), and both
  overfit more by epoch 300. A deeper control therefore does not close the gap: the 8-block
  control is above the 4-block control and above both transformers in every window. With four
  times the learning rate both processors reach their lowest value sooner. The control gains
  over epochs 50 to 150 (0.2566 and 0.2490 against 0.2686 and 0.2605), so part of the gap at
  5e-5 is the control's slow convergence, but its test loss then becomes erratic (0.24 to 0.28
  between epochs 100 and 250), and the transformer stays ahead: 5 % at the lowest epoch (0.2268
  against 0.2397) and 9 % over epochs 50 to 100.
- **The attention is used globally.** The mean distance a node attends over is 620 to 860 km (859
  km for uniform attention). In one block of every run the release node receives 20 to 47 times
  the uniform share, and where the release node itself attends follows the footprint: the offset
  of its attention correlates with the offset of the true footprint's centre of mass (r 0.5 to
  0.8 on both axes in the second or third block).

Limits: one test year, on which the lowest epoch is also chosen; two seeds for the main arms and
one for the others. Not run: a validation year, more seeds, another domain, control runs
longer than 300 epochs, the
transformer without the release-point position features, and an inversion with the footprints.
For the background-only model the transformer brings no gain: see
[HOW_TO_BOUNDARIES.md](HOW_TO_BOUNDARIES.md) ("Transformer processor").

### `trunk_type`: grid-native trunks, without the mesh

```json
"model_parameters": {"trunk_type": "grid_unet", "num_blocks": 4, "node_dim": 64, "transformer_relative_bias": false, ...}
```

Code: `model/layers/grid_trunk.py` (layers and geometry), `model/grid_forecast.py`
(`GridSatelliteDualForecaster`), chosen in `gates/training/training_dual.py` (`build_dual_model`);
tests: `python -m pytest tests/test_grid_trunk.py`. Dual-head model only.

With `"mesh"` (the default) the lat/lon cells are averaged onto the H3 mesh (about one mesh node
per two cells at resolution 4), processed there, and blended back onto the cells from their three
nearest mesh nodes. The two grid trunks leave the mesh out and treat the window as an image; the
two heads then read a feature map that is already on the grid.

- **`"grid_vit"`: a patch-based vision transformer.** The window is cut into `grid_patch_size` x
  `grid_patch_size` patches of cells. A patch becomes one token: the input features of its cells
  side by side, through an MLP of the size of the mesh encoder's (`hidden_dim_processor_node`,
  `hidden_layers_processor_node`). `num_blocks` blocks of global self-attention run over the
  tokens (the blocks of `processor_type: "transformer"`, same class), and a linear layer spreads
  every token back onto its cells. It is the mesh transformer with other tokens: patches of the
  grid instead of mesh nodes.
- **`"grid_unet"`: a hierarchical, U-shaped trunk.** One token per cell (the same MLP), then a
  convolution block at the resolution of the grid; `grid_unet_levels` times the resolution is
  halved (a 2 x 2 convolution with stride 2) and a convolution block follows; at the coarsest level
  `num_blocks` blocks of global self-attention (the same class again); then back up, at each level
  joining the state of the way down (skip connection) before a convolution block. A convolution
  block is residual, as in ConvNeXt: a depthwise `grid_conv_kernel` x `grid_conv_kernel`
  convolution, LayerNorm and an MLP with GELU. The convolutions handle the local structure at full
  resolution, the attention the reach across the window, on few tokens (13 x 13 for a 50 x 50
  window with two levels).
- **Heads.** Footprint: the decoder MLP (`hidden_dim_decoder`, `hidden_layers_decoder`) on every
  cell's features. Background: the convolution head of the mesh model (two stride-2 convolutions
  and one linear layer) on the feature map. Both have the mesh model's parameter count, and the
  per-head learning rates (`head_learning_rates`: trunk / fp / bg) apply as they do there.
- **What it uses.** `node_dim` (the width at every level), `num_blocks` (attention blocks),
  `hidden_dim_processor_node` / `hidden_layers_processor_node`, `hidden_dim_decoder` /
  `hidden_layers_decoder`, `dropout`, `fp_output_dim`, `num_classes`, and the `transformer_*` keys
  with their meaning and defaults (`transformer_mlp_ratio` also sizes the convolution blocks). Set
  `"transformer_relative_bias": false` to leave the learned attention bias out, as in the runs
  below.
- **What it ignores.** Everything that describes the mesh, its message passing or its decoders:
  `resolution`, `edge_dim`, `hidden_*_processor_edge`, `residuals`, `release_edges`,
  `num_mesh_levels`, `attention`, `scatter`, `output_dim`, `processor_type`, ... (the list
  `MESH_ONLY_KEYS` in `model/grid_forecast.py`). These keys may stay in the parameter file; the
  model prints the ones it found. Any other unknown key is an error.
- **Refused.** `dynamic_edges` (wind edges belong to the mesh), `decoder_skip`, `"decoder":
  "dense"`, a norm other than LayerNorm, `grid_patch_size` that does not divide the window. A
  `pretrained_trunk` of a mesh model does not load (strict loading fails).
- **Geometry (assumptions, principle 1).** Node `k` of a batch is the cell at image position
  `(k // width, k % width)`, as in the background head of the mesh model, so neighbouring cells of
  the data are neighbours in the image whatever `grid_node_order` is. A token's position is
  relative to the release point (the central cell): east and north offsets in km on the tangent
  plane there, averaged over the cells of a patch or of a coarse cell, fed as for the transformer
  processor. The offsets are those of entry `k` of the model's grid, so with `grid_node_order:
  "legacy"` "east" and "north" are swapped, as for the mesh model. The convolutions see positions
  only through the input channels (`x_coords` / `y_coords`). Cells beyond the edge of the window
  are zeros for the convolutions, and an odd side is padded with zeros before it is halved (25
  becomes 13).
- **Cost.** One GH200, the recent dual configuration (309 + 16 channels, width 64, 4 attention
  blocks, no relative bias), synthetic batches:

  | trunk | tokens in the attention | parameters in use | per-GPU batch 32, deterministic | batch 128 |
  |---|---:|---:|---|---|
  | `"mesh"`, `processor_type: "gnn"` | none | 285,490 | 115 ms / step, 6.4 GiB | 185 ms / step, 19.4 GiB |
  | `"mesh"`, `processor_type: "transformer"` | 1,261 | 265,330 | 67 ms / step, 2.4 GiB | 131 ms / step, 4.8 GiB |
  | `"grid_vit"`, `grid_patch_size: 2` | 625 | 344,498 | 16 ms / step, 0.7 GiB | 33 ms / step, 2.7 GiB |
  | `"grid_vit"`, `grid_patch_size: 1` | 2,500 | 265,330 | 117 ms / step, 1.6 GiB | 324 ms / step, 6.1 GiB |
  | `"grid_unet"` | 169 | 487,538 | 22 ms / step, 1.1 GiB | 27 ms / step, 4.1 GiB |

  The patch transformer with 2 x 2 patches has more parameters than the mesh transformer because
  its token MLP reads four cells (1,300 inputs); the U-shaped trunk because of its four
  convolution blocks and the layers between the levels (about 35,000 and 16,000 to 25,000 each).
- **Reproducibility.** The saved settings of a run rebuild the model (`predict_dual_model.py`).
  With `"deterministic": true` two runs give the same losses (checked for every row of the table).
  The geometry buffers follow from the grid and are not stored in the checkpoints.

Experiment file: `experiments_dual_grid_trunks_300ep_gpu4_brazil4yr_f2.json` on the base file of
the transformer study.

**Results (2026-12-04), dual-head model.** The data, epochs, learning rates and seeds of the
transformer study above (BRAZIL, trained on 2013-15 and 2017, tested on 2016: 2,170 footprints on
353 days; 300 epochs on 4 GPUs); the arms differ from its arms in `model_parameters` only, and
none has the relative bias. Two seeds (34, 35) for the two trunks and for the mesh transformer
without the bias (its seed 35 was run for this comparison), one seed for the two sensitivity arms.
The mesh rows are the runs of the transformer study. As there, **no validation year: the
"lowest" epoch is chosen on the test year** and is optimistic for every arm. Every prediction
file reproduces the test losses its checkpoint logged. Evidence (tables, scripts, logs; not in
git): `/lus/lfs1aip2/projects/public/u6za/Nawid/recent_config_study/grid_trunks/`.

Test footprint loss, mean over the epochs of a window, and the training loss at the last epoch:

| arm | seed | s / epoch | 50-100 | 100-150 | 150-200 | 200-250 | 250-300 | lowest (epoch) | epoch 300 | training, epoch 300 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `"mesh"`, `gnn` (control) | 34 | 34 | 0.2686 | 0.2605 | 0.2627 | 0.2577 | 0.2562 | 0.2435 (228) | 0.2594 | 0.1197 |
| `"mesh"`, `gnn` (control) | 35 | 33 | 0.2803 | 0.2697 | 0.2630 | 0.2536 | 0.2516 | 0.2459 (247) | 0.2509 | 0.1204 |
| `"mesh"`, `transformer`, with the bias | 34 | 24 | 0.2335 | 0.2327 | 0.2339 | 0.2404 | 0.2436 | 0.2324 (85) | 0.2519 | 0.1043 |
| `"mesh"`, `transformer`, with the bias | 35 | 24 | 0.2346 | 0.2347 | 0.2356 | 0.2363 | 0.2378 | 0.2333 (76) | 0.2351 | 0.1018 |
| `"mesh"`, `transformer` | 34 | 20 | 0.2377 | 0.2336 | 0.2334 | 0.2336 | 0.2368 | 0.2299 (217) | 0.2378 | 0.1022 |
| `"mesh"`, `transformer` | 35 | 20 | 0.2391 | 0.2388 | 0.2410 | 0.2423 | 0.2410 | 0.2366 (128) | 0.2414 | 0.1023 |
| `"grid_vit"`, 2 x 2 patches | 34 | 7 | 0.2374 | 0.2394 | 0.2436 | 0.2486 | 0.2504 | 0.2363 (68) | 0.2526 | 0.1013 |
| `"grid_vit"`, 2 x 2 patches | 35 | 7 | 0.2400 | 0.2420 | 0.2439 | 0.2450 | 0.2483 | 0.2396 (84) | 0.2498 | 0.1022 |
| `"grid_unet"` | 34 | 10 | 0.2340 | 0.2419 | 0.2463 | 0.2495 | 0.2521 | 0.2308 (90) | 0.2532 | 0.0887 |
| `"grid_unet"` | 35 | 10 | 0.2351 | 0.2367 | 0.2389 | 0.2478 | 0.2547 | 0.2301 (67) | 0.2548 | 0.0923 |
| `"grid_vit"`, `grid_patch_size: 1` | 34 | 33 | 0.2416 | 0.2407 | 0.2403 | 0.2428 | 0.2435 | 0.2372 (146) | 0.2458 | 0.1027 |
| `"grid_unet"`, `grid_unet_levels: 1` | 34 | 8 | 0.2372 | 0.2426 | 0.2410 | 0.2407 | 0.2491 | 0.2332 (220) | 0.2504 | 0.0955 |

The arms at the same checkpoint, mean of the seeds' statistics. Footprint loss by distance from
the release point in grid cells; enhancement = footprint times the prior flux map inside the
window (truth: mean 3.2 ppb, standard deviation 4.2); in brackets the difference to the mesh
transformer (no bias) with the 95 % interval of a paired bootstrap over the test days.

| checkpoint | arm | footprint loss | within 5 cells | beyond 15 | enhancement RMSE [ppb] | background RMSE [ppb] |
|---|---|---|---:|---:|---|---:|
| lowest footprint loss | `gnn` | 0.2447 | 0.432 | 0.226 | 2.04 | 6.22 |
| | mesh transformer, with the bias | 0.2329 | 0.445 | 0.212 | 1.83 | 5.88 |
| | mesh transformer | 0.2333 | 0.415 | 0.214 | 1.79 | 6.10 |
| | `grid_vit` | 0.2380 (+0.005 [+0.001, +0.008]) | 0.437 | 0.217 | 1.80 (+0.01 [-0.13, +0.14]) | 5.97 |
| | `grid_unet` | 0.2305 (-0.003 [-0.006, +0.000]) | 0.414 | 0.212 | 1.75 (-0.04 [-0.14, +0.08]) | 6.04 |
| | `grid_vit`, one cell per token | 0.2372 | 0.423 | 0.217 | 1.95 | 6.00 |
| | `grid_unet`, one level | 0.2332 | 0.414 | 0.215 | 1.93 | 6.13 |
| epoch 100 | `gnn` | 0.2674 | 0.586 | 0.240 | 2.26 | 6.12 |
| | mesh transformer, with the bias | 0.2336 | 0.439 | 0.213 | 1.86 | 5.87 |
| | mesh transformer | 0.2356 | 0.440 | 0.215 | 1.80 | 5.92 |
| | `grid_vit` | 0.2393 (+0.004 [-0.000, +0.007]) | 0.432 | 0.219 | 1.80 (-0.00 [-0.11, +0.10]) | 5.94 |
| | `grid_unet` | 0.2452 (+0.010 [+0.006, +0.013]) | 0.431 | 0.226 | 1.77 (-0.03 [-0.13, +0.07]) | 6.05 |
| | `grid_vit`, one cell per token | 0.2418 | 0.447 | 0.220 | 1.99 | 6.05 |
| | `grid_unet`, one level | 0.2357 | 0.427 | 0.216 | 1.71 | 5.96 |
| epoch 200 | `gnn` | 0.2624 | 0.498 | 0.240 | 2.16 | 6.06 |
| | mesh transformer, with the bias | 0.2351 | 0.410 | 0.216 | 1.97 | 6.10 |
| | mesh transformer | 0.2365 | 0.411 | 0.218 | 1.82 | 6.01 |
| | `grid_vit` | 0.2441 (+0.008 [+0.003, +0.012]) | 0.414 | 0.224 | 1.86 (+0.05 [-0.11, +0.21]) | 5.98 |
| | `grid_unet` | 0.2455 (+0.009 [+0.005, +0.013]) | 0.415 | 0.226 | 1.92 (+0.10 [-0.07, +0.29]) | 6.00 |
| | `grid_vit`, one cell per token | 0.2452 | 0.427 | 0.225 | 2.03 | 6.02 |
| | `grid_unet`, one level | 0.2427 | 0.402 | 0.226 | 1.89 | 6.04 |
| epoch 300 | `gnn` | 0.2552 | 0.443 | 0.236 | 2.01 | 6.07 |
| | mesh transformer, with the bias | 0.2435 | 0.412 | 0.225 | 2.02 | 6.48 |
| | mesh transformer | 0.2396 | 0.403 | 0.222 | 1.86 | 6.18 |
| | `grid_vit` | 0.2512 (+0.012 [+0.006, +0.017]) | 0.416 | 0.232 | 1.99 (+0.13 [-0.09, +0.38]) | 6.18 |
| | `grid_unet` | 0.2540 (+0.014 [+0.010, +0.018]) | 0.405 | 0.236 | 1.94 (+0.08 [-0.11, +0.26]) | 6.35 |
| | `grid_vit`, one cell per token | 0.2458 | 0.410 | 0.227 | 2.13 | 6.09 |
| | `grid_unet`, one level | 0.2504 | 0.407 | 0.233 | 2.02 | 6.22 |

What averaging predictions gives (the mean of the runs' predictions in the training space, scored
on the same test footprints; at each run's lowest epoch / at epoch 100):

| predictions averaged | runs | mean of the runs' losses | loss of the mean prediction | background RMSE of the mean [ppb] |
|---|---:|---:|---:|---:|
| two seeds of `gnn` | 2 | 0.2447 / 0.2674 | 0.2252 / 0.2500 | 5.59 / 5.71 |
| two seeds of the mesh transformer, with the bias | 2 | 0.2329 / 0.2336 | 0.2201 / 0.2192 | 5.52 / 5.52 |
| two seeds of the mesh transformer | 2 | 0.2333 / 0.2356 | 0.2141 / 0.2211 | 5.60 / 5.52 |
| two seeds of `grid_vit` | 2 | 0.2380 / 0.2393 | 0.2235 / 0.2228 | 5.59 / 5.56 |
| two seeds of `grid_unet` | 2 | 0.2305 / 0.2452 | 0.2169 / 0.2291 | 5.68 / 5.69 |
| the four mesh transformers | 4 | 0.2331 / 0.2346 | 0.2085 / 0.2130 | 5.31 / 5.32 |
| `grid_unet` and `grid_vit`, two seeds each | 4 | 0.2342 / 0.2423 | 0.2107 / 0.2133 | 5.38 / 5.36 |
| all eight runs with attention | 8 | 0.2337 / 0.2384 | 0.2050 / 0.2086 | 5.23 / 5.23 |
| all ten runs | 10 | 0.2359 / 0.2442 | 0.2023 / 0.2098 | 5.20 / 5.23 |

What the runs show:

- **The patch transformer on the grid is the mesh transformer, slightly worse and three times
  cheaper.** Its lowest test loss is 2 % above the mesh transformer's (0.2380 against 0.2333,
  interval of the difference [+0.001, +0.008]), the enhancement an inversion sees is the same
  (1.80 against 1.79 ppb), and an epoch takes 7 s instead of 20. The mesh was therefore not losing what matters by being
  coarser than the grid: a token per cell (2,500 tokens) gives the same lowest loss as 2 x 2
  patches (0.2372 against 0.2363 with the same seed) at five times the time, and a worse
  enhancement (one seed).
- **The hierarchical trunk equals the mesh transformer at its best, and gets there for a
  fraction of the cost.** Lowest test loss 0.2308 / 0.2301 against 0.2299 / 0.2366 (difference
  -0.003, interval [-0.006, +0.000]), enhancement RMSE 1.75 against 1.79 ppb (no difference); it
  is the best arm within 3 cells of the release point at every checkpoint (0.53 against 0.59 at
  epoch 100, 0.49 against 0.52 at epoch 300), where its convolutions work at the resolution of
  the grid. It first reaches the control's lowest loss (0.2435) after 34 to 37 epochs, about 6
  minutes, against 37 to 50 epochs, 15 to 17 minutes, for the mesh transformers; the control
  needs 228 epochs or never gets there. Its seeds agree to 0.001 at the lowest epoch; the two
  seeds of the mesh transformer differ by 0.007, as much as the trunks differ from each other.
- **It overfits soonest: 300 epochs are far too many for the grid trunks.** Both reach their
  lowest test loss between epochs 67 and 90 and rise from there (`grid_unet`: 0.235 over epochs
  50 to 100, 0.253 over 250 to 300), while the training loss keeps falling, lowest of all for
  `grid_unet` (0.089 to 0.092 at epoch 300 against 0.102 for the mesh transformer), which also has
  the most parameters. At epoch 300 `grid_unet` is no better than the control (0.2540 against
  0.2552). Beyond 3 cells from the release point it is 2 to 7 % above the mesh transformer at
  epochs 100 to 300, and within 2 % of it at its own lowest epoch. Train the grid trunks for 100
  epochs at most, or choose the checkpoint on a validation year. Not tried: dropout, a higher
  weight decay, a learning-rate decay.
- **One level instead of two** (attention at 25 x 25 = 625 tokens, one seed) is between the two
  trunks: lowest loss 0.2332, slower to overfit than two levels, 8 s per epoch.
- **The background head does not depend on the trunk**: RMSE 5.9 to 6.5 ppb for every arm and
  checkpoint, and the differences of the grid trunks to the mesh transformer are inside their
  intervals at every checkpoint.
- **All trunks with attention end at the same place, and averaging runs gains more than any of
  them.** Four different trunks have a lowest test loss of 0.230 to 0.240 and an enhancement RMSE
  of 1.75 to 1.83 ppb (two seeds each). The mean prediction of two seeds of one trunk is 5.5 to
  8 % lower than its members (0.2305 to 0.2169 for `grid_unet`), of four runs 10 %, of eight
  12 %, and the background RMSE falls from about 6.0 to 5.6, 5.3 and 5.2 ppb. Two runs of
  DIFFERENT trunks gain as much as two seeds of one (6 to 8.5 % over eight such pairs), not
  more: the trunks do not make different errors, the runs differ by chance. Read as a common part
  and a part that averages out, a single run's loss of about 0.233 is about 0.20 that every seed
  and trunk shares and about 0.03 that is the run's own. The trunk is therefore no longer what
  limits the footprint head on this data: the shared 0.20 needs other inputs, more data or a
  larger window, and the 0.03 is removed by averaging, which the grid trunks make cheap (four
  `grid_unet` runs of 100 epochs take about 67 minutes on 4 GPUs, 40 % of one 300-epoch control).

Limits: one test year, on which the lowest epoch is also chosen (the fixed-epoch rows and the
windows have no choice in them); two seeds for the main arms and one for the sensitivity arms;
the averages are scored on that same test year. Not run: a validation year, regularisation of the
grid trunks, more than two seeds of a trunk, another domain, an inversion with the footprints. A
window larger than 50 x 50 (what the hierarchy is meant for: the attention stays on the coarse
level) is the next section. The grid trunks exist for the dual-head model only.

**A 100 x 100 window (2026-12-04 / 05).** `"grid_unet"` with inputs AND footprint on the
100 x 100 window around the release point (`train_load_data.size: 100`, three levels: 100, 50,
25, attention at 13 x 13), against the same trunk on the 50 x 50 window with the same soundings.
Files: `parameter_dual_brazil4yr_f4_size100_...json`, `parameter_dual_brazil4yr_f4_...json` (the
control) and `experiments_dual_grid_unet_window_gpu4_brazil4yr_f4.json`. Both are trained on
**every 4th sounding** of 2013-15 and 2017 (16,848 footprints): at every 2nd the 100 x 100 inputs
are 408 GiB and do not fit a 400G job (208 GiB at every 4th). Test: the 2,170 footprints of 2016
of every other run, on which the central 50 x 50 cells of the larger window are the small window
(checked on the truth of every file). Two seeds per arm; one seed of the 100 x 100 window with two
levels (attention at 25 x 25). Evidence: `.../recent_config_study/grid_trunks/window_100/`
(`scripts/window_compare.py`).

Of the true footprint mass inside the 100 x 100 window, 58 % lies in the central 50 x 50 cells,
and 61 % of the true prior-flux enhancement (5.25 ppb on average over the larger window, 3.22
over the centre). "Enhancement over the 100 x 100 window" below is what an inversion on that
window sees: each model's own enhancement, where a 50 x 50 model has no ring, against the truth
over the whole larger window. Mean of the two seeds; at each run's lowest test loss / epoch 100 /
epoch 300.

| arm | test loss on the central 50 x 50 | within 5 cells | enhancement over the centre, RMSE [ppb] | enhancement over the 100 x 100 window: bias, RMSE [ppb] | background RMSE [ppb] |
|---|---|---|---|---|---|
| 50 x 50, every 4th sounding (control) | 0.2446 / 0.2612 / 0.2660 | 0.486 / 0.519 / 0.450 | 1.88 / 2.00 / 2.09 | -1.99, 3.89 / -1.61, 3.57 / -1.74, 3.68 | 6.33 / 6.46 / 6.58 |
| 50 x 50, every 2nd sounding (the runs above) | 0.2305 / 0.2452 / 0.2540 | 0.414 / 0.431 / 0.405 | 1.75 / 1.77 / 1.94 | -2.22, 4.01 / -1.82, 3.64 / -2.00, 3.89 | 6.04 / 6.05 / 6.35 |
| 100 x 100, three levels | 0.2632 / 0.2662 / 0.2965 | 0.607 / 0.628 / 0.577 | 2.09 / 2.08 / 2.39 | -0.66, 3.05 / -0.42, 2.97 / +0.34, 3.31 | 6.25 / 6.37 / 6.51 |
| 100 x 100, two levels (one seed) | 0.2555 / 0.2864 / 0.2653 | 0.549 / 0.670 / 0.509 | 2.05 / 2.26 / 2.16 | -0.81, 3.06 / +0.35, 3.02 / -0.30, 3.13 | 6.19 / 6.21 / 6.37 |
| centre of the 50 x 50 run (every 2nd), ring of the 100 x 100 run | as the 50 x 50 run | | 1.75 / 1.77 / 1.94 | -0.75, 2.67 / -0.24, 2.50 / -0.09, 2.74 | |

- **The larger window gives an inversion on it a better enhancement**: RMSE 3.0 to 3.3 ppb instead
  of 3.6 to 4.0 (difference to the control -0.84 [-1.04, -0.64] at the lowest epoch, -0.61 [-0.79,
  -0.42] at epoch 100, -0.37 [-0.62, -0.10] at 300), and the bias of a model without a ring, about
  -2 ppb, is mostly gone. The ring itself is predicted with an RMSE of 1.64 ppb (r 0.80; truth 2.0
  ppb on average); its mass is 18 % low in the median with a spread of a factor of two per
  footprint.
- **But the centre gets worse.** On the central 50 x 50 cells the test loss is 2 to 11 % above the
  control's and within 5 cells of the release point 21 to 28 % above it, at every checkpoint, and
  the enhancement over the centre is 0.1 to 0.3 ppb worse. The centre is a quarter of the cells
  the loss averages over, and the 81 cells nearest the release point are 0.8 % of them instead of
  3.2 %. The earlier message-passing run on a 100 x 100 window lost the centre in the same way.
  Two levels (attention on coarse cells of 4 instead of 8 cells a side) lose less of it at three
  of the four checkpoints, with the same enhancement over the window (one seed).
- **Putting two runs together is the best there is now**: the centre from a 50 x 50 run and the
  ring from a 100 x 100 run give an RMSE of 2.5 to 2.7 ppb over the 100 x 100 window (r 0.89 to
  0.91, against 0.84 to 0.86 for a 50 x 50 run alone), a third below the 50 x 50 run alone. With
  the true centre the ring's own error is 1.6 ppb, with the true ring the centre's own 1.75 to 1.9;
  the two errors go the same way more often than not, so their sum is larger than independent
  errors would give.
- **The background head gains nothing** from the larger window (intervals of the difference to
  the control include zero at every checkpoint).
- **Half the soundings cost the 50 x 50 trunk 4 to 6 %** of test loss, and 10 to 17 % within 5
  cells (control against the runs on every 2nd sounding): the amount of data is a direct lever,
  and the 100 x 100 runs had half of it.
- Cost: 10 to 11 s per epoch of 131 steps on 4 GPUs (6 s for the control), an hour for 300
  epochs.

What follows for a larger window: keep the centre at its own weight and resolution and add the
ring more coarsely (a nested design: the 50 x 50 window as it is, the ring in blocks of 2 x 2
cells, about twice the data of a 50 x 50 run instead of four times, so that every 2nd sounding
fits), or, without new data code, weight the loss so that the central cells count as they do in
a 50 x 50 run. Not run: either of those, the larger window on every 2nd sounding, a window
beyond 100 x 100 (the fixed-grid study put 59 % of a footprint's mass in the LPDM domain outside
the 50 x 50 window; with the 58 % above that leaves roughly 30 % outside 100 x 100), a
message-passing or mesh-transformer control on the larger window with these inputs.

---

## Training Control

```json
"learning_rate": 5e-5,
"use_wandb": true
```

| Field | Description |
|-------|-------------|
| `learning_rate` | Initial learning rate for the optimiser. |
| `use_wandb` | If `true`, logs metrics and artefacts to Weights & Biases. Requires the `wandb` section below. See `HOW_TO_WandB.md`. |

---

## `wandb`

Weights & Biases run configuration. Only used if `use_wandb` is `true`.

```json
"wandb": {
    "project": "gates-tests-working",
    "entity": "gates-lab",
    "tags": ["SAHARA", "gpu", "PixelWeightedMSELoss", ...]
}
```

| Field | Description |
|-------|-------------|
| `project` | W&B project name under which this run is logged. |
| `entity` | W&B team or user account name. |
| `tags` | List of string tags attached to the run for filtering in the W&B dashboard. |

| `mode` | Optional. `"offline"` writes the run to `WANDB_DIR` without talking to api.wandb.ai (upload later with `wandb sync wandb/wandb/offline-run-*`); `"online"` forces online; absent = the `WANDB_MODE` environment variable / W&B default. Added 2026-10-05 after an online run's final upload blocked a 4-GPU job for > 1.5 h; all three dual trainers and the data-loading summary run of `run_dual_experiments_shared_data.py` honour it. |
---

## `epochs`

Controls the training schedule and checkpointing.

```json
"epochs": {
    "training": 250,
    "visualize": 30,
    "patience": 100,
    "model_save": 50
}
```

| Field | Description |
|-------|-------------|
| `training` | Total number of training epochs. |
| `visualize` | Frequency (in epochs) at which diagnostic plots are generated and saved to `training_imgs/`. |
| `patience` | Early stopping patience: training stops if validation loss does not improve for this many consecutive epochs. |
| `model_save` | Frequency (in epochs) at which a model checkpoint is saved to disk. |

---

## `loss_functions`

Configures training and evaluation loss functions.

```json
"loss_functions": {
    "criterion": "gates_losses.PixelWeightedMSELoss",
    "criterion_params": {
        "weight_label": "fp_original",
        "transform_fn": "scale_and_shift",
        "w": 1000,
        "a": 1.0
    },
    "criterion_test": "gates_losses.MSELoss",
    "criterion_test_params": {}
}
```

| Field | Description |
|-------|-------------|
| `criterion` | Loss function class used during training, specified as `module.ClassName`. |
| `criterion_params` | Keyword arguments for the train loss function. |
| `criterion_test` | Loss function used for evaluation/test metrics. Typically a simpler unweighted MSE. |
| `criterion_test_params` | Additional keyword arguments for the test loss function. |

For a specific loss function:
| `criterion_params.weight_label` | The data field used to derive per-pixel loss weights (e.g. the original unscaled footprint). |
| `criterion_params.transform_fn` | The transform function to apply to the `weight_label`. function  `scale_and_shift` scales the data by parameter `w` and shifts it (adds) parameter `a`|


---

## See Also

- [HOW_TO_CONFIG.md](HOW_TO_CONFIG.md) — setting up `config.yml` with data paths
- [HOW_TO_DATA.md](HOW_TO_DATA.md) — data pipeline reference
- [HOW_TO_WandB.md](HOW_TO_WandB.md) — Weights & Biases logging
- [HOW_TO_evaluation.md](HOW_TO_evaluation.md) — evaluation workflow
- [HOW_TO_LARGE_DATASETS.md](HOW_TO_LARGE_DATASETS.md) — month cache for large training sets (`data_cache`)
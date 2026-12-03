# GATES_LPDM_emulator v0.2.0

This repo implements a new, more user-friendly version of the model described at [Enabling Fast Greenhouse Gas Emissions Inference from Satellites with GATES: a Graph-Neural-Network Atmospheric Transport Emulation System (GMD, 2026)](https://gmd.copernicus.org/articles/19/1893/2026/gmd-19-1893-2026.html)  

Please note that this is the most up-to-date branch, and although it is functional, documentation and usability can be patchy! Keep an eye on this repo and on our website [https://gates-lab.github.io/](https://gates-lab.github.io/) for updates.

## File structure
```
GATES_LPDM_emulator/
├── gates/                 # the installable package
│   ├── data/              # loading, datasets, grids, caching
│   ├── model/             # the GNN
│   ├── training/          # training loops (single-head, dual-head, pretraining)
│   ├── evaluation/        # metrics.py, loss_functions.py
│   ├── plotting/
│   └── utils/
├── How_Tos/               # HOW_TO_*.md guides (listed below)
├── parameter_files/       # parameter JSON templates and experiment lists
├── scripts/               # train_GATES_model.py, predict_GATES_model.py and helpers
├── notebooks/             # data_tutorial.ipynb, plotting_results.ipynb, ...
├── tests/                 # pytest suite, see tests/HOW_TO_TESTS.md
├── train_*.py             # dual-head, boundary and met-pretraining trainers
└── predict_*.py           # matching prediction scripts
```

Please check the following HowTos for info on different aspects!
- [HOW_TO_CONFIG.md](How_Tos/HOW_TO_CONFIG.md) for info on setting up the `config.yml` with your paths
- [HOW_TO_PARAMETER_FILE.md](How_Tos/HOW_TO_PARAMETER_FILE.md) for a full reference on the training parameter JSON
- [HOW_TO_LAUNCH.md](How_Tos/HOW_TO_LAUNCH.md) for launching training runs, locally and on SLURM
- [HOW_TO_CONTAINERS_AND_JOBS.md](How_Tos/HOW_TO_CONTAINERS_AND_JOBS.md) for SLURM jobs and Apptainer containers on Isambard-AI
- [HOW_TO_DATA.md](How_Tos/HOW_TO_DATA.md) for info on the data structures and loading
- [HOW_TO_evaluation.md](How_Tos/HOW_TO_evaluation.md) for info on the metrics and loss functions
- [HOW_TO_WandB.md](How_Tos/HOW_TO_WandB.md) for info on how to set up tracking and logging of your models with the Weights and Biases package
- [HOW_TO_BOUNDARIES.md](How_Tos/HOW_TO_BOUNDARIES.md) for predicting boundary conditions from boundary footprints and CAMS concentration curtains
- [HOW_TO_DUAL_REFIT_TRAINING.md](How_Tos/HOW_TO_DUAL_REFIT_TRAINING.md) for the dual-head (footprint + background) trainer, its joint loss and the bg-head freeze/refit schedule (section 4b: `train_dual_headlr_model.py`, the copy with per-head learning rates)
- [HOW_TO_MULTI_GPU.md](How_Tos/HOW_TO_MULTI_GPU.md) for training the dual-head model on several GPUs of one node (`"distributed": {"num_gpus": N}`) — read its note on the effective batch size first
- [HOW_TO_LARGE_DATASETS.md](How_Tos/HOW_TO_LARGE_DATASETS.md) for training the dual-head model on large data sets (`"data_cache": {"enabled": true}`): months are loaded once and kept on disk, the training batches are built with one copy of the data
- [HOW_TO_MET_PRETRAINING.md](How_Tos/HOW_TO_MET_PRETRAINING.md) for self-supervised pretraining of the shared trunk on meteorology, then warm-starting a dual-head run from it
- [tests/HOW_TO_TESTS.md](tests/HOW_TO_TESTS.md) for running the tests and the sample data they use
- [experiment_summaries/dual_head_experiments_summary.md](experiment_summaries/dual_head_experiments_summary.md) for the results of every dual-head experiment (schedules, weight sweeps, per-head learning rates) with their W&B run ids

## Setting up

### Environment

The repo requires `python=3.12`, `xarray=2025.1`, and `pytorch=2.3`. Install the environment from [env_gates_pytorch.yml](env_gates_pytorch.yml).


You might need to make modifications to the environment if you want a CPU-only installation, or for different cuda versions.  If you are installing the environment on the login node of a cluster with GPUs, use the following to force a CUDA-install.

```
CONDA_OVERRIDE_CUDA=12.1 conda env create -f env_gates_pytorch.yml

```

### Installing the repo
To install an editable version of this package in your repository, run the following from the root of the repo

```
pip install --no-build-isolation --no-deps -e .
```

### Config

Generate a `config.yml` at the repo root with default local paths:

```bash
python gates/config.py
```

For HPC platforms (`bp`, `oracle`, `isambard_ai`), pass the `--platform` flag:

```bash
python gates/config.py --platform bp
```

Then edit `config.yml` to point to your data directories (`fp_datadir`, `met_datadir`, etc.). See [HOW_TO_CONFIG.md](How_Tos/HOW_TO_CONFIG.md) for full details.

## Model
Check `model_description.md` for more info on the architecture!

The model operates on two levels: lat-lon grid (of same resolution and shape for the inputs and the outputs) and an intermediate abstract layer, with nodes arranged in hexagons.
In the current setup, the model builds a grid and mesh pair using the location of a "reference footprint", and all predictions are done on this grid:
```python
grid, _ = get_grid(data, parameters.get("grid_reference_fp"))
```
An improvement would be to explore a way to select the best reference footprint, or to find a way to do this dynamically for each footprint.

## Parameter file

The parameter file is a JSON that controls data loading, variable selection, model architecture, and training schedule. Templates are in `parameter_files/`: `NEW_parameter_template_gpu_new3.json` for `scripts/train_GATES_model.py` and `parameter_template_dual.json` for the dual-head trainers.

Key top-level fields to set for a new run:

| Field | Description |
|-------|-------------|
| `model_name` | Unique experiment identifier |
| `train_load_data.years` / `test_load_data.years` | Years used for training and evaluation |
| `train_load_data.region` | Geographic domain (must match a domain in `config.yml`) |
| `train_load_data.size` | Side length (grid cells) of the patch cut per footprint |
| `variables.met_variables` / `variables.met_levels` | Met variables and vertical levels used as inputs |
| `model_parameters` | GNN architecture (num_blocks, node_dim, edge_dim, resolution, …) |
| `epochs.training` | Total training epochs |
| `use_wandb` | Set to `true` to enable Weights & Biases logging |

See [HOW_TO_PARAMETER_FILE.md](How_Tos/HOW_TO_PARAMETER_FILE.md) for a full field reference.

## Training

```bash
python scripts/train_GATES_model.py parameter_file.json
# if the file is not in parameter_files_dir from config.yml:
python scripts/train_GATES_model.py --file_path /path/to/folder/ parameter_file.json
# on a SLURM cluster:
sbatch launch_train.sh
```

Use `scripts/train_GATES_model.py` to train a model. Set up all your model parameters using a parameter JSON (see [Parameter file](#parameter-file) above). A new folder will be created in the `save_models_dir` set in `config.yml`, populated with the following:
```
.
└── model_name/
    ├── grid_model_name.pickle
    ├── training_settings_model_name.json
    ├── model_name_updates.txt
    ├── transform_parameters_model_name.pickle
    ├── training_imgs/
    │   ├── model_name_0.png
    │   ├── model_name_1.png
    │   └── ...
    ├── model_name_50.pt
    ├── model_name_100.pt
    └── ...
```

A single-head variant that predicts where the particles leave the domain (the boundary exit curtains) instead of a footprint and a background value is `train_exit_model.py`, see [How_Tos/HOW_TO_EXIT_CURTAINS.md](How_Tos/HOW_TO_EXIT_CURTAINS.md).

The whole LPDM domain as an input grid for the background (the domain's meteorology in 50 x 50 bins with the release point marked, instead of or next to the 50 x 50 window; `train_load_data.input_domain` modes `"domain"` / `"native_and_domain"`, `gates/data/whole_domain.py`) is run through `train_whole_domain_model.py` (the per-head-LR trainer plus a check of the option); see the `input_domain` row of [How_Tos/HOW_TO_PARAMETER_FILE.md](How_Tos/HOW_TO_PARAMETER_FILE.md) and section 5 of [How_Tos/HOW_TO_LARGE_DATASETS.md](How_Tos/HOW_TO_LARGE_DATASETS.md).
The whole LPDM domain as the model's FIXED grid (357 x 190 cells or 2 x 2 bins, the same for every sample, the release node marked by channels and per-sample release edges; the footprint predicted on the whole grid) is trained with `train_fixed_grid_model.py` (`"fixed_grid"` block; cache `prepare_fixed_grid_cache.py`); see [How_Tos/HOW_TO_FIXED_GRID.md](How_Tos/HOW_TO_FIXED_GRID.md).

### Predicting: same model and size

```bash
python scripts/predict_GATES_model.py --test_year 2019 --reference_model <model_name>
# if the model is not under save_models_dir from config.yml, add --model_path /path/to/trained_models/
```
Run `python scripts/predict_GATES_model.py --help` for the other options (`--month`, `--checkpoint`, `--save_path`, `--dry_run`, ...).

### Predicting: different size, different domain etc 
This is still not implemented in the new version


## Inversion - TO DO!

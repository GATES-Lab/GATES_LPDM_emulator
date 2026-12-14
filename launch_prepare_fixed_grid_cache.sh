#!/bin/bash
#SBATCH --job-name=fg_cache
#SBATCH --partition=workq
#SBATCH --account=brics.b5bn
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=03:00:00
#SBATCH --output=output_logs/fixed_grid_cache_%j.out

# Isambard-AI launcher: build the fixed-grid month cache of a parameter file (prepare_fixed_grid_cache.py), so
# the fixed-grid trainer starts from cached months. See How_Tos/HOW_TO_FIXED_GRID.md.
#     PARAM_FILE=parameter_fixed_grid_bin2_....json sbatch launch_prepare_fixed_grid_cache.sh            (all months)
#     PARAM_FILE=... sbatch --array=0-5 launch_prepare_fixed_grid_cache.sh                                (6 jobs, every 6th month)
#     PARAM_FILE=... SPLIT=test sbatch launch_prepare_fixed_grid_cache.sh                                 (test year only)
# A month needs the month's footprints (~0.4 GiB), ~180 archive steps on the domain (~4 GiB read) and holds the
# slots (2.5 GiB at full resolution); 120G is ample. No GPU.
# Another project: pass REPO, SIF and the account, e.g.
#     REPO=/projects/u6za/public/Nawid/GATES_LPDM_emulator SIF=/projects/u6za/data/env/gates_env_v2.sif \
#         PARAM_FILE=... sbatch --account=brics.u6za --array=0-5 launch_prepare_fixed_grid_cache.sh
REPO="${REPO:-/projects/b5bn/public/Nawid/GATES_LPDM_emulator}"
SIF="${SIF:-/projects/b5bn/data/env/gates_env_v3.sif}"
PARAM_FILE="${PARAM_FILE:?set PARAM_FILE=<parameter file name>}"
SPLIT="${SPLIT:-both}"
cd "${REPO}"
echo "=== Job ${SLURM_JOB_ID} started at $(date) on $(hostname) ==="
ARGS=(--split "${SPLIT}")
[[ -n "${PARAM_PATH}" ]] && ARGS+=(--file_path "${PARAM_PATH}")
[[ -n "${SLURM_ARRAY_TASK_ID}" ]] && ARGS+=(--shard "${SLURM_ARRAY_TASK_ID}/${SLURM_ARRAY_TASK_COUNT}")
[[ -n "${REBUILD}" ]] && ARGS+=(--rebuild)
echo "=== fixed-grid cache for ${PARAM_FILE} (args: ${ARGS[*]}) ==="
apptainer exec --bind "/lus,/lus/lfs1aip2/projects:/projects" \
  --env PYTHONUNBUFFERED=1,PYTHONFAULTHANDLER=1,PYTHONPATH="${REPO}" "${SIF}" \
  python -u prepare_fixed_grid_cache.py "${PARAM_FILE}" "${ARGS[@]}" 2>&1 \
  | grep -v "WITH CHUNKING\|^$\|RuntimeWarning\|warnings.warn\|Graph build\|met_unique\|Tasks\|computing met\|^<xarray\|^Dimensions\|^Coordinates\|^Data variables\|^  \* \|^    [a-z_]* *(\|^Attributes\|FutureWarning\|open_zarr\|DeprecationWarning\|utcnow"
EXIT_CODE=${PIPESTATUS[0]}
echo "CACHE_EXIT_CODE=${EXIT_CODE}"
echo "=== Job finished at $(date) ==="
exit ${EXIT_CODE}

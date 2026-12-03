#!/bin/bash
#SBATCH --job-name=bnd_split
#SBATCH --partition=workq
#SBATCH --account=brics.u6za
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --time=10:00:00
#SBATCH --output=output_logs/boundary_split_%j.out

# Isambard-AI launcher for the background-only model with a validation year
# (train_boundary_split_model.py; see How_Tos/HOW_TO_BOUNDARIES.md).
#
# Submit from the repository root (the logs go to output_logs/, which must exist):
#   sbatch launch_boundary_split_isambard.sh                                 # the parameter file as it is
#   EXPERIMENTS="four_ratio" sbatch launch_boundary_split_isambard.sh        # one entry of the experiments file
#   EXPERIMENTS="single four_raw" sbatch launch_boundary_split_isambard.sh   # two runs sharing the GPU
#   EXPERIMENTS="single" OVERRIDES="learning_rate=5e-5 epochs.training=100" TAG=lr5e-5 sbatch launch_boundary_split_isambard.sh
#
# Several EXPERIMENTS run at the same time on the one GPU, each with its own log
# (output_logs/boundary_split_<job>_<experiment>.out). The model is small and a run alone uses
# about 45 % of a GH200 at the batch size of 5: measured on 2,272 soundings, two or three runs at
# once each take about 1.3x / 1.7x as long as one alone, so sharing costs less GPU time in total.
# With batches of 32 or more a run uses the whole GPU and sharing gains nothing. Memory: a run
# peaks at about 45 GB of host memory (15,000 training + 22,000 test soundings), so keep to two
# runs within the 115 GB that come with one GPU.
#
# Several GPUs (a parameter file with "distributed": {"num_gpus": 4}, e.g.
# parameter_boundary_split_brazil_allsoundings.json): ask for them on the command line and give
# ONE experiment per job, since a run then uses all the GPUs of the job:
#   PARAM_FILE=parameter_boundary_split_brazil_allsoundings.json EXPERIMENTS="single" \
#       sbatch --gpus=4 --job-name=bnd_single launch_boundary_split_isambard.sh
# The job keeps one task; the trainer starts one process per extra GPU itself.
#
# Written for the u6za project. For another project change --account above and pass REPO / SIF;
# the cache directories are in the parameter file.

REPO="${REPO:-/projects/u6za/public/Nawid/GATES_LPDM_emulator}"
SIF="${SIF:-/projects/u6za/data/env/gates_env_v2.sif}"
PARAM_FILE="${PARAM_FILE:-parameter_boundary_split_brazil.json}"
EXPERIMENTS_FILE="${EXPERIMENTS_FILE:-experiments_boundary_split_brazil.json}"
LOG_DIR="${LOG_DIR:-${REPO}/output_logs}"

cd "${REPO}" || exit 1
mkdir -p "${LOG_DIR}"
echo "=== Job ${SLURM_JOB_ID} started at $(date) on $(hostname) ==="
nvidia-smi -L || true

COMMON=()
for item in ${OVERRIDES}; do          # space-separated KEY=JSON items (no spaces inside an item)
  COMMON+=(--override "${item}")
done
if [[ -n "${TAG}" ]]; then
  COMMON+=(--tag "${TAG}")
fi

# --- Weights & Biases (same rule as launch_dual_zarr_isambard.sh) -----------
# Online when credentials exist (~/.netrc, written once by `wandb login`) and api.wandb.ai is
# reachable, otherwise offline: the run is then recorded under ${REPO}/wandb and can be uploaded
# later with scripts/sync_offline_wandb.sh (How_Tos/HOW_TO_WandB.md).
if [[ -z "${WANDB_MODE}" ]]; then
  if grep -qs "api.wandb.ai" "${HOME}/.netrc" \
      && curl -s -o /dev/null --max-time 15 https://api.wandb.ai/; then
    WANDB_MODE=online
  else
    WANDB_MODE=offline
    echo "*** FLAG: W&B is OFFLINE for this job (no ~/.netrc credentials or no route to api.wandb.ai)."
    echo "*** Upload the runs later with:  scripts/sync_offline_wandb.sh   (after \`wandb login\`)"
  fi
fi
export WANDB_MODE
export WANDB_DIR="${REPO}/wandb"
mkdir -p "${WANDB_DIR}"

# /projects is a host symlink to /lus/lfs1aip2/projects: bind the Lustre tree and re-expose it
# at /projects so the /projects/... paths of config.yml and the parameter file resolve.
BINDS="/lus,/lus/lfs1aip2/projects:/projects"

run_one() {   # $1 = experiment name ("" = the parameter file as it is), $2 = log file ("" = this job's log)
  local args=("${PARAM_FILE}")
  if [[ -n "$1" ]]; then
    args+=(--experiments "${EXPERIMENTS_FILE}" --experiment "$1")
  fi
  args+=("${COMMON[@]}")
  echo "=== python train_boundary_split_model.py ${args[*]}  (container: ${SIF}) ${2:+-> $2}"
  if [[ -n "$2" ]]; then
    exec > "$2" 2>&1
  fi
  apptainer exec --nv \
    --bind "${BINDS}" \
    --env WANDB_MODE="${WANDB_MODE}",WANDB_DIR="${WANDB_DIR}",PYTHONUNBUFFERED=1,PYTHONFAULTHANDLER=1,PYTHONPATH="${REPO}" \
    "${SIF}" \
    python -u train_boundary_split_model.py "${args[@]}"
}

EXIT_CODE=0
if [[ -z "${EXPERIMENTS}" ]]; then
  run_one "" ""
  EXIT_CODE=$?
else
  PIDS=()
  for experiment in ${EXPERIMENTS}; do
    ( run_one "${experiment}" "${LOG_DIR}/boundary_split_${SLURM_JOB_ID}_${experiment}${TAG:+_${TAG}}.out" ) &
    PIDS+=($!)
    sleep 5   # different timestamps in the run names
  done
  for pid in "${PIDS[@]}"; do
    wait "${pid}" || EXIT_CODE=1
  done
fi
echo "TRAIN_EXIT_CODE=${EXIT_CODE}"
echo "=== Job finished at $(date) ==="
exit ${EXIT_CODE}

#!/bin/bash
# Upload Weights & Biases runs that were recorded offline (a job runs offline when it finds no
# W&B credentials or cannot reach api.wandb.ai; see launch_boundary_split_isambard.sh).
#
# Usage (from the repository root, on a login node):
#   scripts/sync_offline_wandb.sh                 # every offline run that has not been uploaded yet
#   scripts/sync_offline_wandb.sh wandb/wandb/offline-run-20261201_121913-dowf79x0 [...]
#
# Without arguments, the runs under ${WANDB_DIR:-<repo>/wandb}/wandb are uploaded, except those
# already uploaded (wandb leaves a *.synced file) and those written to in the last 10 minutes
# (still training: uploading a run before it has finished leaves it incomplete online).
# The project and entity are the ones stored in each run ("wandb" block of its parameter file).
#
# Needs credentials for this account: run `wandb login` once (it writes ~/.netrc; the key is at
# https://wandb.ai/authorize), or export WANDB_API_KEY for this call.
#
# Written for the u6za project on Isambard-AI; pass REPO / SIF for another checkout or container.

REPO="${REPO:-/projects/u6za/public/Nawid/GATES_LPDM_emulator}"
SIF="${SIF:-/projects/u6za/data/env/gates_env_v2.sif}"
RUNS_DIR="${WANDB_DIR:-${REPO}/wandb}/wandb"

if ! grep -qs "api.wandb.ai" "${HOME}/.netrc" && [[ -z "${WANDB_API_KEY}" ]]; then
  echo "No W&B credentials: run \`wandb login\` once (or export WANDB_API_KEY), then call this again." >&2
  exit 1
fi

RUNS=()
if [[ $# -gt 0 ]]; then
  RUNS=("$@")
else
  for run in "${RUNS_DIR}"/offline-run-*; do
    [[ -d "${run}" ]] || continue
    if compgen -G "${run}/*.synced" > /dev/null; then
      continue                                              # uploaded before
    fi
    if [[ -n "$(find "${run}" -name '*.wandb' -mmin -10)" ]]; then
      echo "skipping ${run##*/}: written to in the last 10 minutes (still running?)"
      continue
    fi
    RUNS+=("${run}")
  done
fi
if [[ ${#RUNS[@]} -eq 0 ]]; then
  echo "Nothing to upload under ${RUNS_DIR}."
  exit 0
fi

echo "Uploading ${#RUNS[@]} run(s) to W&B"
apptainer exec --bind /lus,/lus/lfs1aip2/projects:/projects \
  --env WANDB_API_KEY="${WANDB_API_KEY}" \
  "${SIF}" wandb sync "${RUNS[@]}"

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
# The project and entity are the ones stored in each run ("wandb" block of its parameter file),
# unless ENTITY and / or PROJECT are set: the runs then go there instead, e.g. to the own entity of a
# key that the team's project refuses:
#   ENTITY=<user> scripts/sync_offline_wandb.sh wandb/wandb/offline-run-...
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

SYNC_ARGS=()
[[ -n "${ENTITY}" ]] && SYNC_ARGS+=(--entity "${ENTITY}")
[[ -n "${PROJECT}" ]] && SYNC_ARGS+=(--project "${PROJECT}")
echo "Uploading ${#RUNS[@]} run(s) to W&B${ENTITY:+ (entity ${ENTITY})}${PROJECT:+ (project ${PROJECT})}"
# (in the W&B directory: the default TMPDIR of Isambard, /local/user/<uid>, is not bound into the container)
SYNC_LOG="$(mktemp -p "${WANDB_DIR:-${REPO}/wandb}" sync_log.XXXXXX)"
apptainer exec --bind /lus,/lus/lfs1aip2/projects:/projects \
  --env WANDB_API_KEY="${WANDB_API_KEY}" \
  "${SIF}" wandb sync "${SYNC_ARGS[@]}" "${RUNS[@]}" 2>&1 | tee "${SYNC_LOG}"

# `wandb sync` prints "done." and leaves a *.synced marker even when the server REFUSED the upload
# (2026-12-04: a key without access to the team's project, HTTP 403 "the provided API key cannot
# access this resource"; nothing was uploaded and 14 runs were marked as uploaded). So every run
# is looked up on the server afterwards; a run that is not there loses its marker, so that the
# next call uploads it, and the script fails.
apptainer exec --bind /lus,/lus/lfs1aip2/projects:/projects \
  --env WANDB_API_KEY="${WANDB_API_KEY}" \
  "${SIF}" python - "${SYNC_LOG}" "${RUNS[@]}" <<'PY'
import re, sys
from pathlib import Path
import wandb

log, run_dirs = Path(sys.argv[1]).read_text(), [Path(a) for a in sys.argv[2:]]
api = wandb.Api(timeout=30)
online, missing = [], []
for run_dir in run_dirs:
    run_id = run_dir.name.rstrip("/").rsplit("-", 1)[-1]
    found = re.search(rf"https://wandb\.ai/([^/\s]+)/([^/\s]+)/runs/{re.escape(run_id)}\b", log)
    try:
        if not found:
            raise RuntimeError("wandb sync printed no address for it")
        api.run(f"{found.group(1)}/{found.group(2)}/{run_id}")
        online.append(run_id)
    except Exception as error:
        missing.append((run_dir, str(error).splitlines()[0][:150]))
        for marker in run_dir.glob("*.synced"):
            marker.unlink()
print(f"On the server: {len(online)} of {len(run_dirs)} run(s).")
for run_dir, why in missing:
    print(f"NOT uploaded: {run_dir.name}: {why}")
if missing:
    print("The upload markers of those runs were removed: fix the access (the key in ~/.netrc must be allowed to "
          "write to the runs' entity / project) and call this script again.")
    sys.exit(1)
PY
STATUS=$?
rm -f "${SYNC_LOG}"
exit ${STATUS}

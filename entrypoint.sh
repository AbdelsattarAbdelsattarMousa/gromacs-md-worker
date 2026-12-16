#!/usr/bin/env bash
set -euo pipefail

# Required for HF sync:
#   HF_REPO     e.g. ABasha154/qsarify-camber-l4-pilot-20261202
#   HF_TOKEN    Hugging Face token with write access to HF_REPO
# Optional:
#   HF_SUBDIR         subdirectory in HF dataset (default: runs/salad)
#   TPR_PATH          path to .tpr inside HF_REPO (default: ${HF_SUBDIR}/${DEFFNM}.tpr)
#   DEFFNM            GROMACS file prefix (default: md)
#   NTOMP             OpenMP threads (default: nproc, capped at 16)
#   CPT_MIN           checkpoint interval in minutes (default: 5)
#   SYNC_MIN          background HF upload interval in minutes (default: 15)
#   BENCH_STEPS       if set (e.g. 25000), runs a quick benchmark (-noconfout) and stops
#   EXTRA_GMX_FLAGS   default: "-nb gpu -pme gpu -bonded gpu"
#   DISCORD_WEBHOOK   optional Discord webhook URL for status & ns/day alerts

export HF_REPO=${HF_REPO:-}
export HF_TOKEN=${HF_TOKEN:-}
export HF_SUBDIR=${HF_SUBDIR:-runs/salad}
export DEFFNM=${DEFFNM:-md}
export TPR_PATH=${TPR_PATH:-${HF_SUBDIR}/${DEFFNM}.tpr}
export CPT_MIN=${CPT_MIN:-5}
export SYNC_MIN=${SYNC_MIN:-15}
export BENCH_STEPS=${BENCH_STEPS:-}
export EXTRA_GMX_FLAGS=${EXTRA_GMX_FLAGS:--nb gpu -pme gpu -bonded gpu}
export DISCORD_WEBHOOK=${DISCORD_WEBHOOK:-}

CORES=$(nproc)
if [ -n "${NTOMP:-}" ]; then
  THREADS="$NTOMP"
else
  THREADS=$(( CORES > 16 ? 16 : CORES ))
fi

GPU_NAME=$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -1 || echo "unknown GPU")
CPU_NAME=$(awk -F: '/model name/{print $2; exit}' /proc/cpuinfo 2>/dev/null | xargs || echo "unknown CPU")
NODE_ID=${SALAD_MACHINE_ID:-${CONTAINER_ID:-$(hostname)}}

notify() {
  local msg="$1"
  echo "[$(date '+%F %T')] $msg"
  if [ -n "$DISCORD_WEBHOOK" ]; then
    NOTIFY_MSG="$msg" python3 -c '
import json, os, urllib.request
req = urllib.request.Request(
    os.environ["DISCORD_WEBHOOK"],
    data=json.dumps({"content": os.environ["NOTIFY_MSG"]}).encode(),
    headers={"Content-Type": "application/json", "User-Agent": "gromacs-md-worker"},
)
try:
    urllib.request.urlopen(req, timeout=15).read()
except Exception as e:
    print("Discord notify failed:", e)
' || true
  fi
}

echo "=== GROMACS MD WORKER ==="
echo "Node: $NODE_ID | GPU: $GPU_NAME | CPU: $CPU_NAME (${CORES} cores, using -ntomp ${THREADS})"
gmx --version | head -n 12

if [ -z "$HF_REPO" ] || [ -z "$HF_TOKEN" ]; then
  echo "ERROR: HF_REPO and HF_TOKEN environment variables are required."
  echo "Sleeping 3600s so container does not crash-loop."
  sleep 3600
  exit 1
fi

mkdir -p /work/run
cd /work/run

# 1. Sync input TPR and any existing checkpoint/completion marker from HF
python3 - <<'PY'
import os
from huggingface_hub import HfApi, hf_hub_download

repo = os.environ["HF_REPO"]
token = os.environ["HF_TOKEN"]
subdir = os.environ.get("HF_SUBDIR", "runs/salad").strip("/")
deffnm = os.environ.get("DEFFNM", "md")
tpr_path = os.environ.get("TPR_PATH", f"{subdir}/{deffnm}.tpr").strip("/")
bench = bool(os.environ.get("BENCH_STEPS", "").strip())

api = HfApi(token=token)
files = set(api.list_repo_files(repo_id=repo, repo_type="dataset"))

if not bench and f"{subdir}/{deffnm}.gro" in files:
    open("ALREADY_DONE", "w").write("1")
    print(f"Found {subdir}/{deffnm}.gro in HF dataset -> job already complete.")
else:
    if tpr_path not in files:
        raise SystemExit(f"ERROR: TPR_PATH '{tpr_path}' not found in dataset '{repo}'")
    local_tpr = hf_hub_download(repo_id=repo, repo_type="dataset", filename=tpr_path, token=token, local_dir="/work/dl")
    os.replace(local_tpr, f"/work/run/{deffnm}.tpr")
    print(f"Downloaded TPR -> /work/run/{deffnm}.tpr")
    if not bench:
        for ext in ("cpt", "xtc", "edr", "log"):
            remote = f"{subdir}/{deffnm}.{ext}"
            if remote in files:
                p = hf_hub_download(repo_id=repo, repo_type="dataset", filename=remote, token=token, local_dir="/work/dl")
                os.replace(p, f"/work/run/{deffnm}.{ext}")
                print(f"Restored {remote}")
PY

if [ -f ALREADY_DONE ]; then
  notify "✅ MD job \`${HF_SUBDIR}/${DEFFNM}\` already complete on HF. Stop the container group."
  sleep 86400
  exit 0
fi

upload_files() {
  python3 - <<'PY'
import os, glob
from huggingface_hub import HfApi

repo = os.environ["HF_REPO"]
token = os.environ["HF_TOKEN"]
subdir = os.environ.get("HF_SUBDIR", "runs/salad").strip("/")
deffnm = os.environ.get("DEFFNM", "md")
api = HfApi(token=token)

for ext in ("cpt", "log", "edr", "xtc", "gro"):
    fn = f"{deffnm}.{ext}"
    if os.path.exists(fn) and os.path.getsize(fn) > 0:
        try:
            api.upload_file(
                path_or_fileobj=fn,
                path_in_repo=f"{subdir}/{fn}",
                repo_id=repo,
                repo_type="dataset",
            )
            print(f"Uploaded {fn} -> {subdir}/{fn}")
        except Exception as e:
            print(f"Upload failed for {fn}: {e}")
PY
}

# 2. Quick benchmark mode
if [ -n "$BENCH_STEPS" ]; then
  notify "🧪 Starting GROMACS benchmark (${BENCH_STEPS} steps) on **${GPU_NAME}** | ${CPU_NAME} (${THREADS} threads)"
  # shellcheck disable=SC2086
  gmx mdrun -deffnm "$DEFFNM" -nsteps "$BENCH_STEPS" -noconfout -ntmpi 1 -ntomp "$THREADS" $EXTRA_GMX_FLAGS
  PERF=$(grep -E "^Performance:" "${DEFFNM}.log" | tail -1 || echo "Performance: unknown")
  upload_files
  notify "🏁 **GROMACS Benchmark Done** (${BENCH_STEPS} steps)\n- GPU: **${GPU_NAME}**\n- CPU: ${CPU_NAME} (${THREADS} threads)\n- ${PERF}\n- Log uploaded to \`${HF_REPO}/${HF_SUBDIR}/${DEFFNM}.log\`\n(Stop the SaladCloud container group now.)"
  sleep 86400
  exit 0
fi

# 3. Production auto-resume mode with periodic HF checkpoint sync
RESUME_NOTE="fresh start"
[ -f "${DEFFNM}.cpt" ] && RESUME_NOTE="resumed from checkpoint"
notify "▶️ GROMACS MD (${RESUME_NOTE}) on **${GPU_NAME}** | ${CPU_NAME} (${THREADS}t) -> \`${HF_SUBDIR}/${DEFFNM}\`"

(
  while true; do
    sleep "$(( SYNC_MIN * 60 ))"
    upload_files
  done
) &
SYNC_PID=$!
trap 'kill $SYNC_PID 2>/dev/null || true' EXIT

# shellcheck disable=SC2086
gmx mdrun -deffnm "$DEFFNM" -cpi "${DEFFNM}.cpt" -cpt "$CPT_MIN" -append -ntmpi 1 -ntomp "$THREADS" $EXTRA_GMX_FLAGS

kill "$SYNC_PID" 2>/dev/null || true
PERF=$(grep -E "^Performance:" "${DEFFNM}.log" | tail -1 || echo "Performance: unknown")
upload_files
notify "🎉 **GROMACS MD Complete!** \`${HF_SUBDIR}/${DEFFNM}\`\n- GPU: **${GPU_NAME}**\n- ${PERF}\n- Results uploaded to \`${HF_REPO}/${HF_SUBDIR}/\`\n(Stop the SaladCloud container group now.)"
sleep 86400

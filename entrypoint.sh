#!/usr/bin/env bash
# Salad Vidu stage-1 test: prove the model runs at real-time chunk speed
# on one US RTX 5090 node. Writes progress to $STATE_FILE for /status.
# Secrets (HF_TOKEN, STATUS_TOKEN) come from env; never printed.
set -u
export VIDU_S3_ROOT="${VIDU_S3_ROOT:-/workspace/vidu-s3-workspace}"
STATE_FILE="${STATE_FILE:-/tmp/vidu-test-state.json}"
export STATE_FILE
mkdir -p "$VIDU_S3_ROOT"
cd /opt/vidu-s3-single-gpu-nvfp4 || exit 1

state() { # state <stage> <detail>
  python3 - "$1" "$2" <<'PY'
import json, os, sys, time
path = os.environ["STATE_FILE"]
try:
    cur = json.load(open(path))
except Exception:
    cur = {"history": []}
cur["stage"] = sys.argv[1]
cur["detail"] = sys.argv[2]
cur["updated_at"] = time.time()
cur.setdefault("history", []).append(
    {"stage": sys.argv[1], "detail": sys.argv[2], "at": cur["updated_at"]})
json.dump(cur, open(path, "w"), indent=2)
print(f"[vidu-test] {sys.argv[1]}: {sys.argv[2]}", flush=True)
PY
}

python3 /opt/status_server.py &
state "starting" "status server up on port ${PORT:-8080}"

# 0. Preflight gate: driver + free VRAM for TEST_MODE (default microbluey).
# On hard failure with SALAD_IMDS_REALLOCATE=1, Salad moves us to another
# node (free) instead of burning billed time on a bad host.
if ! python3 /opt/preflight.py; then
  state "preflight-failed" "node failed driver/VRAM gate for TEST_MODE=${TEST_MODE:-microbluey}; reallocation requested if enabled - if instance does not move, kill group and redeploy"
  sleep infinity
fi
state "preflight-passed" "driver/VRAM gate ok for TEST_MODE=${TEST_MODE:-microbluey}"

# 1. GPU + driver report (CUDA 13 needs a recent host driver; this is the coin-flip)
if command -v nvidia-smi >/dev/null 2>&1; then
  GPU_LINE="$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1 | head -1)"
  state "gpu" "$GPU_LINE"
else
  state "gpu-missing" "nvidia-smi not found"
fi

# 2. Environment (repo script installs upstream env + package, editable)
if [ ! -x "$VIDU_S3_ROOT/venv/bin/python" ]; then
  state "setup" "running scripts/setup_env.sh"
  bash scripts/setup_env.sh || { state "failed" "setup_env.sh failed"; sleep infinity; }
fi
PY="$VIDU_S3_ROOT/venv/bin/python"
CACHE="$VIDU_S3_ROOT/quant_cache"

# 3. Weights: Avatar Mini only, skip Refiner. Needs HF_TOKEN with Gemma terms accepted.
if [ -z "${HF_TOKEN:-}" ]; then
  state "blocked" "HF_TOKEN not set - weights download needs a Hugging Face read token with Gemma terms accepted"
  sleep infinity
fi
state "download" "downloading Avatar Mini weights (skip refiner)"
"$PY" scripts/download_avatar_mini.py --root "$VIDU_S3_ROOT" --skip-refiner \
  || { state "failed" "download_avatar_mini.py failed"; sleep infinity; }

# 4. Cold run at 384 (writes NVFP4 cache), then warm run (cache_hit=true expected)
state "cold-run" "official example, 384, nvfp4, cold cache"
"$PY" scripts/run_avatar_mini.py --resolution 384 --duration "${DURATION:-30}" --seed 0 \
  --quant-backend nvfp4 --skip-refiner --quant-cache-dir "$CACHE" \
  --out-dir "$VIDU_S3_ROOT/outputs/cold" \
  || { state "failed" "cold run failed"; sleep infinity; }

state "warm-run" "official example, 384, nvfp4, warm cache"
"$PY" scripts/run_avatar_mini.py --resolution 384 --duration "${DURATION:-30}" --seed 0 \
  --quant-backend nvfp4 --skip-refiner --quant-cache-dir "$CACHE" \
  --out-dir "$VIDU_S3_ROOT/outputs/warm" \
  || { state "failed" "warm run failed"; sleep infinity; }

# 5. Surface benchmark.json summary in state (chunk timing is the pass/fail)
python3 - "$VIDU_S3_ROOT/outputs/warm/benchmark.json" <<'PY' || true
import json, os, sys
bench = json.load(open(sys.argv[1]))
path = os.environ["STATE_FILE"]
cur = json.load(open(path))
cur["benchmark"] = bench
json.dump(cur, open(path, "w"), indent=2)
PY
state "done" "cold+warm runs finished - see /status benchmark; kill the group to stop billing"
sleep infinity

#!/usr/bin/env bash
# Salad Vidu container. MODE=live (default): load the model resident and serve the
# streaming websocket + client page on $PORT. MODE=bench: stage-1 cold/warm benchmark.
# Progress goes to $STATE_FILE (served at /status while setup runs) and to stdout.
# Secrets (HF_TOKEN, STATUS_TOKEN/STREAM_TOKEN) come from env; never printed.
set -u
export VIDU_S3_ROOT="${VIDU_S3_ROOT:-/workspace/vidu-s3-workspace}"
STATE_FILE="${STATE_FILE:-/tmp/vidu-test-state.json}"
export STATE_FILE
MODE="${MODE:-live}"
mkdir -p "$VIDU_S3_ROOT"
cd /opt/vidu-s3-single-gpu-nvfp4 || exit 1

# Keep the container up briefly after a failure so /status can be read, then exit (stops billing).
hold() { sleep "${FAIL_HOLD_SEC:-900}"; exit 1; }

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
print(f"[vidu] {sys.argv[1]}: {sys.argv[2]}", flush=True)
PY
}

python3 /opt/status_server.py &
STATUS_PID=$!
state "starting" "mode=$MODE; status server up on port ${PORT:-8080}"

if ! python3 /opt/preflight.py; then
  state "preflight-failed" "node failed driver/VRAM gate for TEST_MODE=${TEST_MODE:-microbluey}; reallocation requested if enabled - if instance does not move, kill group and redeploy"
  hold
fi
state "preflight-passed" "driver/VRAM gate ok"

if command -v nvidia-smi >/dev/null 2>&1; then
  state "gpu" "$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1 | head -1)"
else
  state "gpu-missing" "nvidia-smi not found"
fi

if [ ! -x "$VIDU_S3_ROOT/venv/bin/python" ]; then
  state "setup" "running scripts/setup_env.sh"
  bash scripts/setup_env.sh || { state "failed" "setup_env.sh failed"; hold; }
fi
PY="$VIDU_S3_ROOT/venv/bin/python"
CACHE="$VIDU_S3_ROOT/quant_cache"

if [ -z "${HF_TOKEN:-}" ]; then
  state "blocked" "HF_TOKEN not set - weights download needs a Hugging Face read token with Gemma terms accepted"
  hold
fi
state "download" "downloading Avatar Mini weights (skip refiner)"
"$PY" scripts/download_avatar_mini.py --root "$VIDU_S3_ROOT" --skip-refiner \
  || { state "failed" "download_avatar_mini.py failed"; hold; }

if [ "$MODE" = "live" ]; then
  state "stream-deps" "installing aiohttp + pillow into the model venv"
  "$PY" -m pip --isolated --disable-pip-version-check install --no-user -q aiohttp pillow \
    || { state "failed" "pip install aiohttp pillow failed"; hold; }
  if [ "${TTS_PROVIDER:-}" = "kokoro" ]; then
    state "kokoro" "installing + pre-fetching local Kokoro voice (best effort)"
    export HF_HOME="${HF_HOME:-$VIDU_S3_ROOT/cache/huggingface}"
    "$PY" -m pip --isolated --disable-pip-version-check install --no-user -q kokoro soundfile \
      && "$PY" -c "from kokoro import KPipeline; p=KPipeline(lang_code='a'); list(p('Ready.', voice='${KOKORO_VOICE:-af_heart}')); print('kokoro ok')" \
      || state "kokoro-failed" "Kokoro setup failed; streaming still works, 'say'/'speak' will report no voice. Use TTS_BASE_URL instead."
  fi
  if [ -n "${TS_AUTHKEY:-}" ]; then
    state "tailscale" "joining your tailnet (userspace) so the brain can reach your own device"
    if command -v tailscaled >/dev/null 2>&1; then
      "$PY" -m pip --isolated --disable-pip-version-check install --no-user -q aiohttp-socks \
        || state "tailscale-failed" "pip install aiohttp-socks failed"
      mkdir -p /tmp/tailscale
      tailscaled --tun=userspace-networking --socks5-server=127.0.0.1:1055 \
        --state=mem: --socket=/tmp/tailscale/tailscaled.sock >/tmp/tailscaled.log 2>&1 &
      sleep 3
      if tailscale --socket=/tmp/tailscale/tailscaled.sock up --authkey="$TS_AUTHKEY" \
           --hostname="salad-vidu-$(head -c4 /dev/urandom | od -An -tx1 | tr -d ' \n')" --accept-dns=false --timeout=60s >/tmp/tailscale-up.log 2>&1; then
        export BRAIN_SOCKS_PROXY="socks5://127.0.0.1:1055"
        state "tailscale-up" "joined the tailnet; brain requests go through it"
      else
        state "tailscale-failed" "tailscale up failed: $(tail -c 200 /tmp/tailscale-up.log | tr '\n' ' ')"
      fi
    else
      state "tailscale-failed" "tailscale is not installed in this image"
    fi
    unset TS_AUTHKEY
  fi
  if [ -z "${STREAM_TOKEN:-${STATUS_TOKEN:-}}" ]; then
    state "blocked" "STREAM_TOKEN not set - refusing to open the websocket to the internet without a token"
    hold
  fi
  if [ -n "${REFERENCE_IMAGE_B64:-}" ]; then if printf '%s' "$REFERENCE_IMAGE_B64" | base64 -d > /tmp/avatar-reference.jpg 2>/dev/null && [ -s /tmp/avatar-reference.jpg ]; then export AVATAR_IMAGE=/tmp/avatar-reference.jpg; export AVATAR_PROMPT="${AVATAR_PROMPT:-A person talking naturally to the camera, friendly expression, natural head movement.}"; echo "[entrypoint] using uploaded avatar reference photo"; else echo "[entrypoint] REFERENCE_IMAGE_B64 invalid; using built-in default avatar"; fi; unset REFERENCE_IMAGE_B64; fi; state "live" "handing port ${PORT:-8080} to the stream server; engine loads next (see /status engine_state)"
  kill "$STATUS_PID" 2>/dev/null; wait "$STATUS_PID" 2>/dev/null
  cd /opt
  export ENGINE=vidu PYTHONPATH=/opt PYTHONDONTWRITEBYTECODE=1
  exec "$PY" -m stream.stream_server
fi

# ---- MODE=bench (stage-1 benchmark, unchanged) ----
state "cold-run" "official example, 384, nvfp4, cold cache"
"$PY" scripts/run_avatar_mini.py --resolution 384 --duration "${DURATION:-30}" --seed 0 \
  --quant-backend nvfp4 --skip-refiner --quant-cache-dir "$CACHE" \
  --out-dir "$VIDU_S3_ROOT/outputs/cold" \
  || { state "failed" "cold run failed"; hold; }
state "warm-run" "official example, 384, nvfp4, warm cache"
"$PY" scripts/run_avatar_mini.py --resolution 384 --duration "${DURATION:-30}" --seed 0 \
  --quant-backend nvfp4 --skip-refiner --quant-cache-dir "$CACHE" \
  --out-dir "$VIDU_S3_ROOT/outputs/warm" \
  || { state "failed" "warm run failed"; hold; }
python3 - "$VIDU_S3_ROOT/outputs/warm/benchmark.json" <<'PY' || true
import json, os, sys
bench = json.load(open(sys.argv[1]))
path = os.environ["STATE_FILE"]
cur = json.load(open(path))
cur["benchmark"] = bench
json.dump(cur, open(path, "w"), indent=2)
PY
state "done" "cold+warm runs finished - see /status benchmark; kill the group to stop billing"
hold

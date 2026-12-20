#!/usr/bin/env bash
# One-command deploy of the live avatar to Salad, with a hard auto-stop.
#   export SALAD_API_KEY=...   HF_TOKEN=...      (read tokens; never commit or paste in chat)
#   ./tools/deploy_live.sh
# Optional: ORG (fukgradle) PROJECT (default) MAX_MINUTES (45) DRY_RUN=1
# EARTHRUNTIME_KEY=... sets the brain (base URL, model qwen3.6-35b, key). Use a dedicated low-balance key.
# Brain/voice (all optional, passed through): BRAIN_BASE_URL BRAIN_API_KEY BRAIN_MODEL BRAIN_SYSTEM
#   TS_AUTHKEY=<tailscale auth key> lets the container reach a brain on your own tailnet (BRAIN_BASE_URL=http://100.x.y.z:PORT/v1)
#   TTS_PROVIDER=kokoro (local) or TTS_BASE_URL TTS_API_KEY TTS_MODEL TTS_VOICE (OpenAI-compatible)
# Prints the phone URL when the model is ready. Ctrl-C or MAX_MINUTES deletes the group (stops billing).
set -euo pipefail
ORG="${ORG:-fukgradle}"; PROJECT="${PROJECT:-default}"; NAME="${NAME:-vidu-stage2-live}"
MAX_MINUTES="${MAX_MINUTES:-45}"
GPU_CLASS="${GPU_CLASS:-851399fb-7329-4195-a042-d6514b28cf33}"   # RTX 5090 (from the stage-1 runs)
IMAGE="${IMAGE:-ghcr.io/tgodds8-svg/vidu-salad-test:latest}"
API="https://api.salad.com/api/public/organizations/$ORG/projects/$PROJECT/containers"
: "${HF_TOKEN:?set HF_TOKEN}"; [ -n "${DRY_RUN:-}" ] || : "${SALAD_API_KEY:?set SALAD_API_KEY}"
# EarthRuntime shortcut: one key configures the brain (OpenAI-compatible, qwen3.6-35b, reasoning off by default)
if [ -n "${EARTHRUNTIME_KEY:-}" ]; then
  export BRAIN_BASE_URL="${BRAIN_BASE_URL:-https://api.earthruntime.com/v1}"
  export BRAIN_MODEL="${BRAIN_MODEL:-qwen3.6-35b}"
  export BRAIN_API_KEY="${BRAIN_API_KEY:-$EARTHRUNTIME_KEY}"
fi
STREAM_TOKEN="${STREAM_TOKEN:-$(python3 -c 'import secrets;print(secrets.token_urlsafe(36))')}"

BODY=$(NAME="$NAME" IMAGE="$IMAGE" GPU_CLASS="$GPU_CLASS" HF_TOKEN="$HF_TOKEN" STREAM_TOKEN="$STREAM_TOKEN" python3 - <<'PY'
import json, os
print(json.dumps({
  "name": os.environ["NAME"], "autostart_policy": True, "restart_policy": "never",
  "replicas": 1, "country_codes": ["us"],
  "networking": {"protocol": "http", "port": 8080, "auth": False},   # our STREAM_TOKEN is the gate
  "container": {
    "image": os.environ["IMAGE"], "priority": "high",
    "resources": {"cpu": 8, "memory": 32768, "gpu_classes": [os.environ["GPU_CLASS"]],
                  "storage_amount": 107374182400},
    "environment_variables": {
      "MODE": "live", "PORT": "8080", "TEST_MODE": "microbluey", "SALAD_IMDS_REALLOCATE": "1",
      "HF_TOKEN": os.environ["HF_TOKEN"], "STREAM_TOKEN": os.environ["STREAM_TOKEN"],
      "STATUS_TOKEN": os.environ["STREAM_TOKEN"],
      **{k: os.environ[k] for k in ("BRAIN_BASE_URL","BRAIN_API_KEY","BRAIN_MODEL","BRAIN_SYSTEM","BRAIN_MAX_TOKENS",
          "TS_AUTHKEY","TTS_PROVIDER","TTS_BASE_URL","TTS_API_KEY","TTS_MODEL","TTS_VOICE","KOKORO_VOICE") if os.environ.get(k)}}}}))
PY
)
redact() { local t="$1"; for v in HF_TOKEN STREAM_TOKEN BRAIN_API_KEY TTS_API_KEY TS_AUTHKEY; do
    [ -n "${!v:-}" ] && t="${t//${!v}/<$v>}"; done; printf '%s\n' "$t"; }
if [ -n "${DRY_RUN:-}" ]; then redact "$BODY"; exit 0; fi

stop() { echo; echo "Deleting $NAME (stops billing)..."; curl -fsS -X DELETE -H "Salad-Api-Key: $SALAD_API_KEY" "$API/$NAME" >/dev/null && echo "deleted." || echo "DELETE FAILED - delete the group in the Salad portal now."; }
trap 'stop; exit 130' INT TERM

echo "Creating container group $NAME ..."
RESP=$(curl -sS -X POST -H "Salad-Api-Key: $SALAD_API_KEY" -H "Content-Type: application/json" -d "$BODY" -w '\n%{http_code}' "$API")
CODE=${RESP##*$'\n'}; JSON=${RESP%$'\n'*}
[ "$CODE" = 201 ] || [ "$CODE" = 200 ] || { redact "Create failed (HTTP $CODE): $JSON"; exit 1; }
trap 'stop; exit 130' INT TERM
START=$(date +%s); URL=""; LAST=""
echo "Auto-stop in $MAX_MINUTES min. Waiting for a node, weights download (~10 min) and model load..."
while :; do
  [ $(( $(date +%s) - START )) -gt $(( MAX_MINUTES * 60 )) ] && { echo "MAX_MINUTES reached."; stop; exit 2; }
  G=$(curl -sS -H "Salad-Api-Key: $SALAD_API_KEY" "$API/$NAME" || true)
  URL=$(echo "$G" | python3 -c 'import sys,json
try: print(json.load(sys.stdin).get("networking",{}).get("dns") or "")
except Exception: print("")')
  if [ -n "$URL" ]; then
    S=$(curl -sS -m 10 -H "X-Status-Token: $STREAM_TOKEN" "https://$URL/status" 2>/dev/null || true)
    ST=$(echo "$S" | python3 -c 'import sys,json
try:
  d=json.load(sys.stdin); print(d.get("engine_state",{}).get("state") or d.get("stage") or "?")
except Exception: print("waiting")')
    [ "$ST" != "$LAST" ] && { echo "[$(( ($(date +%s)-START)/60 )) min] $ST"; LAST="$ST"; }
    case "$ST" in
      ready) echo; echo "READY. Open on your phone:"; echo "  https://$URL/?token=$STREAM_TOKEN"; break;;
      failed|preflight-failed|blocked) echo "Stopped on: $ST. Details: curl -H 'X-Status-Token: $STREAM_TOKEN' https://$URL/status"; stop; exit 1;;
    esac
  fi
  sleep 15
done
echo; echo "Test it, then press Ctrl-C here (or wait for the auto-stop) to delete the group."
while [ $(( $(date +%s) - START )) -le $(( MAX_MINUTES * 60 )) ]; do sleep 20; done
echo "MAX_MINUTES reached."; stop

# Handoff: Vidu Salad streaming wrapper → Luna app hookup

Source: Claude conversation "Vidu Salad streaming wrapper" (Dec 18, 2026), https://claude.ai/share/732d716d-ae53-408e-be65-c5ab001ee6ac
Note: two Claude responses in the share didn't load (first voice/brain response, final Luna response). Everything below is from the visible text. The Luna hookup was NOT designed or pushed — Claude had only started reading the Luna repo structure when the conversation ended.

## Goal
Real-time talking avatar/companion: Vidu avatar model on a Salad Cloud RTX 5090, streamed to Luke's phone, EarthRuntime Qwen brain, TTS voice, persona = Luna. Personal use only. Luke wants it as hands-off as possible.

## Repo / accounts
- Repo: github.com/tgodds8-svg/vidu-salad-test (main)
- Image: ghcr.io/tgodds8-svg/vidu-salad-test:latest
- Salad: org fukgradle, balance $4.41, auto-recharge OFF (hard cap, do not enable, do not add credits without Luke's explicit go)
- Hugging Face: wwtjd, Gemma access granted, deployed token = salad-vidu18
- Open housekeeping: revoke unused HF tokens salad-vidu14–17; rotate STREAM_TOKEN after tests

## Stage 1 result (proven)
- Warm 363 ms mean / 385 ms p95 per chunk vs 500 ms target, RTX 5090, Avatar Mini 384 NVFP4
- Cold p95 647 ms (over target)
- Caveat: offline steady-state chunk timing only, NOT end-to-end streaming proof. 363 ms likely excludes 2x upscaler, audio prep, and image encoding — true live headroom is thinner than it looks.

## What's built and pushed
Latest commit: 7381d4a (voice/persona panel + QoL). Image build succeeded. All tests are mock/fake — first real GPU run has NOT happened yet.

Commits: streaming server (after bb2abdb) → abc3687 voice/brain layer → 960fd5b EarthRuntime shortcut → 7381d4a voice/persona panel.

Files: engine_base.py, engine_mock.py, stream_server.py, client.html, test_mock.py, test_conversation.py, tools/deploy_live.sh, README.

### Streaming wrapper
- One server, port 8080: serves phone page (client.html), WebSocket, /status
- 25 fps, 12 frames/chunk = 0.48 s audio; wav2vec2 16 kHz 768-dim features
- Frames [chunk,12,3,H,W] reordered time-first before VAE decode
- Client audio queue 0.48 s; LEAD_CHUNKS=2 (face leads voice slightly)
- 384 resolution, NO upscaling yet (defer 2x until latency proven)
- Cold start: renders silent chunks at load so slow first chunks happen before user speaks
- Auth: Salad gateway API-key auth OFF (browsers can't send the header on WebSocket); STREAM_TOKEN (random 32+ chars, ?token= in phone URL) is the only lock
- Mic needs HTTPS; Salad gateway provides it
- 25 mock checks pass; client.html verified in headless Chromium (frames, sync, metrics, reconnect)
- Real model engine UNTESTED on GPU — written against upstream line by line, expect first-run fixes

### Voice/brain layer
- Type message → brain streams reply → TTS sentence-by-sentence (starts after first sentence; merges sentences <24 chars)
- Doesn't speak *actions*, markdown, or emoji; remembers last 20 turns; Interrupt stops reply+speech
- Client: chat box, speak-exactly option, transcript, voice-start latency readout
- Brain env: BRAIN_BASE_URL, BRAIN_API_KEY, BRAIN_MODEL, BRAIN_SYSTEM (persona = only content rule)
- Voice env: TTS_PROVIDER=kokoro (free, local on node, UNTESTED there; Kokoro failure must not break video) or any /audio/speech endpoint
- No brain/TTS env = video + audio-file test still work
- Deploy script redacts secrets in dry-run (verified 0 leaks)

### EarthRuntime
- OpenAI-compatible streaming: https://api.earthruntime.com/v1
- Deploy shortcut: EARTHRUNTIME_KEY fills brain settings, model defaults qwen3.6-35b (reasoning off, fast replies). Luke knows EarthRuntime's nuances — don't re-explain it to him.
- ~$0.10/M input, ~$0.90/M output tokens; zero balance = HTTP 402 shown on page
- Chat only: no voice, no STT

### Voice/persona panel + QoL (7381d4a)
- Panel in client.html: voice dropdown, speed slider, Test button, custom voice ID box, brain-model dropdown, editable persona, custom voice service option (key stays server-side), named presets in browser, last-used re-applied on connect. Live changes, no redeploy.
- Idle shutdown: model loaded + nobody connected 30 min → server exits, billing stops (plus deploy script's own 45-min stop)
- Auto-reconnect resends last 40 messages so she remembers the conversation
- Talk button: phone browser speech recognition (Chrome sends audio to Google)
- Screen stays awake while connected; Full screen mode = her + talk bar only

## Deploy (Luke's go-ahead required — spends credit)
Weights download ~10 min; a run costs ~$0.30–0.50 of the $4.41. Ctrl-C deletes the Salad group and stops billing.

export SALAD_API_KEY=...  HF_TOKEN=...  EARTHRUNTIME_KEY=...  TTS_PROVIDER=kokoro
cd vidu-salad-test && git pull && ./tools/deploy_live.sh

Then open printed URL (?token=...) on phone, tap Connect, send an audio file (lip-sync test) or type/talk.
Deploy script untested against Salad; reads gateway URL from networking.dns (believed field) — if no URL prints, get it from Salad portal.
MODE=bench preserves stage-1 behavior; MODE=live + STREAM_TOKEN = live.

## Risks / unknowns
- Dropped/replacement Salad node = redownload ~45 GiB weights + reconvert; wrapper needs loading state, phone must tolerate long waits
- Secrets (HF token, EarthRuntime key) sit in container settings on a stranger's PC — scoped/revocable keys only
- Unverified: real engine on GPU, Kokoro on node, deploy script networking.dns, true end-to-end latency
- First-run failure evidence needed: /status output + terminal text; watch "Speech → shown" latency — if >~2.5 s, cheapest fixes first (LEAD_CHUNKS), upscale only after

## Next step (where it stopped)
Luke said yes to the Luna app hookup ("Yes please the Luna hool"). Claude started attaching/reading the Luna repo; final response didn't load, so no design/code exists yet. Needed: Luna repo identity/structure, then plan how the stream client embeds in the app. Also confirm whether deploy_live.sh has been run since, and collect /status + latency if so.

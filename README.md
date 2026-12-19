# Vidu live-avatar streaming (stage 2, step 1)

Streams Vidu S3 Avatar Mini from one Salad RTX 5090 to a phone browser. This is the
streaming wrapper only: no TTS voice, no brain. You drive the avatar with an audio file
or your mic, which is the right first test (does it stream and stay in sync?).

## What is here
- `stream/stream_server.py` - one port: client page `/`, websocket `/ws`, `/status`, `/health`.
  Token auth, heartbeats (Salad gateway drops idle sockets at ~100 s), reconnect replaces the old session,
  paced so it never runs more than `LEAD_CHUNKS` (default 1) ahead of real time.
- `stream/engine_vidu.py` - the real model, resident in one process. Per 0.5 s audio chunk:
  DAC+wav2vec conditioning -> backbone -> LightVAE decode -> JPEG. Warm-up at load so
  the cold first chunks are paid before you connect.
- `stream/engine_mock.py` - no-GPU stand-in. `python3 -m tests.test_mock` runs 25 checks.
- `stream/client.html` - phone/desktop client. Plays video+audio on one clock, shows model time,
  jitter, buffer, stalls, RTT, bandwidth, and speech->shown latency.
- `Dockerfile`, `entrypoint.sh` (`MODE=live` default, `MODE=bench` = the old benchmark).

## Wire format (for the later phone app)
client -> server: binary PCM int16 24 kHz mono; JSON `ping`, `end_utterance`, `interrupt`, `stats`.
server -> client: JSON `hello/state/pong/error`; binary chunk =
`[u32 header_len][header json][0.5 s pcm][jpeg x12]` (13 frames on the first chunk).

## Talking to her (brain + voice)
Type in the "Talk to her" box. Text -> brain -> sentences -> TTS -> avatar audio, so she starts speaking
after the first sentence, not the whole reply. "Speak exactly" skips the brain (voice test). Interrupt stops both.
- Brain: any OpenAI-compatible streaming chat endpoint. `BRAIN_BASE_URL` (ending in `/v1`), `BRAIN_API_KEY`,
  `BRAIN_MODEL`, `BRAIN_SYSTEM` (the persona and the only content policy; nothing here filters).
  It must be reachable from the internet, since Salad nodes cannot see your home network.
- EarthRuntime: `export EARTHRUNTIME_KEY=...` before the deploy script sets base URL `https://api.earthruntime.com/v1`
  and model `qwen3.6-35b`. It is chat-only, so voice comes from Kokoro or another TTS provider. Use a dedicated key on a small
  prepaid balance: it sits in the container environment on a stranger's PC, so revoke it after tests.
- Voice: `TTS_PROVIDER=kokoro` (local, free, 24 kHz native; untested on the node) or
  `TTS_BASE_URL`/`TTS_API_KEY`/`TTS_MODEL`/`TTS_VOICE` for an OpenAI-compatible `/audio/speech`.
- Replies are capped (`BRAIN_MAX_TOKENS`, default 300); `*stage directions*`, markdown and emoji are not spoken.
- Not built yet: speech-in (ASR). Typed input first.
- Tested with a fake brain and fake TTS: `python3 -m tests.test_conversation`.

## Daily-use features (client)
- **Voice & persona panel:** voice dropdown, speed, brain model, editable persona, optional custom OpenAI-compatible voice
  endpoint (its key lives only in server memory), named presets (saved in the browser; keys are never saved). Changes apply live.
- **Talk by voice:** the "Talk" button uses the browser's speech recognition (Chrome/Safari). In Chrome that audio goes to Google's
  recognizer. Anything her own voice leaks into the mic while she speaks is ignored; use headphones for the best result.
- **Auto-reconnect + memory:** if the connection drops or the node is replaced, the page reconnects with backoff and re-sends the
  conversation (last 40 messages, kept in this browser) to the fresh server.
- **Screen stays awake** while connected; **Full screen** mode hides everything except her and a talk bar.
- **Cost guards:** `IDLE_SHUTDOWN_MIN` (default 30; 0 disables) exits the server when the model is loaded and nobody has been
  connected that long, which ends the container (restart policy is `never`). After a startup failure the container holds
  `FAIL_HOLD_SEC` (default 900) so `/status` can be read, then exits instead of billing forever. Confirm in the Salad portal
  that an exited group stops billing the first time.

## Run it (hands-off)
```
export SALAD_API_KEY=...   HF_TOKEN=...
./tools/deploy_live.sh
```
It creates the group (RTX 5090, US, high priority), waits for the model, prints the phone URL with a
fresh random token, and deletes the group on Ctrl-C or after `MAX_MINUTES` (default 45). Salad's $0.70/hr
and your prepaid balance with auto-recharge off are the hard cap if the terminal dies.
`DRY_RUN=1` prints the request body (secrets redacted) without calling Salad.

## Run it (manual)
1. Push this folder to github.com/tgodds8-svg/vidu-salad-test (replace the old files). Actions builds the image.
2. Deploy `salad-deploy.live.template.json`: fill image, RTX 5090 class UUID, HF_TOKEN, and a
   long random STREAM_TOKEN (32+ chars). `networking.auth` is false on purpose (browsers can't send
   Salad's API-key header on a websocket), so STREAM_TOKEN is the only gate.
3. Wait for `/status` (header `X-Status-Token`) to show engine_state `ready` (weights download ~10 min, load 1-3 min).
4. On the phone open `https://<gateway-url>/?token=<STREAM_TOKEN>`, Connect, pick an audio file, Send.
5. Read `/status` -> `timing` for per-stage numbers, then kill the group.

## What the first run must answer
- `audio_cond_ms` + `backbone_ms` + `vae_ms` + `convert_ms` + `encode_wait_ms` vs 500 ms. The offline 363 ms figure
  did NOT include audio conditioning or JPEG encode.
- Downlink Mbps and stalls over the real gateway.
- Speech -> shown latency on the client (target: under ~2 s before TTS is added).

## Not verified
`engine_vidu.py` has never run on a GPU. It follows the upstream live worker and the benchmark script
line for line, but the first Salad run is its real test. Server, protocol, client and pacing are tested against the mock.

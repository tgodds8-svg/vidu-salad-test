"""Conversation layer test: fake OpenAI-style brain (SSE) + fake TTS (raw PCM), mock engine.

Run:  python3 -m tests.test_conversation
"""
import asyncio
import json
import os
import struct
import sys
import time

BRAIN_PORT, TTS_PORT, PORT, TTS2_PORT = 18781, 18782, 18783, 18784
os.environ.update(STREAM_TOKEN="tok", ENGINE="mock", MOCK_STEP_MS="60", HOST="127.0.0.1",
                  BRAIN_BASE_URL=f"http://127.0.0.1:{BRAIN_PORT}/v1", BRAIN_API_KEY="brainkey",
                  BRAIN_MODEL="fake-model", BRAIN_SYSTEM="You are a test persona.",
                  TTS_PROVIDER="openai", TTS_BASE_URL=f"http://127.0.0.1:{TTS_PORT}/v1", TTS_VOICE="v1")

import aiohttp
import numpy as np
from aiohttp import web

from stream import stream_server as S
from stream.conversation import SentenceSplitter, clean_for_speech
from stream.engine_mock import MockEngine

fails, seen = [], {"brain": [], "tts": [], "tts2": []}


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        fails.append(name)


# ---- unit: splitter + cleaner -------------------------------------------------
sp, out = SentenceSplitter(), []
for d in ["Hello the", "re! How are ", "you today? I was ", "thinking about you.", " Tell me more"]:
    out += sp.feed(d)
out += sp.flush()
check("splitter cuts on sentence ends, early first piece, merges short ones", out == ["Hello there!", "How are you today? I was thinking about you.", "Tell me more"], out)  # short sentences merge on purpose
check("cleaner drops *actions*, markdown, emoji",
      clean_for_speech("*smiles softly* Hi **you** \U0001F60A  # ok") == "Hi you ok", clean_for_speech("*smiles softly* Hi **you** \U0001F60A  # ok"))
check("splitter hard-splits long runs", all(len(p) <= 230 for p in SentenceSplitter().feed("word " * 120)))


# ---- fake brain + tts servers --------------------------------------------------
async def chat(request):
    body = await request.json()
    seen["brain"].append({"auth": request.headers.get("Authorization"), "body": body})
    resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
    await resp.prepare(request)
    last = body["messages"][-1]["content"]
    text = f"*waves* You said {last}. That is lovely! Tell me more about it."
    for i in range(0, len(text), 7):
        await resp.write(b"data: " + json.dumps({"choices": [{"delta": {"content": text[i:i + 7]}}]}).encode() + b"\n\n")
        await asyncio.sleep(0.01)
    await resp.write(b"data: [DONE]\n\n")
    return resp


async def speech(request):
    body = await request.json()
    seen["tts"].append({"body": body})
    n = int(24000 * (0.4 + 0.02 * len(body["input"])))
    t = np.arange(n) / 24000
    pcm = (np.sin(2 * np.pi * 180 * t) * 0.5 * 32767).astype("<i2").tobytes()
    return web.Response(body=pcm, content_type="audio/pcm")


async def speech2(request):
    body = await request.json()
    seen["tts2"].append({"auth": request.headers.get("Authorization"), "body": body})
    t = np.arange(24000) / 24000
    return web.Response(body=(np.sin(2 * np.pi * 300 * t) * 0.5 * 32767).astype("<i2").tobytes())


def parse(blob):
    hl = struct.unpack("<I", blob[:4])[0]
    h = json.loads(blob[4:4 + hl])
    return h, blob[4 + hl:4 + hl + h["audio_bytes"]]


async def main():
    runners = []
    for port, routes in ((BRAIN_PORT, [web.post("/v1/chat/completions", chat)]),
                         (TTS_PORT, [web.post("/v1/audio/speech", speech)]),
                         (TTS2_PORT, [web.post("/v2/audio/speech", speech2)])):
        a = web.Application(); a.add_routes(routes)
        r = web.AppRunner(a); await r.setup(); await web.TCPSite(r, "127.0.0.1", port).start(); runners.append(r)
    app = S.make_app(MockEngine(height=96, width=64))
    r = web.AppRunner(app); await r.setup(); await web.TCPSite(r, "127.0.0.1", PORT).start(); runners.append(r)

    async with aiohttp.ClientSession() as http:
        ws = await http.ws_connect(f"http://127.0.0.1:{PORT}/ws?token=tok")
        events, chunks = [], []

        async def pump(seconds):
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                try:
                    m = await ws.receive(timeout=0.5)
                except asyncio.TimeoutError:
                    continue
                if m.type == aiohttp.WSMsgType.TEXT:
                    events.append(json.loads(m.data))
                elif m.type == aiohttp.WSMsgType.BINARY:
                    chunks.append(parse(m.data))

        await pump(1.0)
        hello = next(e for e in events if e["type"] == "hello")
        check("hello advertises brain+tts", hello["conversation"] == {"brain": True, "tts": True}, hello.get("conversation"))

        await ws.send_str(json.dumps({"type": "say", "text": "good morning"}))
        await pump(6.0)
        tr = [e for e in events if e["type"] == "transcript"]
        check("user transcript echoed", any(e["role"] == "user" and e["text"] == "good morning" for e in tr))
        reply = "".join(e["text"] for e in tr if e["role"] == "assistant")
        check("brain reply streamed as deltas", "You said good morning" in reply and len([e for e in tr if e["role"] == "assistant"]) > 3, reply)
        b = seen["brain"][0]
        check("brain got bearer key, model, system prompt, user msg",
              b["auth"] == "Bearer brainkey" and b["body"]["model"] == "fake-model" and b["body"]["stream"] is True
              and b["body"]["messages"][0] == {"role": "system", "content": "You are a test persona."}
              and b["body"]["messages"][-1] == {"role": "user", "content": "good morning"})
        spoken = [t["body"]["input"] for t in seen["tts"]]
        check("tts got sentences, not stage directions", len(spoken) >= 2 and all("*" not in s and "waves" not in s for s in spoken), spoken)
        check("tts asked for the configured voice", all(t["body"]["voice"] == "v1" and t["body"]["response_format"] == "pcm" for t in seen["tts"]))
        speech_chunks = [c for c in chunks if c[0]["speech"]]
        check("speech audio reached the avatar stream", len(speech_chunks) >= 2, len(speech_chunks))
        check("speech audio is non-silent", any(np.abs(np.frombuffer(c[1], "<i2")).max() > 5000 for c in speech_chunks))
        lat = next((e for e in events if e["type"] == "latency"), None)
        check("first-audio latency reported", lat is not None and lat["first_audio_ms"] < 3000, lat)

        # second turn keeps history
        await ws.send_str(json.dumps({"type": "say", "text": "and again"}))
        await pump(5.0)
        msgs = seen["brain"][-1]["body"]["messages"]
        check("history carried to second turn", [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"][:len(msgs)]
              and len(msgs) == 4, [m["role"] for m in msgs])

        # speak exactly: no brain call
        n_brain = len(seen["brain"])
        await ws.send_str(json.dumps({"type": "speak", "text": "Exactly this sentence."}))
        await pump(3.0)
        check("speak bypasses the brain", len(seen["brain"]) == n_brain and seen["tts"][-1]["body"]["input"] == "Exactly this sentence.")


        # ---- runtime voice / persona / custom endpoint ----
        st0 = hello["state"]
        check("state lists voices, persona, model; no secrets", st0["voices"] and st0["voice"] == "v1" and st0["persona"] == "You are a test persona."
              and st0["model"] == "fake-model" and "brainkey" not in json.dumps(st0), st0)

        async def cfg(**kw):
            events.clear()
            await ws.send_str(json.dumps({"type": "config", **kw}))
            await pump(0.6)
            return next((e for e in events if e["type"] == "config"), None), [e for e in events if e["type"] == "error"]

        r, e = await cfg(voice="v2", speed=1.25)
        check("config echoes new voice/speed", r and r["state"]["voice"] == "v2" and r["state"]["speed"] == 1.25 and not e, (r, e))
        await ws.send_str(json.dumps({"type": "speak", "text": "Voice check."}))
        await pump(2.0)
        last = seen["tts"][-1]["body"]
        check("tts used switched voice and speed", last["voice"] == "v2" and last["speed"] == 1.25, last)

        r, e = await cfg(persona="You are a pirate.", model="other-model")
        await ws.send_str(json.dumps({"type": "say", "text": "ahoy"}))
        await pump(4.0)
        b = seen["brain"][-1]["body"]
        check("persona and model switched live", b["model"] == "other-model" and b["messages"][0]["content"] == "You are a pirate.", b["messages"][0])

        r, e = await cfg(custom={"base_url": f"http://127.0.0.1:{TTS2_PORT}/v2", "api_key": "ttskey", "model": "m2", "voice": "cv"}, use_custom=True)
        check("custom endpoint accepted, key not echoed", r and r["state"]["provider"] == "custom" and r["state"]["custom"]["has_key"] and "ttskey" not in json.dumps(r), r)
        await ws.send_str(json.dumps({"type": "speak", "text": "Custom voice."}))
        await pump(2.5)
        c = seen["tts2"][-1] if seen["tts2"] else None
        check("custom endpoint received request with its key/model/voice",
              c and c["auth"] == "Bearer ttskey" and c["body"]["model"] == "m2" and c["body"]["voice"] == "cv" and c["body"]["input"] == "Custom voice.", c)

        r, e = await cfg(custom={"base_url": "not a url"})
        check("bad custom URL rejected", bool(e), e)
        r, e = await cfg(use_custom=False)
        n2 = len(seen["tts2"]); n1 = len(seen["tts"])
        await ws.send_str(json.dumps({"type": "speak", "text": "Back to built-in."}))
        await pump(2.0)
        check("switching back uses built-in provider again", len(seen["tts"]) == n1 + 1 and len(seen["tts2"]) == n2, (len(seen["tts"]) - n1, len(seen["tts2"]) - n2))

        # interrupt mid-reply
        n_tts = len(seen["tts"])
        await ws.send_str(json.dumps({"type": "say", "text": "interrupt me"}))
        await pump(0.5)
        await ws.send_str(json.dumps({"type": "interrupt"}))
        chunks.clear()
        await pump(3.0)
        check("interrupt stops speech quickly", sum(c[0]["speech"] for c in chunks) <= 2, sum(c[0]["speech"] for c in chunks))
        errs = [e for e in events if e["type"] == "error"]
        check("no errors during run", not errs, errs)
        st = await (await http.get(f"http://127.0.0.1:{PORT}/status", headers={"X-Status-Token": "tok"})).json()
        check("status shows conversation caps", st["conversation"] == {"brain": True, "tts": True})
        await ws.close()
    for r in runners:
        await r.cleanup()


async def brain_retry_test():
    import aiohttp
    from aiohttp import web as _w
    from stream import conversation as C
    C.BRAIN_RETRY_BASE_S = 0.01
    calls = {"n": 0}

    async def flaky(request):
        calls["n"] += 1
        if calls["n"] < 3:
            return _w.json_response({"error": {"message": "Service Unavailable", "code": "503"}}, status=503)
        resp = _w.StreamResponse(); await resp.prepare(request)
        await resp.write(b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\ndata: [DONE]\n\n')
        return resp
    app = _w.Application(); app.router.add_post("/v1/chat/completions", flaky)
    runner = _w.AppRunner(app); await runner.setup(); await _w.TCPSite(runner, "127.0.0.1", 18941).start()
    async with aiohttp.ClientSession() as http:
        b = C.Brain("http://127.0.0.1:18941/v1", "k", "m", "sys", 50)
        out = "".join([d async for d in b.stream(http, [{"role": "user", "content": "hi"}])])
        check("brain retries transient 503s then streams", out == "hello" and calls["n"] == 3, (out, calls))
        calls["n"] = -10          # always 503
        try:
            [d async for d in b.stream(http, [{"role": "user", "content": "hi"}])]
            check("persistent 503 still raises after retries", False)
        except RuntimeError as exc:
            check("persistent 503 still raises after retries", "503" in str(exc), str(exc))
    await runner.cleanup()

    # live model list from {base}/models
    async def models(request):
        return _w.json_response({"data": [{"id": "qwen3.6-35b"}, {"id": "gpt-oss-120b"}, {"nope": 1}]})
    app = _w.Application(); app.router.add_get("/v1/models", models)
    runner = _w.AppRunner(app); await runner.setup(); await _w.TCPSite(runner, "127.0.0.1", 18942).start()
    conv = C.Conversation(C.Brain("http://127.0.0.1:18942/v1", "k", "qwen3.6-35b", "sys", 50), None)
    err = await conv.refresh_models()
    st = conv.state()
    check("model list is fetched from the provider and merged", err is None and st["models"] == ["qwen3.6-35b", "gpt-oss-120b"], (err, st["models"]))
    conv.configure({"model": "some-typed-model"})
    check("a typed model name is accepted", conv.state()["model"] == "some-typed-model" and "some-typed-model" in conv.state()["models"])
    conv.brain.base_url = "http://127.0.0.1:1/v1"
    check("model list failure is reported, not fatal", (await conv.refresh_models()) is not None)
    await conv.close() if hasattr(conv, "close") else None
    await runner.cleanup()

asyncio.run(brain_retry_test())
asyncio.run(main())
print("\nFAILED: " + ", ".join(fails) if fails else "\nALL PASSED")
sys.exit(1 if fails else 0)

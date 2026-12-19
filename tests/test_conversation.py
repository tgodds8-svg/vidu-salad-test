"""Conversation layer test: fake OpenAI-style brain (SSE) + fake TTS (raw PCM), mock engine.

Run:  python3 -m tests.test_conversation
"""
import asyncio
import json
import os
import struct
import sys
import time

BRAIN_PORT, TTS_PORT, PORT = 18781, 18782, 18783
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

fails, seen = [], {"brain": [], "tts": []}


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


def parse(blob):
    hl = struct.unpack("<I", blob[:4])[0]
    h = json.loads(blob[4:4 + hl])
    return h, blob[4 + hl:4 + hl + h["audio_bytes"]]


async def main():
    runners = []
    for port, routes in ((BRAIN_PORT, [web.post("/v1/chat/completions", chat)]),
                         (TTS_PORT, [web.post("/v1/audio/speech", speech)])):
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


asyncio.run(main())
print("\nFAILED: " + ", ".join(fails) if fails else "\nALL PASSED")
sys.exit(1 if fails else 0)

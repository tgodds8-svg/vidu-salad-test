"""End-to-end test of the streaming server with the mock engine (no GPU).

Run:  cd vidu-stream && python3 -m tests.test_mock
"""
import asyncio
import io
import json
import os
import struct
import sys
import time

os.environ.update(STREAM_TOKEN="secret-test-token", ENGINE="mock", MOCK_STEP_MS="120", HOST="127.0.0.1")

import aiohttp
import numpy as np
from aiohttp import web
from PIL import Image

from stream import stream_server as S
from stream.engine_mock import MockEngine

PORT = 18765
BASE = f"http://127.0.0.1:{PORT}"
fails = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        fails.append(name)


def parse(blob: bytes):
    hl = struct.unpack("<I", blob[:4])[0]
    h = json.loads(blob[4:4 + hl])
    off = 4 + hl
    audio = blob[off:off + h["audio_bytes"]]
    off += h["audio_bytes"]
    jpegs = []
    for sz in h["frame_sizes"]:
        jpegs.append(blob[off:off + sz])
        off += sz
    assert off == len(blob), "trailing bytes in packet"
    return h, audio, jpegs


def tone(seconds, hz=220, rate=24000):
    t = np.arange(int(seconds * rate)) / rate
    return (np.sin(2 * np.pi * hz * t) * 0.6 * 32767).astype("<i2").tobytes()


async def collect(ws, n, timeout=20):
    chunks = []
    end = time.monotonic() + timeout
    while len(chunks) < n and time.monotonic() < end:
        msg = await ws.receive(timeout=timeout)
        if msg.type == aiohttp.WSMsgType.BINARY:
            chunks.append((time.monotonic(), *parse(msg.data)))
        elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.ERROR):
            break
    return chunks


async def main():
    engine = MockEngine(height=336, width=192)
    app = S.make_app(engine)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", PORT).start()
    async with aiohttp.ClientSession() as http:
        # --- open endpoints / auth -------------------------------------------------
        async with http.get(f"{BASE}/health") as r:
            check("health open", r.status == 200)
        async with http.get(f"{BASE}/status") as r:
            check("status rejects missing token", r.status == 401)
        async with http.get(f"{BASE}/status", headers={"X-Status-Token": "secret-test-token"}) as r:
            check("status accepts token", r.status == 200)
        async with http.get(f"{BASE}/") as r:
            body = await r.text()
            check("client page served", r.status == 200 and "Avatar stream test" in body)
        async with http.get(f"{BASE}/ws?token=wrong") as r:
            check("ws rejects bad token", r.status == 401)

        # --- session ---------------------------------------------------------------
        t_connect = time.monotonic()
        ws = await http.ws_connect(f"{BASE}/ws?token=secret-test-token")
        hello = None
        while hello is None:
            m = await ws.receive_json()
            if m["type"] == "hello":
                hello = m
        check("hello fields", hello["fps"] == 24 and hello["width"] == 192 and hello["input_rate"] == 24000)

        await ws.send_str(json.dumps({"type": "ping", "t": 123}))
        # idle chunks first (silence), then speech
        idle = await collect(ws, 3)
        check("idle chunks arrive", len(idle) == 3)
        h0 = idle[0][1]
        check("first chunk has 13 frames (head+12)", h0["n_frames"] == 13 and h0["head"] == 1, h0["n_frames"])
        check("later chunks have 12 frames", all(c[1]["n_frames"] == 12 for c in idle[1:]))
        check("frame_start sequence", [c[1]["frame_start"] for c in idle] == [0, 13, 25], [c[1]["frame_start"] for c in idle])
        check("audio_start_frame sequence", [c[1]["audio_start_frame"] for c in idle] == [1, 13, 25])
        check("idle chunks flagged silence", all(not c[1]["speech"] for c in idle))
        check("audio is 0.5 s of silence", all(len(c[2]) == 24000 and not any(c[2]) for c in idle))
        im = Image.open(io.BytesIO(idle[0][3][0]))
        check("jpeg decodes to engine size", im.size == (192, 336), im.size)

        # speech: 2.0 s tone sent in 100 ms slices, then end_utterance
        pcm = tone(2.0)
        sent_at = time.monotonic()
        for i in range(0, len(pcm), 4800):
            await ws.send_bytes(pcm[i:i + 4800])
            await asyncio.sleep(0.05)
        await ws.send_str(json.dumps({"type": "end_utterance"}))
        got = await collect(ws, 8)
        speech = [c for c in got if c[1]["speech"]]
        check("speech chunks produced", len(speech) == 4, len(speech))
        check("speech audio passes through unchanged", b"".join(c[2] for c in speech) == pcm[:len(pcm)] or
              b"".join(c[2] for c in speech)[:len(pcm)] == pcm)
        check("seq contiguous", [c[1]["seq"] for c in idle + got] == list(range(len(idle + got))))
        # mouth moves with audio: speech frames should differ from idle frames
        a = np.asarray(Image.open(io.BytesIO(idle[1][3][0])), dtype=int)
        b = np.asarray(Image.open(io.BytesIO(speech[1][3][6])), dtype=int)
        check("speech frame differs from idle frame", np.abs(a - b).mean() > 0.2)

        # pacing: engine must not run unboundedly ahead of the wall clock
        total_chunks = len(idle) + len(got)
        elapsed = time.monotonic() - t_connect
        allowed = (total_chunks - S.LEAD_CHUNKS - 1) * 0.5
        check("pacing respects lead", elapsed >= allowed, f"{elapsed:.2f}s for {total_chunks} chunks")

        # interrupt clears queued audio
        await ws.send_bytes(tone(5.0))
        await ws.send_str(json.dumps({"type": "interrupt"}))
        after = await collect(ws, 4)
        check("interrupt stops speech within ~1-2 chunks", sum(c[1]["speech"] for c in after) <= 2,
              [c[1]["speech"] for c in after])

        await ws.send_str(json.dumps({"type": "stats", "stalls": 2, "rtt_ms": 41.0}))
        await asyncio.sleep(0.3)
        async with http.get(f"{BASE}/status", headers={"X-Status-Token": "secret-test-token"}) as r:
            st = await r.json()
        check("status has timing summary", st["timing"]["chunks"] > 5 and "total_ms" in st["timing"], st["timing"].keys())
        check("status has client stats", st["timing"]["client"].get("stalls") == 2)
        check("session flagged active", st["session_active"] is True)

        # reconnect replaces stale session
        ws2 = await http.ws_connect(f"{BASE}/ws?token=secret-test-token")
        first = await ws2.receive_json()
        old_closed = False
        try:
            while True:
                m = await ws.receive(timeout=3)
                if m.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED):
                    old_closed = True
                    break
        except asyncio.TimeoutError:
            pass
        check("reconnect replaces old session", old_closed)
        new = await collect(ws2, 2)
        check("new session restarts at seq 0 with head frame", new and new[0][1]["seq"] == 0 and new[0][1]["n_frames"] == 13)
        await ws2.close()
    await runner.cleanup()


asyncio.run(main())
print("\nFAILED: " + ", ".join(fails) if fails else "\nALL PASSED")
sys.exit(1 if fails else 0)

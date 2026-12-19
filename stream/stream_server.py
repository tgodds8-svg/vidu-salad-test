#!/usr/bin/env python3
"""Single-port streaming server for the live avatar.

One port (Salad gateway exposes exactly one) serves:
  GET /health          open, for probes
  GET /                client page (the websocket itself needs the token)
  GET /status          engine state + timing summary (token)
  GET /ws?token=...    live session websocket

Wire protocol
  client -> server
    binary : PCM int16 little-endian, 24 kHz mono (any size; server re-chunks to 0.5 s)
    json   : {"type":"ping","t":<client ms>}
             {"type":"end_utterance"}   flush a partial chunk (pads with silence)
             {"type":"interrupt"}       drop queued audio
             {"type":"stats", ...}      client playback stats, stored for /status
  server -> client
    json   : {"type":"hello", ...}, {"type":"state","state":"loading|ready"}, {"type":"pong","t":..}
    binary : one chunk packet:  [u32 header_len][header json][audio pcm][jpeg 0][jpeg 1]...
             header: seq, frame_start, audio_start_frame, n_frames, frame_sizes[], audio_bytes,
                     timings{...}, server_ms

Pacing: the engine runs at most LEAD_CHUNKS ahead of the wall clock. With no queued
audio it renders silence (idle animation). When speech is queued it renders it as fast
as the model allows.
"""
from __future__ import annotations

import asyncio
import hmac
import io
import json
import os
import statistics
import struct
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from aiohttp import WSMsgType, web
from PIL import Image

from .conversation import Conversation
from .engine_base import BODY_FRAMES, CHUNK_BYTES, CHUNK_SECONDS, FPS, Engine, silence_chunk

TOKEN = os.environ.get("STREAM_TOKEN") or os.environ.get("STATUS_TOKEN", "")
PORT = int(os.environ.get("PORT", "8080"))
JPEG_QUALITY = int(os.environ.get("JPEG_QUALITY", "80"))
LEAD_CHUNKS = float(os.environ.get("LEAD_CHUNKS", "1"))
MAX_AUDIO_BUFFER = CHUNK_BYTES * 2 * 60  # 60 s
IDLE_SHUTDOWN_MIN = float(os.environ.get("IDLE_SHUTDOWN_MIN", "30"))  # 0 disables
PARTIAL_WAIT_S = 0.15
CLIENT_HTML = Path(__file__).with_name("client.html")


def token_ok(supplied: str | None) -> bool:
    if not TOKEN:
        return True
    return supplied is not None and hmac.compare_digest(supplied.encode(), TOKEN.encode())


AVATAR_MAX_BYTES = 3 * 1024 * 1024
AVATAR_PATH = "/tmp/avatar-live.jpg"


def prepare_avatar(b64: str, width: int, height: int, out_path: str = AVATAR_PATH) -> str:
    """Decode an uploaded photo, centre-crop it to the engine's aspect ratio and save a JPEG."""
    import base64
    raw = base64.b64decode(b64, validate=False)
    if not raw or len(raw) > AVATAR_MAX_BYTES:
        raise ValueError("photo is empty or too large (max 3 MB)")
    img = Image.open(io.BytesIO(raw))
    img = img.convert("RGB")
    sw, sh = img.size
    if sw < 64 or sh < 64:
        raise ValueError("photo is too small")
    target = width / height
    if sw / sh > target:                       # too wide: trim the sides
        nw = int(sh * target)
        box = ((sw - nw) // 2, 0, (sw - nw) // 2 + nw, sh)
    else:                                      # too tall: trim top and bottom
        nh = int(sw / target)
        box = (0, (sh - nh) // 2, sw, (sh - nh) // 2 + nh)
    img = img.crop(box).resize((width, height), Image.LANCZOS)
    img.save(out_path, "JPEG", quality=92)
    return out_path


def encode_jpegs(frames) -> list[bytes]:
    out = []
    for f in frames:
        buf = io.BytesIO()
        Image.fromarray(f).save(buf, "JPEG", quality=JPEG_QUALITY)
        out.append(buf.getvalue())
    return out


def pack_chunk(header: dict, audio: bytes, jpegs: list[bytes]) -> bytes:
    header = dict(header, audio_bytes=len(audio), frame_sizes=[len(j) for j in jpegs])
    h = json.dumps(header, separators=(",", ":")).encode()
    return struct.pack("<I", len(h)) + h + audio + b"".join(jpegs)


class Stats:
    def __init__(self):
        self.rows = deque(maxlen=400)
        self.client = {}
        self.lock = threading.Lock()

    def add(self, row: dict):
        with self.lock:
            self.rows.append(row)

    def summary(self) -> dict:
        with self.lock:
            rows = list(self.rows)
        out = {"chunks": len(rows), "client": self.client}
        for key in ("total_ms", "backbone_ms", "audio_cond_ms", "vae_ms", "encode_ms"):
            vals = sorted(r[key] for r in rows if key in r)
            if vals:
                out[key] = {"mean": round(statistics.fmean(vals), 1),
                            "p95": round(vals[min(len(vals) - 1, int(0.95 * len(vals)))], 1),
                            "max": round(vals[-1], 1)}
        out["recent"] = rows[-20:]
        return out


class Session:
    """One websocket + one engine thread."""

    def __init__(self, app: web.Application, ws: web.WebSocketResponse):
        self.app, self.ws = app, ws
        self.engine: Engine = app["engine"]
        self.loop = asyncio.get_running_loop()
        self.out: asyncio.Queue = asyncio.Queue()
        self.stop = threading.Event()
        self.cv = threading.Condition()
        self.buf = bytearray()
        self.flush = False
        self.thread: threading.Thread | None = None
        self.pool: ThreadPoolExecutor = app["jpeg_pool"]

    # -- audio in (any thread) -------------------------------------------------
    def push_audio(self, data: bytes):
        with self.cv:
            if len(self.buf) + len(data) <= MAX_AUDIO_BUFFER:
                self.buf.extend(data)
            self.cv.notify_all()

    def end_utterance(self):
        with self.cv:
            self.flush = True
            self.cv.notify_all()

    def interrupt(self):
        with self.cv:
            self.buf.clear()
            self.flush = False

    def _next_audio(self, deadline: float) -> tuple[bytes, bool]:
        """Return (pcm chunk, is_speech)."""
        with self.cv:
            while not self.stop.is_set():
                if len(self.buf) >= CHUNK_BYTES:
                    pcm = bytes(self.buf[:CHUNK_BYTES])
                    del self.buf[:CHUNK_BYTES]
                    return pcm, True
                if self.flush and self.buf:
                    pcm = bytes(self.buf).ljust(CHUNK_BYTES, b"\0")
                    self.buf.clear()
                    self.flush = False
                    return pcm, True
                if not self.buf:
                    self.flush = False
                    return silence_chunk(), False
                # partial speech: give the rest a moment to arrive, then fall back
                remaining = min(deadline, time.monotonic() + PARTIAL_WAIT_S) - time.monotonic()
                if remaining <= 0:
                    return silence_chunk(), False
                self.cv.wait(timeout=remaining)
        return silence_chunk(), False

    # -- engine thread ---------------------------------------------------------
    def start(self):
        self.thread = threading.Thread(target=self._run, name="engine", daemon=True)
        self.thread.start()

    def _run(self):
        try:
            self.engine.start_session()
            t0 = time.monotonic()
            k = 0
            while not self.stop.is_set():
                due = t0 + (k - LEAD_CHUNKS) * CHUNK_SECONDS
                while not self.stop.is_set() and time.monotonic() < due:
                    time.sleep(0.005)
                if self.stop.is_set():
                    break
                pcm, speech = self._next_audio(deadline=time.monotonic() + 0.25)
                started = time.monotonic()
                res = self.engine.step(pcm)
                total_ms = (time.monotonic() - started) * 1000
                fut = self.pool.submit(encode_jpegs, res.frames)
                head = 1 if k == 0 else 0
                header = {
                    "type": "chunk", "seq": k, "speech": speech,
                    "frame_start": 0 if k == 0 else 1 + BODY_FRAMES * k,
                    "audio_start_frame": 1 + BODY_FRAMES * k,
                    "n_frames": int(res.frames.shape[0]), "head": head,
                    "timings": {**res.timings, "total_ms": round(total_ms, 1)},
                }
                self.loop.call_soon_threadsafe(self.out.put_nowait, (header, pcm, fut, started))
                k += 1
        except Exception as exc:  # report and end the session
            import traceback
            traceback.print_exc()
            self.loop.call_soon_threadsafe(self.out.put_nowait, ("error", f"{type(exc).__name__}: {exc}"))
        finally:
            try:
                self.engine.end_session()
            except Exception:
                pass

    # -- sender (event loop) ---------------------------------------------------
    async def sender(self):
        stats: Stats = self.app["stats"]
        while True:
            item = await self.out.get()
            if item is None:
                return
            if item[0] == "error":
                await self.ws.send_json({"type": "error", "message": item[1]})
                return
            header, pcm, fut, started = item
            t_enc = time.monotonic()
            jpegs = await asyncio.wrap_future(fut)
            encode_ms = (time.monotonic() - t_enc) * 1000 + 0.0
            header["timings"]["encode_wait_ms"] = round(encode_ms, 1)
            header["server_ms"] = int(time.time() * 1000)
            header["queued_ms"] = round((time.monotonic() - started) * 1000, 1)
            payload = pack_chunk(header, pcm, jpegs)
            await self.ws.send_bytes(payload)
            tm = header["timings"]
            stats.add({"seq": header["seq"], "speech": header["speech"], "bytes": len(payload),
                       **{k: v for k, v in tm.items() if isinstance(v, (int, float))}})

    def close(self):
        self.stop.set()
        with self.cv:
            self.cv.notify_all()
        self.loop.call_soon_threadsafe(self.out.put_nowait, None)


def touch(app: web.Application):
    app["last_active"] = time.monotonic()


def idle_expired(app: web.Application, now: float | None = None) -> bool:
    """True when the model is loaded, nobody is connected, and it has been idle too long."""
    if IDLE_SHUTDOWN_MIN <= 0 or app["engine_state"]["state"] != "ready" or app.get("session") is not None:
        return False
    return (now if now is not None else time.monotonic()) - app["last_active"] > IDLE_SHUTDOWN_MIN * 60


def clean_history(messages) -> list[dict]:
    out = []
    for m in (messages or [])[-40:]:
        if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str) and m["content"].strip():
            out.append({"role": m["role"], "content": m["content"][:4000]})
    return out


async def ws_handler(request: web.Request) -> web.StreamResponse:
    if not token_ok(request.query.get("token")):
        return web.json_response({"error": "bad token"}, status=401)
    ws = web.WebSocketResponse(heartbeat=20, max_msg_size=8 * 1024 * 1024)
    await ws.prepare(request)
    app = request.app

    old = app.get("session")
    if old is not None:  # a reconnect replaces the stale session
        old.close()
        await old.ws.close(code=4000, message=b"replaced")
    # wait for the model before starting the session
    while app["engine_state"]["state"] == "loading" and not ws.closed:
        await ws.send_json({"type": "state", "state": "loading", "detail": app["engine_state"]["detail"]})
        await asyncio.sleep(2)
    if ws.closed:
        return ws
    if app["engine_state"]["state"] == "failed":
        await ws.send_json({"type": "error", "message": app["engine_state"]["detail"]})
        await ws.close()
        return ws

    eng = app["engine"]
    session = Session(app, ws)
    app["session"] = session
    touch(app)
    await ws.send_json({"type": "hello", "engine": eng.name, "fps": FPS, "width": eng.width,
                        "height": eng.height, "chunk_seconds": CHUNK_SECONDS,
                        "input_rate": 24000, "body_frames": BODY_FRAMES,
                        "conversation": app["conversation"].capabilities(),
                        "state": app["conversation"].state(),
                        "history_len": len(app["conversation"].history)})
    session.start()
    send_task = asyncio.create_task(session.sender())
    try:
        async for msg in ws:
            if msg.type == WSMsgType.BINARY:
                session.push_audio(msg.data)
            elif msg.type == WSMsgType.TEXT:
                try:
                    data = json.loads(msg.data)
                except ValueError:
                    continue
                kind = data.get("type")
                if kind == "ping":
                    await ws.send_json({"type": "pong", "t": data.get("t")})
                elif kind == "end_utterance":
                    session.end_utterance()
                elif kind == "interrupt":
                    app["conversation"].cancel()
                    session.interrupt()
                elif kind == "history":
                    conv = app["conversation"]
                    if not conv.history:  # only restore into an empty server (e.g. after a node swap)
                        conv.history = clean_history(data.get("messages"))
                        await ws.send_json({"type": "history", "restored": len(conv.history)})
                elif kind == "config":
                    if data.get("refresh_models"):
                        merr = await app["conversation"].refresh_models()
                        if merr:
                            await ws.send_json({"type": "error", "message": merr})
                    err = app["conversation"].configure(data)
                    if err:
                        await ws.send_json({"type": "error", "message": err})
                    await ws.send_json({"type": "config", "state": app["conversation"].state()})
                elif kind in ("say", "speak"):
                    text = str(data.get("text", "")).strip()[:2000]
                    if text:
                        if kind == "say":
                            await ws.send_json({"type": "transcript", "role": "user", "text": text, "final": True})
                        app["conversation"].start(session, ws, text, speak_only=(kind == "speak"))
                elif kind == "avatar":
                    try:
                        path = await asyncio.get_running_loop().run_in_executor(
                            None, prepare_avatar, str(data.get("data", "")), eng.width, eng.height)
                        eng.queue_avatar(path)
                    except Exception as exc:
                        await ws.send_json({"type": "error", "message": f"avatar not changed: {exc}"})
                        continue
                    await ws.send_json({"type": "avatar", "ok": True})
                    await ws.close(code=4001, message=b"avatar")   # client reconnects; new session uses it
                    break
                elif kind == "stats":
                    app["stats"].client = {k: v for k, v in data.items() if k != "type"}
    finally:
        touch(app)
        app["conversation"].cancel()
        session.close()
        send_task.cancel()
        if app.get("session") is session:
            app["session"] = None
    return ws


async def health(_):
    return web.json_response({"ok": True})


async def index(_):
    return web.Response(text=CLIENT_HTML.read_text(encoding="utf-8"), content_type="text/html")


async def status(request: web.Request):
    if not token_ok(request.headers.get("X-Status-Token") or request.query.get("token")):
        return web.json_response({"error": "bad token"}, status=401)
    return web.json_response({"engine": request.app["engine"].name,
                              "engine_state": request.app["engine_state"],
                              "session_active": request.app.get("session") is not None,
                              "idle_shutdown_min": IDLE_SHUTDOWN_MIN,
                              "idle_for_s": round(time.monotonic() - request.app["last_active"]),
                              "conversation": request.app["conversation"].capabilities(),
                              "timing": request.app["stats"].summary()})


def make_app(engine: Engine) -> web.Application:
    app = web.Application()
    app["engine"] = engine
    app["engine_state"] = {"state": "loading", "detail": "starting"}
    app["stats"] = Stats()
    app["jpeg_pool"] = ThreadPoolExecutor(max_workers=3, thread_name_prefix="jpeg")
    app["session"] = None
    app["last_active"] = time.monotonic()
    app["conversation"] = Conversation.from_env()
    app.add_routes([web.get("/health", health), web.get("/", index),
                    web.get("/status", status), web.get("/ws", ws_handler)])

    async def load_engine(app):
        def work():
            try:
                app["engine_state"].update(state="loading", detail=f"loading {engine.name} engine")
                engine.load()
                app["engine_state"].update(state="ready", detail="ready")
            except Exception as exc:
                import traceback
                traceback.print_exc()
                app["engine_state"].update(state="failed", detail=f"{type(exc).__name__}: {exc}")
        threading.Thread(target=work, name="engine-load", daemon=True).start()

    app.on_startup.append(load_engine)

    async def idle_watchdog(app):
        async def loop():
            while True:
                await asyncio.sleep(30)
                if app["engine_state"]["state"] != "ready":
                    touch(app)  # loading time never counts as idle
                elif idle_expired(app):
                    print(f"[stream] idle for {IDLE_SHUTDOWN_MIN:g} min with nobody connected; shutting down to stop billing", flush=True)
                    import signal
                    os.kill(os.getpid(), signal.SIGTERM)
                    return
        app["watchdog"] = asyncio.create_task(loop())
    app.on_startup.append(idle_watchdog)

    async def close_conversation(app):
        await app["conversation"].close()
    app.on_cleanup.append(close_conversation)
    return app


def build_engine() -> Engine:
    kind = os.environ.get("ENGINE", "mock")
    if kind == "mock":
        from .engine_mock import MockEngine
        return MockEngine()
    if kind == "vidu":
        from .engine_vidu import ViduEngine
        return ViduEngine.from_env()
    raise SystemExit(f"unknown ENGINE={kind!r}")


def main():
    if not TOKEN:
        print("WARNING: STREAM_TOKEN/STATUS_TOKEN not set; websocket is open to anyone", flush=True)
    web.run_app(make_app(build_engine()), host=os.environ.get("HOST", "::"), port=PORT, access_log=None, print=None)


if __name__ == "__main__":
    main()

"""Brain + voice for the live avatar: text in -> LLM -> sentences -> TTS -> avatar audio.

Provider-neutral on purpose. The brain is any OpenAI-compatible streaming chat endpoint
(EarthRuntime if it speaks that protocol, otherwise a thin adapter), and TTS is either an
OpenAI-compatible /audio/speech endpoint or Kokoro running locally in the container.
Whatever you put in BRAIN_SYSTEM is the only content policy; nothing here filters.

Environment
  BRAIN_BASE_URL   e.g. https://host/v1          (required for 'say')
  BRAIN_API_KEY    bearer token                   (optional)
  BRAIN_MODEL      model name sent to the API     (default "default")
  BRAIN_SYSTEM     persona / system prompt
  BRAIN_MAX_TOKENS reply cap (default 300; spoken replies should be short)
  TTS_PROVIDER     openai | kokoro | none         (default: openai if TTS_BASE_URL set, else none)
  TTS_BASE_URL / TTS_API_KEY / TTS_MODEL / TTS_VOICE   for the openai provider (asks for raw 24 kHz PCM)
  KOKORO_VOICE     default af_heart
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time

import aiohttp
import numpy as np

HISTORY_TURNS = 20
SENTENCE_END = re.compile(r"(?<=[.!?…])[\"')\]]*\s+|\n+")
EMOJI = re.compile("[\U00010000-\U0010ffff\u2600-\u27bf\ufe0f]")


def clean_for_speech(text: str) -> str:
    """Drop *stage directions*, markdown marks and emoji so TTS doesn't read them out."""
    text = re.sub(r"\*[^*\n]{0,120}\*", " ", text)
    text = re.sub(r"[`#_>~|]", "", text.replace("**", ""))
    text = EMOJI.sub("", text)
    return re.sub(r"\s+", " ", text).strip()


class SentenceSplitter:
    """Turns streamed text deltas into speakable pieces, first piece as early as possible."""

    def __init__(self, first_min: int = 12, min_len: int = 24, hard_max: int = 220):
        self.buf, self.first, self.first_min, self.min_len, self.hard_max = "", True, first_min, min_len, hard_max

    def feed(self, delta: str) -> list[str]:
        self.buf += delta
        out = []
        while True:
            need = self.first_min if self.first else self.min_len
            cut = None
            for m in SENTENCE_END.finditer(self.buf):
                if m.start() >= need:
                    cut = m.end()
                    break
            if cut is None and len(self.buf) > self.hard_max:
                k = max(self.buf.rfind(", ", 0, self.hard_max), self.buf.rfind(" ", 0, self.hard_max))
                cut = k + 1 if k > 0 else self.hard_max
            if cut is None:
                return out
            piece, self.buf = self.buf[:cut].strip(), self.buf[cut:]
            if piece:
                out.append(piece)
                self.first = False

    def flush(self) -> list[str]:
        piece, self.buf = self.buf.strip(), ""
        return [piece] if piece else []


# ----------------------------------------------------------------------------- brain
class Brain:
    def __init__(self, base_url, api_key, model, system, max_tokens):
        self.base_url, self.api_key, self.model = base_url.rstrip("/"), api_key, model
        self.system, self.max_tokens = system, max_tokens

    @classmethod
    def from_env(cls) -> "Brain | None":
        url = os.environ.get("BRAIN_BASE_URL")
        if not url:
            return None
        return cls(url, os.environ.get("BRAIN_API_KEY", ""), os.environ.get("BRAIN_MODEL", "default"),
                   os.environ.get("BRAIN_SYSTEM", "You are a warm, attentive companion. Keep replies short and natural, "
                                                  "one to three sentences, as if speaking aloud."),
                   int(os.environ.get("BRAIN_MAX_TOKENS", "300")))

    async def stream(self, http: aiohttp.ClientSession, history: list[dict]):
        """Yield text deltas from an OpenAI-compatible streaming chat completion."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {"model": self.model, "stream": True, "max_tokens": self.max_tokens,
                "messages": [{"role": "system", "content": self.system}, *history]}
        async with http.post(f"{self.base_url}/chat/completions", json=body, headers=headers) as r:
            if r.status != 200:
                raise RuntimeError(f"brain HTTP {r.status}: {(await r.text())[:200]}")
            async for raw in r.content:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    return
                try:
                    delta = json.loads(data)["choices"][0]["delta"].get("content")
                except (ValueError, KeyError, IndexError):
                    continue
                if delta:
                    yield delta


# ------------------------------------------------------------------------------- tts
class OpenAITTS:
    """POST {base}/audio/speech with response_format=pcm -> raw 24 kHz s16le mono."""

    def __init__(self, base_url, api_key, model, voice):
        self.base_url, self.api_key, self.model, self.voice = base_url.rstrip("/"), api_key, model, voice

    async def synth(self, http: aiohttp.ClientSession, text: str):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {"model": self.model, "voice": self.voice, "input": text, "response_format": "pcm"}
        async with http.post(f"{self.base_url}/audio/speech", json=body, headers=headers) as r:
            if r.status != 200:
                raise RuntimeError(f"tts HTTP {r.status}: {(await r.text())[:200]}")
            carry = b""
            async for chunk in r.content.iter_chunked(4800):
                data = carry + chunk
                carry = data[len(data) // 2 * 2:]          # keep sample alignment
                if len(data) >= 2:
                    yield data[:len(data) // 2 * 2]


class KokoroTTS:
    """Local Kokoro-82M (24 kHz native). Loaded lazily; weights must already be in the HF cache."""

    def __init__(self, voice="af_heart"):
        self.voice, self.pipe, self.lock = voice, None, asyncio.Lock()

    def _load(self):
        from kokoro import KPipeline
        self.pipe = KPipeline(lang_code="a")

    def _run(self, text):
        if self.pipe is None:
            self._load()
        out = []
        for _, _, audio in self.pipe(text, voice=self.voice):
            arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
            out.append((np.clip(arr, -1, 1) * 32767).astype("<i2").tobytes())
        return b"".join(out)

    async def synth(self, http, text):
        async with self.lock:
            yield await asyncio.get_running_loop().run_in_executor(None, self._run, text)


def make_tts():
    kind = os.environ.get("TTS_PROVIDER") or ("openai" if os.environ.get("TTS_BASE_URL") else "none")
    if kind == "openai":
        return OpenAITTS(os.environ["TTS_BASE_URL"], os.environ.get("TTS_API_KEY", ""),
                         os.environ.get("TTS_MODEL", "tts-1"), os.environ.get("TTS_VOICE", "alloy"))
    if kind == "kokoro":
        return KokoroTTS(os.environ.get("KOKORO_VOICE", "af_heart"))
    return None


# ------------------------------------------------------------------------ conversation
class Conversation:
    """One companion conversation. History lives in memory (personal use, one user)."""

    def __init__(self, brain: Brain | None = None, tts=None):
        self.brain, self.tts = brain, tts
        self.history: list[dict] = []
        self.task: asyncio.Task | None = None
        self.http: aiohttp.ClientSession | None = None

    @classmethod
    def from_env(cls) -> "Conversation":
        return cls(Brain.from_env(), make_tts())

    def capabilities(self) -> dict:
        return {"brain": self.brain is not None, "tts": self.tts is not None}

    def cancel(self):
        if self.task and not self.task.done():
            self.task.cancel()

    def start(self, session, ws, text: str, speak_only: bool):
        self.cancel()
        session.interrupt()
        self.task = asyncio.create_task(self._run(session, ws, text, speak_only))

    async def _run(self, session, ws, text, speak_only):
        t_start = time.monotonic()
        if self.http is None:
            self.http = aiohttp.ClientSession(trust_env=True, timeout=aiohttp.ClientTimeout(total=120))
        queue: asyncio.Queue = asyncio.Queue()
        reply_parts: list[str] = []
        producer = None
        try:
            if self.tts is None:
                await ws.send_json({"type": "error", "message": "no TTS configured (set TTS_PROVIDER or TTS_BASE_URL)"})
                return
            if speak_only:
                await ws.send_json({"type": "transcript", "role": "assistant", "text": text, "final": True})
                queue.put_nowait(text)
                queue.put_nowait(None)
            else:
                if self.brain is None:
                    await ws.send_json({"type": "error", "message": "no brain configured (set BRAIN_BASE_URL)"})
                    return
                self.history.append({"role": "user", "content": text})
                del self.history[:-HISTORY_TURNS * 2]
                producer = asyncio.create_task(self._produce(ws, queue, reply_parts))

            first_audio = True
            while True:
                piece = await queue.get()
                if piece is None:
                    break
                spoken = clean_for_speech(piece)
                if not spoken:
                    continue
                async for pcm in self.tts.synth(self.http, spoken):
                    session.push_audio(pcm)
                    if first_audio:
                        first_audio = False
                        await ws.send_json({"type": "latency", "first_audio_ms": round((time.monotonic() - t_start) * 1000)})
            session.end_utterance()
            if producer:
                await producer
                self.history.append({"role": "assistant", "content": "".join(reply_parts)})
        except asyncio.CancelledError:
            if reply_parts:  # keep what was said so far, marked as interrupted
                self.history.append({"role": "assistant", "content": "".join(reply_parts) + " [interrupted]"})
            raise
        except Exception as exc:
            await ws.send_json({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
        finally:
            if producer and not producer.done():
                producer.cancel()

    async def _produce(self, ws, queue: asyncio.Queue, reply_parts: list[str]):
        splitter = SentenceSplitter()
        try:
            async for delta in self.brain.stream(self.http, self.history):
                reply_parts.append(delta)
                await ws.send_json({"type": "transcript", "role": "assistant", "text": delta, "final": False})
                for piece in splitter.feed(delta):
                    queue.put_nowait(piece)
            for piece in splitter.flush():
                queue.put_nowait(piece)
        finally:
            queue.put_nowait(None)

    async def close(self):
        self.cancel()
        if self.http:
            await self.http.close()

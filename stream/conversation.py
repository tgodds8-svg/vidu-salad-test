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
BRAIN_RETRY_BASE_S = float(os.environ.get("BRAIN_RETRY_BASE_S", "1.0"))
BRAIN_RETRIES = int(os.environ.get("BRAIN_RETRIES", "6"))   # ~25 s of patience for provider hiccups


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

    async def fetch_models(self, http: aiohttp.ClientSession) -> list[str]:
        """GET {base}/models (OpenAI-compatible) -> model ids. Raises on failure."""
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        async with http.get(f"{self.base_url}/models", headers=headers,
                            timeout=aiohttp.ClientTimeout(total=15)) as r:
            if r.status != 200:
                raise RuntimeError(f"models HTTP {r.status}")
            data = await r.json(content_type=None)
        ids = [str(m.get("id", "")).strip() for m in (data.get("data") or []) if isinstance(m, dict)]
        return [i for i in ids if i][:200]

    async def stream(self, http: aiohttp.ClientSession, history: list[dict]):
        """Yield text deltas from an OpenAI-compatible streaming chat completion."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {"model": self.model, "stream": True, "max_tokens": self.max_tokens,
                "messages": [{"role": "system", "content": self.system}, *history]}
        # Transient upstream trouble (e.g. EarthRuntime 503 "authentication database
        # temporarily unreachable") is retried before any text is spoken.
        for attempt in range(BRAIN_RETRIES + 1):
            r = await http.post(f"{self.base_url}/chat/completions", json=body, headers=headers)
            if r.status in (429, 500, 502, 503, 504) and attempt < BRAIN_RETRIES:
                await r.release()
                cb = getattr(self, "on_retry", None)
                if cb:
                    try:
                        cb(attempt + 1, BRAIN_RETRIES, r.status)
                    except Exception:
                        pass
                await asyncio.sleep(min(BRAIN_RETRY_BASE_S * 2 ** attempt, 6.0))
                continue
            break
        async with r:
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

    async def synth(self, http: aiohttp.ClientSession, text: str, voice=None, speed=None):
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {"model": self.model, "voice": voice or self.voice, "input": text, "response_format": "pcm"}
        if speed and abs(speed - 1.0) > 0.01:
            body["speed"] = speed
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

    def _run(self, text, voice=None, speed=None):
        if self.pipe is None:
            self._load()
        out = []
        for _, _, audio in self.pipe(text, voice=voice or self.voice, speed=speed or 1.0):
            arr = audio.detach().cpu().numpy() if hasattr(audio, "detach") else np.asarray(audio)
            out.append((np.clip(arr, -1, 1) * 32767).astype("<i2").tobytes())
        return b"".join(out)

    async def synth(self, http, text, voice=None, speed=None):
        async with self.lock:
            yield await asyncio.get_running_loop().run_in_executor(None, self._run, text, voice, speed)


KOKORO_VOICES = ["af_heart", "af_bella", "af_nicole", "af_sarah", "af_sky", "af_aoede", "af_kore", "af_nova",
                 "af_river", "af_jessica", "af_alloy", "am_adam", "am_michael", "am_eric", "am_liam", "am_onyx", "am_puck"]
OPENAI_VOICES = ["alloy", "ash", "coral", "echo", "fable", "nova", "onyx", "sage", "shimmer"]


def voice_list(tts) -> list[str]:
    extra = [v.strip() for v in os.environ.get("TTS_VOICES", "").split(",") if v.strip()]
    base = KOKORO_VOICES if isinstance(tts, KokoroTTS) else OPENAI_VOICES if tts is not None else []
    out = list(dict.fromkeys(extra + base))
    if tts is not None and tts.voice not in out:
        out.insert(0, tts.voice)
    return out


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
        self.voice: str | None = None       # runtime override for the default provider
        self.speed = 1.0
        self.custom: OpenAITTS | None = None  # user-supplied OpenAI-compatible endpoint
        self.use_custom = False
        self.history: list[dict] = []
        self.task: asyncio.Task | None = None
        self.http: aiohttp.ClientSession | None = None

    @classmethod
    def from_env(cls) -> "Conversation":
        return cls(Brain.from_env(), make_tts())

    def _brain_http(self) -> aiohttp.ClientSession:
        """Session used for the brain only: via the tailnet SOCKS5 proxy when BRAIN_SOCKS_PROXY is set."""
        proxy = os.environ.get("BRAIN_SOCKS_PROXY", "")
        if not proxy:
            return self._http()
        if getattr(self, "brain_http", None) is None:
            from aiohttp_socks import ProxyConnector
            self.brain_http = aiohttp.ClientSession(connector=ProxyConnector.from_url(proxy, rdns=True),
                                                    timeout=aiohttp.ClientTimeout(total=120))
        return self.brain_http

    def _http(self) -> aiohttp.ClientSession:
        if self.http is None:
            self.http = aiohttp.ClientSession(trust_env=True, timeout=aiohttp.ClientTimeout(total=120))
        return self.http

    async def refresh_models(self) -> str | None:
        """Ask the brain provider which models it offers. Returns an error string or None."""
        if not self.brain:
            return "no brain configured"
        try:
            self.live_models = await self.brain.fetch_models(self._brain_http())
        except Exception as exc:
            return f"could not fetch the model list ({exc}); you can still type a model name"
        return None

    def capabilities(self) -> dict:
        return {"brain": self.brain is not None, "tts": self.active_tts() is not None}

    def active_tts(self):
        return self.custom if (self.use_custom and self.custom) else self.tts

    def state(self) -> dict:
        """Everything the client's voice/persona panel needs (never includes API keys)."""
        kind = "custom" if (self.use_custom and self.custom) else (
            "kokoro" if isinstance(self.tts, KokoroTTS) else "openai" if self.tts else None)
        models = [m.strip() for m in os.environ.get("BRAIN_MODELS", "").split(",") if m.strip()]
        models += [m for m in getattr(self, "live_models", []) if m not in models]
        if self.brain and self.brain.model not in models:
            models.insert(0, self.brain.model)
        return {"provider": kind, "default_provider": "kokoro" if isinstance(self.tts, KokoroTTS) else "openai" if self.tts else None,
                "voices": voice_list(self.tts), "voice": self.voice or (self.tts.voice if self.tts else None),
                "speed": self.speed, "persona": self.brain.system if self.brain else "",
                "model": self.brain.model if self.brain else None, "models": models,
                "custom": ({"base_url": self.custom.base_url, "model": self.custom.model, "voice": self.custom.voice,
                            "has_key": bool(self.custom.api_key)} if self.custom else None),
                "capabilities": self.capabilities()}

    def configure(self, cfg: dict) -> str | None:
        """Apply client settings. Returns an error string or None."""
        if "speed" in cfg:
            try:
                self.speed = min(2.0, max(0.5, float(cfg["speed"])))
            except (TypeError, ValueError):
                return "speed must be a number between 0.5 and 2"
        if cfg.get("voice"):
            self.voice = str(cfg["voice"])[:60]
        if self.brain:
            if isinstance(cfg.get("persona"), str) and cfg["persona"].strip():
                self.brain.system = cfg["persona"].strip()[:6000]
            if cfg.get("model"):
                self.brain.model = str(cfg["model"])[:80]
        if "custom" in cfg:
            c = cfg["custom"]
            if not c:
                self.custom = None
            else:
                url = str(c.get("base_url", "")).strip()
                if not re.match(r"^https?://[^\s]+$", url):
                    return "custom endpoint needs an http(s) base URL"
                prev = self.custom
                key = c.get("api_key") or (prev.api_key if prev and prev.base_url.rstrip("/") == url.rstrip("/") else "")
                self.custom = OpenAITTS(url, key, str(c.get("model") or "tts-1")[:80], str(c.get("voice") or "alloy")[:60])
        if "use_custom" in cfg:
            if cfg["use_custom"] and not self.custom:
                return "set a custom endpoint first"
            self.use_custom = bool(cfg["use_custom"])
        return None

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
            tts = self.active_tts()
            if tts is None:
                await ws.send_json({"type": "error", "message": "no TTS configured (set TTS_PROVIDER or TTS_BASE_URL, or add a custom endpoint)"})
                return
            voice = None if (self.use_custom and self.custom) else self.voice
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
                async for pcm in tts.synth(self.http, spoken, voice=voice, speed=self.speed):
                    session.push_audio(pcm)
                    if first_audio:
                        first_audio = False
                        await ws.send_json({"type": "latency", "first_audio_ms": round((time.monotonic() - t_start) * 1000)})
            session.end_utterance()
            if producer:
                await producer
                self.history.append({"role": "assistant", "content": "".join(reply_parts)})
            await ws.send_json({"type": "turn_end", "brain": producer is not None})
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
            self.brain.on_retry = lambda n, total, status: asyncio.get_running_loop().create_task(
                ws.send_json({"type": "brain_retry", "attempt": n, "of": total, "status": status}))
            async for delta in self.brain.stream(self._brain_http(), self.history):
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
        if getattr(self, "brain_http", None):
            await self.brain_http.close()

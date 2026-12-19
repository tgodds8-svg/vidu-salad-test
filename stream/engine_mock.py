"""Mock engine: no GPU. Draws a simple face whose mouth follows audio loudness.

Lets the whole pipeline (server, client, pacing, auth, metrics) be tested
anywhere. MOCK_STEP_MS simulates model time per chunk.
"""
from __future__ import annotations

import os
import time

import numpy as np
from PIL import Image, ImageDraw

from .engine_base import BODY_FRAMES, CHUNK_BYTES, Engine, StepResult


class MockEngine(Engine):
    name = "mock"

    def __init__(self, height: int = 672, width: int = 384):
        self.height, self.width = height, width
        self.step_ms = float(os.environ.get("MOCK_STEP_MS", "360"))
        self.index = 0

    def queue_avatar(self, path: str) -> None:
        self.pending_avatar = path

    def start_session(self) -> None:
        self.index = 0
        path = getattr(self, "pending_avatar", None)
        if path:  # mock "re-encode": remember the portrait so tests can see the swap happened
            self.avatar_path, self.pending_avatar = path, None

    def _face(self, mouth: float, tick: int) -> np.ndarray:
        img = Image.new("RGB", (self.width, self.height), (28, 30, 44))
        d = ImageDraw.Draw(img)
        cx, cy = self.width // 2, self.height // 2
        d.ellipse([cx - 110, cy - 150, cx + 110, cy + 120], fill=(224, 187, 160))
        for dx in (-45, 45):
            d.ellipse([cx + dx - 14, cy - 60, cx + dx + 14, cy - 40], fill=(30, 30, 30))
        mh = 6 + int(mouth * 60)
        d.ellipse([cx - 40, cy + 40, cx + 40, cy + 40 + mh], fill=(120, 30, 40))
        d.text((10, 10), f"MOCK frame {tick}", fill=(255, 255, 255))
        return np.asarray(img, dtype=np.uint8)

    def step(self, pcm: bytes) -> StepResult:
        t0 = time.perf_counter()
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
        n = 1 + BODY_FRAMES if self.index == 0 else BODY_FRAMES
        # Per-frame loudness over the body audio.
        frame_len = max(1, len(samples) // BODY_FRAMES)
        frames = []
        for i in range(n):
            j = max(0, i - (1 if self.index == 0 else 0))
            seg = samples[j * frame_len:(j + 1) * frame_len]
            level = float(np.sqrt(np.mean(seg ** 2))) if seg.size else 0.0
            frames.append(self._face(min(1.0, level * 6), self.index * BODY_FRAMES + i))
        spent = (time.perf_counter() - t0) * 1000
        if spent < self.step_ms:
            time.sleep((self.step_ms - spent) / 1000)
        self.index += 1
        return StepResult(np.stack(frames), {"backbone_ms": self.step_ms})

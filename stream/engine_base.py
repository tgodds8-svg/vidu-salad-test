"""Engine interface shared by the real Vidu engine and the mock engine.

One Engine instance serves one live session at a time. The server calls
step() once per 500 ms audio chunk and sends back the video frames.

Timeline contract (mirrors upstream's live worker):
  - audio is 24 kHz mono int16, cut on a 0.5 s grid (CHUNK_BYTES)
  - step 0 returns 13 frames: 1 "head" frame (no audio) + 12 body frames
  - every later step returns 12 frames
  - audio of step s starts at global frame 1 + 12*s
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FPS = 24
INPUT_RATE = 24000
CHUNK_BYTES = INPUT_RATE  # 0.5 s of 16-bit mono = 12000 samples * 2 bytes
CHUNK_SECONDS = 0.5
BODY_FRAMES = 12


@dataclass
class StepResult:
    frames: np.ndarray            # uint8 [N, H, W, 3]
    timings: dict = field(default_factory=dict)  # ms, per stage


class Engine:
    name = "base"
    height = 0
    width = 0

    def load(self) -> None:
        """Heavy one-time load (weights, caches). Called once at startup."""

    def queue_avatar(self, path: str) -> None:
        """Use this portrait (already cropped to the engine's aspect) from the next session on."""
        raise NotImplementedError("this engine cannot swap avatars")

    def start_session(self) -> None:
        """Reset state for a new live session (prefill)."""

    def step(self, pcm: bytes) -> StepResult:
        raise NotImplementedError

    def end_session(self) -> None:
        pass


def silence_chunk() -> bytes:
    return bytes(CHUNK_BYTES)

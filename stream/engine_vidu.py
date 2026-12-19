"""Real engine: Vidu S3 Avatar Mini, NVFP4, one RTX 5090, resident in one process.

Built from two upstream sources, reusing their code rather than rewriting it:
  - microbluey/vidu-s3-single-gpu-nvfp4 scripts/run_avatar_mini.py   (loaders, VAE, caches)
  - Vidu-S3 engine/runtime/backbone.py                               (per-chunk audio conditioning,
                                                                      head/body timing of the live worker)

NOT YET RUN ON A GPU. The first Salad run is its test. Every stage logs timings so the
first run tells us where time goes (notably audio conditioning, which the offline
benchmark computed up front and therefore never counted in the 363 ms/chunk figure).

Environment
  VIDU_S3_ROOT       workspace with models/ and quant_cache/        (default /workspace/vidu-s3-workspace)
  VIDU_REPO          microbluey checkout                            (default /opt/vidu-s3-single-gpu-nvfp4)
  VIDU_SRC           upstream Vidu-S3 source (engine/)              (default $VIDU_S3_ROOT/Vidu-S3)
  AVATAR_IMAGE       portrait image                                 (default upstream example)
  AVATAR_PROMPT      caption text, or AVATAR_PROMPT_FILE (json/txt) (default upstream example caption)
  AUDIO_DEVICE       cuda:0 | cpu for DAC + wav2vec                 (default cuda:0, falls back to cpu)
  RESOLUTION         384 | 512                                      (default 384)
  WARMUP_CHUNKS      silent chunks rendered at load                 (default 8)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from .engine_base import CHUNK_BYTES, Engine, StepResult

HEAD_SAMPLES = 48000 // 6          # upstream live worker: 1/6 s of silence for the head
HEAD_TOKENS, BODY_TOKENS, DAC_CONTEXT_TOKENS = 8, 25, 5
INPUT_RATE, MODEL_RATE = 24000, 48000


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000, 1)


class ViduEngine(Engine):
    name = "vidu-avatar-mini"

    def __init__(self, root: Path, repo: Path, src: Path, image: Path, prompt: str,
                 resolution: int = 384, audio_device: str = "cuda:0", warmup_chunks: int = 8,
                 seed: int = 0):
        self.root, self.repo, self.src, self.image = root, repo, src, image
        self.prompt, self.resolution, self.audio_device = prompt, resolution, audio_device
        self.warmup_chunks, self.seed = warmup_chunks, seed
        self.height = self.width = 0
        self.loaded = False

    @classmethod
    def from_env(cls) -> "ViduEngine":
        root = Path(os.environ.get("VIDU_S3_ROOT", "/workspace/vidu-s3-workspace"))
        repo = Path(os.environ.get("VIDU_REPO", "/opt/vidu-s3-single-gpu-nvfp4"))
        src = Path(os.environ.get("VIDU_SRC", str(root / "Vidu-S3")))
        image = Path(os.environ.get("AVATAR_IMAGE", str(src / "assets" / "avatar_example_image.png")))
        prompt = os.environ.get("AVATAR_PROMPT")
        if not prompt:
            pf = Path(os.environ.get("AVATAR_PROMPT_FILE", str(src / "assets" / "avatar_example_prompt.json")))
            text = pf.read_text(encoding="utf-8")
            try:
                data = json.loads(text)
                prompt = data[0]["prompt"] if isinstance(data, list) else data["prompt"]
            except (ValueError, KeyError, IndexError, TypeError):
                prompt = text
        return cls(root, repo, src, image, prompt,
                   resolution=int(os.environ.get("RESOLUTION", "384")),
                   audio_device=os.environ.get("AUDIO_DEVICE", "cuda:0"),
                   warmup_chunks=int(os.environ.get("WARMUP_CHUNKS", "8")))

    # ------------------------------------------------------------------ load --
    def load(self) -> None:
        sys.path.insert(0, str(self.repo / "scripts"))
        sys.path.insert(0, str(self.repo))
        sys.path.insert(0, str(self.src))
        sys.dont_write_bytecode = True

        import run_avatar_mini as ram                      # microbluey runner (helpers only)
        ram.configure_environment()                        # cache dirs must be set before first compile
        import torch
        from engine.apps.media import frames_from_video, load_image, resolve_resolution
        from engine.audio_vae import DacAudioVAE
        from engine.transformer import ViduS3AvatarBackboneRequest
        from engine.wav2vec import Wav2Vec2Encoder
        from engine.wav2vec.encoder import sinc_resample
        from vidu_s3_nvfp4.models import BACKBONE, DAC, WAV2VEC
        from vidu_s3_nvfp4.quant_backends import load_or_convert_backbone

        self.torch, self.ram = torch, ram
        self.frames_from_video, self.sinc_resample = frames_from_video, sinc_resample
        self.Request = ViduS3AvatarBackboneRequest
        torch.cuda.set_device(0)
        t_all = time.perf_counter()
        models = self.root / "models"
        self.models = models
        low_hw = resolve_resolution(str(self.resolution), self.image)
        self.low_hw = low_hw
        self.height, self.width = low_hw

        with torch.inference_mode():
            # 1. caption -> CPU embeddings (text encoder is released straight after)
            t0 = time.perf_counter()
            hidden, mask = ram.encode_captions(models, {0: self.prompt}, ram.DEVICE)[0]
            self.caption = (hidden, mask)
            print(f"[vidu] caption encoded {_ms(t0)} ms", flush=True)

            # 2. portrait -> source latent (encoder-only VAE, released afterwards)
            t0 = time.perf_counter()
            pixels = load_image(self.image, *low_hw)
            with ram.releasing(ram.make_vae(models, device=ram.DEVICE)) as vae:
                self.source_latent = ram.encode_reference(vae, pixels, "source_latent")
            print(f"[vidu] portrait encoded {_ms(t0)} ms", flush=True)

            # 3. backbone (NVFP4, cached conversion)
            t0 = time.perf_counter()
            cache_dir = Path(os.environ.get("QUANT_CACHE_DIR", str(self.root / "quant_cache")))
            self.model, info = load_or_convert_backbone(
                models / BACKBONE, backend="nvfp4", device=ram.DEVICE, timesteps=None,
                cache_dir=cache_dir, load_cache=True, save_cache=True)
            print(f"[vidu] backbone ready {_ms(t0)} ms  cache_hit={info.get('cache_hit')}", flush=True)

            # 4. LightVAE decoder (streaming, causal cache)
            t0 = time.perf_counter()
            self.vae = ram.make_vae(models, light=True)
            print(f"[vidu] decoder ready {_ms(t0)} ms", flush=True)

            # 5. DAC + wav2vec for per-chunk audio conditioning
            t0 = time.perf_counter()
            self.dac, self.speech = self._audio_models(DacAudioVAE, Wav2Vec2Encoder, models / DAC, models / WAV2VEC)
            self.silence = torch.zeros(1, 2, HEAD_SAMPLES, device=self.audio_dev)
            self.head_audio, self.head_speech = self._audio_condition(self.silence, None)
            print(f"[vidu] audio encoders ready on {self.audio_dev} {_ms(t0)} ms", flush=True)

        # 6. warm up: the offline run's cold p95 (647 ms) is first-chunks cost; pay it here, not live
        t0 = time.perf_counter()
        self.start_session()
        for _ in range(self.warmup_chunks):
            self.step(bytes(CHUNK_BYTES))
        self.end_session()
        print(f"[vidu] warmup {self.warmup_chunks} chunks {_ms(t0)} ms; total load {_ms(t_all)} ms; "
              f"peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
        self.loaded = True

    def _audio_models(self, DacAudioVAE, Wav2Vec2Encoder, dac_path, w2v_path):
        torch = self.torch
        for dev in dict.fromkeys((self.audio_device, "cpu")):
            try:
                dac = DacAudioVAE(str(dac_path), device=dev, dtype="fp32")
                speech = Wav2Vec2Encoder(str(w2v_path), device=dev, dtype="bf16")
                self.audio_dev = torch.device(dev)
                return dac, speech
            except Exception as exc:  # fall back to CPU rather than burn a billed run
                print(f"[vidu] audio encoders on {dev} failed ({type(exc).__name__}: {exc})", flush=True)
        raise RuntimeError("could not construct audio encoders")

    # ----------------------------------------------------------- audio -------
    def _waveform(self, pcm: bytes):
        import numpy as np
        torch = self.torch
        mono = torch.from_numpy(np.frombuffer(pcm, dtype="<i2").astype(np.float32)) / 32768.0
        wave = self.sinc_resample(mono, INPUT_RATE, MODEL_RATE).expand(1, 2, -1).contiguous()
        return wave.to(self.audio_dev)

    def _audio_condition(self, wave, previous):
        """Per-chunk DAC + wav2vec conditioning (same recipe as upstream's live worker)."""
        torch = self.torch
        if previous is None:
            tokens, dac_wave, speech_wave = HEAD_TOKENS, wave, wave
        else:
            tokens = BODY_TOKENS
            ctx = DAC_CONTEXT_TOKENS * self.dac.downsampling_ratio
            dac_wave = torch.cat((previous[..., -ctx:], wave), dim=-1)
            speech_wave = torch.cat((previous, wave), dim=-1)
        audio_ref = self.dac.encode(dac_wave)[..., -tokens:]
        speech_cond = self.speech.encode(speech_wave).transpose(1, 2)[..., -tokens:]
        if audio_ref.shape[-1] != tokens or speech_cond.shape[-1] != tokens:
            raise RuntimeError(f"audio encoders gave {audio_ref.shape[-1]}/{speech_cond.shape[-1]} tokens, want {tokens}")
        return audio_ref.contiguous(), speech_cond.contiguous()

    # --------------------------------------------------------- session -------
    def queue_avatar(self, path: str) -> None:
        self.pending_avatar = path

    def _apply_pending_avatar(self) -> None:
        path = getattr(self, "pending_avatar", None)
        if not path:
            return
        self.pending_avatar = None
        from engine.apps.media import load_image
        torch, ram = self.torch, self.ram
        t0 = time.perf_counter()
        try:
            with torch.inference_mode():
                pixels = load_image(Path(path), *self.low_hw)
                with ram.releasing(ram.make_vae(self.models, device=ram.DEVICE)) as vae:
                    self.source_latent = ram.encode_reference(vae, pixels, "source_latent")
            print(f"[vidu] new portrait encoded {_ms(t0)} ms", flush=True)
        except Exception as exc:  # keep the previous portrait rather than killing the session
            import traceback
            traceback.print_exc()
            print(f"[vidu] avatar swap failed, keeping previous portrait: {exc}", flush=True)

    def start_session(self) -> None:
        torch, ram = self.torch, self.ram
        self._apply_pending_avatar()
        try:
            self.vae.streaming_decode_finish()  # clear any causal cache left by an aborted session
        except Exception:
            pass
        with torch.inference_mode():
            hidden, mask = self.caption
            self.head = self.model.infer(self.Request(
                prompt=hidden, prompt_mask=mask, audio_ref=self.head_audio, speech_cond=self.head_speech,
                resolution=self.low_hw, cond_video_latent=self.source_latent, seed=self.seed,
                mode="prefill", cache_references=True)).video_latent
        self.previous = self.silence
        self.first = True

    def end_session(self) -> None:
        try:
            self.vae.streaming_decode_finish()
        except Exception:
            pass

    def _sync(self):
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()

    def step(self, pcm: bytes) -> StepResult:
        torch = self.torch
        timings = {}
        with torch.inference_mode():
            t0 = time.perf_counter()
            wave = self._waveform(pcm)
            audio_ref, speech_cond = self._audio_condition(wave, self.previous)
            self.previous = wave
            self._sync()
            timings["audio_cond_ms"] = _ms(t0)

            t0 = time.perf_counter()
            latent = self.model.infer(self.Request(
                audio_ref=audio_ref, speech_cond=speech_cond, resolution=self.low_hw,
                seed=self.seed, cache_references=True)).video_latent
            if self.first:
                latent = torch.cat((self.head, latent), dim=2)
                self.head = None
            self._sync()
            timings["backbone_ms"] = _ms(t0)

            t0 = time.perf_counter()
            frames = self.vae.streaming_decode_chunk(latent[0])        # [N,3,H,W]
            self._sync()
            timings["vae_ms"] = _ms(t0)

            t0 = time.perf_counter()
            rgb = self.frames_from_video(frames.permute(1, 0, 2, 3))   # uint8 [N,H,W,3]
            timings["convert_ms"] = _ms(t0)
        expected = 13 if self.first else 12
        if rgb.shape[0] != expected or rgb.shape[-1] != 3:
            raise RuntimeError(f"decoder returned {rgb.shape}, expected {expected} frames of HxWx3")
        self.first = False
        return StepResult(rgb, timings)

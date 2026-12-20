# Salad Vidu image: stage-1 benchmark (MODE=bench) and stage-2 live streaming (MODE=live).
# Linux AMD64 (Salad/WSL2 requirement). Weights are NOT baked in (Salad caps images at
# 35 GB compressed); the entrypoint downloads Avatar Mini at startup onto ephemeral disk.
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    VIDU_S3_ROOT=/workspace/vidu-s3-workspace \
    PORT=8080

# gcc/libc6-dev/python3-dev: Triton compiles kernels at runtime (run 1 failure)
# fontconfig/fonts-dejavu-core: ffmpeg drawtext in the benchmark mux (run 2 failure)
# espeak-ng: phonemizer for the optional local Kokoro voice (TTS_PROVIDER=kokoro)
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl git python3 gcc libc6-dev python3-dev fontconfig fonts-dejavu-core espeak-ng \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

# Pinned microbluey commit checked 2026-12-18
RUN git clone https://github.com/microbluey/vidu-s3-single-gpu-nvfp4.git \
      /opt/vidu-s3-single-gpu-nvfp4 \
 && cd /opt/vidu-s3-single-gpu-nvfp4 \
 && git checkout 211eeba03fed2e74f66367d4eb4d973bdc638c27

# Tailscale (userspace networking) so the brain can be a model on the user's own phone/PC over their
# tailnet. Best effort: if the download fails the image still builds and TS_AUTHKEY just reports an error.
ARG TAILSCALE_VERSION=1.78.1
RUN ( curl -fsSL "https://pkgs.tailscale.com/stable/tailscale_${TAILSCALE_VERSION}_amd64.tgz" -o /tmp/ts.tgz \
      && tar -xzf /tmp/ts.tgz -C /tmp \
      && install -m 0755 /tmp/tailscale_${TAILSCALE_VERSION}_amd64/tailscale /tmp/tailscale_${TAILSCALE_VERSION}_amd64/tailscaled /usr/local/bin/ \
      && rm -rf /tmp/ts.tgz /tmp/tailscale_* ) || echo "WARNING: tailscale not installed"

COPY status_server.py /opt/status_server.py
COPY preflight.py /opt/preflight.py
COPY stream/ /opt/stream/
COPY entrypoint.sh /opt/entrypoint.sh
RUN chmod +x /opt/entrypoint.sh

EXPOSE 8080
ENTRYPOINT ["/opt/entrypoint.sh"]

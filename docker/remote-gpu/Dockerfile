# The Wizard's Brush as a session host, as a container: the app itself with
# SESSION_HOST=true, running the jobs another install sends with device remote.
#
# Dependencies are installed here, at build time, never on rented hardware where
# a resolver failure costs money by the second. They are uv.lock itself, exported
# with hashes by the project's pinned uv (`make remote-gpu-requirements`, which
# `make remote-gpu-image` runs), so the image runs exactly the versions the app
# is tested with; uv.lock pins Python 3.12.
#
# Build (from the repo root):
#   make remote-gpu-image
#
# --platform=linux/amd64 matters: Runpod hosts are x86_64, and an arm64 image
# built on Apple Silicon fails with "exec format error" after the push, not
# before it.
#
# Never tag this `latest`. Hosts cache images per machine, so a mutable tag
# serves stale code with no way to tell which build is live — the same problem
# the host health's `build` exists to catch. Tag with the build id.

# ---------------------------------------------------------------------------
# Base: a plain Python image, NOT nvidia/cuda.
#
# Measured on the cuda-base build: `cuda-libraries-12-8` 3.11 GB + cuDNN 1.05 GB
# + cudart 204 MB, while the torch layer was 6.96 GB — because torch's cu128
# wheels already pull nvidia-cublas/cudnn/cufft/... as dependencies and ship
# their own CUDA runtime. The base was carrying a second copy of libraries torch
# brings anyway, for ~4.4 GB.
#
# What the container genuinely needs from outside is the *driver*, and that comes
# from the host through the container runtime, not from any image. So the CUDA
# base buys nothing here.
#
# If you ever add something that links system CUDA (a compiled extension, nvcc),
# this is the line to change back — and the image will grow by those 4.4 GB again.
# ---------------------------------------------------------------------------
ARG BASE_IMAGE=python:3.12-slim-bookworm

# torch and torchvision are the versions uv.lock pins (a test holds these ARGs to
# it); only the CUDA build differs. uv.lock's cu130 build needs NVIDIA driver 580
# or newer, while cu128 runs on 570 or newer, which rented hosts more often
# have. The torch wheel brings its own CUDA libraries, so the lock's nvidia-*,
# cuda-* and triton are left to it. 2.10 is also the floor for HiDream-O1.
ARG TORCH_VERSION=2.11.0
ARG TORCHVISION_VERSION=0.26.0
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
FROM ${BASE_IMAGE}
ARG TORCH_VERSION
ARG TORCHVISION_VERSION
ARG TORCH_INDEX_URL

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

# git: _prepare_hidream() pins the HiDream runner by commit.
# libgomp1: torch's OpenMP runtime, which a slim base does not carry and which
# fails at import rather than at build time if it is missing.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates git libgomp1 \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade pip setuptools wheel

RUN python -m pip install --index-url "${TORCH_INDEX_URL}" \
        "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}"

# uv.lock, exported with hashes and installed --no-deps over the torch install,
# so every other package is at its locked version. filterpy (facexlib's) ships
# only an sdist, hence no --only-binary and no build isolation.
# The check is `pip check` with exactly the two metadata overrides the app's
# own lock makes and tests (setuptools over torch's <82 cap, for its security
# fix; protobuf 5 over mediapipe's stale <5): plain `pip check` refuses both,
# so it can never pass on the locked versions. Anything else missing or
# conflicting fails the build rather than a rented GPU.
WORKDIR /app
COPY uv.lock /app/uv.lock
COPY scripts/image_requirements.py /app/scripts/image_requirements.py
COPY scripts/check_dependencies.py /app/scripts/check_dependencies.py
COPY docker/remote-gpu/requirements.txt /tmp/requirements.txt
RUN python -m pip install --require-hashes --no-deps --no-build-isolation \
        -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt \
    && python scripts/check_dependencies.py

# Some CUDA bases ship torchao 0.10, which peft's LoRA loader rejects. We run
# full bf16 and never use it.
RUN python -m pip uninstall -y torchao || true

# The app, and the files `backend.app.version.build_id()` hashes, so the image
# reports the same build as the checkout it was built from. No secrets: HF_TOKEN
# and API_TOKEN arrive as deploy-time environment, so the image is publishable.
COPY backend /app/backend
COPY docker/remote-gpu/Dockerfile /app/docker/remote-gpu/Dockerfile
# Where the app reads its version, which a host reports with its build.
COPY pyproject.toml /app/pyproject.toml
# This install's model slots as the app's .env; deploy-time environment beats it.
COPY docker/remote-gpu/remote-gpu-config.env /app/.env

# Prove the image can import what it will run and name its own build and
# version, here on the build machine rather than on a metered GPU.
RUN python -c "import backend.app.main, diffusers, transformers, peft, accelerate, \
        imageio_ffmpeg, sentencepiece; \
        from backend.app.version import UNKNOWN, build_id, get_version; \
        assert build_id() and get_version() != UNKNOWN, (build_id(), get_version()); \
        print('build', build_id(), 'version', get_version())"

# Every mutable path lives under /app/data: weights, caches, the database and
# the host's uploads and outputs. The app keeps its mutable paths inside its own
# folder, so persistent storage is mounted there (the Runpod provisioner mounts a
# network volume at /app/data); without one, every start downloads the weights
# again into a layer that is discarded on stop.
ENV SESSION_HOST=true \
    HOST=0.0.0.0 \
    PORT=8000 \
    WARM_UP=false \
    OUTPUT_DIR=/app/data/output \
    MODELS_DIR=/app/data/models \
    LORA_DIR=/app/data/models/loras \
    WEIGHTS_DIR=/app/data/models/weights \
    TRAINING_DIR=/app/data/models/training \
    HF_HOME=/app/data/models/huggingface

EXPOSE 8000
CMD ["sh", "-c", "exec python -m uvicorn backend.app.main:app --host \"$HOST\" --port \"$PORT\""]

# FlashHead as a live face: speech in, video frames out.
# https://github.com/Soul-AILab/SoulX-FlashHead  (code Apache 2.0)
#
# Upstream's source as published, no patches, plus face_server.py, which is ours.
# Deployed by kio-public-cluster manual/flashhead/, next to ../streamer.
#
#   docker build -t docker-private.privpub.krystof.io/krystof-io/flashhead-face:latest .
#   docker push docker-private.privpub.krystof.io/krystof-io/flashhead-face:latest
#
# RobustVideoMatting cuts her out of each frame, so that the background can keep still
# (https://github.com/PeterL1n/RobustVideoMatting, GPL 3.0). Its weights are in the image.
#
# Pinned: base images by digest, FlashHead, SageAttention and RobustVideoMatting by commit,
# its weights by sha256, every Python package by hash. Not pinned: Ubuntu's own packages.
#
# To regenerate the lock, see ../../opentalking/app/Dockerfile and use this folder.

FROM docker-proxy.private.krystof.io/nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66 AS build
ARG FLASHHEAD_COMMIT=8ca0f753181ec972eb6eff8455638f0878a74317
# Tag v2.2.0
ARG SAGEATTENTION_COMMIT=eb615cf6cf4d221338033340ee2de1c37fbdba4a
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential ca-certificates git ninja-build python3 python3-dev python3-venv \
    && rm -rf /var/lib/apt/lists/*
RUN set -eu; get() { git init -q "$1"; git -C "$1" fetch -q --depth 1 "$2" "$3"; \
        git -C "$1" -c advice.detachedHead=false checkout -q FETCH_HEAD; test "$(git -C "$1" rev-parse HEAD)" = "$3"; rm -rf "$1/.git"; }; \
    get /opt/flashhead https://github.com/Soul-AILab/SoulX-FlashHead.git "$FLASHHEAD_COMMIT"; \
    get /src/sageattention https://github.com/thu-ml/SageAttention.git "$SAGEATTENTION_COMMIT"
COPY requirements.lock /tmp/requirements.lock
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --no-deps --require-hashes --only-binary :all: -r /tmp/requirements.lock
# FlashHead's fast mode (FLASHHEAD_LOSSY_ACCEL) borrows vLLM's FP8 arithmetic. Only
# those functions are used; vLLM's server and its usage reports never start.
RUN echo "vllm==0.10.1.1 --hash=sha256:8ca0dd985e1ceac8540e7719c654f1553b3ba8a43c685ac8d3fa1366ffb6443a" > /tmp/vllm.txt \
    && /opt/venv/bin/pip install --no-cache-dir --no-deps --require-hashes --only-binary :all: -r /tmp/vllm.txt
# Built for Blackwell only: RTX PRO 5000 / 6000 and RTX 50.
RUN cd /src/sageattention && TORCH_CUDA_ARCH_LIST="12.0" /opt/venv/bin/pip install --no-cache-dir --no-deps --no-build-isolation .

# On its own, so that changing it does not rebuild the slow stage above.
FROM build AS cutout
ARG RVM_COMMIT=53d74c6826735f01f4406b5ca9075eee27bec094
ARG RVM_WEIGHTS_SHA256=c191a807251164c073dce5fa408e7a816070d539b882b2a3150330a9fec112ce
RUN set -eu; git init -q /src/rvm; cd /src/rvm; \
    git fetch -q --depth 1 https://github.com/PeterL1n/RobustVideoMatting.git "$RVM_COMMIT"; \
    git -c advice.detachedHead=false checkout -q FETCH_HEAD; test "$(git rev-parse HEAD)" = "$RVM_COMMIT"; \
    mkdir /opt/rvm; cp -r model LICENSE /opt/rvm/; \
    python3 -c "import urllib.request as u; u.urlretrieve('https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_resnet50.pth', '/opt/rvm/rvm_resnet50.pth')"; \
    echo "$RVM_WEIGHTS_SHA256  /opt/rvm/rvm_resnet50.pth" | sha256sum -c -

FROM docker-proxy.private.krystof.io/library/ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09
# gcc: PyTorch's compiler, which FlashHead relies on for its speed, calls it.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates ffmpeg g++ libegl1 libgl1 libgles2 libglib2.0-0t64 libgomp1 python3 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/venv /opt/venv
COPY --from=build /opt/flashhead /opt/flashhead
# PyTorch's compiler builds a small Python module with gcc when the engine starts, which needs
# Python's headers. Built here once to prove it can, with an empty stand-in for the driver's
# libcuda, which only exists on the GPU node.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libpython3-dev \
    && rm -rf /var/lib/apt/lists/* \
    && cd /tmp && gcc -shared -o libcuda.so -x c /dev/null \
    && d=/opt/venv/lib/python3.12/site-packages/triton/backends/nvidia \
    && gcc "$d/driver.c" -O3 -shared -fPIC -o cuda_utils.so -lcuda -L. "-I$d/include" -I/usr/include/python3.12 \
    && rm libcuda.so cuda_utils.so
COPY --from=cutout /opt/rvm /opt/rvm
COPY face_server.py /opt/face/face_server.py
# Everything imports, and the service names every setting it is missing.
RUN cd /opt/flashhead && PYTHONPATH=. /opt/venv/bin/python -c "import flash_head.inference, flash_head.utils.cpu_face_handler, sageattention, mediapipe, cv2; \
from vllm import _custom_ops; \
from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape; \
from vllm.model_executor.layers.quantization.utils.w8a8_utils import Fp8LinearOp, maybe_create_device_identity" > /dev/null \
    && PYTHONPATH=/opt/rvm /opt/venv/bin/python -c "import torch; from model import MattingNetwork; \
MattingNetwork('resnet50').load_state_dict(torch.load('/opt/rvm/rvm_resnet50.pth', weights_only=True))" \
    && /opt/venv/bin/python /opt/face/face_server.py 2>&1 | grep "missing settings: FACE_PORT"
USER 1000:1000
# No runtime defaults: the commands and every setting come from the manifest.
CMD ["sleep", "infinity"]

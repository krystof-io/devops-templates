# SoulX-FlashHead and SoulX-FlashTalk engines for OpenTalking
# https://github.com/Soul-AILab/SoulX-FlashHead
# https://github.com/Soul-AILab/SoulX-FlashTalk
# https://github.com/datascale-ai/omnirt (FlashTalk's server)
#
# Upstream sources as published, no patches. One image, two deployments in
# kio-public-cluster manual/opentalking/. FlashHead's server is not here: neither
# project ships one, so it is written for this setup and mounted from the manifests.
#
#   docker build -t docker-private.privpub.krystof.io/krystof-io/opentalking-soulx:latest .
#   docker push docker-private.privpub.krystof.io/krystof-io/opentalking-soulx:latest
#
# To regenerate the lock, see app/Dockerfile and use soulx/ in place of app/.

FROM docker-proxy.private.krystof.io/nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66 AS build
ARG FLASHHEAD_COMMIT=8ca0f753181ec972eb6eff8455638f0878a74317
ARG FLASHTALK_COMMIT=2ba2e1e801d59a9f526212a5aae5d374db8f2978
ARG OMNIRT_COMMIT=91d2c504a3eca40b7ce0b5d55b684aed7fefee0c
# Tag v2.2.0
ARG SAGEATTENTION_COMMIT=eb615cf6cf4d221338033340ee2de1c37fbdba4a
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential ca-certificates git ninja-build python3 python3-dev python3-venv \
    && rm -rf /var/lib/apt/lists/*
RUN set -eu; get() { git init -q "$1"; git -C "$1" fetch -q --depth 1 "$2" "$3"; \
        git -C "$1" -c advice.detachedHead=false checkout -q FETCH_HEAD; test "$(git -C "$1" rev-parse HEAD)" = "$3"; rm -rf "$1/.git"; }; \
    get /opt/flashhead https://github.com/Soul-AILab/SoulX-FlashHead.git "$FLASHHEAD_COMMIT"; \
    get /opt/flashtalk https://github.com/Soul-AILab/SoulX-FlashTalk.git "$FLASHTALK_COMMIT"; \
    get /opt/omnirt https://github.com/datascale-ai/omnirt.git "$OMNIRT_COMMIT"; \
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

FROM docker-proxy.private.krystof.io/library/ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09
# gcc: PyTorch's compiler, which FlashHead relies on for its speed, calls it.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates ffmpeg g++ libegl1 libgl1 libgles2 libglib2.0-0t64 libgomp1 python3 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/venv /opt/venv
COPY --from=build /opt/flashhead /opt/flashhead
COPY --from=build /opt/flashtalk /opt/flashtalk
COPY --from=build /opt/omnirt /opt/omnirt
# PyTorch's compiler builds a small Python module with gcc when the engine starts, which needs
# Python's headers. Built here once to prove it can, with an empty stand-in for the driver's
# libcuda, which only exists on the GPU node.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libpython3-dev \
    && rm -rf /var/lib/apt/lists/* \
    && cd /tmp && gcc -shared -o libcuda.so -x c /dev/null \
    && d=/opt/venv/lib/python3.12/site-packages/triton/backends/nvidia \
    && gcc "$d/driver.c" -O3 -shared -fPIC -o cuda_utils.so -lcuda -L. "-I$d/include" -I/usr/include/python3.12 \
    && rm libcuda.so cuda_utils.so
# Everything imports. FlashTalk asks for the current GPU while importing; there is none
# during a build, so that one question is answered for it.
RUN cd /opt/flashhead && PYTHONPATH=. /opt/venv/bin/python -c "import flash_head.inference, sageattention, mediapipe, websockets; \
from vllm import _custom_ops; \
from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape; \
from vllm.model_executor.layers.quantization.utils.w8a8_utils import Fp8LinearOp, maybe_create_device_identity" \
    && cd /opt/flashtalk && PYTHONPATH=. /opt/venv/bin/python -c "import runpy, sys, torch; \
torch.cuda.current_device = lambda: 0; sys.argv = ['server', '--help']; \
runpy.run_path('/opt/omnirt/model_backends/flashtalk/flashtalk_ws_server.py', run_name='__main__')" > /dev/null
USER 1000:1000
# No runtime defaults: the commands and every setting come from the manifest.
CMD ["sleep", "infinity"]

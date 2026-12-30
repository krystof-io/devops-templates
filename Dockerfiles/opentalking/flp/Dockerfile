# FasterLivePortrait engine for OpenTalking, served by OmniRT
# https://github.com/datascale-ai/omnirt
# https://github.com/warmshao/FasterLivePortrait
#
# One patch: tensorrt10.patch. FasterLivePortrait is written for TensorRT 8: four of its
# converter's calls no longer exist in 10, and 10 returns the head-pose model's outputs in
# another order. Everything else is upstream's source as published.
# The TensorRT plugin the model needs is
# compiled here from its source: the ready-made one on Hugging Face is built for
# TensorRT 8 and cannot load with the version OmniRT uses.
#
# The TensorRT engines themselves are built on the GPU the first time the pod
# starts, and kept on the volume. Every setting comes from
# kio-public-cluster manual/opentalking/deployment-fasterliveportrait.yaml.
#
#   docker build -t docker-private.privpub.krystof.io/krystof-io/opentalking-flp:latest .
#   docker push docker-private.privpub.krystof.io/krystof-io/opentalking-flp:latest
#
# To regenerate the lock, see app/Dockerfile and use flp/ in place of app/.

FROM docker-proxy.private.krystof.io/nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66 AS build
ARG OMNIRT_COMMIT=91d2c504a3eca40b7ce0b5d55b684aed7fefee0c
ARG FLP_COMMIT=8aad3602177547aaa5e4beec0c3ef5b7944e7a1f
ARG PLUGIN_COMMIT=f964750b8ce8d5453251a4036572d471a4c395e1
# Tag v10.16, for its header files only.
ARG TENSORRT_COMMIT=52399f555c2f80cb690a4a558b604e1a5f227e7c
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential ca-certificates git python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*
RUN set -eu; get() { git init -q "$1"; git -C "$1" fetch -q --depth 1 --filter=blob:none "$2" "$3"; \
        [ -z "${4:-}" ] || git -C "$1" sparse-checkout set "$4"; \
        git -C "$1" -c advice.detachedHead=false checkout -q FETCH_HEAD; test "$(git -C "$1" rev-parse HEAD)" = "$3"; rm -rf "$1/.git"; }; \
    get /opt/omnirt https://github.com/datascale-ai/omnirt.git "$OMNIRT_COMMIT"; \
    get /opt/flp https://github.com/warmshao/FasterLivePortrait.git "$FLP_COMMIT"; \
    get /src/plugin https://github.com/SeanWangJS/grid-sample3d-trt-plugin.git "$PLUGIN_COMMIT"; \
    get /src/tensorrt https://github.com/NVIDIA/TensorRT.git "$TENSORRT_COMMIT" include
COPY requirements.lock /tmp/requirements.lock
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --no-deps --require-hashes --only-binary :all: -r /tmp/requirements.lock
# The `tensorrt` import name: plain Python on top of the two packages in the lock.
ADD --checksum=sha256:a044fe4a2e2e51fc205d806534102529c6f744402350b7730d221c99ffa6d269 https://files.pythonhosted.org/packages/d5/a1/4841ac6b5e6d1d4a7f289013d359ed8479ec186a946e84446822cd4f5cc5/tensorrt_cu12-10.16.1.11.tar.gz /tmp/tensorrt.tar.gz
RUN tar xzf /tmp/tensorrt.tar.gz -C /opt/venv/lib/python3.12/site-packages --strip-components=1 tensorrt_cu12-10.16.1.11/tensorrt
# sm_120 is Blackwell: RTX PRO 5000 / 6000 and RTX 50.
RUN set -eu; mkdir -p /opt/plugin; lib=$(find /opt/venv -name 'libnvinfer.so.10' | head -1); test -n "$lib"; \
    nvcc -std=c++17 -O3 -shared -Xcompiler -fPIC -gencode arch=compute_120,code=sm_120 \
        -I/src/tensorrt/include -I/src/plugin/src /src/plugin/src/*.cpp /src/plugin/src/*.cu \
        -Xlinker "$lib" -o /opt/plugin/libgrid_sample_3d_plugin.so
COPY tensorrt10.patch /tmp/
RUN cd /opt/flp && git apply --verbose /tmp/tensorrt10.patch

FROM docker-proxy.private.krystof.io/library/ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates ffmpeg libegl1 libgl1 libgles2 libglib2.0-0t64 libgomp1 python3 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/venv /opt/venv
COPY --from=build /opt/omnirt /opt/omnirt
COPY --from=build /opt/flp /opt/flp
COPY --from=build /opt/plugin /opt/plugin
WORKDIR /opt/flp
# Everything imports, the plugin loads and registers, and the converter's TensorRT calls
# exist. No GPU is needed.
RUN PYTHONPATH=/opt/omnirt/src:/opt/flp /opt/venv/bin/python -c "import ctypes, tensorrt as trt; \
ctypes.CDLL('/opt/plugin/libgrid_sample_3d_plugin.so', mode=ctypes.RTLD_GLOBAL); \
assert any(c.name == 'GridSample3D' for c in trt.get_plugin_registry().plugin_creator_list), 'plugin not registered'; \
trt.Builder.build_serialized_network, trt.IBuilderConfig.set_memory_pool_limit, trt.MemoryPoolType.WORKSPACE, trt.BuilderFlag.FP16; \
import omnirt.cli.main, omnirt.models.fasterliveportrait.runtime; \
from omnirt.server import create_app; create_app(default_backend='cuda', max_concurrency=1, pipeline_cache_size=1); \
from src.pipelines.gradio_live_portrait_pipeline import GradioLivePortraitPipeline; \
from src.pipelines.joyvasa_audio_to_motion_pipeline import JoyVASAAudio2MotionPipeline"
USER 1000:1000
# No runtime defaults: the command and every setting come from the manifest.
CMD ["sleep", "infinity"]

# LocAvatar: live talking avatar, engines Vidu S3 and SenseNova-Realita H3
# https://github.com/locraftapp/locavatar
#
# One patch, settings.patch: it turns hard-coded values (video bitrate, H3 decoder,
# reply length, wording, motion prompts) into required settings that the page can edit,
# adds typed messages and conversations without a microphone, and stops H3 from
# speaking under its idle prompt. It touches the page and the Python only; the C++
# engines are built as upstream wrote them.
#
# What the app may reach on the network is enforced by the Cilium policy in
# kio-public-cluster manual/locavatar/, and the weights live on a volume; neither
# weights nor secrets are baked in.
#
# Pinned: base images by digest, the repo by commit, every Python package by
# sha256 (requirements.lock), npm by the integrity values in upstream's lock.
# Not pinned: Ubuntu packages (cmake, ninja, ffmpeg, python3).
#
# Build and push by hand, then put the digest `docker push` prints in
# kio-public-cluster manual/locavatar/deployment.yaml:
#   docker build -t docker-private.privpub.krystof.io/krystof-io/locavatar:latest .
#   docker push docker-private.privpub.krystof.io/krystof-io/locavatar:latest
#
# To regenerate the lock after editing requirements.in:
#   uv pip compile requirements.in --python-version 3.12 \
#     --python-platform x86_64-manylinux_2_39 --generate-hashes --emit-index-url \
#     --index-url https://pypi.org/simple \
#     --extra-index-url https://download.pytorch.org/whl/cu128 \
#     --index-strategy unsafe-best-match --only-binary :all: \
#     --exclude-newer <a date a few weeks back> -o requirements.lock

# ---- source ----------------------------------------------------------------
FROM docker-proxy.private.krystof.io/nvidia/cuda:12.8.1-devel-ubuntu24.04@sha256:520292dbb4f755fd360766059e62956e9379485d9e073bbd2f6e3c20c270ed66 AS base
ARG LOCAVATAR_COMMIT=1f337ec5953494670fff26b1bcb35efd1fc969ae
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential ca-certificates cmake git ninja-build python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/locavatar
RUN git init -q . \
    && git fetch -q --depth 1 https://github.com/locraftapp/locavatar.git "${LOCAVATAR_COMMIT}" \
    && git checkout -q --detach FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "${LOCAVATAR_COMMIT}" \
    && rm -rf .git docs

# ---- patched source --------------------------------------------------------
# Separate from `base`, so that editing the patch does not rebuild the engines.
FROM base AS app
COPY settings.patch /tmp/settings.patch
RUN git apply --verbose /tmp/settings.patch

# ---- web page --------------------------------------------------------------
FROM docker-proxy.private.krystof.io/library/node:22-bookworm-slim@sha256:c88745c2d38bc82ba20d2bdfdb18423b1d2b8968dbcfc6dbae140044ed14b31e AS web
COPY --from=app /opt/locavatar/apps/web /web
WORKDIR /web
RUN npm ci --ignore-scripts --no-audit --no-fund && npm run build \
    && test -f dist/index.html && test -d dist/assets

# ---- engines ---------------------------------------------------------------
FROM base AS engines
COPY requirements.lock /tmp/requirements.lock
# Same path as in the final image: the binaries record it as their library path.
RUN python3 -m venv .venv \
    && .venv/bin/pip install --no-cache-dir --require-hashes --only-binary :all: -r /tmp/requirements.lock
# Built for Blackwell only (RTX PRO 5000 / 6000, RTX 50), as sm_120a: the engines use
# FP8/FP4 instructions the compiler refuses for plain sm_120, which is what upstream's
# Linux guide says to use. CMake 3.28's list has no documented form for the "a", so
# the list is OFF and the target is passed directly. The Python tokenizer option is
# upstream's own alternative to building one with Rust.
# `-include sys/stat.h` supplies a header platform_posix.cpp uses without including;
# without it the build stops on Ubuntu 24.04. A flag, so the source stays as it is.
RUN set -eu; torch_root=$(.venv/bin/python -c 'import torch, pathlib; print(pathlib.Path(torch.__file__).parent)'); \
    cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_ARCHITECTURES=OFF \
        -DCMAKE_CUDA_FLAGS="-gencode arch=compute_120a,code=sm_120a" \
        -DCMAKE_CXX_FLAGS="-include sys/stat.h" \
        -DLOCAVATAR_BUILD_VIDU_S3=ON -DLOCAVATAR_BUILD_H3=ON -DLOCAVATAR_BUILD_TESTS=OFF \
        -DLOCAVATAR_LIBTORCH_ROOT="$torch_root" \
        -DLOCAVATAR_CUDNN_ROOT="$torch_root/../nvidia/cudnn" \
        -DLOCAVATAR_PYTHON_TOKENIZER=/opt/locavatar/.venv/bin/python; \
    cmake --build build --target vidu_generate vidu_validate h3_stream_daemon h3_generate h3_decode -- -k 0
# Keep what the engines need at run time: programs and shared libraries.
RUN mkdir -p /out && find build \( -path 'build/bin/*' -o -name '*.so' \) -type f \
        -exec cp --parents -a {} /out/ \;

# ---- final image -----------------------------------------------------------
FROM docker-proxy.private.krystof.io/library/ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates ffmpeg libgomp1 python3 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/locavatar
COPY --from=engines /opt/locavatar/.venv .venv
COPY --from=base /opt/locavatar/LICENSE /opt/locavatar/NOTICE /opt/locavatar/THIRD_PARTY_NOTICES.md ./
COPY --from=base /opt/locavatar/licenses licenses
COPY --from=base /opt/locavatar/assets assets
COPY --from=app /opt/locavatar/engines/nvidia engines/nvidia
COPY --from=app /opt/locavatar/apps/web apps/web
COPY --from=web /web/dist apps/web/dist
COPY --from=engines /out/build build
# The page server creates work folders for its (unused) try-on and swap modes here.
RUN install -d -o 1000 -g 1000 /opt/locavatar/.cache /data

# Every library must resolve, and the server must import. No GPU is needed.
RUN set -eu; export LD_LIBRARY_PATH="$(ls -d .venv/lib/python3.12/site-packages/nvidia/*/lib | sed "s|^|$PWD/|" | paste -sd:)"; \
    for b in build/bin/*; do case "$b" in *tokenizer*) continue;; esac; \
        if ldd "$b" | grep 'not found'; then echo "unresolved: $b"; exit 1; fi; done; \
    .venv/bin/python apps/web/server/vidu_live.py --help >/dev/null; \
    .venv/bin/python engines/nvidia/h3/scripts/h3_live_worker.py --help >/dev/null

USER 1000:1000
# No runtime defaults: the command and every setting come from the manifest.
CMD ["sleep", "infinity"]

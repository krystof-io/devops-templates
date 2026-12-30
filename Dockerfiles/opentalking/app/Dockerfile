# OpenTalking: live talking avatar, app and web page, with the QuickTalk engine
# https://github.com/datascale-ai/opentalking
#
# Two patches, both for FlashHead:
#   flashhead-client.patch  one line; without it a FlashHead conversation cannot start,
#                           as OpenTalking passes its own client options it rejects
#   flashhead-idle.patch    keeps the avatar moving between replies (upstream freezes it)
# Everything else is upstream's source as published. One image, three containers in
# kio-public-cluster manual/opentalking/deployment.yaml: the app, nginx (page), and
# coturn (carries the video to the browser over one port).
#
# Every setting comes from the manifest; no weights, avatars' uploads or secrets
# are baked in. What it may reach on the network is enforced by the Cilium policy.
#
# Pinned: base images by digest, the repo by commit, Python packages by sha256
# (requirements.lock), npm by the integrity values in upstream's lock.
# Not pinned: Ubuntu packages (coturn, ffmpeg, nginx, python3).
#
# Build and push by hand, then put the digest `docker push` prints in the manifest:
#   docker build -t docker-private.privpub.krystof.io/krystof-io/opentalking:latest .
#   docker push docker-private.privpub.krystof.io/krystof-io/opentalking:latest
#
# To regenerate the lock, run from the folder above this one:
#   uv pip compile app/requirements.in --overrides overrides.txt --python-version 3.12 \
#     --python-platform x86_64-manylinux_2_39 --generate-hashes --emit-index-url \
#     --index-url https://pypi.org/simple \
#     --extra-index-url https://download.pytorch.org/whl/cu128 \
#     --index-strategy unsafe-best-match --only-binary :all: \
#     --exclude-newer <a date a few weeks back> -o new.lock
# and move new.lock over app/requirements.lock. Writing onto the old file fails.

FROM docker-proxy.private.krystof.io/library/ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09 AS build
ARG OPENTALKING_COMMIT=8c739a5a6f114daf71aeace832a668c3ad60f536
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates git python3 python3-venv \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.lock /tmp/requirements.lock
RUN python3 -m venv /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --no-deps --require-hashes --only-binary :all: -r /tmp/requirements.lock
WORKDIR /opt/opentalking
RUN git init -q . \
    && git fetch -q --depth 1 https://github.com/datascale-ai/opentalking.git "${OPENTALKING_COMMIT}" \
    && git checkout -q --detach FETCH_HEAD \
    && test "$(git rev-parse HEAD)" = "${OPENTALKING_COMMIT}" \
    && rm -rf .git docs tests
COPY flashhead-client.patch /tmp/
COPY flashhead-idle.patch /tmp/
RUN git apply --verbose /tmp/flashhead-client.patch /tmp/flashhead-idle.patch

FROM docker-proxy.private.krystof.io/library/node:22-bookworm-slim@sha256:c88745c2d38bc82ba20d2bdfdb18423b1d2b8968dbcfc6dbae140044ed14b31e AS web
COPY --from=build /opt/opentalking /src
WORKDIR /src/apps/web
RUN npm ci --ignore-scripts --no-audit --no-fund && npm run build && test -f dist/index.html

FROM docker-proxy.private.krystof.io/library/ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates coturn ffmpeg libegl1 libgl1 libgles2 libglib2.0-0t64 libgomp1 nginx-light python3 \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/opentalking
COPY --from=build /opt/venv /opt/venv
COPY --from=build /opt/opentalking ./
COPY --from=web /src/apps/web/dist /opt/web
# The app imports with everything QuickTalk needs. No GPU is required for this.
# The idle setting is for this check only; the manifest sets the real one.
RUN cd /opt/opentalking && OPENTALKING_FLASHHEAD_IDLE_AHEAD_FRAMES=0 /opt/venv/bin/python -c "import apps.unified.main, aiortc, cv2, insightface, kornia, mediapipe, onnx2torch, onnxruntime, torch, transformers; import opentalking.models.quicktalk.adapter, opentalking.models.quicktalk.runtime_v2" \
    && turnserver --version && nginx -v
USER 1000:1000
# No runtime defaults: the commands and every setting come from the manifest.
CMD ["sleep", "infinity"]

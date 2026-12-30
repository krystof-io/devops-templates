# The FlashHead avatar's streamer: turns text into her voice, gets the picture from the
# face service (../face) and sends both to the browser over WebRTC.
#
# It is the streamer of https://github.com/avaturn-live/avtr-1 with our own code from
# ../avtr1/live (voice, hands-free, emotion tags, the Hermes HUD's routes), changed for
# FlashHead by apply_flashhead.py. AVTR-1's face model, its environment and its weights
# are not in this image. Licence of the streamer: PolyForm Noncommercial 1.0.0.
#
# Build from the folder above this one's parent, so that ../avtr1/live can be read:
#   cd devops-templates/Dockerfiles
#   docker build -f flashhead/streamer/Dockerfile -t docker-private.privpub.krystof.io/krystof-io/flashhead-streamer:latest .
#   docker push docker-private.privpub.krystof.io/krystof-io/flashhead-streamer:latest
#
# Pinned: base image by digest, repo by commit, pixi by sha256, every package by the
# hash in upstream's pixi.lock. Not pinned: Ubuntu's ca-certificates, curl and git,
# which are only in the build stage.

FROM docker-proxy.private.krystof.io/library/ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09 AS build
ARG AVTR1_COMMIT=eb1e5a89ed7bec3debe712b090efd676b3a420bd
ARG PIXI_VERSION=v0.83.0
ARG PIXI_SHA256=064f371e692aaa3400ac581c89da2843c91437f20c2d9155395a5d0037f33551
ARG PREACT_TGZ_SHA256=0e4ff39b2a63f38a860205485efecfd4025d52d51cc139b8f70f9fa3abe15479
ARG HTM_TGZ_SHA256=2425b9bee11409177bcabc7f32e319926fc6690c1701c0b257c88bdff2d5ba90
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates curl git \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL -o /tmp/pixi.tgz "https://github.com/prefix-dev/pixi/releases/download/${PIXI_VERSION}/pixi-x86_64-unknown-linux-musl.tar.gz" \
    && echo "${PIXI_SHA256}  /tmp/pixi.tgz" | sha256sum -c - && tar -xzf /tmp/pixi.tgz -C /usr/local/bin pixi
WORKDIR /opt/avtr-1
RUN git init -q . && git fetch -q --depth 1 https://github.com/avaturn-live/avtr-1.git "${AVTR1_COMMIT}" \
    && git checkout -q --detach FETCH_HEAD && test "$(git rev-parse HEAD)" = "${AVTR1_COMMIT}" && rm -rf .git
# The lock file names a CUDA version for the whole workspace; this environment has none.
RUN CONDA_OVERRIDE_CUDA=12.8 pixi install --frozen -e streamer
# The page's two JavaScript libraries, served from here instead of a CDN.
RUN set -eu; mkdir -p vendor /tmp/v; cd /tmp/v; \
    curl -fsSL -o preact.tgz https://registry.npmjs.org/preact/-/preact-10.22.0.tgz; \
    curl -fsSL -o htm.tgz https://registry.npmjs.org/htm/-/htm-3.1.1.tgz; \
    echo "${PREACT_TGZ_SHA256}  preact.tgz" | sha256sum -c -; echo "${HTM_TGZ_SHA256}  htm.tgz" | sha256sum -c -; \
    tar -xzf preact.tgz; cp package/dist/preact.module.js package/hooks/dist/hooks.module.js /opt/avtr-1/vendor/; rm -r package; \
    tar -xzf htm.tgz; cp package/dist/htm.module.js /opt/avtr-1/vendor/
COPY avtr1/live/kio_*.py avtr1/live/test_*.py src/
COPY avtr1/live/local_engine.py src/avaturn_live_streamer/conversation_engines/
COPY avtr1/live/apply_patches.py flashhead/streamer/apply_flashhead.py flashhead/streamer/flash_tuning.py /tmp/
RUN .pixi/envs/streamer/bin/python -I /tmp/apply_patches.py /opt/avtr-1 \
    && .pixi/envs/streamer/bin/python /tmp/apply_flashhead.py /opt/avtr-1
COPY flashhead/streamer/flash_*.py flashhead/streamer/test_flash_*.py src/
RUN cd src && for t in speech_text video_shape speech_tags fillers stats flash_tuning flash_pieces; do ../.pixi/envs/streamer/bin/python test_$t.py || exit 1; done
# Only the streamer goes into the final image.
RUN rm -rf src/avtr1_renderer src/kio_motion_tuning.py src/test_*.py scripts example \
    && .pixi/envs/streamer/bin/python -c "import avaturn_live_streamer.local_stream_cli, flash_pieces, aioice.ice" \
    && date -u +%Y-%m-%dT%H:%M:%SZ > kio-build.txt

FROM docker-proxy.private.krystof.io/library/ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09
COPY --from=build /opt/avtr-1 /opt/avtr-1
WORKDIR /opt/avtr-1
USER 1000:1000
# No runtime defaults: the command and every setting come from the manifest.
CMD ["sleep", "infinity"]

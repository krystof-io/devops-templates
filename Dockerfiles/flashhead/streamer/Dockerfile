# The FlashHead avatar's streamer: turns text into her voice, gets the picture from the
# face service (../face) and sends both to the browser over WebRTC.
#
# Everything it is made of is in this folder; where the code came from and its licence
# (noncommercial only) are in NOTICE.md.
#
#   cd devops-templates/Dockerfiles
#   docker build -t docker-private.privpub.krystof.io/krystof-io/flashhead-streamer:latest flashhead/streamer
#   docker push docker-private.privpub.krystof.io/krystof-io/flashhead-streamer:latest
#
# Pinned: base image by digest, pixi by sha256, every package by the hash in pixi.lock.
# Not pinned: Ubuntu's ca-certificates and curl, which are only in the build stage.

FROM docker-proxy.private.krystof.io/library/ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09 AS build
ARG PIXI_VERSION=v0.83.0
ARG PIXI_SHA256=064f371e692aaa3400ac581c89da2843c91437f20c2d9155395a5d0037f33551
ARG PREACT_TGZ_SHA256=0e4ff39b2a63f38a860205485efecfd4025d52d51cc139b8f70f9fa3abe15479
ARG HTM_TGZ_SHA256=2425b9bee11409177bcabc7f32e319926fc6690c1701c0b257c88bdff2d5ba90
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL -o /tmp/pixi.tgz "https://github.com/prefix-dev/pixi/releases/download/${PIXI_VERSION}/pixi-x86_64-unknown-linux-musl.tar.gz" \
    && echo "${PIXI_SHA256}  /tmp/pixi.tgz" | sha256sum -c - && tar -xzf /tmp/pixi.tgz -C /usr/local/bin pixi
WORKDIR /opt/streamer
COPY pixi.toml pixi.lock patch_aioice.py ./
# The .pth file lets Python find src/.
RUN pixi install --frozen && ln -s .pixi/envs/default/bin/python python \
    && p=.pixi/envs/default/lib/python3.12/site-packages \
    && echo /opt/streamer/src > "$p/streamer.pth" && ./python -I patch_aioice.py "$p/aioice/ice.py" && rm patch_aioice.py
# The page's two JavaScript libraries, served from here instead of a CDN.
RUN set -eu; mkdir -p vendor /tmp/v; cd /tmp/v; \
    curl -fsSL -o preact.tgz https://registry.npmjs.org/preact/-/preact-10.22.0.tgz; \
    curl -fsSL -o htm.tgz https://registry.npmjs.org/htm/-/htm-3.1.1.tgz; \
    echo "${PREACT_TGZ_SHA256}  preact.tgz" | sha256sum -c -; echo "${HTM_TGZ_SHA256}  htm.tgz" | sha256sum -c -; \
    tar -xzf preact.tgz; cp package/dist/preact.module.js package/hooks/dist/hooks.module.js /opt/streamer/vendor/; rm -r package; \
    tar -xzf htm.tgz; cp package/dist/htm.module.js /opt/streamer/vendor/
COPY LICENSE-STREAMER.md PATENTS.md NOTICE.md ./
COPY src src
RUN cd src && for t in speech_text video_shape speech_tags fillers stats flash_tuning flash_pieces; do ../python test_$t.py || exit 1; done
RUN rm src/test_*.py && ./python -c "import avaturn_live_streamer.local_stream_cli, flash_pieces, aioice.ice" \
    && date -u +%Y-%m-%dT%H:%M:%SZ > kio-build.txt

FROM docker-proxy.private.krystof.io/library/ubuntu:24.04@sha256:541f4bc68ba6724c7bbf055e3f8e9fd1be134f690a5521a22e7904249ed82f09
COPY --from=build /opt/streamer /opt/streamer
WORKDIR /opt/streamer
USER 1000:1000
# No runtime defaults: the command and every setting come from the manifest.
CMD ["sleep", "infinity"]

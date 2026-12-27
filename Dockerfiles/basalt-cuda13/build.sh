#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────
# basalt-cuda13 — Basalt (jesdga95/basalt), built from UPSTREAM'S OWN
# Dockerfile, unmodified, at a pinned release tag.
#
# There is deliberately no Dockerfile in this directory: we carry no patches,
# so a local copy would only be a second place for upstream's build logic to
# drift. This script clones the pinned tag and runs `docker build` on it.
# See README.md for the why behind each pin.
#
#   ./build.sh            # build   docker-private.privpub.krystof.io/krystof-io/basalt-cuda13:<version>
#   PUSH=1 ./build.sh     # build and push (needs `docker login docker-private.privpub.krystof.io`)
#
# Every pin below is an env override, e.g. BASALT_MODELS=qwen4exp ./build.sh
# ─────────────────────────────────────────────────────────────────────
set -euo pipefail

# Upstream release tag, and the commit it pointed at when this pin was made.
# A tag can be moved; the commit check below makes that a loud failure.
# Bumping the version: set both, or BASALT_COMMIT= (empty) to skip the check.
BASALT_VERSION="${BASALT_VERSION:-v0.11.0}"
BASALT_COMMIT="${BASALT_COMMIT-14a54d72362ff3c92d15acc19fd3054cf20bc3b6}"

# CUDA base tag. Upstream defaults to 13.4.3, whose base image declares
# NVIDIA_REQUIRE_CUDA=cuda>=13.4. worker-4's driver (595.71.05) advertises
# CUDA 13.2, so pin 13.2.1 — same ceiling llama-swap-unified-cuda13 pins to.
CUDA_TAG="${CUDA_TAG:-13.2.1}"

# Model architectures compiled into the binary. `all` is upstream's default
# (every non-deprecated architecture). No weights are baked in either way.
BASALT_MODELS="${BASALT_MODELS:-all}"

IMAGE="${IMAGE:-docker-private.privpub.krystof.io/krystof-io/basalt-cuda13}"
TAG="${TAG:-${BASALT_VERSION#v}}"

# The upstream checkout is KEPT between runs, under .src/ beside this script
# (gitignored). That is what makes a re-run hit Docker's build cache: upstream's
# Dockerfile does `COPY . /opt/basalt/` and its .dockerignore keeps .git in the
# context (the build stamps the commit from it), and two fresh clones of the
# same tag differ inside .git — index, reflog, even the pack file names. A
# throwaway clone per run therefore recompiles everything, every time.
# To force a clean rebuild from a fresh clone: rm -rf .src
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
src="${BASALT_SRC:-$here/.src/$BASALT_VERSION}"

if [ ! -e "$src" ]; then
  tmp="$src.clone.$$"
  trap 'rm -rf "$tmp"' EXIT
  mkdir -p "$(dirname "$src")"
  git clone --quiet --depth 1 --branch "$BASALT_VERSION" https://github.com/jesdga95/basalt.git "$tmp"
  mv "$tmp" "$src"
  trap - EXIT
fi

got="$(git -C "$src" rev-parse HEAD)"
if [ -n "$BASALT_COMMIT" ] && [ "$got" != "$BASALT_COMMIT" ]; then
  echo "ERROR: $src is at $got, expected $BASALT_COMMIT for $BASALT_VERSION — the tag moved, the pin is stale, or the checkout is not that tag" >&2
  exit 1
fi
# The checkout IS the build context, so it has to be exactly the tag.
# GIT_OPTIONAL_LOCKS=0 keeps `git status` from rewriting .git/index, which
# would itself change the context and throw the cache away.
dirty="$(GIT_OPTIONAL_LOCKS=0 git -C "$src" status --porcelain --untracked-files=all)"
if [ -n "$dirty" ]; then
  echo "ERROR: $src has local changes or stray files; remove it and re-run:" >&2
  echo "$dirty" | head -20 >&2
  exit 1
fi
echo "=== basalt $BASALT_VERSION ($got)  CUDA_TAG=$CUDA_TAG  BASALT_MODELS=$BASALT_MODELS  ->  $IMAGE:$TAG"

docker build --progress=plain \
  --build-arg "CUDA_TAG=$CUDA_TAG" \
  --build-arg "BASALT_MODELS=$BASALT_MODELS" \
  --label "org.opencontainers.image.source=https://github.com/jesdga95/basalt" \
  --label "org.opencontainers.image.version=$BASALT_VERSION" \
  --label "org.opencontainers.image.revision=$got" \
  -t "$IMAGE:$TAG" \
  "$src"

if [ "${PUSH:-0}" = "1" ]; then
  docker push "$IMAGE:$TAG"
fi

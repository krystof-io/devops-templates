# basalt-cuda13

[Basalt](https://github.com/jesdga95/basalt) (local inference engine for NVIDIA Blackwell), built from
**upstream's own Dockerfile, unmodified**, at a pinned release tag. Runs in `manual/basalt/` of
`kio-public-cluster` on worker-4's RTX PRO 6000.

## Why we build it, and why there is no Dockerfile here

Upstream publishes release archives only (`.tar.gz` / `.zip` per platform) — no container image on GHCR or
Docker Hub, and no image push in its workflows. Its README says to clone and `docker build`. A cluster needs
an image in a registry, so we run that build and push the result.

We carry **no patches** (unlike `strata-cuda13-nextn-mtp`), so a Dockerfile in this directory would only be a
copy of upstream's that drifts on every release — upstream's already changed between `v0.11.0` and `main`.
`build.sh` clones the pinned tag and builds upstream's Dockerfile as it is at that tag.

## Pins

| Pin | Value | Why |
| --- | --- | --- |
| `BASALT_VERSION` | `v0.11.0` | Latest release (2026-12-23). `main` documents features newer than the release. |
| `BASALT_COMMIT` | `14a54d72362ff3c92d15acc19fd3054cf20bc3b6` | What the tag pointed at when pinned; the build fails if the tag has moved. |
| `CUDA_TAG` | `13.2.1` | Upstream defaults to `13.4.3`, whose base image declares `NVIDIA_REQUIRE_CUDA=cuda>=13.4`. worker-4's driver `595.71.05` advertises CUDA 13.2. Same ceiling `llama-swap-unified-cuda13` pins to. Upstream's `docs/building.md` also notes the FP4/FP8 decode path converts directly to BF16 only from CUDA 13.2 up, so do not go lower either. |
| `BASALT_MODELS` | `all` | Upstream's default: every non-deprecated model architecture is compiled in. It selects code, not weights — the model is chosen by `basalt_config.json`. Narrowing it (e.g. `qwen4exp`, the architecture id that runs Qwen3.8-Flash-Next and Qwen4-35B-A3B) is not worth it: the full build takes about nine minutes. |

Whether Talos' NVIDIA toolkit enforces `NVIDIA_REQUIRE_CUDA` has not been tested; the 13.2.1 pin makes the
question moot.

## Build and push

```bash
cd Dockerfiles/basalt-cuda13
./build.sh                                   # -> docker-private.privpub.krystof.io/krystof-io/basalt-cuda13:0.11.0

docker login docker-private.privpub.krystof.io
docker push docker-private.privpub.krystof.io/krystof-io/basalt-cuda13:0.11.0
```

`PUSH=1 ./build.sh` does both. Every pin is an environment override (`CUDA_TAG=... ./build.sh`).
No GPU is needed to build. The base images come from `nvcr.io` directly, as upstream's Dockerfile names them.

**Re-runs are cached.** `build.sh` keeps its upstream checkout in `.src/<version>/` (gitignored) and reuses
it, so a second run finishes in about a second (measured: 8m05s to seed, then 1.5s with 16 cached steps and
no compile). A fresh clone per run would recompile everything: upstream's build context includes `.git`, and
two clones of the same tag differ there. `rm -rf .src` forces a clean rebuild.

**Do not push over a tag that is already in the registry.** A rebuild is the same source and recipe but not
the same bytes, and even a fully cached run gets a new image id. The cluster pulls with `IfNotPresent`, so
a re-pushed tag would leave nodes on whichever copy they pulled first. For a real rebuild use a new tag:
`TAG=0.11.0-r2 PUSH=1 ./build.sh`, then update `manual/basalt/deployment.yaml`.

## Verify a build

```bash
IMG=docker-private.privpub.krystof.io/krystof-io/basalt-cuda13:0.11.0
docker run --rm --entrypoint basalt $IMG --version          # v0.11.0 (14a54d7236)
docker image inspect $IMG --format '{{.Config.User}} {{json .Config.Entrypoint}}'
docker image inspect $IMG --format '{{range .Config.Env}}{{println .}}{{end}}' | grep -E 'NVIDIA_REQUIRE_CUDA|CUDA_VERSION'
```

Expected: user `1000:1000`, entrypoint `basalt serve --config /data/basalt_config.json --host 0.0.0.0`,
`CUDA_VERSION=13.2.1`, `NVIDIA_REQUIRE_CUDA=cuda>=13.2 …`.

## Status

`basalt-cuda13:0.11.0` is **in the registry** (pushed 2026-12-27), digest
`sha256:0b7d04b89fe74dda75c82a2cd9010894395fc80e7802970110616c6c9d54a5f6`. It is the first build made on
pc-agent-2026 that day (9m17s on 16 cores, 4.73 GB), and the one the checks above were run against.
`basalt config check` accepts `manual/basalt/basalt_config.json`, and started without a GPU the server stops
at its preflight with the right errors (no NVIDIA driver, pack file not found).

**Not yet run on a GPU.** The first start on worker-4 is the real test.

## Bumping the version

Set `BASALT_VERSION` and `BASALT_COMMIT` in `build.sh`, re-read upstream's Dockerfile at the new tag for a
changed `CUDA_TAG` default or new build args, rebuild, and update the image tag in
`manual/basalt/deployment.yaml`. The release tags are annotated, so the commit is the peeled `^{}` line:

```bash
git ls-remote https://github.com/jesdga95/basalt 'refs/tags/<tag>*'
```

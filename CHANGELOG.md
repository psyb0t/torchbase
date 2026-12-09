# Changelog

All notable changes per release. Versions follow [SemVer](https://semver.org/).

## v0.1.4

- Add an Ubuntu 24.04 CPU image with Python 3.12 and PyTorch 2.14.0.

## v0.1.3

v0.1.2 was tagged but never released: its checks could not build the development image, so no images were promoted. This release carries its pipeline change.

- Installs Pyright with its bundled Node.js wheel (`pyright[nodejs]`). The development image no longer downloads Node.js through nodeenv, which failed on a Node.js pre-release version string.
- Release tags no longer rebuild or retest. A push to main builds every tuple image and also tags it `sha-<commit>`. A `v*` tag waits for that commit's main run to succeed, promotes the same image digests to the release tags, and then cuts the GitHub release from the tag notes.
- Pull requests run lint and tests only.

## v0.1.2

- Release tags no longer rebuild or retest. A push to main builds every tuple image and also tags it `sha-<commit>`. A `v*` tag waits for that commit's main run to succeed, promotes the same image digests to the release tags, and then cuts the GitHub release from the tag notes.
- Pull requests run lint and tests only.

## v0.1.1

- Add Python 3.12, Torch 2.5.1 CPU and CUDA 12.4 base tuples for Audiolla, with separate hash-locked dependencies and image tag shapes.
- Honor tuple selection in GPU build tests and verify real tensor operations on CPU and CUDA.
- Document matching downstream Torchaudio installation and the retained Torch checkpoint-loading vulnerability.
- Grant the reusable code workflow permission to upload security results.

## v0.1.0

Initial release.

- Added a digest-pinned PyTorch base-image matrix with Python 3.12 and 3.13 CPU, CUDA 12.6, and CUDA 13.0 tuples.
- Added one generic Dockerfile, one validated tuple registry, and generated Docker workflow targets for future Python, CUDA, and Torch combinations.
- Added locked CPU and CUDA dependencies, non-root runtime images, local CPU and GPU image verification, and Docker Buildx cache export.

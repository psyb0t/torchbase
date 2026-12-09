# Torchbase contributor guide

Torchbase builds Python and PyTorch base images for CPU and CUDA. See [README.md](README.md) for the published image variants and local build commands.

Run `make lint` and `make test-coverage` for repository checks. Run `make build-test TUPLE=<id>` to verify a changed image and `make build-test-cuda-gpu TUPLE=<id>` to exercise a changed CUDA image on a machine with an NVIDIA GPU.

Read [.agents/rules/images.md](.agents/rules/images.md) when changing an image or its publication settings.

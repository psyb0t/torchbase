# Image variants

Register new variants in `tuples.json`. The shared Dockerfile and workflow build from this registry. Give a new Python, Torch, backend, or operating system combination its own tag shape so existing consumers keep the image they selected.

Reuse a hash-locked requirements pair when the Python version, Torch version, and wheel backend match. Use `make model-lock TUPLE=<id>` when a variant's Python dependencies change.

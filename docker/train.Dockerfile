# GPU training / generation image (PyTorch + HF stack).
# Untrusted generated code is NOT executed here: verification is delegated to the
# network-less sandbox containers through the host Docker socket (see compose.yaml).
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-devel

# docker CLI only (talks to the host daemon via the mounted socket)
COPY --from=docker:28-cli /usr/local/bin/docker /usr/local/bin/docker

# Python dependencies of train.py / eval (requirements.txt at the project root)
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Optional fast kernels for Qwen3.5 Gated DeltaNet (causal-conv1d compiles CUDA code; slow build)
ARG WITH_FLA=0
RUN if [ "$WITH_FLA" = "1" ]; then \
        pip install --no-cache-dir flash-linear-attention && \
        (MAX_JOBS=4 pip install --no-cache-dir --no-build-isolation causal-conv1d || echo "causal-conv1d skipped") ; \
    fi

ENV HF_HOME=/cache/hf \
    PYTHONPATH=/workspace:/workspace/eval \
    PYTHONUNBUFFERED=1
WORKDIR /workspace

#!/bin/sh
# Convert a merged model (serve/merge_lora.py) to GGUF and quantize it, with the llama.cpp image.
# Runs on the CPU; the files stay in the model cache on the large drive (HF_MODEL_CACHE).
#
#   sh serve/to_gguf.sh round1            # merged/round1 -> gguf/round1-Q4_K_M.gguf
#   sh serve/to_gguf.sh round1 Q8_0       # another quantization
set -eu
name=$1
quant=${2:-Q4_K_M}
cache=${HF_MODEL_CACHE:-F:/Soft/Python/hf-cache}
image=ghcr.io/ggml-org/llama.cpp:full-cuda

run() {
    entry=$1
    shift
    MSYS_NO_PATHCONV=1 docker run --rm --memory 8g -v "$cache:/cache" --entrypoint "$entry" "$image" "$@"
}

if [ ! -f "$cache/gguf/$name-BF16.gguf" ]; then
    mkdir -p "$cache/gguf"
    run python3 /app/convert_hf_to_gguf.py "/cache/merged/$name" \
        --outtype bf16 --outfile "/cache/gguf/$name-BF16.gguf"
fi

run /app/llama-quantize "/cache/gguf/$name-BF16.gguf" "/cache/gguf/$name-$quant.gguf" "$quant"

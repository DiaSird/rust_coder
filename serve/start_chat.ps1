# Start (or restart) the chat server: http://127.0.0.1:8766
# The container sees the project read-only and is reachable from this PC only.
#   -CkptDir         folder with the LoRA checkpoints to chat with
#   -Implementation  "custom" runs our own models/qwen35 instead of transformers
param(
    [string]$CkptDir = 'ckpt/coder_qwen35_4b/checkpoints',
    [ValidateSet('transformers', 'custom')][string]$Implementation = 'transformers',
    [double]$MaxVramGb = 4.5
)
$root = (Split-Path $PSScriptRoot) -replace '\\', '/'
$cache = if ($env:HF_MODEL_CACHE) { $env:HF_MODEL_CACHE } else { 'F:/Soft/Python/hf-cache' }

if (docker ps -aq --filter 'name=^rc-chat$') { docker rm -f rc-chat | Out-Null }

docker run -d --name rc-chat --gpus all --memory 6g --cpus 4 `
    -p 127.0.0.1:8766:8766 -w /workspace -e PYTHONPATH=/workspace `
    -e HF_HOME=/cache/hf -e HF_HUB_OFFLINE=1 -e RUST_CODER_MAX_VRAM_GB=$MaxVramGb -e TRITON_CACHE_DIR=/cache/hf/triton `
    -v "${root}:/workspace:ro" -v "${cache}:/cache/hf" `
    rust-coder-train python serve/chat.py --host 0.0.0.0 `
    --ckpt_dir $CkptDir --implementation $Implementation | Out-Null

if ($LASTEXITCODE -ne 0) { exit 1 }
'chat: http://127.0.0.1:8766  (stop: docker rm -f rc-chat)'

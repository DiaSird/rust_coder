# Fast generation with llama.cpp

transformers' `generate` with a 4-bit (bitsandbytes) model is slow on a 6 GB GPU: a batch of
8 practice answers took about 5 minutes. llama.cpp serves a GGUF model with continuous
batching, so many answers are written at the same time.

## 1. Merge the LoRA into the weights (CPU, little RAM)

```sh
docker compose run --rm -e HF_HUB_OFFLINE=1 train \
  python serve/merge_lora.py --ckpt ckpt/coder_qwen35_4b/checkpoints/000165-0.343.ckpt \
  --out /cache/hf/merged/round1
```

## 2. Convert to GGUF and quantize (CPU)

```sh
sh serve/to_gguf.sh round1 Q8_0     # -> F:/Soft/Python/hf-cache/gguf/round1-Q8_0.gguf
```

## 3. Start the server (GPU)

```sh
docker run -d --name rc-llama --restart on-failure:20 --gpus all -p 127.0.0.1:8080:8080 \
  -v F:/Soft/Python/hf-cache:/cache ghcr.io/ggml-org/llama.cpp:full-cuda --server \
  -m /cache/gguf/round1-Q8_0.gguf --jinja -ngl 99 -c 49152 -np 8 \
  --host 0.0.0.0 --port 8080
```

`-np 8` gives 8 slots of 6,144 tokens each (`-c` is shared by the slots). `--jinja` uses the
chat template of the model; the client turns thinking off (`serve/llama_client.py`).

## 4. Use it

```sh
python -m agent.practice solve --url http://127.0.0.1:8080 --hours 2
python -m agent.run "A crate that parses semantic versions" --out my_crate --url http://127.0.0.1:8080/v1
```

Use Q8_0. On the same 32 practice tasks (temperature 0.6, first answer) the round 1 model
passed 6 with NF4 (transformers), 3 with Q4_K_M and 7 with Q8_0. Q8_0 takes about 6 GB of VRAM
with 8 slots; Q4_K_M about 4.8 GB.

Q8_0 is a different quantization from the NF4 used in training and in eval/compare.py, so
scores measured through the server must be compared with each other, not with NF4 scores.

# rust_coder

Fine-tuning Qwen3.5-4B into a Rust specialist that trains and runs on a single 6 GB GPU
(RTX 3060 Laptop).

The goal is code quality close to a frontier model on Rust tasks whose result can be checked
with tests. A small model rarely gets there in one shot, so the agent works in steps:

1. **Design**: the model lists the files, types and functions.
2. **Implementation**: it announces and writes one file after another, including tests.
3. **Check**: clippy and the tests run in an isolated container.
4. **Fix**: the model gets the error and repairs its code, until the crate passes.

One 4B model does all of this. With several candidates, the best one that passes is kept.

The project is in progress. [docs/design.md](docs/design.md) (Japanese) has the plan and the
measured results so far.

## Setup

You need Docker with GPU support. The images contain everything else.

```bash
docker compose build sandbox   # isolated Rust environment for generated code
docker compose build train     # PyTorch, transformers, PEFT, bitsandbytes
cp .env.example .env           # only needed for gated Hugging Face models
docker compose run --rm train bash
```

## Training

```bash
python train.py fit -c configs/coder_qwen35_4b.yaml

# Resume after an interruption
python train.py fit -c configs/coder_qwen35_4b.yaml --ckpt_path last

# Merge the LoRA weights into a normal Hugging Face folder
python train.py export --ckpt <checkpoint.ckpt> --out outputs/export/coder
```

Training uses QLoRA (4-bit base, LoRA r=16) and needs nearly all of the 6 GB. Set
`RUST_CODER_MAX_VRAM_GB=` (empty) to lift the default 5 GB cap. Before a long run, try
`--trainer.max_steps 20` first.

The training data is built by `dataloaders/skeleton.py` (The Stack) and `dataloaders/crates.py`
(crates.io). It is not part of this repository.

### Model architecture

![Architecture of Qwen3.5-4B](docs/images/architecture.svg)

Three linear attention layers, whose memory does not grow with the text, are followed by one
softmax attention layer. This repeats eight times.
[docs/architecture.md](docs/architecture.md) (Japanese) explains the parts.

### Changing the architecture

`models/qwen35/` is Qwen3.5 written out in plain PyTorch. It loads the published weights, so
you can add or change parts and keep the pretrained knowledge:

```yaml
model:
  implementation: custom        # default: transformers
  new_modules: [".my_adapter."] # name parts of modules you added; trained with the LoRA
```

Start with the docstring in [models/qwen35/loading.py](models/qwen35/loading.py). Both
implementations use the same weight names, so LoRA checkpoints work with either one. The tests
compare their outputs, losses and gradients on a small random model.

## Chat

```powershell
powershell -ExecutionPolicy Bypass -File serve/start_chat.ps1
powershell -ExecutionPolicy Bypass -File serve/start_chat.ps1 -Implementation custom
```

Open http://127.0.0.1:8766, or use the OpenAI-compatible API at `http://127.0.0.1:8766/v1`. The
server loads the newest checkpoint and reads it again whenever training saves one. The 4B model
does not fit on the GPU next to a 4B training run.

## Agent

With the chat server running:

```bash
python -m agent.run "A crate that parses and compares semantic versions" --out my_crate
python -m agent.run "..." --out my_crate --candidates 4 --max_fixes 6
```

It works with any OpenAI-compatible server (`--url`). Only the standard library is supported so
far. Solutions that pass are kept in `runs/agent/solved.jsonl` for further training.

## Dashboard

```bash
python eval/dashboard.py   # http://127.0.0.1:8765
```

Shows training progress, evaluation results and GPU use. It only needs the Python standard
library, so it can run outside the container.

## Page language

Both pages have a language menu (English and Japanese). The texts are in `locales/en.json` and
`locales/ja.json`. To add a language, copy one of these files, for example to `locales/fr.json`,
and translate the values. No code changes are needed.

## Evaluation

```bash
python eval/eval_multiple.py run --model Qwen/Qwen3.5-4B --load_in_4bit \
    --dataset humaneval --out runs/base/humaneval.completions.jsonl
python eval/agent_eval.py --help   # complete crates from requirements, on unseen crates
python eval/task_eval.py --help    # 12 crates with a fixed API and hidden tests
python eval/speed.py               # latency and tokens per second of a running server
```

Generated code is compiled and run only in a Docker container without network access
(`eval/sandbox.py`).

## Layout

```
train.py       training entry point (LightningCLI: fit / cache / export)
configs/       one YAML file per training run
models/        training module, and our own Qwen3.5 in models/qwen35/
dataloaders/   building the data sets and feeding them to training
agent/         instruction -> design -> code -> check -> fix
eval/          benchmarks, sandbox, quality score, dashboard
serve/         chat server and page
locales/       texts of the web pages
utils/         callbacks, VRAM cap, downloads
tests/         pytest
docker/        images for training and for the sandbox
docs/          design and detailed usage (Japanese)
```

## Tests

```bash
pytest tests
```

## Files kept out of git

Secrets (`.env`), machine-specific settings (`evalrepos.json`), data, checkpoints and results are
git-ignored. Use `.env.example` and `evalrepos.example.json` as templates.

## License

The code is under the [MIT License](LICENSE). The model weights and the data sets are not
included and keep their own licenses.

"""Small chat API (OpenAI-compatible) and web page for trying the current model.

    powershell -ExecutionPolicy Bypass -File serve/start_chat.ps1
    -> page http://127.0.0.1:8766 , API http://127.0.0.1:8766/v1

Endpoints:
    GET  /v1/models
    POST /v1/chat/completions   {"model", "messages", "stream", "max_tokens", "temperature", "top_p"}
    POST /v1/completions        {"model", "prompt", ...}   plain text continuation

Models: "latest" is the base model plus the newest LoRA checkpoint in --ckpt_dir (re-read
whenever training saves a new one); "base" is the same model with the LoRA switched off.

The model is loaded on the first request and dropped after --idle_minutes, so the
server costs little memory while nobody is chatting. One request runs at a time.
On the GPU the model is 4-bit (NF4), so that it fits next to a running training job.

``--implementation custom`` runs our own model code (models/qwen35) instead of transformers.
The texts of the page are in locales/<language>.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import threading
import time
import uuid
from collections.abc import Iterable, Iterator
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, cast

if TYPE_CHECKING:
    from torch import Tensor
    from transformers import PreTrainedTokenizerBase

    from models.lightning_module import RustCoderModule

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from utils.locales import read_asset  # noqa: E402

PAGE = Path(__file__).with_name("chat.html")
MODELS = ("latest", "base")
MAX_BODY = 1_000_000
REPETITION_PENALTY = 1.05  # a base model loops easily


class BadRequest(ValueError):
    """The client sent something unusable (reported as HTTP 400)."""


class TextEngine(Protocol):
    """What the HTTP layer needs; tests use a fake one."""

    def info(self) -> dict[str, object]: ...

    def stream(self, req: GenRequest) -> Iterator[str]: ...


class GenRequest:
    """Validated request body of either endpoint."""

    def __init__(self, body: object, chat: bool) -> None:
        if not isinstance(body, dict):
            raise BadRequest("body must be a JSON object")

        self.model = body.get("model") or "latest"
        if self.model not in MODELS:
            raise BadRequest(f"model must be one of {', '.join(MODELS)}")

        self.messages: list[dict[str, str]] = []
        self.prompt = ""
        if chat:
            msgs = body.get("messages")
            if not isinstance(msgs, list) or not msgs:
                raise BadRequest("messages must be a non-empty list")

            for m in msgs:
                if (
                    not isinstance(m, dict)
                    or m.get("role") not in ("system", "user", "assistant")
                    or not isinstance(m.get("content"), str)
                ):
                    raise BadRequest("each message needs a role and a text content")

                self.messages.append({"role": m["role"], "content": m["content"]})
        else:
            prompt = body.get("prompt")
            if not isinstance(prompt, str) or not prompt:
                raise BadRequest("prompt must be a non-empty string")

            self.prompt = prompt

        self.chat = chat
        self.stream = body.get("stream") is True
        self.max_tokens = int(self._number(body, "max_tokens", 512, 1, 4096))
        self.temperature = self._number(body, "temperature", 0.7, 0.0, 2.0)
        self.top_p = self._number(body, "top_p", 0.9, 0.01, 1.0)

    @staticmethod
    def _number(body: dict, key: str, default: float, low: float, high: float) -> float:
        value = body.get(key)
        if value is None:
            return default
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise BadRequest(f"{key} must be a number")
        if not low <= value <= high:
            raise BadRequest(f"{key} must be between {low} and {high}")

        return float(value)


class Engine:
    """The base model with the newest LoRA checkpoint, loaded on demand."""

    def __init__(
        self,
        ckpt_dir: Path,
        device: str,
        threads: int,
        idle_minutes: float,
        implementation: str | None = None,
    ) -> None:
        self.ckpt_dir, self.device, self.threads = ckpt_dir, device, threads
        self.implementation = implementation  # None: the one used for training
        self.idle_seconds = idle_minutes * 60
        self.lock = threading.Lock()
        self.module: RustCoderModule | None = None
        self.loaded: tuple[Path, float] | None = None
        self.step: int | None = None
        self.last_used = time.monotonic()
        threading.Thread(target=self._unload_when_idle, daemon=True).start()

    def info(self) -> dict[str, object]:
        return {"loaded": self.module is not None, "step": self.step, "busy": self.lock.locked()}

    def _unload_when_idle(self) -> None:
        while True:
            time.sleep(30)
            with self.lock:
                if self.module and time.monotonic() - self.last_used > self.idle_seconds:
                    self.module = self.loaded = None
                    gc.collect()
                    if self.device == "cuda":
                        import torch

                        torch.cuda.empty_cache()

                    print("[chat] idle: model unloaded", flush=True)

    def _checkpoints(self) -> list[tuple[Path, float]]:
        found = [(p, p.stat().st_mtime) for p in self.ckpt_dir.glob("*.ckpt")]
        return sorted(found, key=lambda x: x[1], reverse=True)

    def _refresh(self) -> RustCoderModule:
        """Load the model, or swap in newer LoRA weights when training has saved some."""
        import torch

        from models.lightning_module import RustCoderModule

        torch.set_num_threads(self.threads)
        candidates = self._checkpoints()
        if not candidates:
            raise RuntimeError(f"no checkpoint in {self.ckpt_dir}")
        if self.module is not None and self.loaded == candidates[0]:
            return self.module

        for found in candidates[:3]:  # the newest one may still be half-written
            try:
                ckpt = torch.load(found[0], map_location="cpu", weights_only=False, mmap=True)
                break
            except (RuntimeError, OSError, EOFError) as e:
                print(f"[chat] cannot read {found[0].name}: {e}", flush=True)
        else:
            raise RuntimeError("no readable checkpoint")

        module = self.module
        if module is None:
            hparams = {k: v for k, v in ckpt["hyper_parameters"].items() if not k.startswith("_")}
            # 4-bit weights leave room for the training run on the same GPU.
            hparams |= {"gradient_checkpointing": False, "load_in_4bit": self.device == "cuda"}
            if self.implementation:
                hparams["implementation"] = self.implementation

            module = RustCoderModule(**hparams)
            module.configure_model()
            module.peft.eval()

        state = ckpt["state_dict"]
        if missing := [k for k in module.state_dict() if "lora_" in k and k not in state]:
            raise RuntimeError(f"{found[0].name} does not match the model: no {missing[0]}")

        module.load_state_dict(state, strict=False)
        self.module, self.loaded, self.step = module, found, int(ckpt["global_step"])
        print(f"[chat] loaded {found[0].name} (step {self.step})", flush=True)

        return module

    def stream(self, req: GenRequest) -> Iterator[str]:
        """Yield text pieces. Closing the iterator stops the generation."""
        from transformers import AutoTokenizer

        with self.lock:
            module = self._refresh()
            tok = AutoTokenizer.from_pretrained(module.model_name)
            text = req.prompt
            if req.chat:
                text = tok.apply_chat_template(
                    req.messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )

            ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids
            generate = self._stream_transformers
            if module.custom_model() is not None:
                generate = self._stream_custom

            lora = module.peft.disable_adapter() if req.model == "base" else nullcontext()
            try:
                with lora:
                    yield from generate(module, tok, ids.to(self.device), req)
            finally:
                self.last_used = time.monotonic()

    @staticmethod
    def _end_ids(tok: PreTrainedTokenizerBase) -> tuple[int, ...]:
        ids = (tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>"))
        return tuple(i for i in ids if isinstance(i, int))

    def _stream_custom(
        self, module: RustCoderModule, tok: PreTrainedTokenizerBase, ids: Tensor, req: GenRequest
    ) -> Iterator[str]:
        """Generate with models/qwen35."""
        model = module.custom_model()
        assert model is not None
        tokens = model.stream(
            ids,
            req.max_tokens,
            req.temperature,
            req.top_p,
            eos_ids=self._end_ids(tok),
            repetition_penalty=REPETITION_PENALTY,
        )
        yield from decode_pieces(tok, tokens)

    def _stream_transformers(
        self, module: RustCoderModule, tok: PreTrainedTokenizerBase, ids: Tensor, req: GenRequest
    ) -> Iterator[str]:
        """Generate with transformers, which needs a second thread for streaming."""
        import torch
        from transformers import (
            StoppingCriteria,
            StoppingCriteriaList,
            TextIteratorStreamer,
        )

        stop = threading.Event()

        class Stopped(StoppingCriteria):
            def __call__(
                self,
                input_ids: torch.LongTensor,
                scores: tuple[torch.Tensor] | None,
                **kwargs: object,
            ) -> torch.BoolTensor:
                done = torch.full((input_ids.shape[0],), stop.is_set(), device=input_ids.device)
                return cast("torch.BoolTensor", done)

        # AutoTokenizer always returns this kind; the streamer asks for the exact class.
        streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
        options: dict[str, object] = {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "max_new_tokens": req.max_tokens,
            "use_cache": True,  # the training module turns it off in the config
            "eos_token_id": list(self._end_ids(tok)),
            "pad_token_id": tok.convert_tokens_to_ids("<|endoftext|>"),
            "repetition_penalty": REPETITION_PENALTY,
            "streamer": streamer,
            "stopping_criteria": StoppingCriteriaList([Stopped()]),
            "do_sample": req.temperature > 0,
        }
        if req.temperature > 0:
            options |= {"temperature": req.temperature, "top_p": req.top_p}

        errors: list[Exception] = []

        def run() -> None:
            try:
                with torch.no_grad():
                    module.peft.generate(**options)
            except Exception as e:  # handed to the request thread below
                errors.append(e)
                streamer.end()

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        try:
            for piece in streamer:
                if piece:
                    yield piece

            if errors:
                raise RuntimeError(str(errors[0])) from errors[0]
        finally:
            stop.set()
            worker.join()


def decode_pieces(tok: PreTrainedTokenizerBase, tokens: Iterable[int]) -> Iterator[str]:
    """Turn token ids into text pieces, waiting while a character is still incomplete."""
    ids: list[int] = []
    sent = 0
    text = ""

    for token in tokens:
        ids.append(token)
        text = str(tok.decode(ids, skip_special_tokens=True))
        if text.endswith("\ufffd"):  # e.g. half of a Japanese character
            continue
        if len(text) > sent:
            yield text[sent:]
            sent = len(text)

    if len(text) > sent:
        yield text[sent:]


def make_handler(engine: TextEngine) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj: object) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode())

        def _error(self, code: int, message: str) -> None:
            self._json(code, {"error": {"message": message}})

        def do_GET(self) -> None:
            if self.path == "/":
                self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif self.path == "/v1/models":
                data = [{"id": m, "object": "model", "owned_by": "rust_coder"} for m in MODELS]
                self._json(200, {"object": "list", "data": data, "status": engine.info()})
            elif asset := read_asset(self.path):
                self._send(200, *asset)
            else:
                self._error(404, "not found")

        def do_POST(self) -> None:
            if self.path not in ("/v1/chat/completions", "/v1/completions"):
                return self._error(404, "not found")
            # A web page on another site cannot send this type without a CORS preflight.
            if self.headers.get_content_type() != "application/json":
                return self._error(415, "Content-Type must be application/json")

            try:
                length = int(self.headers.get("Content-Length") or 0)
                if not 0 < length <= MAX_BODY:
                    raise BadRequest("missing or too large body")

                req = GenRequest(json.loads(self.rfile.read(length)), "chat" in self.path)
            except ValueError as e:  # BadRequest, JSON and encoding errors
                return self._error(400, str(e))

            pieces = engine.stream(req)
            try:
                if req.stream:
                    self._stream(req, pieces)
                else:
                    self._json(200, self._body(req, "".join(pieces)))
            except (BrokenPipeError, ConnectionError):
                pass  # the client pressed "stop" or closed the page
            except Exception as e:
                print(f"[chat] failed: {e!r}", flush=True)
                if not req.stream:
                    self._error(500, str(e))
            finally:
                close = getattr(pieces, "close", None)
                if close:
                    close()

        def _body(self, req: GenRequest, text: str, chunk: bool = False, end: bool = True) -> dict:
            choice: dict[str, object] = {"index": 0, "finish_reason": "stop" if end else None}
            if not req.chat:
                kind, choice["text"] = "text_completion", text
            elif chunk:
                kind, choice["delta"] = "chat.completion.chunk", {"content": text} if text else {}
            else:
                kind = "chat.completion"
                choice["message"] = {"role": "assistant", "content": text}

            return {
                "id": self.request_id,
                "object": kind,
                "created": int(time.time()),
                "model": req.model,
                "choices": [choice],
            }

        @property
        def request_id(self) -> str:
            if not hasattr(self, "_id"):
                self._id = f"chat-{uuid.uuid4().hex[:12]}"

            return self._id

        def _stream(self, req: GenRequest, pieces: Iterator[str]) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

            def event(obj: object) -> None:
                self.wfile.write(f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode())
                self.wfile.flush()

            try:
                for piece in pieces:
                    event(self._body(req, piece, chunk=True, end=False))

                event(self._body(req, "", chunk=True))
            except ConnectionError:
                raise
            except Exception as e:
                print(f"[chat] failed: {e!r}", flush=True)
                event({"error": {"message": str(e)}})

            self.wfile.write(b"data: [DONE]\n\n")

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="Chat API for the model in training.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8766)
    ap.add_argument("--ckpt_dir", type=Path, default=Path("ckpt/coder_qwen35_4b/checkpoints"))
    ap.add_argument(
        "--device", choices=["cuda", "cpu"], default="cuda", help="cpu works but is very slow"
    )
    ap.add_argument(
        "--implementation",
        choices=["transformers", "custom"],
        default=None,
        help="custom: our own models/qwen35 (default: the one the checkpoint was trained with)",
    )
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--idle_minutes", type=float, default=10)
    a = ap.parse_args()

    if a.device == "cuda":
        from utils.gpu import limit_vram

        limit_vram()  # RUST_CODER_MAX_VRAM_GB: never take the training run's memory

    engine = Engine(a.ckpt_dir, a.device, a.threads, a.idle_minutes, a.implementation)
    print(f"[chat] http://{a.host}:{a.port}", flush=True)
    ThreadingHTTPServer((a.host, a.port), make_handler(engine)).serve_forever()


if __name__ == "__main__":
    main()

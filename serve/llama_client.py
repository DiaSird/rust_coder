"""Answers from a llama.cpp server (llama-server), several conversations at once.

The server batches the requests that arrive together (one slot per request), which is much
faster than transformers' generate with a 4-bit model. Start it as described in
serve/llamacpp.md, with --jinja so that the template of the model is used.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

Message = dict[str, str]
RETRIES = 6
WAIT = 60  # seconds


class LlamaServer:
    def __init__(self, url: str, max_tokens: int, parallel: int = 8) -> None:
        self.url, self.max_tokens, self.parallel = url.rstrip("/"), max_tokens, parallel

    def chat(self, messages: list[Message], temperature: float = 0.0) -> str:
        body = {
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": temperature,
            "top_p": 0.95,
            # The same closed, empty thinking block as in training (dataloaders/dataset.py).
            "chat_template_kwargs": {"enable_thinking": False},
        }
        request = urllib.request.Request(
            f"{self.url}/v1/chat/completions",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        for attempt in range(RETRIES):
            try:
                with urllib.request.urlopen(request, timeout=3600) as response:
                    answer = json.loads(response.read())

                return answer["choices"][0]["message"]["content"] or ""
            except urllib.error.HTTPError as error:
                if error.code == 400:  # e.g. the conversation does not fit the context
                    return ""
                if attempt == RETRIES - 1:
                    raise

                print(f"[llama] {error}; retrying in {WAIT}s", flush=True)
                time.sleep(WAIT)
            except (urllib.error.URLError, ConnectionError) as error:
                # The GPU driver sometimes fails ("CUDA error: unknown error") and the server
                # restarts (docker --restart on-failure), which takes about two minutes.
                if attempt == RETRIES - 1:
                    raise

                print(f"[llama] {error}; retrying in {WAIT}s", flush=True)
                time.sleep(WAIT)

        raise AssertionError("unreachable")

    def chat_all(self, conversations: list[list[Message]], temperature: float = 0.0) -> list[str]:
        with ThreadPoolExecutor(self.parallel) as pool:
            return list(pool.map(lambda messages: self.chat(messages, temperature), conversations))

    def __call__(self, prompts: list[str]) -> list[str]:
        """Greedy answers to single-message prompts (the interface of agent_eval.Generator)."""
        return self.chat_all([[{"role": "user", "content": prompt}] for prompt in prompts])

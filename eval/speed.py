"""Measure the speed of a running OpenAI-compatible server (our chat server, vLLM, llama.cpp).

    python eval/speed.py                                        # serve/chat.py
    python eval/speed.py --url http://127.0.0.1:8000/v1 --model my-model

Prints the median time to the first text and the median number of text pieces per second
after it. One piece is about one token. The first request only warms the server up.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request

PROMPT = "Write a Rust function that parses a semantic version string, with unit tests."


def measure(url: str, model: str, max_tokens: int) -> tuple[float, float]:
    """Seconds until the first text, and text pieces per second after it."""
    body = {
        "model": model,
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
    }
    request = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )

    start = time.perf_counter()
    times: list[float] = []
    with urllib.request.urlopen(request, timeout=600) as response:
        for line in response:
            data = line.decode().removeprefix("data: ").strip()
            if not data or data == "[DONE]":
                continue

            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"]["message"])

            choices = event.get("choices")
            if choices and choices[0]["delta"].get("content"):
                times.append(time.perf_counter())

    if len(times) < 2:
        raise RuntimeError("the server returned too little text to measure")

    return times[0] - start, (len(times) - 1) / (times[-1] - times[0])


def main() -> None:
    ap = argparse.ArgumentParser(description="Latency and speed of a running server.")
    ap.add_argument("--url", default="http://127.0.0.1:8766/v1")
    ap.add_argument("--model", default="latest")
    ap.add_argument("--max_tokens", type=int, default=128)
    ap.add_argument("--runs", type=int, default=3)
    a = ap.parse_args()

    measure(a.url, a.model, 8)  # warm-up
    results = [measure(a.url, a.model, a.max_tokens) for _ in range(a.runs)]
    first = statistics.median(r[0] for r in results)
    speed = statistics.median(r[1] for r in results)
    print(f"first text: {first:.2f} s, speed: {speed:.1f} pieces/s ({a.runs} runs)")


if __name__ == "__main__":
    main()

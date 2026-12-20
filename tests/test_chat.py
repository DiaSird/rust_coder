import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from typing import TYPE_CHECKING, cast

import pytest

from serve.chat import GenRequest, decode_pieces, make_handler

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


class FakeEngine:
    def info(self) -> dict[str, object]:
        return {"loaded": True, "step": 1, "busy": False}

    def stream(self, req: GenRequest):
        if req.prompt == "boom":
            raise RuntimeError("broken")

        yield from ("fn ", "main() {}")


@pytest.fixture
def url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(FakeEngine()))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


def post(url: str, body: object, ctype: str = "application/json") -> str:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": ctype})
    return urllib.request.urlopen(req, timeout=10).read().decode()


def test_chat_and_completion(url):
    msgs = [{"role": "user", "content": "hi"}]
    full = json.loads(post(url + "/v1/chat/completions", {"messages": msgs}))
    assert full["choices"][0]["message"] == {"role": "assistant", "content": "fn main() {}"}
    events = post(url + "/v1/chat/completions", {"messages": msgs, "stream": True}).split("\n\n")
    assert events[-2] == "data: [DONE]"
    deltas = [json.loads(e[6:])["choices"][0]["delta"].get("content", "") for e in events[:-2]]
    assert "".join(deltas) == "fn main() {}"
    text = json.loads(post(url + "/v1/completions", {"prompt": "fn"}))["choices"][0]["text"]
    assert text == "fn main() {}"


@pytest.mark.parametrize(
    ("body", "ctype", "code"),
    [
        ({"messages": []}, "application/json", 400),
        (
            {"messages": [{"role": "user", "content": "x"}], "max_tokens": 0},
            "application/json",
            400,
        ),
        ({"messages": [{"role": "user", "content": "x"}], "model": "gpt"}, "application/json", 400),
        ({"messages": [{"role": "user", "content": "x"}]}, "text/plain", 415),
    ],
)
def test_bad_requests(url, body, ctype, code):
    with pytest.raises(urllib.error.HTTPError) as e:
        post(url + "/v1/chat/completions", body, ctype)

    assert e.value.code == code


def test_engine_failure_is_reported(url):
    with pytest.raises(urllib.error.HTTPError) as e:
        post(url + "/v1/completions", {"prompt": "boom"})

    assert e.value.code == 500
    assert "broken" in post(url + "/v1/completions", {"prompt": "boom", "stream": True})


def test_page_and_texts_are_served(url):
    page = urllib.request.urlopen(url + "/", timeout=10).read().decode()
    assert 'src="i18n.js"' in page
    texts = json.loads(urllib.request.urlopen(url + "/locales", timeout=10).read())
    assert texts["ja"]["chat"]["send"] == "送信" and texts["en"]["chat"]["send"] == "Send"


def test_decode_pieces_never_splits_a_character():
    class ByteTokenizer:
        def decode(self, ids: list[int], skip_special_tokens: bool) -> str:
            return bytes(ids).decode("utf-8", errors="replace")

    tok = cast("PreTrainedTokenizerBase", ByteTokenizer())
    pieces = list(decode_pieces(tok, "fn 送信".encode()))
    assert pieces == ["f", "n", " ", "送", "信"]

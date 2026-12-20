"""
学習・評価の進捗ダッシュボード（標準ライブラリのみ）

  python eval/dashboard.py                # http://127.0.0.1:8765
  python eval/dashboard.py --port 9000 --host 0.0.0.0

読むもの（プロジェクト直下からの相対パス）:
  ckpt/**/progress.jsonl         train.py が書く学習ログ（loss / lr / step）
  runs/**/*.completions.jsonl    eval_multiple.py の生成結果
  runs/**/*.results.jsonl        eval_multiple.py の採点結果
  nvidia-smi / docker ps         GPU 使用状況、稼働中のサンドボックス数

画面は dashboard.html、文言は locales/<言語>.json（画面右上で切り替え）。
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import comb

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from utils.locales import read_asset  # noqa: E402


def read_jsonl(path):
    rows = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass  # 書き込み途中の最終行
    except OSError:
        pass

    return rows


def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0

    return 1.0 - comb(n - c, k) / comb(n, k)


def rel(p):
    return os.path.relpath(p, ROOT).replace("\\", "/")


# ---------------------------------------------------------------------------
def training_status():
    runs = []
    for path in glob.glob(os.path.join(ROOT, "ckpt", "**", "progress.jsonl"), recursive=True):
        rows = read_jsonl(path)
        if not rows:
            continue

        logs = [r for r in rows if r.get("event") == "log"]
        last = rows[-1]
        losses = [(r["step"], r["loss"]) for r in logs if "loss" in r]
        step, max_steps = last.get("step", 0), last.get("max_steps", 0)
        elapsed = last.get("elapsed", 0)
        # 最後の begin 以降の速度から残り時間を推定
        begins = [r for r in rows if r.get("event") == "begin"]
        b = begins[-1] if begins else rows[0]
        done_since = step - b.get("step", 0)
        rate = (
            done_since / max(last.get("time", 0) - b.get("time", 0), 1e-9) if done_since > 0 else 0
        )
        ended = last.get("event") == "end"
        age = time.time() - last.get("time", 0)
        runs.append(
            {
                "name": rel(os.path.dirname(path)),
                "mode": last.get("mode", "?"),
                "state": "done" if ended else ("running" if age < 600 else "stalled"),
                "step": step,
                "max_steps": max_steps,
                "progress": step / max_steps if max_steps else 0,
                "elapsed": elapsed,
                "eta": (max_steps - step) / rate if rate > 0 and not ended else None,
                "loss": losses[-1][1] if losses else None,
                "loss_first": losses[0][1] if losses else None,
                "lr": next(
                    (r["learning_rate"] for r in reversed(logs) if "learning_rate" in r), None
                ),
                "vram_gb": next((r["vram_gb"] for r in reversed(logs) if "vram_gb" in r), None),
                "losses": losses[-500:],
                "updated": last.get("time", 0),
            }
        )

    runs.sort(key=lambda r: r["updated"], reverse=True)
    return runs


def normalize_result(r):
    """agent_eval.py の行（ok / log）を eval_multiple.py の形（statuses / logs）にそろえる。"""
    if "statuses" in r:
        return r

    log = r.get("log", "")
    if r.get("ok"):
        status = "OK"
    elif "could not compile" in log or r.get("compiles") is False:
        status = "CompileError"
    else:
        status = "RuntimeError"

    return {**r, "statuses": [status], "logs": [log]}


def eval_status():
    out = []
    for cpath in glob.glob(os.path.join(ROOT, "runs", "**", "*.completions.jsonl"), recursive=True):
        comps = read_jsonl(cpath)
        rpath = cpath[: -len(".completions.jsonl")] + ".results.jsonl"
        results = [normalize_result(r) for r in read_jsonl(rpath)]
        counts = {}

        for r in results:
            for s in r.get("statuses", []):
                counts[s] = counts.get(s, 0) + 1

        n = min((len(r["statuses"]) for r in results), default=0)
        pk = {}
        for k in (1, 10):
            if results and k <= n:
                pk[f"pass@{k}"] = sum(
                    pass_at_k(len(r["statuses"]), r["statuses"].count("OK"), k) for r in results
                ) / len(results)

        meta = comps[0] if comps else {}
        solved = [r["name"] for r in results if "OK" in r.get("statuses", [])]
        failed = [
            {
                "name": r["name"],
                "status": r["statuses"][0],
                "log": (r.get("logs") or [""])[0][-400:],
            }
            for r in results
            if "OK" not in r.get("statuses", [])
        ]
        out.append(
            {
                "name": rel(cpath)[: -len(".completions.jsonl")],
                "model": meta.get("model", "?"),
                "temperature": meta.get("temperature"),
                "generated": len(comps),
                "scored": len(results),
                "counts": counts,
                "pass": pk,
                "solved": solved,
                "failed": failed[:50],
                "updated": max(os.path.getmtime(p) for p in (cpath, rpath) if os.path.exists(p)),
            }
        )

    out.sort(key=lambda r: r["updated"], reverse=True)
    return out


def _cmd(argv):
    try:
        r = subprocess.run(
            argv, capture_output=True, text=True, timeout=5, encoding="utf-8", errors="replace"
        )
        return r.stdout if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def system_status():
    gpu = None
    s = _cmd(
        [
            "nvidia-smi",
            "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    if s:
        name, util, used, total, temp = [x.strip() for x in s.splitlines()[0].split(",")]
        gpu = {
            "name": name,
            "util": float(util),
            "mem_used": float(used),
            "mem_total": float(total),
            "temp": float(temp),
        }

    d = _cmd(["docker", "ps", "--format", "{{.Names}}"])
    names = d.split() if d is not None else []
    return {
        "gpu": gpu,
        "docker": d is not None,
        "sandboxes": sum(n.startswith("rv-") for n in names),
        "train_containers": sum("train" in n for n in names),
        "time": time.time(),
    }


def status():
    return {"training": training_status(), "eval": eval_status(), "system": system_status()}


# ---------------------------------------------------------------------------
PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.html")


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/api/status"):
            body, ctype = (
                json.dumps(status(), ensure_ascii=False).encode("utf-8"),
                "application/json",
            )
        elif self.path in ("/", "/index.html"):
            with open(PAGE, "rb") as f:
                body, ctype = f.read(), "text/html; charset=utf-8"
        elif asset := read_asset(self.path):
            body, ctype = asset
        else:
            self.send_error(404)
            return

        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass


def main():
    global ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1", help="外部公開しない。LAN から見るなら 0.0.0.0")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument(
        "--root", default=ROOT, help="ckpt/ と runs/ がある場所（既定: プロジェクト直下）"
    )
    a = ap.parse_args()
    ROOT = os.path.abspath(a.root)
    print(f"ダッシュボード: http://{a.host}:{a.port}", flush=True)
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()

"""
Rust コードを隔離環境でコンパイル・実行するバックエンド（標準ライブラリのみ）

  DockerBackend : ネットワーク遮断した常駐コンテナに `docker exec` でジョブを流す（推奨）
  LocalBackend  : ホストの rustc を直接使う（隔離なし。既に隔離環境の中にいる場合だけ使う）

cargo は使わず rustc / clippy-driver を直接呼ぶ。
  - CARGO_HOME への書き込みやターゲットディレクトリのロック競合が無い
  - 1ジョブ = 1ディレクトリなので並列化が安全

環境変数:
  RV_BACKEND        docker | local          (既定: docker)
  RV_IMAGE          サンドボックスイメージ   (既定: rust-coder-sandbox)
  RV_WORKERS        並列コンテナ数           (既定: 4)
  RV_MEMORY         コンテナあたりメモリ上限 (既定: 2g)
  RV_CPUS           コンテナあたりCPU上限    (既定: 2)
"""

from __future__ import annotations

import atexit
import io
import os
import queue
import shutil
import subprocess
import tarfile
import tempfile
import threading
import uuid
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TypeVar

Item = TypeVar("Item")
Output = TypeVar("Output")

MAX_LOG = 4000
EDITION = "2021"
IMAGE = os.environ.get("RV_IMAGE", "rust-coder-sandbox")


@dataclass
class StepResult:
    ok: bool
    returncode: int
    output: str  # stdout + stderr（末尾 MAX_LOG 文字）
    timed_out: bool = False


def _tail(s: str) -> str:
    return s[-MAX_LOG:]


# ---------------------------------------------------------------------------
# コンパイル・実行手順（バックエンド共通）
# ---------------------------------------------------------------------------
def rustc_cmd(src: str, out: str, *extra: str) -> list[str]:
    return ["rustc", "--edition", EDITION, "-A", "warnings", *extra, src, "-o", out]


def check_cmd(src: str) -> list[str]:
    # --emit=metadata = cargo check 相当（コード生成をしないので速い）
    return [
        "rustc",
        "--edition",
        EDITION,
        "--crate-type",
        "lib",
        "--emit=metadata",
        "-A",
        "warnings",
        "--out-dir",
        ".",
        src,
    ]


def clippy_cmd(src: str) -> list[str]:
    # dead_code は「pub でない関数を書いただけ」で出るので除外
    return [
        "clippy-driver",
        "--edition",
        EDITION,
        "--crate-type",
        "lib",
        "--emit=metadata",
        "--out-dir",
        ".",
        "-D",
        "warnings",
        "-A",
        "dead_code",
        src,
    ]


# ---------------------------------------------------------------------------
# Docker バックエンド
# ---------------------------------------------------------------------------
class _Container:
    def __init__(self, image: str, memory: str, cpus: str, restart_every: int):
        self.image, self.memory, self.cpus = image, memory, cpus
        self.restart_every = restart_every
        self.name: str | None = None
        self.jobs = 0
        self.start()

    def start(self):
        self.name = f"rv-{uuid.uuid4().hex[:12]}"
        cmd = [
            "docker",
            "run",
            "-d",
            "--rm",
            "--init",
            "--name",
            self.name,
            "--network",
            "none",
            "--read-only",
            "--tmpfs",
            "/work:rw,exec,nosuid,size=512m,mode=1777",
            "--tmpfs",
            "/tmp:rw,exec,nosuid,size=256m,mode=1777",
            "--cap-drop",
            "ALL",
            "--security-opt",
            "no-new-privileges",
            "--pids-limit",
            "256",
            "--memory",
            self.memory,
            "--memory-swap",
            self.memory,
            "--cpus",
            self.cpus,
            self.image,
            "sleep",
            "infinity",
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")

        if r.returncode != 0:
            raise RuntimeError(
                f"サンドボックス起動失敗: {r.stderr.strip()}\n"
                f"イメージ未作成なら: docker build -t {self.image} -f docker/sandbox.Dockerfile docker"
            )

        self.jobs = 0

    def stop(self):
        if self.name:
            subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)
            self.name = None

    def exec(
        self,
        argv: list[str],
        *,
        user="runner",
        workdir="/work",
        stdin: bytes | None = None,
        timeout: int = 60,
    ) -> StepResult:
        # docker exec のクライアントを殺してもコンテナ内のプロセスは止まらない。
        # → コンテナ内の timeout -s KILL で確実に止める。外側の timeout は保険。
        inner = ["timeout", "-s", "KILL", str(timeout), *argv]
        cmd = ["docker", "exec", "-i", "-u", user, "-w", workdir, self.name, *inner]
        try:
            r = subprocess.run(cmd, input=stdin, capture_output=True, timeout=timeout + 30)
        except subprocess.TimeoutExpired:
            return StepResult(False, -1, "timeout", True)

        out = (r.stdout + r.stderr).decode("utf-8", errors="replace")
        timed_out = r.returncode in (124, 137)
        return StepResult(
            r.returncode == 0,
            r.returncode,
            _tail("timeout\n" + out if timed_out else out),
            timed_out,
        )

    def run_job(self, files: dict[str, str], steps, timeout: int) -> list[StepResult]:
        if self.jobs >= self.restart_every:  # 長時間の汚染を避けるため定期的に作り直す
            self.stop()
            self.start()

        self.jobs += 1
        job = f"/work/{uuid.uuid4().hex[:12]}"
        buf = io.BytesIO()

        with tarfile.open(fileobj=buf, mode="w") as tar:
            for name, text in files.items():
                data = text.encode("utf-8")
                info = tarfile.TarInfo(name)
                info.size, info.mode = len(data), 0o644
                tar.addfile(info, io.BytesIO(data))

        up = self.exec(
            ["sh", "-c", f"mkdir -p {job} && tar -x -C {job}"], stdin=buf.getvalue(), timeout=30
        )
        if not up.ok:
            if self._alive():
                raise RuntimeError(f"ファイル転送失敗: {up.output}")

            self.start()  # コンテナが落ちていたら作り直して1回だけ再試行
            up = self.exec(
                ["sh", "-c", f"mkdir -p {job} && tar -x -C {job}"], stdin=buf.getvalue(), timeout=30
            )
            if not up.ok:
                raise RuntimeError(f"ファイル転送失敗: {up.output}")

        results = []
        try:
            for step in steps(results):
                if step is None:
                    break

                results.append(self.exec(step, workdir=job, timeout=timeout))
        finally:
            # 残ったプロセス（fork したまま終わった等）を全部殺してから掃除
            self.exec(["sh", "-c", "kill -9 -1 2>/dev/null; true"], timeout=10)
            self.exec(["rm", "-rf", job], timeout=30)

        return results

    def _alive(self) -> bool:
        if self.name is None:
            return False

        r = subprocess.run(
            ["docker", "inspect", "-f", "{{.State.Running}}", self.name],
            capture_output=True,
            text=True,
        )
        return r.stdout.strip() == "true"


class DockerBackend:
    exe_suffix = ""

    def __init__(
        self,
        workers: int | None = None,
        image: str = IMAGE,
        memory: str | None = None,
        cpus: str | None = None,
        restart_every: int = 200,
    ):
        self.workers = workers or int(os.environ.get("RV_WORKERS", "4"))
        memory = memory or os.environ.get("RV_MEMORY", "2g")
        cpus = cpus or os.environ.get("RV_CPUS", "2")
        self.pool: queue.Queue[_Container] = queue.Queue()
        self._all = []

        for _ in range(self.workers):
            c = _Container(image, memory, cpus, restart_every)
            self._all.append(c)
            self.pool.put(c)

        atexit.register(self.close)

    def run_job(self, files, steps, timeout=60):
        c = self.pool.get()
        try:
            return c.run_job(files, steps, timeout)
        finally:
            self.pool.put(c)

    def close(self):
        for c in self._all:
            c.stop()

        self._all = []


# ---------------------------------------------------------------------------
# ローカルバックエンド（隔離なし）
# ---------------------------------------------------------------------------
class LocalBackend:
    exe_suffix = ".exe" if os.name == "nt" else ""

    def __init__(self, workers: int | None = None):
        self.workers = workers or int(os.environ.get("RV_WORKERS", "4"))

    def run_job(self, files, steps, timeout=60):
        d = tempfile.mkdtemp(prefix="rv-")
        try:
            for name, text in files.items():
                with open(os.path.join(d, name), "w", encoding="utf-8", newline="\n") as f:
                    f.write(text)

            results = []
            for step in steps(results):
                if step is None:
                    break

                argv = list(step)
                if argv[0].startswith("./"):
                    argv[0] = os.path.join(d, argv[0][2:])

                try:
                    r = subprocess.run(argv, cwd=d, capture_output=True, timeout=timeout)
                    out = (r.stdout + r.stderr).decode("utf-8", errors="replace")
                    results.append(StepResult(r.returncode == 0, r.returncode, _tail(out)))
                except subprocess.TimeoutExpired:
                    results.append(StepResult(False, -1, "timeout", True))

            return results
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def close(self):
        pass


# ---------------------------------------------------------------------------
_backend = None
_lock = threading.Lock()


def get_backend():
    """プロセス内で共有するバックエンド（初回呼び出し時にコンテナを起動）"""
    global _backend
    with _lock:
        if _backend is None:
            kind = os.environ.get("RV_BACKEND", "docker")
            _backend = LocalBackend() if kind == "local" else DockerBackend()

        return _backend


def parallel_map(
    fn: Callable[[Item], Output], items: Iterable[Item], workers: int | None = None
) -> list[Output]:
    """fn(item) を並列実行して順番通りに返す（スレッドはサブプロセス待ちだけなので GIL は問題にならない）"""
    workers = workers or get_backend().workers
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))

"""
Rust verifier: compile and test code in the isolated sandbox and return a reward
Uses:
  1) Evaluation         : python rust_verifier.py eval   --model M --problems p.jsonl
  2) Rejection sampling : python rust_verifier.py sample --model M --problems p.jsonl -k 8 --out good.jsonl
  3) GRPO reward        : from rust_verifier import trl_reward  (for the TRL GRPOTrainer)

Each line of problems.jsonl: {"prompt": "...task...", "tests": "#[cfg(test)] mod tests { ... }"}

Rewards:
  0.0  no code found / does not compile
  0.2  cargo check passes
  0.3  + no clippy warnings
  1.0  all tests pass

Everything runs through sandbox.py, by default in a Docker container without network.
First build it: docker build -t rust-coder-sandbox -f docker/sandbox.Dockerfile docker
RV_BACKEND=local runs on the host instead (no isolation; only inside an already isolated system).
"""

import argparse
import json
import re

from hf_types import as_generating
from sandbox import check_cmd, clippy_cmd, get_backend, parallel_map, rustc_cmd

CODE_RE = re.compile(r"```(?:rust|rs)?[ \t]*\n(.*?)```", re.S)


def extract_code(text: str) -> str | None:
    blocks = CODE_RE.findall(text)
    if blocks:
        return max(blocks, key=len)

    return text if "fn " in text else None


def verify(code: str | None, tests: str = "", timeout: int = 60):
    """Return (reward, compiler output). The output helps to fix the code or to study failures.

    Runs in the sandbox (default: Docker without network). Uses rustc directly, not cargo.
    """
    if not code:
        return 0.0, "no code"

    be = get_backend()
    exe = "t" + be.exe_suffix
    st = {"reward": 0.0}

    def steps(res):
        yield clippy_cmd("lib.rs")  # clippy passing implies that check passes
        if res[-1].ok:
            st["reward"] = 0.3
        else:
            yield check_cmd("lib.rs")
            if not res[-1].ok:
                return

            st["reward"] = 0.2

        if tests:
            yield rustc_cmd("lib.rs", exe, "--test")
            if not res[-1].ok:
                return

            yield ["./" + exe, "-q", "--test-threads=1"]
            if res[-1].ok:
                st["reward"] = 1.0

    res = be.run_job({"lib.rs": code + "\n\n" + (tests or "")}, steps, timeout)
    if st["reward"] == 1.0:
        return 1.0, ""

    # The output of the last failed step is the reason (only clippy failed: its remarks)
    fails = [r for r in res if not r.ok]
    return st["reward"], (fails[-1].output if fails else "")


def verify_program(program: str, timeout: int = 30):
    """MultiPL-E form: compile and run a complete program with main.
    Returns (status, output)  status = OK | CompileError | RuntimeError | Timeout"""
    be = get_backend()
    exe = "prog" + be.exe_suffix

    def steps(res):
        yield rustc_cmd("main.rs", exe)
        if res[-1].ok:
            yield ["./" + exe]

    res = be.run_job({"main.rs": program}, steps, timeout)
    if not res[0].ok:
        return ("Timeout" if res[0].timed_out else "CompileError"), res[0].output

    r = res[1]
    if r.ok:
        return "OK", r.output

    return ("Timeout" if r.timed_out else "RuntimeError"), r.output


def trl_reward(prompts, completions, tests, **kwargs):
    """For the TRL GRPOTrainer. The dataset needs a tests column."""

    def one(ct):
        c, t = ct
        text = c if isinstance(c, str) else c[-1]["content"]
        return verify(extract_code(text), t)[0]

    return parallel_map(one, list(zip(completions, tests)))


def generate(model, tok, prompt, k, max_new_tokens=1024, temperature=0.8):
    import torch

    msgs = [{"role": "user", "content": prompt}]
    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(
        model.device
    )
    with torch.no_grad():
        out = model.generate(
            ids,
            do_sample=k > 1,
            temperature=temperature,
            top_p=0.95,
            num_return_sequences=k,
            max_new_tokens=max_new_tokens,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
        )

    return [tok.decode(o[ids.shape[1] :], skip_special_tokens=True) for o in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["eval", "sample"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--problems", required=True)
    ap.add_argument("-k", type=int, default=8)
    ap.add_argument("--out", default="accepted.jsonl")
    a = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model)
    loaded = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda")
    loaded.eval()
    model = as_generating(loaded)
    probs = [json.loads(l) for l in open(a.problems, encoding="utf-8") if l.strip()]

    k = 1 if a.cmd == "eval" else a.k
    solved, fout = 0, open(a.out, "w", encoding="utf-8") if a.cmd == "sample" else None
    for i, p in enumerate(probs):
        cands = generate(model, tok, p["prompt"], k, temperature=0.2 if k == 1 else 0.8)
        rewards = parallel_map(lambda c: verify(extract_code(c), p.get("tests", ""))[0], cands)
        best = next((c for c, r in zip(cands, rewards) if r == 1.0), None)
        solved += best is not None

        if fout and best:  # only passing answers become the next SFT data (expert iteration)
            fout.write(
                json.dumps({"instruction": p["prompt"], "response": best}, ensure_ascii=False)
                + "\n"
            )

        print(f"[{i+1}/{len(probs)}] solved={solved}", flush=True)

    print(f"{a.cmd}: pass@{k} = {solved/len(probs):.3f}")


if __name__ == "__main__":
    main()

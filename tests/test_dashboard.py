import json

from eval import dashboard


def test_eval_status_reads_both_result_formats(tmp_path, monkeypatch):
    rows = {
        "multiple": {"name": "a", "statuses": ["OK"], "logs": [""]},
        "agent": {"name": "b", "ok": False, "compiles": False, "log": "error[E0425]"},
    }
    (tmp_path / "runs").mkdir()
    for name, row in rows.items():
        for kind in ("completions", "results"):
            path = tmp_path / "runs" / f"{name}.{kind}.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    monkeypatch.setattr(dashboard, "ROOT", str(tmp_path))
    counts = {e["name"]: e["counts"] for e in dashboard.eval_status()}
    assert counts == {"runs/multiple": {"OK": 1}, "runs/agent": {"CompileError": 1}}

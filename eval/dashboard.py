"""
学習・評価の進捗ダッシュボード（標準ライブラリのみ）

  python eval/dashboard.py                # http://127.0.0.1:8765
  python eval/dashboard.py --port 9000 --host 0.0.0.0

読むもの（プロジェクト直下からの相対パス）:
  ckpt/**/progress.jsonl         train_lora.py が書く学習ログ（loss / lr / step）
  runs/**/*.completions.jsonl    eval_multiple.py の生成結果
  runs/**/*.results.jsonl        eval_multiple.py の採点結果
  nvidia-smi / docker ps         GPU 使用状況、稼働中のサンドボックス数
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import comb

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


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
                "state": (
                    "完了" if ended else ("学習中" if age < 600 else "停止?（10分以上更新なし）")
                ),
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
PAGE = r"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>rust_coder 進捗</title>
<style>
:root{--bg:#f6f7f9;--card:#fff;--fg:#1c2330;--mut:#6b7480;--line:#e3e6ea;--acc:#c2410c;--ok:#15803d;--ng:#b91c1c;--warn:#a16207}
@media (prefers-color-scheme:dark){:root{--bg:#14171c;--card:#1d2128;--fg:#e6e8eb;--mut:#9aa3ad;--line:#2c323b;--acc:#fb923c;--ok:#4ade80;--ng:#f87171;--warn:#facc15}}
*{box-sizing:border-box}body{margin:0;font:14px/1.5 system-ui,"Segoe UI","Hiragino Sans","Yu Gothic UI",sans-serif;background:var(--bg);color:var(--fg)}
header{padding:16px 24px;display:flex;align-items:baseline;gap:16px;border-bottom:1px solid var(--line)}
h1{font-size:18px;margin:0}h2{font-size:15px;margin:24px 0 8px}.mut{color:var(--mut)}
main{padding:8px 24px 40px;max-width:1200px;margin:auto}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(340px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
.kpis{display:flex;gap:20px;flex-wrap:wrap}.kpi b{display:block;font-size:22px;font-variant-numeric:tabular-nums}.kpi span{color:var(--mut);font-size:12px}
.bar{height:8px;background:var(--line);border-radius:4px;overflow:hidden;margin:8px 0}.bar>i{display:block;height:100%;background:var(--acc)}
.tag{display:inline-block;padding:1px 8px;border-radius:99px;font-size:12px;border:1px solid var(--line)}
.ok{color:var(--ok)}.ng{color:var(--ng)}.warn{color:var(--warn)}
table{border-collapse:collapse;width:100%}td,th{text-align:left;padding:4px 6px;border-bottom:1px solid var(--line);font-variant-numeric:tabular-nums}th{color:var(--mut);font-weight:500;font-size:12px}
svg{width:100%;height:160px;display:block}
details summary{cursor:pointer;color:var(--mut)}pre{white-space:pre-wrap;font-size:12px;background:var(--bg);padding:6px;border-radius:6px;max-height:160px;overflow:auto}
.stack{display:flex;height:10px;border-radius:5px;overflow:hidden;margin:6px 0}.stack i{display:block;height:100%}
.empty{color:var(--mut);padding:12px 0}
</style></head><body>
<header><h1>rust_coder 進捗</h1><span class="mut" id="upd"></span></header>
<main>
<h2>システム</h2><div class="card kpis" id="sys"></div>
<h2>学習</h2><div class="grid" id="train"></div>
<h2>評価</h2><div id="eval"></div>
</main>
<script>
const $=s=>document.querySelector(s);
const esc=s=>String(s??"").replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const pct=x=>(x*100).toFixed(1)+"%";
const dur=s=>{if(s==null)return"–";s=Math.round(s);const h=Math.floor(s/3600),m=Math.floor(s%3600/60);return h?`${h}時間${m}分`:`${m}分${s%60}秒`};
const ago=t=>dur(Date.now()/1000-t)+"前";
const MODE={cpt:"① 継続事前学習",sft:"② SFT",grpo:"③ GRPO"};
const COL={OK:"var(--ok)",CompileError:"var(--ng)",RuntimeError:"var(--warn)",Timeout:"var(--mut)"};
const JA={OK:"合格",CompileError:"コンパイル失敗",RuntimeError:"テスト失敗",Timeout:"タイムアウト"};
function chart(pts){
  if(pts.length<2)return'<div class="empty">loss の記録待ち</div>';
  const W=600,H=160,P=28,xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1]);
  const x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys)||1;
  const X=x=>P+(x-x0)/((x1-x0)||1)*(W-P-8),Y=y=>8+(1-(y-y0)/((y1-y0)||1))*(H-P-8);
  const d=pts.map((p,i)=>(i?"L":"M")+X(p[0]).toFixed(1)+" "+Y(p[1]).toFixed(1)).join("");
  return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="loss の推移">
  <line x1="${P}" y1="${H-P}" x2="${W}" y2="${H-P}" stroke="var(--line)"/>
  <text x="2" y="14" font-size="11" fill="var(--mut)">${y1.toFixed(3)}</text>
  <text x="2" y="${H-P}" font-size="11" fill="var(--mut)">${y0.toFixed(3)}</text>
  <text x="${P}" y="${H-8}" font-size="11" fill="var(--mut)">step ${x0}</text>
  <text x="${W-4}" y="${H-8}" font-size="11" fill="var(--mut)" text-anchor="end">step ${x1}</text>
  <path d="${d}" fill="none" stroke="var(--acc)" stroke-width="2" vector-effect="non-scaling-stroke"/></svg>`;
}
function render(s){
  $("#upd").textContent="最終更新 "+new Date(s.system.time*1000).toLocaleTimeString()+"（10秒ごとに自動更新）";
  const g=s.system.gpu;
  $("#sys").innerHTML=(g?`<div class="kpi"><b>${g.util}%</b><span>GPU 使用率（${esc(g.name)}）</span></div>
   <div class="kpi"><b>${(g.mem_used/1024).toFixed(1)} / ${(g.mem_total/1024).toFixed(1)} GB</b><span>VRAM</span></div>
   <div class="kpi"><b>${g.temp}℃</b><span>GPU 温度</span></div>`:`<div class="kpi"><b>–</b><span>GPU 情報なし（nvidia-smi 不可）</span></div>`)+
   `<div class="kpi"><b class="${s.system.docker?"ok":"ng"}">${s.system.docker?"起動中":"停止"}</b><span>Docker</span></div>
   <div class="kpi"><b>${s.system.sandboxes}</b><span>稼働中サンドボックス</span></div>`;
  $("#train").innerHTML=s.training.length?s.training.map(r=>{
    const st=r.state==="完了"?"ok":r.state==="学習中"?"":"warn";
    const drop=r.loss!=null&&r.loss_first?` <span class="mut">（開始時 ${r.loss_first.toFixed(3)}）</span>`:"";
    return `<div class="card"><div><b>${esc(MODE[r.mode]||r.mode)}</b> <span class="tag ${st}">${esc(r.state)}</span>
     <div class="mut">${esc(r.name)}</div></div>
     <div class="bar"><i style="width:${pct(r.progress)}"></i></div>
     <div class="mut">step ${r.step} / ${r.max_steps}（${pct(r.progress)}）・経過 ${dur(r.elapsed)}・残り ${r.eta!=null?"約"+dur(r.eta):"–"}</div>
     <div class="kpis" style="margin-top:8px">
      <div class="kpi"><b>${r.loss!=null?r.loss.toFixed(3):"–"}</b><span>loss${drop}</span></div>
      <div class="kpi"><b>${r.lr!=null?r.lr.toExponential(1):"–"}</b><span>学習率</span></div>
      <div class="kpi"><b>${r.vram_gb!=null?r.vram_gb.toFixed(2)+" GB":"–"}</b><span>VRAM ピーク</span></div></div>
     ${chart(r.losses)}<div class="mut">更新 ${ago(r.updated)}</div></div>`}).join("")
    :'<div class="empty">学習ログなし（train_lora.py を実行すると ckpt/&lt;名前&gt;/progress.jsonl に記録される）</div>';
  if(!s.eval.length){$("#eval").innerHTML='<div class="empty">評価結果なし（eval_multiple.py の出力 runs/**/*.completions.jsonl を表示）</div>';return}
  const rows=s.eval.map(e=>{
    const tot=Object.values(e.counts).reduce((a,b)=>a+b,0)||1;
    const stack=Object.entries(e.counts).map(([k,v])=>`<i title="${JA[k]||k} ${v}" style="width:${v/tot*100}%;background:${COL[k]||"var(--mut)"}"></i>`).join("");
    const p1=e.pass["pass@1"];
    return `<tr><td><b>${esc(e.name)}</b><div class="mut">${esc(e.model)}・T=${e.temperature??"–"}</div></td>
     <td><b style="font-size:18px">${p1!=null?pct(p1):"–"}</b>${e.pass["pass@10"]!=null?`<div class="mut">pass@10 ${pct(e.pass["pass@10"])}</div>`:""}</td>
     <td>${e.scored} / ${e.generated} 問<div class="bar"><i style="width:${pct(e.scored/(e.generated||1))}"></i></div></td>
     <td style="min-width:220px"><div class="stack">${stack}</div><div class="mut">${Object.entries(e.counts).map(([k,v])=>`${JA[k]||k} ${v}`).join("・")}</div></td>
     <td class="mut">${ago(e.updated)}</td></tr>
     <tr><td colspan="5"><details><summary>不合格 ${e.failed.length} 問の詳細</summary>${e.failed.map(f=>`<div><b>${esc(f.name)}</b> <span class="tag">${JA[f.status]||f.status}</span><pre>${esc(f.log)}</pre></div>`).join("")}</details></td></tr>`}).join("");
  $("#eval").innerHTML=`<div class="card"><table><tr><th>評価</th><th>pass@1</th><th>採点進捗</th><th>結果内訳</th><th>更新</th></tr>${rows}</table></div>`;
}
async function tick(){try{render(await (await fetch("api/status")).json())}catch(e){$("#upd").textContent="サーバーに接続できない: "+e}}
tick();setInterval(tick,10000);
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/api/status"):
            body, ctype = (
                json.dumps(status(), ensure_ascii=False).encode("utf-8"),
                "application/json",
            )
        elif self.path in ("/", "/index.html"):
            body, ctype = PAGE.encode("utf-8"), "text/html; charset=utf-8"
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

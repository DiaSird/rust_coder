# スクリプトの使い方

## 準備

環境はすべて Docker で用意します（Docker Desktop + WSL2、GPU パススルーが使えること）。

```bash
# 1) 検証用サンドボックス（ネットワーク遮断で生成コードを動かす Rust 環境）
docker compose build sandbox

# 2) 学習・生成用の GPU 環境（PyTorch / transformers / peft / trl / bitsandbytes）
docker compose build train
#   Qwen3.5 系を速くする kernels（flash-linear-attention / causal-conv1d）も入れる場合:
#   compose.yaml の WITH_FLA を "1" にしてからビルド（causal-conv1d のコンパイルで時間がかかる）

# 3) 学習用コンテナに入る（以降のコマンドはこの中で実行）
docker compose run --rm train bash
```

### 検証の仕組み

- 生成コードのコンパイル・実行は `eval/sandbox.py` が起動する専用コンテナ（`rust-coder-sandbox`）の中だけで行います。
  - `--network none` / 読み取り専用ルート / `--cap-drop ALL` / `no-new-privileges` / PID・メモリ・CPU 上限
  - 非 root ユーザーで実行し、コンテナ内の `timeout -s KILL` で無限ループを止める
  - ジョブごとに残ったプロセスを全部 kill し、作業ディレクトリを削除。200 ジョブごとにコンテナを作り直す
- 学習用コンテナは Docker ソケット経由でサンドボックスを起動するだけで、生成コードを自分では実行しません。
- cargo は使わず `rustc` / `clippy-driver` を直接呼びます（依存クレートは使えません）。
- 環境変数：`RV_WORKERS`（並列コンテナ数、既定 4）、`RV_MEMORY`（既定 2g）、`RV_CPUS`（既定 2）。
  `RV_BACKEND=local` にするとホストの rustc で直接実行します（隔離なし）。

### 動作確認（テスト）

```bash
pytest tests            # 学習パイプライン（小さなモデルで fit → export）、 報酬計算・MultiPL-E 採点・隔離（ネット遮断、書込禁止、非root、残留プロセス掃除）
```

ホスト（Windows）でも、pytest があれば `uvx pytest tests` で同じテストを実行できます（Docker を使う）。

## 1. 土台モデルの評価

### 1-1. MultiPL-E（HumanEval / MBPP の Rust 版）

設計書の「評価」の標準ベンチマークです。生成（GPU）と採点（サンドボックス）を分けて実行します。

```bash
# まず 5 問だけで動作確認
python eval/eval_multiple.py run --model Qwen/Qwen3.5-0.8B-Base --dataset humaneval \
    --limit 5 --out runs/qwen35-0.8b/humaneval.completions.jsonl

# 本番（greedy で pass@1）
python eval/eval_multiple.py run --model Qwen/Qwen3.5-0.8B-Base --dataset humaneval \
    --out runs/qwen35-0.8b/humaneval.completions.jsonl

# 論文と同じ条件（n=20, temperature=0.2 で pass@1 / pass@10）
python eval/eval_multiple.py run --model Qwen/Qwen3.5-0.8B-Base --dataset humaneval \
    --n 20 --temperature 0.2 --out runs/qwen35-0.8b/humaneval-t02.completions.jsonl
```

- `generate` / `score` を別々に実行することもできます（`score` は標準ライブラリ + Docker だけで動くので、ホストでも実行可）。
- 出力：`*.completions.jsonl`（生成結果）と `*.results.jsonl`（1 本ごとの `OK` / `CompileError` / `RuntimeError` / `Timeout`）。
  どちらも途中から再開できます。
- 補完形式（プロンプトの続きを書かせる）なので、Base モデルの比較に向いています。
- `--dataset mbpp` で MBPP 版。候補モデル（Qwen3.5-0.8B-Base / Maincoder-1B / Qwen2.5-Coder-0.5B）ごとに実行して比べてください。

### 1-2. 自作課題セット（指示形式）

課題ファイル `problems.jsonl` の1行の形式：

```json
{"prompt": "2つの整数の最大公約数を返す関数 gcd(a: u64, b: u64) -> u64 を書いて", "tests": "#[cfg(test)] mod tests { use super::*; #[test] fn t() { assert_eq!(gcd(12, 18), 6); } }"}
```

実行：

```bash
python eval/rust_verifier.py eval --model Qwen/Qwen3.5-0.8B-Base --problems problems.jsonl
```

最後に `pass@1` が表示されます。候補モデルごとに実行して比べてください。

## 2. 継続事前学習（CPT）

学習は `train.py`（PyTorch Lightning の LightningCLI）で行います。設定は `configs/*.yaml` にまとめてあり、
コマンドラインの `--<セクション>.<項目>` で上書きできます。

```bash
# まず動作確認（20 ステップ、データも 2000 件だけ）
python train.py fit -c configs/cpt_qwen35_0.8b.yaml --trainer.max_steps 20 --data.max_examples 2000

# 本番
python train.py fit -c configs/cpt_qwen35_0.8b.yaml

# データの取得とトークン化だけ先に済ませる（結果はキャッシュされる）
python train.py cache -c configs/cpt_qwen35_0.8b.yaml

# 中断から再開（Ctrl+C で interrupted.ckpt が保存される）
python train.py fit -c configs/cpt_qwen35_0.8b.yaml --ckpt_path ckpt/cpt_qwen35_0.8b/<...>/checkpoints/last.ckpt
```

- `data/rust_corpus.jsonl` は 1 行 1 ファイルで、`content` にソースコードを入れます。
  Hugging Face のデータセット名（例: `ammarnasr/the-stack-rust-clean`）を `--data.train_files` に渡すこともできます。
- **評価用リポジトリ（`evalrepos.json`）のコードは学習データに入れないでください。**
- チェックポイントには LoRA の重みだけを保存します（数百 MB）。進捗は `ckpt/<名前>/progress.jsonl` に書かれ、ダッシュボードに表示されます。
- 学習が終わったら LoRA を統合して Hugging Face 形式で保存します。評価と次の段階で使います。

```bash
python train.py export \
    --ckpt ckpt/cpt_qwen35_0.8b/<...>/checkpoints/last.ckpt --out outputs/export/cpt
python eval/eval_multiple.py run --model outputs/export/cpt --dataset humaneval \
    --out runs/cpt/humaneval.completions.jsonl
```

## 3. SFT

```bash
python train.py fit -c configs/sft_qwen35_0.8b.yaml          # model_name: outputs/export/cpt
python train.py export --ckpt <last.ckpt> --out outputs/export/sft
```

## 4. 棄却サンプリング（合格解を集める）

```bash
python eval/rust_verifier.py sample --model outputs/export/sft \
    --problems problems_train.jsonl -k 8 --out accepted.jsonl
```

`accepted.jsonl` はそのまま SFT のデータとして使えます（`--data.train_files` に加えて手順 3 を再実行）。

## 5. GRPO（強化学習）

`rust_verifier.py` の `trl_reward` を TRL の `GRPOTrainer` に報酬関数として渡します。データセットには `prompt` と `tests` の列を用意してください。

```python
from trl import GRPOConfig, GRPOTrainer
from rust_verifier import trl_reward

trainer = GRPOTrainer(
    model="outputs/export/sft",
    reward_funcs=trl_reward,
    args=GRPOConfig(output_dir="ckpt/grpo", learning_rate=5e-6,
                    num_generations=4, bf16=True),
    train_dataset=dataset,
    peft_config=lora_config,
)
trainer.train()
```

## よくある問題

| 症状 | 対処 |
|---|---|
| VRAM不足（OOM）・学習が極端に遅い | `--data.seq_len 2048` や `--model.lora_r 32` に下げる（Windows では VRAM があふれると OOM にならず遅くなる） |
| Qwen3.5 が読み込めない | モデルカードの手順に従い、テキスト部分だけを読み込む |
| 検証が遅い | `RV_WORKERS` で並列コンテナ数を増やす（CPU コア数 ÷ `RV_CPUS` 程度まで） |
| `サンドボックス起動失敗` | `docker compose build sandbox` でイメージを作る。Docker Desktop が起動しているか確認 |

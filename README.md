# rust_coder

RTX 3060（6GB）で作る、Rust専用の小型コーディングAIプロジェクトです。

## フォルダ構成

```
rust_coder/
├── train.py               学習のエントリポイント（LightningCLI: fit / cache / export）
├── configs/               学習設定（CPT / SFT の YAML）
├── models/                LightningModule（LoRA で小型 LLM を学習）
├── dataloaders/           LightningDataModule（CPT: パッキング + FIM / SFT: 指示形式）
├── utils/                 コールバック（中断保存、GPU メモリ警告、進捗ログ）
├── eval/                  評価・検証まわり
│   ├── sandbox.py         隔離実行バックエンド（Docker / ローカル）
│   ├── rust_verifier.py   検証・評価・棄却サンプリング・GRPO 報酬
│   ├── eval_multiple.py   MultiPL-E（HumanEval / MBPP の Rust 版）評価
│   ├── repo_eval.py       実リポジトリ（evalrepos.json）を使った評価
│   ├── dashboard.py       学習・評価の進捗ダッシュボード（Web）
│   └── train_lora.py      旧 LoRA 学習スクリプト（train.py に置き換え）
├── tests/                 テスト
├── docker/                train.Dockerfile（GPU 学習）/ sandbox.Dockerfile（検証）
├── compose.yaml           Docker 環境
├── requirements.txt       学習用 Python パッケージ
├── evalrepos.example.json 評価用リポジトリ設定の雛形（実物の evalrepos.json は git 管理外）
├── .env.example           秘匿情報（HF_TOKEN）の雛形（実物の .env は git 管理外）
└── docs/                  design.md（設計書）/ usage.md（使い方）
```

秘匿情報（`.env`、トークン、鍵）と生成物（`ckpt/`、`outputs/`、`data/`、`runs/`）は `.gitignore` で git 管理から外しています。

## 進め方の概要

1. `docs/design.md` を読む
2. 環境を用意する（`docs/usage.md` の「準備」）
3. 土台モデルを `eval/eval_multiple.py` と `eval/rust_verifier.py eval` で比較する
4. `train.py` で継続事前学習（`configs/cpt_*.yaml`）→ SFT（`configs/sft_*.yaml`）
5. `eval/rust_verifier.py sample` で合格解を集めて再学習、最後に GRPO

## 進捗の確認

```bash
python eval/dashboard.py      # → http://127.0.0.1:8765 をブラウザで開く
```

学習（step・loss・残り時間・VRAM）、評価（pass@1・合否内訳・不合格の詳細）、GPU と Docker の状態を 10 秒ごとに更新して表示します。
ホストの Python（標準ライブラリのみ）で動くので、学習コンテナの外で起動したままにできます。

## 注意

- 本番の学習前に `--trainer.max_steps 20` で動作と VRAM 使用量を確認してください。
- 生成コードの検証は `eval/sandbox.py` がネットワーク遮断した Docker コンテナ内で行います（`RV_BACKEND=local` は隔離なし）。

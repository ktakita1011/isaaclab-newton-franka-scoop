# isaaclab-newton-franka-scoop

Isaac Lab 3.0 の Newton バックエンド（Implicit MPM と剛体の two-way coupling）を使って、Franka に砂をすくわせるサンプルです。

公式タスク `IsaacContrib-Franka-Pour`（カップの砂を桶に注ぐ）を**継承**し、公式のファイルは 1 行も変えずに「桶の砂をカップですくって持ち上げる」タスクに作り替えています。腕は学習させず、時刻ごとの手先の目標位置（台本）を差分 IK で追わせて動かします。

## 動作環境

- Linux と NVIDIA の RTX 級 GPU
- [Isaac Lab](https://github.com/isaac-sim/IsaacLab) **v3.0.0**（`uv` で構築したもの）

## セットアップ

公式の IsaacLab と、このリポジトリを並べて clone します。

```bash
mkdir -p ~/work && cd ~/work
git clone https://github.com/isaac-sim/IsaacLab.git --branch v3.0.0
git clone https://github.com/ktakita1011/isaaclab-newton-franka-scoop.git
```

```bash
cd ~/work/IsaacLab
uv run isaaclab --help
```

初回は依存パッケージの取得に数分かかります。

## 実行

IsaacLab のフォルダで実行します。

```bash
cd ~/work/IsaacLab
uv run python ~/work/isaaclab-newton-franka-scoop/scoop_agent_smooth.py --num_envs 1 --viz newton_gl
```

- 完成版（`scoop_agent_smooth.py`）の結果は、桶の砂 11,025 粒のうち約 180 粒をすくって持ち上げます
- newton_gl で砂が見えないときは、左のパネルの「Visualization」→「Show Particles」をオンにしてください
- 画面を出さずに数字だけ見るときは `--viz none --max_steps 700` を付けます
- 最初の版は `scoop_agent.py` です。こちらは手首が震えることがあります

台本の数字を変えたら、カップが桶や机を突き抜けないかを先に確かめます。Isaac Lab は要りません。

```bash
python3 check_script.py
```

## ファイル

| パス | 中身 |
|---|---|
| `scoop/scoop_env.py` | Pour 環境を継承した「すくう」環境。砂を桶に入れ直す、カップを手に固定する、粒を数える など |
| `scoop/scoop_env_cfg.py` | 設定。差分 IK の行動、砂の量、終了条件 など |
| `scoop/smooth.py` | 完成版の環境（`Scoop-Franka-Smooth-v0`）。手首に余裕のある場面から始め、桶を横に 1.5 倍に広げる |
| `scoop_agent.py` | 台本どおりに腕を動かし、カップに入った粒を数えるスクリプト |
| `scoop_agent_smooth.py` | 完成版のスクリプト（`scoop_agent.py` の部品を借りて台本とタスクを差し替える） |
| `check_script.py` | 台本でカップが桶や机を突き抜けないかを、形だけで確かめる |
| `docs/scoop_explained.html` | 仕組みの図解（ブラウザで開く） |
| `docs/manual.html` | 環境構築からの手順書（ブラウザで開く） |

## ライセンス

BSD-3-Clause（[LICENSE](LICENSE)）。`scoop_agent.py` は Isaac Lab の `simple_agents.py` をもとにしており、Isaac Lab（BSD-3-Clause）の著作権表示をファイルの先頭に残しています。

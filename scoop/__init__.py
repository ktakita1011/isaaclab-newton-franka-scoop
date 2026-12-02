"""「すくう」タスクを Isaac Lab に登録する。

ここで名前（Scoop-Franka-v0）を登録しておくと、
gym.make("Scoop-Franka-v0") で環境を作れるようになる。
"""

import gymnasium as gym

gym.register(
    id="Scoop-Franka-v0",
    # 環境の本体（動き方）
    entry_point="scoop.scoop_env:ScoopEnv",
    disable_env_checker=True,
    kwargs={
        # 環境の設定（何をどこに置くか）
        "env_cfg_entry_point": "scoop.scoop_env_cfg:ScoopEnvCfg",
    },
)

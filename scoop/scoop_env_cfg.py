"""「すくう」タスクの設定。

公式の Pour（注ぐ）タスクの設定を「継承」して、ちがう所だけ書きかえる。
公式のファイルは1行も変えていない。

変えたところは5つ。
  1. 砂の場所 … カップの中 → 桶（おけ）の中
  2. 腕の動かし方 … 関節の角度 → 手の位置と向き（IK）
  3. 終わる条件 … 「注げた」「こぼれた」で止めない
  4. 始まり方 … 毎回、同じ場面から始める
  5. カップ … 物理で動かない物体にする（手にくっつけるため。scoop_env.py の D）
"""

from __future__ import annotations

import torch

from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
from isaaclab.utils import configclass

from isaaclab_tasks.contrib.franka_pour import pour_env_cfg
from isaaclab_tasks.contrib.franka_pour.geometry import TARGET_CUP_GEOMETRY
from isaaclab_tasks.contrib.franka_pour.media import configure_media_object_fill

# 桶に入れる砂の高さ（桶の深さに対する割合）。0.85 で、砂の表面は桶の底から約 5 cm。
# 砂が浅いと、カップを砂の中で起こすときに、カップの底が桶の底を突き抜けてしまう。
# （0.7 では浅すぎた。1.0 だと縁ぎりぎりで、カップを入れたときにあふれる）
SAND_FILL_LEVEL = 0.85


@configclass
class ScoopEnvCfg(pour_env_cfg.FrankaPourResetDatasetEnvCfg):
    """Pour の設定をもとに、すくう作業用に書きかえた設定。"""

    def __post_init__(self):
        # まず公式の設定をそのまま作る
        super().__post_init__()

        # --- 変更 4：毎回、同じ場面から始める -------------------------------
        # 公式は 2 万通りの場面からランダムに選ぶ。
        # すくう練習では、毎回同じ場面のほうが調整しやすい。
        # （どの場面を使うかは scoop_env.py で決める）
        self.curriculum_freeze = True

        # 1 回の長さ。公式は 12 秒。すくう動きは約 20 秒かかるので、のばす。
        self.episode_length_s = 60.0

        # --- 変更 3：「注げた」「こぼれた」で止めない --------------------------
        # 公式は、砂が桶に入ると「成功」で終わる。
        # 今回は最初から砂が桶にあるので、すぐ終わってしまう。
        # 判定の中身を「いつも False（終わらない）」に差しかえる。
        # （項目そのものを消すと、公式のチェック機能がエラーを出すので、中身だけ変える）
        self.terminations.success.func = _never_done
        self.terminations.particle_out_of_bounds.func = _never_done
        self.terminations.source_receiver_overlap.func = _never_done_with_clearance
        self.terminations.spill.params["terminate"] = False

        # --- 変更 2：腕を「手の位置と向き」で動かす -----------------------------
        # 公式は「関節の角度を少しずつ変える」指令。
        # これだと「カップをここに」と書きにくい。
        # IK（逆運動学：手の目標から関節の角度を計算するしくみ）に差しかえる。
        # 指令は 7 個の数字：手の位置 x, y, z ＋ 手の向き（四元数 x, y, z, w）
        self.actions.arm_action = DifferentialInverseKinematicsActionCfg(
            asset_name="robot",
            joint_names=[f"panda_joint{i}" for i in range(1, 8)],
            body_name="panda_hand",
            controller=DifferentialIKControllerCfg(
                command_type="pose",  # 位置と向きの両方を指定する
                use_relative_mode=False,  # 「今からどれだけ」ではなく「ここへ」と指定する
                ik_method="dls",  # 無理な姿勢でも暴れにくい計算方法
                # 関節が限界（それ以上曲がらない角度）に近づいたら、
                # 手の位置は変えずに、ほかの関節で逃げるようにする
                joint_limit_avoidance_gain=1.0,
            ),
        )
        # グリッパ（指）の指令は公式のまま。マイナスの値で「閉じる」。

        # --- 変更 5：カップを「物理で動かない物体」（kinematic）にする ----------
        # くわしくは scoop_env.py の「D」を見てね。
        self.scene.source_cup.spawn.rigid_props.kinematic_enabled = True


# --- 変更 1：砂を桶の中に作る ------------------------------------------------
# 公式には「カップの寸法で砂を詰める」関数がある。
# その関数を、「桶の寸法で砂を詰める」関数にすり替える。
# （Scoop 以外の設定のときは、公式の関数をそのまま使う）

_original_configure_media_fill = pour_env_cfg._configure_media_fill


def _scoop_configure_media_fill(cfg) -> None:
    if not isinstance(cfg, ScoopEnvCfg):
        _original_configure_media_fill(cfg)
        return
    # 砂を置く場所 ＝ 桶の場所
    cfg.scene.media.init_state.pos = tuple(cfg.scene.target_cup.init_state.pos)
    cfg.scene.media.init_state.rot = tuple(cfg.scene.target_cup.init_state.rot)
    # 桶の内側の寸法で、砂の粒を格子状に並べる
    configure_media_object_fill(
        cfg.scene.media,
        source_inner_width=TARGET_CUP_GEOMETRY.inner_width,
        source_inner_depth=TARGET_CUP_GEOMETRY.inner_depth,
        source_cavity_depth=TARGET_CUP_GEOMETRY.cavity_depth,
        source_bottom_thickness=TARGET_CUP_GEOMETRY.bottom_thickness,
        fill_level=SAND_FILL_LEVEL,
        fill_resolution=pour_env_cfg._MEDIA_FILL_RESOLUTION,
        collider_margin=pour_env_cfg.MPM_COLLIDER_MARGIN,
    )


pour_env_cfg._configure_media_fill = _scoop_configure_media_fill


# --- 「終わらない」判定 -------------------------------------------------------
def _never_done(env) -> torch.Tensor:
    """いつも「終わらない」と答える判定。"""
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)


def _never_done_with_clearance(env, clearance: float) -> torch.Tensor:
    """上と同じ。公式の設定に clearance という値が付いているので、受け取るだけ受け取る。"""
    return _never_done(env)

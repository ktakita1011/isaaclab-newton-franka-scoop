"""「すくう」タスクの、手首が震えない版（fork 版）。

もとの scoop_env_cfg.py と scoop_env.py は、そのまま残している。
ここでは、それを「継承」して、ちがう所を 2 つだけ書きかえた。

震えていた原因：
  IK の「関節の限界をよける機能」（joint_limit_avoidance）が強すぎた。
  手首（7 番目の関節）が限界の近くに来ると、
    IK は「目標の向きにしたい」→ 手首を限界のほうへ回す
    限界よけは「限界から離れたい」→ 手首を強く押し戻す
  この 2 つが毎ステップ交互に勝って、手首がブルブル震えていた。
  （測ると、手首の加速度が、ほかの関節の 10 倍くらいあった）

直したこと：
  1. 限界よけを「弱く・早めに」効かせる（強さ 1.0 → 0.05、効き始め 0.3 → 0.8 rad 手前）
     → 押し戻しがやさしくなり、交互に勝つことがなくなる
  2. 始まりの場面を、手首に余裕がある場面（17788 番）にする
     → すくう途中で手首が限界（2.9 rad）まで回らない。限界よけ自体がほとんど働かない

追加の修正（カップと桶がぶつかる）：
  すくう途中、カップの角が桶の壁に約 4.5 mm めりこんでいた。
  カップは手にくっつけてある（物理で止まらない）ので、壁に当たってもすり抜けてしまう。
  3. 桶を横に 1.5 倍に広げる（深さはそのまま）。砂も広がった桶いっぱいに入れる
     → 壁までの余裕が増えて、カップが壁に届かなくなる
"""

from __future__ import annotations

import gymnasium as gym

from isaaclab.utils import configclass

from isaaclab_tasks.contrib.franka_pour import pour_env_cfg
from isaaclab_tasks.contrib.franka_pour.geometry import TARGET_CUP_GEOMETRY
from isaaclab_tasks.contrib.franka_pour.media import configure_media_object_fill

from .scoop_env import ScoopEnv
from .scoop_env_cfg import SAND_FILL_LEVEL, ScoopEnvCfg

# 始まりの場面。手首（7 番目の関節）の角度が 0.64 rad で、すくっても最大 0.64 rad 付近に収まる。
# もとの版の 11904 番は、手首が 1.13 rad から始まり、傾けると限界の 2.9 rad に当たっていた。
SMOOTH_START_ROW = 17788

# 桶を横（x と y）に何倍に広げるか。深さ（z）は変えない。
# もとの桶は内側 14 cm 四方。1.5 倍で 21 cm 四方になる。
BOWL_SCALE = 1.5


@configclass
class ScoopSmoothEnvCfg(ScoopEnvCfg):
    """もとの設定をもとに、関節の限界よけをやさしくした設定。"""

    def __post_init__(self):
        super().__post_init__()
        controller = self.actions.arm_action.controller
        # 変更 1：限界よけを「弱く・早めに」
        controller.joint_limit_avoidance_gain = 0.05  # もとは 1.0（強すぎて震えた）
        controller.joint_limit_avoidance_margin = 0.8  # もとは 0.3（限界の 0.8 rad 手前から、少しずつ効かせる）
        # 変更 3：桶を横に広げる（見た目も、砂が当たる壁も、いっしょに広がる）
        self.scene.target_cup.spawn.scale = (BOWL_SCALE, BOWL_SCALE, 1.0)


# 変更 3 のつづき：砂も、広げた桶の寸法で詰める。
# scoop_env_cfg.py の「砂を桶に詰める関数」を、もう一度すり替える。
# （この fork 版の設定のときだけ。ほかの設定では、今までの関数をそのまま使う）
_scoop_configure_media_fill = pour_env_cfg._configure_media_fill


def _smooth_configure_media_fill(cfg) -> None:
    if not isinstance(cfg, ScoopSmoothEnvCfg):
        _scoop_configure_media_fill(cfg)
        return
    cfg.scene.media.init_state.pos = tuple(cfg.scene.target_cup.init_state.pos)
    cfg.scene.media.init_state.rot = tuple(cfg.scene.target_cup.init_state.rot)
    configure_media_object_fill(
        cfg.scene.media,
        source_inner_width=TARGET_CUP_GEOMETRY.inner_width * BOWL_SCALE,  # 広げた幅
        source_inner_depth=TARGET_CUP_GEOMETRY.inner_depth * BOWL_SCALE,  # 広げた奥行き
        source_cavity_depth=TARGET_CUP_GEOMETRY.cavity_depth,  # 深さはそのまま
        source_bottom_thickness=TARGET_CUP_GEOMETRY.bottom_thickness,
        fill_level=SAND_FILL_LEVEL,
        fill_resolution=pour_env_cfg._MEDIA_FILL_RESOLUTION,
        collider_margin=pour_env_cfg.MPM_COLLIDER_MARGIN,
    )


pour_env_cfg._configure_media_fill = _smooth_configure_media_fill


class ScoopSmoothEnv(ScoopEnv):
    """もとの環境をもとに、始まりの場面だけ変えた環境。"""

    def _pick_start_row(self) -> int:
        # 変更 2：手首に余裕がある場面を使う
        print(f"[Scoop] 始まりの場面: {SMOOTH_START_ROW} 番（手首に余裕がある場面）")
        return SMOOTH_START_ROW


gym.register(
    id="Scoop-Franka-Smooth-v0",
    entry_point="scoop.smooth:ScoopSmoothEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": "scoop.smooth:ScoopSmoothEnvCfg"},
)

# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# Copyright (c) 2026, Kohei Takita
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
#
# Based on isaaclab_rl/entrypoints/simple_agents.py from Isaac Lab v3.0.0.

"""Franka に砂をすくわせるスクリプト。

もとにしたもの：公式の zero_agent の本体
  (~/work/IsaacLab/source/isaaclab_rl/isaaclab_rl/entrypoints/simple_agents.py の run())
変えたところ：
  - 「何もしない（0 を送る）」指令 → 台本どおりに「すくう」指令（ScoopScript）
  - 1 秒ごとに「カップに入っている砂の粒の数」を表示する
  - 台本が終わったら「すくえた量」をまとめて表示する

学習はしない。人が書いた台本（時刻 → カップの位置と傾き）で腕を動かす。
環境のほうの変更（砂を桶に入れる、カップを手にくっつける など）は scoop/ フォルダにある。

使い方（IsaacLab のフォルダで実行する。パスはこのファイルの場所に合わせる）:
  cd ~/work/IsaacLab
  uv run python ~/work/isaaclab-newton-franka-scoop/scoop_agent.py --num_envs 1 --viz newton_gl
  画面なしで数字だけ見るとき: --viz none --max_steps 640
  newton_gl で砂が見えないときは、左の「Visualization」→「Show Particles」をオンにする
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import sys
from pathlib import Path

# このファイルと同じフォルダにある scoop/ を読みこめるようにする
sys.path.insert(0, str(Path(__file__).resolve().parent))

import warp as wp  # noqa: E402

wp.config.enable_backward = False  # 公式の zero_agent と同じ設定（起動を速くする）

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402
from isaaclab.utils import math as math_utils  # noqa: E402
from isaaclab.utils import validate  # noqa: E402

import isaaclab_tasks  # noqa: E402, F401
from isaaclab_rl.entrypoints.common import (  # noqa: E402
    add_video_args,
    apply_env_overrides,
    apply_video_recording,
    close_env,
    enable_cameras_for_video,
    video_playback_steps,
)
from isaaclab_tasks.contrib.franka_pour.geometry import SOURCE_CUP_GEOMETRY, TARGET_CUP_GEOMETRY  # noqa: E402
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli  # noqa: E402

import scoop  # noqa: E402, F401  （"Scoop-Franka-v0" を登録する）

TASK = "Scoop-Franka-v0"

# =============================================================================
# 台本（ここの数字を変えて、すくい方を調整する）
# =============================================================================
# 1 行が 1 つの「ポーズ」。前のポーズから、次のポーズまで「秒数」をかけて動く。
#   秒数   : そのポーズまでにかける時間
#   横     : 桶の中心から、カップの口までの横の距離 [m]
#            ＋ は手のある側、－ はその反対側（向きは掴み方から自動で決める）
#   高さ   : 砂の表面から、カップの口までの高さ [m]（マイナスは砂の中）
#   傾き   : カップの傾き [度]。0 で口が真上、90 で真横、90 より大きいと口が下を向く
SCRIPT = [
    # 秒数, 横,    高さ,    傾き,  説明
    (3.0, 0.00, 0.20, 0, "立てたまま、桶の上へ"),
    (3.0, -0.02, 0.10, 150, "口を下に向けて、桶の上で構える"),
    (3.0, -0.02, -0.005, 150, "口を砂に差しこむ"),
    (3.0, -0.07, -0.005, 100, "砂の中を押し進む（すくう）"),
    (2.0, -0.06, 0.015, 80, "砂の中でカップを起こす"),
    (2.0, -0.04, 0.10, 30, "起こしながら上げる"),
    (3.0, 0.00, 0.20, 0, "まっすぐ持ち上げる"),
    (3.0, 0.00, 0.20, 0, "止まって、すくえた量を数える"),
]
# この台本は、カップが桶の壁・底や机を突き抜けないように選んだ。
# 数字を変えたら、check_script.py で突き抜けないか確かめてから流すとよい。
#   （カップは長さ 12 cm、桶の内側は 14 cm。倒したカップはほぼ桶いっぱいになるので、
#     口を「－横」の壁ぎわまで寄せてから起こしている）

GRIPPER_CLOSE = -1.0  # グリッパの指令。マイナスで「閉じる」（見た目のため。カップは手にくっつけてある）


def smooth(t: float) -> float:
    """0→1 を、なめらかに（ゆっくり出て、ゆっくり止まる）つなぐ。"""
    t = min(max(t, 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


class ScoopScript:
    """台本どおりに「手の目標」を作って、毎ステップ環境に送る。"""

    def __init__(self, env):
        self.env = env.unwrapped
        self.dt = self.env.step_dt  # 1 ステップの時間（1/30 秒）
        self.step = 0
        self.mouth_height = SOURCE_CUP_GEOMETRY.rim_height  # カップの底から口までの高さ（約 0.119 m）
        self._measure_start()

    # ---- 始まりの様子を測る ----------------------------------------------
    def _measure_start(self) -> None:
        env = self.env
        origin = env.env_origins
        hand = env._robot.data.body_link_pose_w.torch[:, env._robot.body_names.index("panda_hand")]
        cup = env._source_cup.data.root_link_pose_w.torch
        bowl = env._target_cup.data.root_link_pose_w.torch

        # 手から見たカップの位置と向き（掴み方）。これを覚えておくと、
        # 「カップをここに」→「では手はここ」と計算できる。
        self.cup_in_hand_pos = math_utils.quat_apply_inverse(hand[:, 3:7], cup[:, :3] - hand[:, :3])
        self.cup_in_hand_quat = math_utils.quat_mul(math_utils.quat_inv(hand[:, 3:7]), cup[:, 3:7])

        # 桶の中心（水平）と、砂の表面の高さ。座標はロボットの根元が原点。
        self.bowl_xy = bowl[:, :2] - origin[:, :2]
        particles_z = env.particle_pos_e()[..., 2]
        self.sand_top = torch.quantile(particles_z, 0.9, dim=-1)  # 上から 1 割の粒の高さ ≒ 表面
        self.rim_z = (bowl[:, 2] - origin[:, 2]) + TARGET_CUP_GEOMETRY.rim_height

        # カップを立てた向き（最初の向きのまま、まっすぐ上を向かせたもの）
        self.cup_upright_quat = _make_upright(cup[:, 3:7])

        # 「横」の向きを、掴み方から決める。
        # カップは手の横から挟んでいる。口を「手から見てカップの向こう側」へ倒すと、
        # 手がカップの上に来て、腕に無理がない（コップの水を注ぐときと同じ向き）。
        # そこで「横」＝「カップから手へ向かう水平の向き」とする。
        # カップは手のある側（＋横）から入れて、口を反対側（－横）へ倒す。
        hand_upright_quat = math_utils.quat_mul(self.cup_upright_quat, math_utils.quat_inv(self.cup_in_hand_quat))
        cup_to_hand = -math_utils.quat_apply(hand_upright_quat, self._unit_z())  # 手の「指の向き」の逆
        cup_to_hand[:, 2] = 0.0
        self.side = (cup_to_hand / torch.linalg.norm(cup_to_hand, dim=-1, keepdim=True))[:, :2]

        # 最初のカップの位置（口の位置）と向き。台本の 1 行目はここから動き出す。
        self.start_mouth = (cup[:, :3] - origin) + math_utils.quat_apply(cup[:, 3:7], self._mouth_offset())
        self.start_quat = cup[:, 3:7].clone()

        print(
            f"[Scoop] 砂の表面の高さ {float(self.sand_top[0]):.3f} m、"
            f"桶の縁の高さ {float(self.rim_z[0]):.3f} m、"
            f"砂の粒 {env._num_particles} 個"
        )

    def _unit_z(self) -> torch.Tensor:
        return torch.tensor([0.0, 0.0, 1.0], device=self.env.device).expand(self.env.num_envs, -1)

    def _mouth_offset(self) -> torch.Tensor:
        """カップの底の中心から、口の中心までのずれ（カップから見た向き）。"""
        offset = torch.tensor([0.0, 0.0, self.mouth_height], device=self.env.device)
        return offset.expand(self.env.num_envs, -1)

    # ---- 台本の 1 行を「カップの口の位置」と「カップの向き」にする ------------
    def _pose_of(self, row):
        _, along, height, tilt_deg, _ = row
        n = self.env.num_envs
        mouth = torch.zeros(n, 3, device=self.env.device)
        mouth[:, :2] = self.bowl_xy + along * self.side
        mouth[:, 2] = self.sand_top + height
        # 傾ける向き：口を「桶の中心のほう（－横）」へ倒す
        tilt_axis = torch.zeros(n, 3, device=self.env.device)
        tilt_axis[:, 0] = self.side[:, 1]  # （上向き）×（－横）を計算すると、この軸になる
        tilt_axis[:, 1] = -self.side[:, 0]
        angle = torch.full((n,), math.radians(tilt_deg), device=self.env.device)
        tilt = math_utils.quat_from_angle_axis(angle, tilt_axis)
        quat = math_utils.quat_mul(tilt, self.cup_upright_quat)
        return mouth, quat

    def phase(self) -> tuple[int, float]:
        """今が台本の何行目で、その行の何割まで進んだか。"""
        t = self.step * self.dt
        for i, row in enumerate(SCRIPT):
            if t < row[0]:
                return i, t / row[0]
            t -= row[0]
        return len(SCRIPT) - 1, 1.0

    # ---- 毎ステップ呼ばれる：次の指令を作る --------------------------------
    def __call__(self) -> torch.Tensor:
        i, progress = self.phase()
        s = smooth(progress)
        # この行の「出発点」と「到着点」
        if i == 0:
            mouth0, quat0 = self.start_mouth, self.start_quat
        else:
            mouth0, quat0 = self._pose_of(SCRIPT[i - 1])
        mouth1, quat1 = self._pose_of(SCRIPT[i])
        # 出発点と到着点のあいだを、なめらかにつなぐ
        mouth = mouth0 + (mouth1 - mouth0) * s
        cup_quat = _slerp(quat0, quat1, s)

        # 「カップの口をここに」→「カップの底はここ」→「手はここ」と順に計算する
        cup_pos = mouth - math_utils.quat_apply(cup_quat, self._mouth_offset())
        hand_quat = math_utils.quat_mul(cup_quat, math_utils.quat_inv(self.cup_in_hand_quat))
        hand_pos = cup_pos - math_utils.quat_apply(hand_quat, self.cup_in_hand_pos)

        # 指令 8 個 ＝ 手の位置 3 ＋ 手の向き 4（x, y, z, w）＋ グリッパ 1
        gripper = torch.full((self.env.num_envs, 1), GRIPPER_CLOSE, device=self.env.device)
        self.step += 1
        return torch.cat([hand_pos, hand_quat, gripper], dim=-1)

    def total_steps(self) -> int:
        return int(sum(row[0] for row in SCRIPT) / self.dt)


def _make_upright(quat: torch.Tensor) -> torch.Tensor:
    """カップの向きを、いちばん少ない回転で「口が真上」にする。"""
    up = torch.tensor([0.0, 0.0, 1.0], device=quat.device).expand(quat.shape[0], -1)
    cup_up = math_utils.quat_apply(quat, up)  # 今のカップの「上向き」
    axis = torch.linalg.cross(cup_up, up)
    sin = torch.linalg.norm(axis, dim=-1)
    cos = (cup_up * up).sum(dim=-1)
    angle = torch.atan2(sin, cos)
    # すでに真上を向いているときは回さなくてよい（回す軸は何でもよいので x 軸にしておく）
    x_axis = torch.tensor([1.0, 0.0, 0.0], device=quat.device).expand_as(axis)
    axis = torch.where(sin[:, None] > 1e-6, axis / sin[:, None].clamp(min=1e-6), x_axis)
    return math_utils.quat_mul(math_utils.quat_from_angle_axis(angle, axis), quat)


def _slerp(q0: torch.Tensor, q1: torch.Tensor, s: float) -> torch.Tensor:
    """2 つの向きのあいだを、割合 s でなめらかにつなぐ（環境ごと）。"""
    return torch.stack([math_utils.quat_slerp(a, b, s) for a, b in zip(q0, q1)])


def main() -> None:
    # ---- ここから下は、公式の zero_agent（simple_agents.run）とほぼ同じ ----
    parser = argparse.ArgumentParser(description="Franka scoop agent.")
    parser.add_argument("--num_envs", type=int, default=1, help="環境の数（ふつうは 1）")
    parser.add_argument("--max_steps", type=int, default=None, help="この回数だけ動かして終わる")
    parser.add_argument("--task", type=str, default=TASK)
    add_video_args(parser, action="the scoop agent run")
    add_launcher_args(parser)
    parser.set_defaults(device=None, visualizer=["newton_gl"])
    args_cli, hydra_args = setup_preset_cli(parser, None)
    enable_cameras_for_video(args_cli)
    sys.argv = [sys.argv[0]] + hydra_args

    env_cfg, _ = resolve_task_config(args_cli.task, "")
    apply_env_overrides(args_cli, env_cfg)
    args_cli.device = env_cfg.sim.device
    log_dir = os.path.abspath(os.path.join("logs", "scoop_agent"))
    apply_video_recording(env_cfg, log_dir, args_cli, subdir="play")
    validate(env_cfg)

    with launch_simulation(env_cfg, args_cli), contextlib.ExitStack() as cleanup:
        env = gym.make(args_cli.task, cfg=env_cfg)
        cleanup.callback(lambda: close_env(env))
        print(f"[INFO]: Gym action space: {env.action_space}")
        env.reset()

        # ---- 変更：何もしない指令 → 台本の指令 ----
        script = ScoopScript(env)
        unwrapped = env.unwrapped
        hand_id = unwrapped._robot.body_names.index("panda_hand")

        budgets = [n for n in (args_cli.max_steps, video_playback_steps(args_cli, env_cfg)) if n is not None]
        max_steps = min(budgets, default=None)
        sim = unwrapped.sim
        steps_per_second = round(1.0 / script.dt)
        last_phase = -1
        reported = False
        while sim.is_running():
            if max_steps is not None and script.step >= max_steps:
                break
            with torch.inference_mode():
                action = script()
                env.step(action)

            # ---- 変更：ようすを表示する ----
            phase, _ = script.phase()
            if phase != last_phase:
                print(f"[Scoop] {phase + 1}/{len(SCRIPT)}: {SCRIPT[phase][4]}")
                last_phase = phase
            if script.step % steps_per_second == 0:
                hand_now = unwrapped._robot.data.body_link_pose_w.torch[0, hand_id, :3] - unwrapped.env_origins[0]
                miss = float(torch.linalg.norm(hand_now - action[0, :3]))  # 手の目標とのずれ
                print(
                    f"[Scoop] {script.step * script.dt:5.1f} 秒  "
                    f"カップの中の砂 {int(unwrapped.scooped_count()[0])} 粒  "
                    f"手のずれ {miss * 100:.1f} cm"
                )

            # ---- 変更：台本が終わったら、すくえた量をまとめる ----
            if not reported and script.step >= script.total_steps():
                count = int(unwrapped.scooped_count()[0])
                total = unwrapped._num_particles
                print(f"[Scoop] ===== すくえた量: {count} 粒（桶の砂 {total} 粒の {100 * count / total:.1f} %） =====")
                reported = True


if __name__ == "__main__":
    main()

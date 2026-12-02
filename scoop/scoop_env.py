"""「すくう」タスクの環境（シミュレーションの中で何が起きるか）。

公式の Pour 環境を「継承」して、ちがう所だけ書きかえる。

変えたところは4つ。
  A. リセットのたびに、砂を「カップの中」ではなく「桶の中」に置き直す
  B. 桶の「ロボット用の当たり判定」をどける（カップを桶に入れられるようにする）
  C. 始まりの場面を「カップを立てて持ち上げた場面」に固定する
  D. カップを手に「くっつける」（指でつまむだけだと、すくう途中でカップが回って落ちる）
おまけに、「カップに入っている砂の粒の数」を数える関数も足した。
"""

from __future__ import annotations

import newton
import torch
import warp as wp
from isaaclab_newton.physics import NewtonMPMManager

from isaaclab.utils import math as math_utils

from isaaclab_tasks.contrib.franka_pour.pour_env import GRASPING_CATEGORY, FrankaPourEnv

# 始まりの場面の番号（場面データ 2 万通りのうちどれか）。
# None なら、条件に合う場面から自動で 1 つ選ぶ。うまくいった番号があれば、ここに書く。
START_ROW = None


class ScoopEnv(FrankaPourEnv):
    """Pour 環境をもとに、すくう作業用に書きかえた環境。"""

    # ------------------------------------------------------------------
    # B と D：シミュレーションの部品を作るときに、少し手を加える
    # ------------------------------------------------------------------
    def _add_pour_world_to_builder(self, builder, env_id, position, quaternion) -> None:
        # まず公式どおりに作る
        super()._add_pour_world_to_builder(builder, env_id, position, quaternion)

        # B. 公式は、桶を「中まで詰まった箱」として腕やカップとぶつかるようにしている。
        #    これだとカップを桶の中に入れられない。
        #    箱を消すと「桶の重さ」まで消えてエラーになるので、箱を机の下 50 cm へ移す。
        #    （砂の粒は、別に用意された桶の壁にちゃんと当たるので、こぼれない）
        label_end = f"env_{env_id}/TargetCup/geometry/rigid_box"
        for shape_id, label in enumerate(builder.shape_label):
            if str(label).endswith(label_end):
                builder.shape_transform[shape_id] = wp.transform(wp.vec3(0.0, 0.0, -0.5), wp.quat_identity())

        # D. カップを「物理で動かない物体」（kinematic）にする。
        #    こうすると、カップは重力や指の力では動かず、こちらが置いた場所に動く。
        #    毎ステップ「手の位置」に合わせて置き直すので、手にくっついているのと同じになる。
        #    （砂の粒は、今までどおりカップに当たる。すくう物理はちゃんと計算される）
        body_ids = self._current_world_range(builder, "body", env_id)
        cup_body = self._find_world_body(builder, body_ids, env_id, "SourceCup")
        self._add_kinematic_rigid_object_articulation(builder, cup_body)

    # ------------------------------------------------------------------
    # A. 砂の並び方を「桶から見た位置」で覚える
    # ------------------------------------------------------------------
    def _capture_reset_particle_layout(self) -> None:
        # 公式は「カップから見た位置」で覚えて、カップの外に粒があるとエラーにする。
        # 今回は砂が桶にあるので、「桶から見た位置」で覚える。
        particles = self._media.data.default_particle_state_w.torch[0]  # 最初の砂の位置
        bowl = self._target_cup.data.root_link_pose_w.torch[0]  # 最初の桶の位置と向き
        bowl_quat = bowl[None, 3:7].expand(self._num_particles, -1)
        self._reset_particle_local_position = math_utils.quat_apply_inverse(
            bowl_quat, particles[:, :3] - bowl[None, :3]
        )
        self._reset_particle_local_velocity = torch.zeros_like(self._reset_particle_local_position)

    # ------------------------------------------------------------------
    # C. 始まりの場面を決める
    # ------------------------------------------------------------------
    def _setup_after_physics(self) -> None:
        super()._setup_after_physics()  # ここで公式の「場面データ（2 万通り）」が読みこまれる
        if START_ROW is not None:
            self._scoop_row = START_ROW
            print(f"[Scoop] 始まりの場面: {START_ROW} 番（START_ROW で指定）")
        else:
            self._scoop_row = self._pick_start_row()
        # D で使う「手から見たカップの位置と向き」の入れ物
        self._hand_id = self._robot.body_names.index("panda_hand")
        self._cup_in_hand_pos = torch.zeros(self.num_envs, 3, device=self.device)
        self._cup_in_hand_quat = torch.zeros(self.num_envs, 4, device=self.device)
        self._cup_in_hand_quat[:, 3] = 1.0
        self._all_env_ids = torch.arange(self.num_envs, device=self.device)

    def _pick_start_row(self) -> int:
        """場面データから「カップを掴んで、立てたまま持ち上げている場面」を 1 つ選ぶ。"""
        states = self._reset_dataset_states
        cup = states["source_root_pose"]  # カップの位置と向き
        bowl = states["target_root_pose"]  # 桶の位置と向き
        # カップの「上向き」が、どれくらい真上を向いているか（1 なら真上）
        up = torch.tensor([0.0, 0.0, 1.0], device=cup.device).expand(cup.shape[0], -1)
        upright = math_utils.quat_apply(cup[:, 3:7], up)[:, 2]
        # カップと桶の水平距離（近すぎると、最初から桶にめりこむ）
        distance = torch.linalg.norm(cup[:, :2] - bowl[:, :2], dim=-1)
        # 桶が「腕の届きやすい場所」（公式の初期位置 x=0.5, y=-0.18 の近く）にあるか。
        # ロボットの根元に近すぎると、腕が縮こまって低い所まで手が下りない。
        bowl_home = torch.tensor([0.5, -0.18], device=cup.device)
        bowl_ok = torch.linalg.norm(bowl[:, :2] - bowl_home, dim=-1) < 0.06
        ok = (
            (states["category"] == GRASPING_CATEGORY)  # 掴んでいる
            & (upright > 0.995)  # ほぼ真上を向いている
            & (cup[:, 2] > 0.05)  # 机から持ち上げている
            & (distance > 0.15)  # 桶から離れている
            & bowl_ok  # 桶が届きやすい場所にある
        )
        if not bool(ok.any()):
            raise RuntimeError("条件に合う始まりの場面が見つからなかった。")
        # 条件に合う中で、いちばん高く持ち上げている場面を使う
        height = torch.where(ok, cup[:, 2], torch.full_like(cup[:, 2], -1.0))
        row = int(torch.argmax(height))
        print(f"[Scoop] 始まりの場面: {row} 番（候補 {int(ok.sum())} 個、カップの高さ {float(cup[row, 2]):.3f} m）")
        return row

    def reset_pour_scene(self, env_ids) -> None:
        # 公式はランダムに場面を選ぶ。ここで「いつもの場面」に上書きしてからリセットする。
        self.reset_dataset_row_id[env_ids] = self._scoop_row
        super().reset_pour_scene(env_ids)

    # ------------------------------------------------------------------
    # A. リセットのたびに、砂を桶の中へ置き直す
    # ------------------------------------------------------------------
    def _reset_from_dataset(self, env_ids, world_mask) -> None:
        # 公式のリセット（腕とカップを戻し、砂をカップに詰める）
        super()._reset_from_dataset(env_ids, world_mask)
        # その砂を、桶の中へ置き直す
        rows = self.reset_dataset_row_id[env_ids]
        bowl = self._reset_dataset_states["target_root_pose"][rows].clone()
        bowl[:, :3] += self.env_origins[env_ids]  # 各環境の原点ぶんずらす
        count = self._num_particles
        local = self._reset_particle_local_position[None].expand(rows.shape[0], -1, -1)
        bowl_quat = bowl[:, None, 3:7].expand(-1, count, -1)
        position = math_utils.quat_apply(bowl_quat, local) + bowl[:, None, :3]
        self._media.write_particle_pos_to_sim_index(position, env_ids=env_ids)
        self._media.write_particle_velocity_to_sim_index(torch.zeros_like(position), env_ids=env_ids)
        # 砂の計算の「前回までの記憶」を消す（消さないと、砂が瞬間移動したと勘違いする）
        NewtonMPMManager.reset_solver_state(
            world_mask=wp.from_torch(world_mask, dtype=wp.bool),
            flags=newton.StateFlags.BODY | newton.StateFlags.PARTICLE,
        )
        # 公式が覚えている「砂の位置のメモ」も捨てる
        self._particle_region_cache = None
        self._particle_region_cache_step = -1
        self._particle_pos_e_cache = None
        self._particle_pos_e_cache_step = -1

        # D. 「手から見たカップの位置と向き」（掴み方）を、この場面で測っておく
        hand = self._robot.data.body_link_pose_w.torch[env_ids, self._hand_id]
        cup = self._reset_dataset_states["source_root_pose"][rows].clone()
        cup[:, :3] += self.env_origins[env_ids]
        self._cup_in_hand_pos[env_ids] = math_utils.quat_apply_inverse(hand[:, 3:7], cup[:, :3] - hand[:, :3])
        self._cup_in_hand_quat[env_ids] = math_utils.quat_mul(math_utils.quat_inv(hand[:, 3:7]), cup[:, 3:7])

    # ------------------------------------------------------------------
    # D. 毎ステップ、カップを手の位置へ置き直す
    # ------------------------------------------------------------------
    def step(self, action):
        self._stick_cup_to_hand()
        return super().step(action)

    def _stick_cup_to_hand(self) -> None:
        hand = self._robot.data.body_link_pose_w.torch[:, self._hand_id]  # 手の位置と向き
        hand_vel = self._robot.data.body_link_vel_w.torch[:, self._hand_id]  # 手の速さ（並進 3 ＋ 回転 3）
        # カップの位置と向き ＝ 手の位置と向き ＋ 掴み方のずれ
        cup_quat = math_utils.quat_mul(hand[:, 3:7], self._cup_in_hand_quat)
        cup_pos = hand[:, :3] + math_utils.quat_apply(hand[:, 3:7], self._cup_in_hand_pos)
        # カップの速さも手に合わせる（次に置き直すまでの短いあいだも、手についていくように）
        spin = hand_vel[:, 3:]
        cup_lin_vel = hand_vel[:, :3] + torch.linalg.cross(spin, cup_pos - hand[:, :3])
        self._source_cup.write_root_link_pose_to_sim_index(
            root_pose=torch.cat([cup_pos, cup_quat], dim=-1), env_ids=self._all_env_ids
        )
        self._source_cup.write_root_link_velocity_to_sim_index(
            root_velocity=torch.cat([cup_lin_vel, spin], dim=-1), env_ids=self._all_env_ids
        )

    # ------------------------------------------------------------------
    # おまけ：すくえた量を数える（ステップ 7 で使う）
    # ------------------------------------------------------------------
    def scooped_count(self) -> torch.Tensor:
        """カップの中にある砂の粒の数（環境ごと）。"""
        in_cup, _, _ = self._particle_region_masks()
        return in_cup.sum(dim=-1)

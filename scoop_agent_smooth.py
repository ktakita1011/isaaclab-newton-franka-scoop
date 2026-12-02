"""Franka に砂をすくわせるスクリプトの、手首が震えない版（fork 版）。

もとの scoop_agent.py は、そのまま残している。
このファイルは、もとのスクリプトの部品をそのまま借りて、次の 3 つだけ変えている。
  1. 使うタスク：Scoop-Franka-v0 → Scoop-Franka-Smooth-v0
     （関節の限界よけをやさしくし、手首に余裕がある場面から始める。
       桶も横に 1.5 倍に広げて、カップが壁にぶつからないようにした。scoop/smooth.py）
  2. 台本：「砂の中でカップを起こす」ときの高さを 1.5 cm → 1.0 cm に下げた
     （始まりの場面が変わって掴み方が少し変わったので、この場面でいちばんすくえる値にした）
  3. 流す前に、台本でカップが桶や机を突き抜けないかを確かめる（check_script.py）

使い方（IsaacLab のフォルダで実行する）:
  cd ~/work/IsaacLab
  uv run python ~/work/isaaclab-newton-franka-scoop/scoop_agent_smooth.py --num_envs 1 --viz newton_gl
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_script  # noqa: E402  （Isaac Lab を使わない、形だけのチェック）
import scoop_agent as base  # noqa: E402  （もとのスクリプト。ScoopScript や main() を借りる）

import scoop.smooth as smooth  # noqa: E402  （"Scoop-Franka-Smooth-v0" を登録する）

# 変更 2：台本（もとの台本との差は 5 行目の「高さ」だけ）
SMOOTH_SCRIPT = [
    # 秒数, 横,    高さ,    傾き,  説明
    (3.0, 0.00, 0.20, 0, "立てたまま、桶の上へ"),
    (3.0, -0.02, 0.10, 150, "口を下に向けて、桶の上で構える"),
    (3.0, -0.02, -0.005, 150, "口を砂に差しこむ"),
    (3.0, -0.07, -0.005, 100, "砂の中を押し進む（すくう）"),
    (2.0, -0.06, 0.010, 80, "砂の中でカップを起こす"),
    (2.0, -0.04, 0.10, 30, "起こしながら上げる"),
    (3.0, 0.00, 0.20, 0, "まっすぐ持ち上げる"),
    (3.0, 0.00, 0.20, 0, "止まって、すくえた量を数える"),
]


if __name__ == "__main__":
    # 変更 3：流す前に、突き抜けないかを確かめる（広げた桶の寸法で）
    check_script.INNER = 0.070 * smooth.BOWL_SCALE - 0.004  # 桶の中心から内側の壁まで（4 mm の余裕つき）
    check_script.WALL = 0.009 * smooth.BOWL_SCALE + 0.016  # 壁の厚み（＋余裕）
    problems = check_script.check(SMOOTH_SCRIPT)
    if problems:
        print("[Scoop] 台本でカップが突き抜けます。数字を見直してください:")
        for line in problems[:5]:
            print("  " + line)
        raise SystemExit(1)

    # もとのスクリプトの台本とタスク名を差しかえて、もとの main() で流す
    base.SCRIPT[:] = SMOOTH_SCRIPT
    base.TASK = "Scoop-Franka-Smooth-v0"  # 変更 1
    base.main()

"""台本（scoop_agent.py の SCRIPT）で、カップが桶や机を突き抜けないかを確かめる。

なぜ必要か：
  カップは手にくっつけてある（物理で動かない物体）ので、桶の壁や机にぶつかっても止まらない。
  台本の数字しだいで、カップが壁や底を「すり抜けて」しまう。
  シミュレーションを流す前に、ここで形だけを使って確かめる（数秒で終わる）。

やっていること：
  横から見た図（「横」と「高さ」の 2 次元）で、台本どおりに動くカップの輪郭の点を調べる。
  点が「桶の壁の中」「桶の底より下」「机より下」に入ったら、知らせる。
  手（panda_hand）が桶の縁より低くなりすぎていないかも見る。

使い方（Isaac Lab は要らない。ふつうの Python で動く）:
  python3 check_script.py
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

# ---- 寸法 [m]（公式 geometry.py の値。ふちには 4 mm の余裕を足している） ----
SAND_TOP = 0.058  # 砂の表面の高さ（SAND_FILL_LEVEL=0.85 のときの実測）
RIM = 0.074 + 0.004  # 桶の縁の高さ
FLOOR = 0.009 + 0.004  # 桶の底（内側）の高さ
INNER = 0.070 - 0.004  # 桶の中心から内側の壁まで
WALL = 0.009 + 0.016  # 壁の厚み（＋余裕）
CUP_LENGTH = 0.119  # カップの高さ（底から口まで）
CUP_WIDTH = 0.056  # カップの外側の幅
GRASP_HEIGHT = 0.085  # 底から、指で挟んでいる所までの高さ（実測）
HAND_OFFSET = 0.106  # 挟んでいる所から、手（panda_hand）までの距離（実測）
HAND_MIN_Z = 0.09  # 手がこれより低いと、桶の縁にめりこんで見える


def cup_outline(side: float, height: float, tilt_deg: float):
    """台本の 1 ポーズから、カップの輪郭の点と、手の位置を出す（横から見た図）。"""
    tilt = math.radians(tilt_deg)
    axis = (-math.sin(tilt), math.cos(tilt))  # 底 → 口 の向き（口は「－横」へ倒れる）
    normal = (math.cos(tilt), math.sin(tilt))  # カップの幅の向き
    mouth = (side, SAND_TOP + height)
    bottom = (mouth[0] - CUP_LENGTH * axis[0], mouth[1] - CUP_LENGTH * axis[1])
    points = []
    for k in range(13):  # 側面の 2 本の線の上の点
        f = k / 12
        c = (bottom[0] + f * CUP_LENGTH * axis[0], bottom[1] + f * CUP_LENGTH * axis[1])
        for s in (-1, 1):
            points.append((c[0] + s * CUP_WIDTH / 2 * normal[0], c[1] + s * CUP_WIDTH / 2 * normal[1]))
    grasp = (bottom[0] + GRASP_HEIGHT * axis[0], bottom[1] + GRASP_HEIGHT * axis[1])
    hand = (grasp[0] + HAND_OFFSET * normal[0], grasp[1] + HAND_OFFSET * normal[1])
    return points, hand


def problem_at(point) -> str | None:
    x, z = point
    if z < 0.0:
        return "机より下"
    if abs(x) <= INNER:
        return "桶の底より下" if z < FLOOR else None
    if z < RIM and abs(x) < INNER + WALL:
        return "桶の壁の中"
    return None


def check(script) -> list[str]:
    """台本の 2 行目以降の動きを、細かく区切って調べる（1 行目は桶の上空なので省く）。"""
    found = []
    for i in range(1, len(script)):
        _, a0, h0, t0, _ = script[i - 1]
        _, a1, h1, t1, desc = script[i]
        for k in range(31):
            p = k / 30
            s = 3 * p * p - 2 * p**3  # scoop_agent.py と同じ「なめらかなつなぎ方」
            points, hand = cup_outline(a0 + (a1 - a0) * s, h0 + (h1 - h0) * s, t0 + (t1 - t0) * s)
            for pt in points:
                why = problem_at(pt)
                if why:
                    found.append(f"{i + 1} 行目「{desc}」の {p:.0%} の所: カップが{why}（横 {pt[0]:+.3f}, 高さ {pt[1]:.3f}）")
                    break
            if hand[1] < HAND_MIN_Z:
                found.append(f"{i + 1} 行目「{desc}」の {p:.0%} の所: 手が低すぎる（高さ {hand[1]:.3f}）")
    return found


def load_script():
    """scoop_agent.py から SCRIPT の表だけを読み出す（Isaac Lab を読みこまずに済む）。"""
    tree = ast.parse(Path(__file__).with_name("scoop_agent.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "SCRIPT" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("scoop_agent.py に SCRIPT が見つからない")


if __name__ == "__main__":
    problems = check(load_script())
    if problems:
        print(f"突き抜けが {len(problems)} か所あります（同じ行は最初の 5 件だけ表示）:")
        shown = {}
        for line in problems:
            row = line.split(" 行目")[0]
            shown[row] = shown.get(row, 0) + 1
            if shown[row] <= 5:
                print("  " + line)
    else:
        print("OK: カップは桶の壁・底や机を突き抜けません。")

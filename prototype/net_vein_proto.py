#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
net_vein_proto.py
=================
「葉脈の描き方」を直接構成する方式。Grasshopper 標準コンポーネントのみで
再現できる操作だけを使う（グラフ探索・再帰なし）。

考え方
------
点群から網を導くのではなく、脈を順に張る。各脈は必ず「既存の曲線の上の点」
から「既存の曲線の上の点」へ引く。したがって自由端が構造的に発生しない。

  L0 骨格   外周 4 辺 + 4 隅から中心オフセット点へ伸びる幹（非対称 X）
  L1 二次脈 幹上の点 -> 外周上の点（左右へ扇状に。対応付けにジッタ）
  L2 三次脈 隣り合う二次脈どうしを結ぶ（葉の areole を作る）
  L3 四次脈 L2 で出来たセルのうち大きいものだけ追加分割
  最後  全曲線を相互交差させて Shatter -> ネットのトポロジ確定

GH 標準コンポーネント対応
  Divide Curve / Evaluate Curve / Line / Random / Jitter / Series /
  Curve|Curve (MCX) / Shatter / Cull Duplicates / Length / Cull Pattern /
  Trim with Region
"""

import math
import random

X0, X1 = -3875.0, 3875.0
Y0, Y1 = -1309.5, 1309.5
CORNERS = [(X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1)]


def lerp(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def poly_pt(poly, t):
    """ポリライン poly を全長比 t [0,1] で評価。"""
    segs = [dist(poly[i], poly[i + 1]) for i in range(len(poly) - 1)]
    total = sum(segs)
    d = t * total
    for i, s in enumerate(segs):
        if d <= s or i == len(segs) - 1:
            return lerp(poly[i], poly[i + 1], (d / s) if s else 0.0)
        d -= s
    return poly[-1]


# ---------------------------------------------------------------------------
def build(cfg, out_svg, title):
    rng = random.Random(cfg["seed"])
    cx = 0.5 * (X0 + X1) + cfg["cross_ox"] * 0.5 * (X1 - X0)
    cy = 0.5 * (Y0 + Y1) + cfg["cross_oy"] * 0.5 * (Y1 - Y0)
    X = (cx, cy)

    curves = []          # (level, [pt, pt, ...])

    # --- L0 外周 ---------------------------------------------------------
    peri = [[CORNERS[i], CORNERS[(i + 1) % 4]] for i in range(4)]
    for p in peri:
        curves.append((0, p))

    # --- L0 幹（4 隅 -> 中心オフセット点）---------------------------------
    arms = []
    for i, c in enumerate(CORNERS):
        # 幹をわずかに湾曲させる（直線定規感を消す）
        mid = lerp(c, X, 0.5)
        nx, ny = -(X[1] - c[1]), (X[0] - c[0])
        nl = math.hypot(nx, ny) or 1.0
        b = cfg["trunk_bow"] * (rng.random() * 2 - 1)
        mid = (mid[0] + nx / nl * b, mid[1] + ny / nl * b)
        arm = [c, mid, X]
        arms.append(arm)
        curves.append((0, arm))

    # --- L1 二次脈: 幹上の点 -> 外周上の点 --------------------------------
    # 各幹は隣接する 2 辺（隅 i から出る辺と隅 i に入る辺）へ扇状に脈を送る。
    l1 = []
    for i, arm in enumerate(arms):
        for side in (0, 1):
            edge = peri[i] if side == 0 else peri[(i - 1) % 4]
            n = cfg["n_secondary"] + rng.randint(-1, 1)
            for k in range(1, n + 1):
                t = k / (n + 1.0)
                t += (rng.random() * 2 - 1) * cfg["t_jitter"] / (n + 1.0)
                t = min(max(t, 0.06), 0.97)
                a = poly_pt(arm, t)
                # 外周側の着地点: 幹上の位置に概ね対応させ、大きめにジッタ
                u = t ** cfg["fan_exp"]
                if side == 0:
                    u = u if edge[0] == CORNERS[i] else 1.0 - u
                else:
                    u = 1.0 - u if edge[1] == CORNERS[i] else u
                u += (rng.random() * 2 - 1) * cfg["u_jitter"]
                u = min(max(u, 0.04), 0.96)
                b = lerp(edge[0], edge[1], u)
                if dist(a, b) < cfg["len_min"] * 2:
                    continue
                # 脈をわずかに湾曲
                m = lerp(a, b, 0.5)
                nx, ny = -(b[1] - a[1]), (b[0] - a[0])
                nl = math.hypot(nx, ny) or 1.0
                bw = cfg["vein_bow"] * (rng.random() * 2 - 1)
                m = (m[0] + nx / nl * bw, m[1] + ny / nl * bw)
                v = [a, m, b]
                l1.append(v)
                curves.append((1, v))

    # --- L2 三次脈: 隣り合う二次脈どうしを結ぶ -----------------------------
    # 「隣り合う」= 中点どうしが近い脈のペア。GH では Closest Point で得られる。
    mids = [poly_pt(v, 0.5) for v in l1]
    pairs = set()
    for i, mi in enumerate(mids):
        order = sorted(range(len(mids)), key=lambda j: dist(mi, mids[j]))
        for j in order[1:1 + cfg["n_neighbor"]]:
            pairs.add((min(i, j), max(i, j)))
    l2 = []
    for i, j in sorted(pairs):
        n = cfg["n_tertiary"]
        for k in range(1, n + 1):
            if rng.random() > cfg["p_tertiary"]:
                continue
            t = k / (n + 1.0) + (rng.random() * 2 - 1) * cfg["t_jitter"] / (n + 1.0)
            s = t + (rng.random() * 2 - 1) * cfg["cross_jitter"]
            t, s = min(max(t, 0.05), 0.95), min(max(s, 0.05), 0.95)
            a, b = poly_pt(l1[i], t), poly_pt(l1[j], s)
            L = dist(a, b)
            if L < cfg["len_min"] * 1.4 or L > cfg["len_max"]:
                continue
            m = lerp(a, b, 0.5)
            nx, ny = -(b[1] - a[1]), (b[0] - a[0])
            nl = math.hypot(nx, ny) or 1.0
            bw = cfg["vein_bow"] * 0.6 * (rng.random() * 2 - 1)
            m = (m[0] + nx / nl * bw, m[1] + ny / nl * bw)
            v = [a, m, b]
            l2.append(v)
            curves.append((2, v))

    stats = ["L0 %d  L1 %d  L2 %d   total curves %d"
             % (len(peri) + len(arms), len(l1), len(l2), len(curves)),
             "trunk bow %.0f  vein bow %.0f  n_sec %d  n_ter %d"
             % (cfg["trunk_bow"], cfg["vein_bow"], cfg["n_secondary"], cfg["n_tertiary"])]
    svg(out_svg, curves, title, stats)
    print("### %s" % title)
    for s in stats:
        print("    " + s)
    print("    -> %s\n" % out_svg)


def svg(path, curves, title, stats):
    pad = 380.0
    W = (X1 - X0) + 2 * pad
    H = (Y1 - Y0) + 2 * pad + 300

    def PX(x):
        return x - X0 + pad

    def PY(y):
        return (Y1 - y) + pad

    W_LEVEL = {0: 10.0, 1: 5.0, 2: 2.4}
    C_LEVEL = {0: "#4a4436", 1: "#6f6a58", 2: "#98937f"}
    L = ['<svg xmlns="http://www.w3.org/2000/svg" width="%.0f" height="%.0f" viewBox="0 0 %.0f %.0f">'
         % (W * 0.17, H * 0.17, W, H),
         '<rect width="%.0f" height="%.0f" fill="#faf8f4"/>' % (W, H),
         '<text x="%.0f" y="%.0f" font-family="sans-serif" font-size="88" fill="#222">%s</text>'
         % (pad, pad * 0.60, title)]
    for level in (2, 1, 0):
        for lv, poly in curves:
            if lv != level:
                continue
            d = "M %.1f %.1f " % (PX(poly[0][0]), PY(poly[0][1]))
            if len(poly) == 3:
                d += "Q %.1f %.1f %.1f %.1f" % (PX(poly[1][0]), PY(poly[1][1]),
                                                PX(poly[2][0]), PY(poly[2][1]))
            else:
                d += "".join("L %.1f %.1f " % (PX(p[0]), PY(p[1])) for p in poly[1:])
            L.append('<path d="%s" fill="none" stroke="%s" stroke-width="%.1f" '
                     'stroke-linecap="round"/>' % (d, C_LEVEL[lv], W_LEVEL[lv]))
    for c in CORNERS:
        L.append('<circle cx="%.1f" cy="%.1f" r="46" fill="none" stroke="#b03a2e" stroke-width="11"/>'
                 % (PX(c[0]), PY(c[1])))
    ty = PY(Y0) + 130
    for s in stats:
        L.append('<text x="%.0f" y="%.0f" font-family="monospace" font-size="56" fill="#444">%s</text>'
                 % (pad, ty, s))
        ty += 72
    L.append('</svg>')
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


BASE = dict(
    seed=3,
    cross_ox=0.16, cross_oy=-0.20,
    trunk_bow=190.0, vein_bow=110.0,
    n_secondary=6, t_jitter=0.55, u_jitter=0.13, fan_exp=0.85,
    n_neighbor=2, n_tertiary=3, p_tertiary=0.80, cross_jitter=0.16,
    len_min=240.0, len_max=1400.0,
)

if __name__ == "__main__":
    import copy
    import sys
    outdir = sys.argv[1] if len(sys.argv) > 1 else "."
    for name, over in [
        ("V1", dict(seed=3)),
        ("V2", dict(seed=8, n_secondary=7, n_tertiary=4, trunk_bow=260, vein_bow=150)),
        ("V3", dict(seed=15, n_secondary=5, n_tertiary=3, n_neighbor=3, fan_exp=1.15)),
    ]:
        cfg = copy.deepcopy(BASE)
        cfg.update(over)
        build(cfg, "%s/vein_%s.svg" % (outdir, name),
              "leaf-vein net %s (seed %d)" % (name, cfg["seed"]))

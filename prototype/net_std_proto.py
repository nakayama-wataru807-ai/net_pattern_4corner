#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
net_std_proto.py
================
Grasshopper の「標準コンポーネントだけ」で再現できる手順に限定した
ネットパターン生成の検証用プロトタイプ。ghPython を使わない実装に対応する。

対応表（このスクリプトの処理 -> GH 標準コンポーネント）
  S1 敷地と隅          Rectangle / Explode / End Points
  S2 幹（非対称 X）    Construct Point + Line（交点を中心からずらす）
  S3 幹上の節点        Divide Curve + Random（パラメータをジッタ）
  S4 面内の点をばら撒く Populate 2D
  S5 密度勾配で間引く   Closest Point -> Remap -> Random -> Larger Than -> Cull Pattern
  S6 三角形分割        Delaunay Edges
  S7 重複辺の除去      Cull Duplicates（Line 中点で判定）
  S8 長さフィルタ      Length -> Larger/Smaller Than -> Cull Pattern
  S9 段位（樹状の要）  中点->最寄り隅ベクトル と 辺方向の Dot Product
 S10 確率的間引き      Random -> Larger Than -> Cull Pattern（Dot でバイアス）
 S11 自由端の除去      End Points -> Cull Duplicates(Valence) -> List Item -> Cull Pattern
 S12 出力             段位別に 3 系統へ分けて Bake

重要: グラフ探索（最短経路・流量集計）は標準コンポーネントに存在しないため、
      「樹状の階層」は S9 の幾何プロキシ（最寄り支点方向との整列度）で代用する。
"""

import math
import random
from collections import defaultdict

X0, X1 = -3875.0, 3875.0
Y0, Y1 = -1309.5, 1309.5
CORNERS = [(X0, Y0), (X1, Y0), (X1, Y1), (X0, Y1)]


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


# ---------------------------------------------------------------- S4 Populate 2D
def populate2d(n, seed, relax=14):
    """Populate 2D 相当。一様乱数 + Lloyd 風の反発緩和で青色雑音化。"""
    rng = random.Random(seed)
    pts = [(X0 + rng.random() * (X1 - X0), Y0 + rng.random() * (Y1 - Y0)) for _ in range(n)]
    target = math.sqrt((X1 - X0) * (Y1 - Y0) / n) * 0.92
    for _ in range(relax):
        grid = defaultdict(list)
        for i, p in enumerate(pts):
            grid[(int(p[0] // target), int(p[1] // target))].append(i)
        new = list(pts)
        for i, p in enumerate(pts):
            dx = dy = 0.0
            gx, gy = int(p[0] // target), int(p[1] // target)
            for a in range(gx - 1, gx + 2):
                for b in range(gy - 1, gy + 2):
                    for j in grid.get((a, b), ()):
                        if j == i:
                            continue
                        d = dist(p, pts[j])
                        if 1e-6 < d < target:
                            f = (target - d) / target
                            dx += (p[0] - pts[j][0]) / d * f * target * 0.5
                            dy += (p[1] - pts[j][1]) / d * f * target * 0.5
            new[i] = (min(max(p[0] + dx, X0 + 1), X1 - 1),
                      min(max(p[1] + dy, Y0 + 1), Y1 - 1))
        pts = new
    return pts


# ---------------------------------------------------------------- S2/S3 幹
def trunks(cross_ox, cross_oy):
    cx = 0.5 * (X0 + X1) + cross_ox * 0.5 * (X1 - X0)
    cy = 0.5 * (Y0 + Y1) + cross_oy * 0.5 * (Y1 - Y0)
    arms = [("diagonal", [c, (cx, cy)]) for c in CORNERS]
    peri = [("perimeter", [CORNERS[i], CORNERS[(i + 1) % 4]]) for i in range(4)]
    return peri + arms


def divide_jittered(a, b, step, jitter, rng, keep_ends=True):
    """Divide Curve + Random 相当。両端は必ず残す。"""
    L = dist(a, b)
    n = max(1, int(round(L / step)))
    out = []
    for k in range(n + 1):
        t = k / n
        if 0 < k < n:
            t += (rng.random() * 2 - 1) * jitter / n
            t = min(max(t, 0.02), 0.98)
        if not keep_ends and k in (0, n):
            continue
        out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
    return out


# ---------------------------------------------------------------- S6 Delaunay
def delaunay_edges(pts):
    n = len(pts)
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
    d = max(max(xs) - min(xs), max(ys) - min(ys)) * 12.0
    P = list(pts) + [(cx - d, cy - d), (cx + d, cy - d), (cx, cy + d)]

    def orient(a, b, c):
        return ((P[b][0] - P[a][0]) * (P[c][1] - P[a][1])
                - (P[b][1] - P[a][1]) * (P[c][0] - P[a][0]))

    def ccw(t):
        a, b, c = t
        return (a, b, c) if orient(a, b, c) > 0 else (a, c, b)

    def in_circum(t, p):
        a, b, c = t
        ax, ay = P[a][0] - P[p][0], P[a][1] - P[p][1]
        bx, by = P[b][0] - P[p][0], P[b][1] - P[p][1]
        cx_, cy_ = P[c][0] - P[p][0], P[c][1] - P[p][1]
        return ((ax * ax + ay * ay) * (bx * cy_ - cx_ * by)
                - (bx * bx + by * by) * (ax * cy_ - cx_ * ay)
                + (cx_ * cx_ + cy_ * cy_) * (ax * by - bx * ay)) > 0

    tris = [ccw((n, n + 1, n + 2))]
    for p in range(n):
        bad, good = [], []
        for t in tris:
            (bad if in_circum(t, p) else good).append(t)
        border = defaultdict(int)
        for a, b, c in bad:
            for e in ((a, b), (b, c), (c, a)):
                border[tuple(sorted(e))] += 1
        tris = good
        for e, cnt in border.items():
            if cnt == 1:
                tris.append(ccw((e[0], e[1], p)))
    E = set()
    for a, b, c in tris:
        if max(a, b, c) >= n:
            continue
        for u, v in ((a, b), (b, c), (c, a)):
            E.add((min(u, v), max(u, v)))
    return E


# ---------------------------------------------------------------- 本体
def build(cfg, out_svg, title):
    rng = random.Random(cfg["seed"])

    # --- S2/S3 幹とその上の節点 --------------------------------------
    chains = trunks(cfg["cross_ox"], cfg["cross_oy"])
    node = {}          # 座標(丸め) -> index
    pts, kinds = [], []

    def push(p, kind):
        k = (round(p[0], 2), round(p[1], 2))
        if k in node:
            return node[k]
        node[k] = len(pts)
        pts.append(p)
        kinds.append(kind)
        return node[k]

    for c in CORNERS:
        push(c, "corner")

    skel_pairs = set()
    for kind, (a, b) in chains:
        ids = [push(p, kind) for p in
               divide_jittered(a, b, cfg["trunk_step"], cfg["trunk_jitter"], rng)]
        for u, v in zip(ids, ids[1:]):
            if u != v:
                skel_pairs.add((min(u, v), max(u, v)))

    # --- S4 Populate 2D ------------------------------------------------
    raw = populate2d(cfg["pop_count"], cfg["seed"])

    # --- S5 密度勾配で間引く（隅に近いほど残す）------------------------
    d_ref = 0.5 * math.hypot(X1 - X0, Y1 - Y0)
    for p in raw:
        d = min(dist(p, c) for c in CORNERS)
        t = min(1.0, d / d_ref) ** cfg["density_exp"]
        keep_p = cfg["keep_near"] + (cfg["keep_far"] - cfg["keep_near"]) * t
        if rng.random() > keep_p:
            continue
        if min((dist(p, q) for q in pts), default=1e9) < cfg["len_min"]:
            continue
        push(p, "inner")

    # --- S6 Delaunay + 幹の辺を必ず含める -------------------------------
    E = delaunay_edges(pts) | skel_pairs
    edges = sorted(E)
    is_skel = [e in skel_pairs for e in edges]

    # --- S8 長さフィルタ ------------------------------------------------
    keep = [True] * len(edges)
    for i, (a, b) in enumerate(edges):
        if is_skel[i]:
            continue
        L = dist(pts[a], pts[b])
        if L < cfg["len_min"] or L > cfg["len_max"]:
            keep[i] = False

    # --- S9/S10 段位（最寄り隅方向との整列度）で確率的に間引く -----------
    align = [0.0] * len(edges)
    for i, (a, b) in enumerate(edges):
        mx = 0.5 * (pts[a][0] + pts[b][0])
        my = 0.5 * (pts[a][1] + pts[b][1])
        c = min(CORNERS, key=lambda c: dist((mx, my), c))
        vx, vy = c[0] - mx, c[1] - my
        n1 = math.hypot(vx, vy) or 1.0
        ex, ey = pts[b][0] - pts[a][0], pts[b][1] - pts[a][1]
        n2 = math.hypot(ex, ey) or 1.0
        align[i] = abs((vx * ex + vy * ey) / (n1 * n2))
        if is_skel[i] or not keep[i]:
            continue
        p_keep = cfg["p_base"] + (cfg["p_align"] - cfg["p_base"]) * align[i] ** cfg["align_exp"]
        if rng.random() > p_keep:
            keep[i] = False

    # --- S11 自由端の除去（Cull Duplicates の Valence 相当を反復）--------
    passes = 0
    while True:
        val = defaultdict(int)
        for i, (a, b) in enumerate(edges):
            if keep[i]:
                val[a] += 1
                val[b] += 1
        dead = {u for u, v in val.items() if v == 1 and kinds[u] != "corner"}
        if not dead:
            break
        for i, (a, b) in enumerate(edges):
            if keep[i] and (a in dead or b in dead):
                keep[i] = False
        passes += 1
        if passes > 12:
            break

    # --- 統計 -----------------------------------------------------------
    live = [i for i in range(len(edges)) if keep[i]]
    val = defaultdict(int)
    for i in live:
        a, b = edges[i]
        val[a] += 1
        val[b] += 1
    used = [u for u in val if val[u] > 0]
    Ls = sorted(dist(pts[edges[i][0]], pts[edges[i][1]]) for i in live)
    v2 = sum(1 for u in used if val[u] == 2 and kinds[u] != "corner")
    stats = [
        "nodes %d   members %d   loops %d   free-end passes %d"
        % (len(used), len(live), len(live) - len(used) + 1, passes),
        "member len  min %.0f / med %.0f / max %.0f mm   total %.1f m"
        % (Ls[0], Ls[len(Ls) // 2], Ls[-1], sum(Ls) / 1000.0),
        "valence  min %d / max %d   valence-2 nodes %d   corner %s"
        % (min(val[u] for u in used), max(val[u] for u in used), v2,
           [val[node[(round(c[0], 2), round(c[1], 2))]] for c in CORNERS]),
    ]
    svg(out_svg, pts, edges, keep, align, is_skel, title, stats)
    print("### %s" % title)
    for s in stats:
        print("    " + s)
    print("    -> %s\n" % out_svg)


def svg(path, pts, edges, keep, align, is_skel, title, stats):
    pad = 380.0
    W = (X1 - X0) + 2 * pad
    H = (Y1 - Y0) + 2 * pad + 380

    def X(x):
        return x - X0 + pad

    def Y(y):
        return (Y1 - y) + pad

    L = ['<svg xmlns="http://www.w3.org/2000/svg" width="%.0f" height="%.0f" viewBox="0 0 %.0f %.0f">'
         % (W * 0.17, H * 0.17, W, H),
         '<rect width="%.0f" height="%.0f" fill="#faf8f4"/>' % (W, H),
         '<text x="%.0f" y="%.0f" font-family="sans-serif" font-size="88" fill="#222">%s</text>'
         % (pad, pad * 0.60, title)]
    live = [i for i in range(len(edges)) if keep[i]]
    for i in sorted(live, key=lambda k: (is_skel[k], align[k])):
        a, b = edges[i]
        t = 1.0 if is_skel[i] else align[i] ** 1.4
        L.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="rgb(%d,%d,%d)" '
                 'stroke-width="%.2f" stroke-linecap="round"/>'
                 % (X(pts[a][0]), Y(pts[a][1]), X(pts[b][0]), Y(pts[b][1]),
                    int(160 - 98 * t), int(172 - 110 * t), int(150 - 102 * t), 1.6 + 8.4 * t))
    for c in CORNERS:
        L.append('<circle cx="%.1f" cy="%.1f" r="46" fill="none" stroke="#b03a2e" stroke-width="11"/>'
                 % (X(c[0]), Y(c[1])))
    ty = Y(Y0) + 130
    for s in stats:
        L.append('<text x="%.0f" y="%.0f" font-family="monospace" font-size="56" fill="#444">%s</text>'
                 % (pad, ty, s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")))
        ty += 72
    L.append('</svg>')
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


BASE = dict(
    seed=4,
    cross_ox=0.14, cross_oy=-0.22,
    trunk_step=520.0, trunk_jitter=0.55,
    pop_count=220,
    density_exp=0.85, keep_near=1.0, keep_far=0.55,
    len_min=240.0, len_max=1150.0,
    p_base=0.30, p_align=0.95, align_exp=1.6,
)

if __name__ == "__main__":
    import copy
    import sys
    outdir = sys.argv[1] if len(sys.argv) > 1 else "."
    for name, over in [
        ("S1", dict(seed=4)),
        ("S2", dict(seed=11, pop_count=300, p_base=0.24, align_exp=2.0, trunk_step=470)),
        ("S3", dict(seed=19, pop_count=170, p_base=0.36, align_exp=1.2, trunk_step=600)),
    ]:
        cfg = copy.deepcopy(BASE)
        cfg.update(over)
        build(cfg, "%s/std_%s.svg" % (outdir, name), "standard-component net  %s (seed %d)" % (name, cfg["seed"]))

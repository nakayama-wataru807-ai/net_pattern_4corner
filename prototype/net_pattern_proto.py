#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
net_pattern_proto.py
====================
4隅支持ケーブルネットの「樹状（葉脈状）」パターン生成プロトタイプ。

目的:
  Grasshopper / ghPython へ移植する前に、アルゴリズムの妥当性と
  出来上がるパターンの見た目を WSL 上の素の Python3 で検証する。
  （numpy / scipy / matplotlib 不使用。SVG を直接出力。）

パイプライン:
  NET-01  骨格生成      外周4辺 + 対角2本（交点は中心からオフセット＝対称性を壊す）
  NET-02  節点散布      可変半径ポアソンディスク（力の集中する隅ほど密）
  NET-03  候補辺        Delaunay 三角形分割（Bowyer-Watson）
  NET-04  幹の抽出      4隅を多点ソースとする Dijkstra + 流量バンドリング反復
  NET-05  吻合(loop)    枝どうしを結ぶ弦を追加し閉ループ化（自由端ゼロ）
  NET-06  張力可能性    各節点の辺方向が平面を正に張るか検査 → 不足分を補填
  NET-07  形状決定      力密度法(FDM)で平面(x,y)と鉛直(z)を解く
  NET-08  部材力        T = q * L → PE ライン号数の割付
  NET-09  出力          SVG / 統計

構造的な前提:
  * 支持は 4 隅のみ。外周ワイヤも PE ラインであり支点ではない
    （＝最短経路は「最寄りの長辺」ではなく「最寄りの隅」へ向かう）。
  * 平面 FDM で固定するのも 4 隅のみ。外周は内側へ弓なりに引き込まれる。
    引き込み量は外周の張力 T_ref で制御する。
  * 力密度は q = T / L0 として与える（＝段位ごとに張力一定）。
    こうすると設計形状がほぼ釣合形状になり、緩和で部材長が壊れない。
  * 荷重は内部節点に等分（合計 W_total）。ネット自重は無視。
"""

import math
import random
import heapq
from collections import defaultdict

# =====================================================================
# 0. 設定
# =====================================================================

CONFIG = dict(
    # --- 敷地（Rhino 上の長方形。単位 mm）---------------------------
    x_min=-3875.0, x_max=3875.0,
    y_min=-1309.5, y_max=1309.5,

    # --- 骨格 NET-01 -------------------------------------------------
    use_diagonals=True,
    cross_offset_x=0.14,   # 対角交点を中心から X 方向へ（半幅比）ずらす → 左右非対称化
    cross_offset_y=-0.22,  # 同 Y 方向（半高比）                      → 上下非対称化
    skeleton_jitter=0.28,  # 骨格節点間隔のばらつき [0-1]

    # --- 節点密度 NET-02 ---------------------------------------------
    len_min=250.0,         # 編み作業上の最小部材長 [mm]
    len_max=900.0,         # 目標最大部材長 [mm]
    r_near=270.0,          # 隅（力が集中する側）の節点間隔 [mm]
    r_far=560.0,           # 隅から遠い側の節点間隔 [mm]
    density_exp=0.85,      # 密度勾配の効き（大きいほど隅だけ密）
    quad_asym=0.26,        # 象限ごとの密度ばらつき（左右上下対称性を壊す）
    noise_amp=0.22,        # 低周波ノイズによる密度ゆらぎ
    noise_cells=3.5,       # ノイズの周期（帯の長辺あたりのセル数）
    dart_factor=90,        # ダート投擲回数 = dart_factor * 予想節点数

    # --- 幹の抽出 NET-04 ---------------------------------------------
    bundle_iter=12,        # 流量バンドリング反復回数
    bundle_beta=2.4,       # 既存流量による辺コスト割引の強さ
    trunk_discount=0.55,   # 骨格（対角・外周）辺のコスト割引 → 幹になりやすく

    # --- 吻合 NET-05 -------------------------------------------------
    loop_ratio=0.40,       # 木以外の Delaunay 辺のうち採用する割合
    loop_min_sep=3,        # 木上の距離がこれ以上離れた節点同士のみ結ぶ
    max_valence=6,         # 1 節点あたりの最大接続本数（編み作業性）

    # --- 形状決定 NET-07 ---------------------------------------------
    T_ref=60.0,            # 主脈（外周・対角）の張力 [N]（自動スケール前の基準）
    t_flow_exp=0.50,       # 内部辺: T ∝ (flow/flowmax)^exp
    t_min_ratio=0.14,      # 最も細い辺の張力比（下限）
    target_sag=380.0,      # 目標最大たわみ [mm]（満たすよう T 全体を自動調整）
    relax_iter=6000,
    relax_blend=1.0,       # 1.0 = 完全緩和 / 0 = 設計形状のまま
    # 平面緩和で固定する節点:
    #   "frame"   外周節点も固定 = 外周に剛な枠／桟がある前提。矩形を保つ
    #   "corners" 4 隅のみ固定   = 外周も PE ラインという物理的に純粋な条件。
    #                             外周は内側へはらみ、全体がレンズ（葉）形になる
    plan_fix="frame",

    # --- 荷重 ----------------------------------------------------------
    W_total=98.1,          # 10 kgf = 98.1 N（内部節点に等分）

    # --- 乱数 ----------------------------------------------------------
    seed=1,
)

# PE ライン規格（8 本編み目安。号数 -> (直径 mm, 直線強力 N)）
PE_TABLE = [
    ("PE #0.6", 0.128,  59.0),
    ("PE #0.8", 0.148,  78.0),
    ("PE #1.0", 0.165,  98.0),
    ("PE #1.5", 0.205, 132.0),
    ("PE #2",   0.235, 157.0),
    ("PE #3",   0.285, 216.0),
    ("PE #4",   0.330, 265.0),
    ("PE #6",   0.405, 392.0),
    ("PE #8",   0.470, 490.0),
    ("PE #10",  0.520, 588.0),
]
KNOT_EFF = 0.55      # 結節による強度低下
SAFETY = 3.0         # 安全率（UHMWPE のクリープを見込む）


# =====================================================================
# 1. ユーティリティ
# =====================================================================

class ValueNoise2D(object):
    """格子上の乱数を平滑補間する低周波ノイズ。numpy 不要。"""

    def __init__(self, nx, ny, seed):
        rng = random.Random(seed)
        self.nx, self.ny = nx, ny
        self.g = [[rng.random() for _ in range(ny + 1)] for _ in range(nx + 1)]

    @staticmethod
    def _fade(t):
        return t * t * (3.0 - 2.0 * t)

    def at(self, u, v):
        u = min(max(u, 0.0), 0.9999) * self.nx
        v = min(max(v, 0.0), 0.9999) * self.ny
        i, j = int(u), int(v)
        fu, fv = self._fade(u - i), self._fade(v - j)
        a = self.g[i][j] * (1 - fu) + self.g[i + 1][j] * fu
        b = self.g[i][j + 1] * (1 - fu) + self.g[i + 1][j + 1] * fu
        return a * (1 - fv) + b * fv


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def seg_intersect(p1, p2, p3, p4, eps=1e-9):
    """線分 p1p2 と p3p4 が内部で交差するか。端点共有は False。"""
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    d1, d2 = cross(p3, p4, p1), cross(p3, p4, p2)
    d3, d4 = cross(p1, p2, p3), cross(p1, p2, p4)
    if abs(d1) < eps or abs(d2) < eps or abs(d3) < eps or abs(d4) < eps:
        return False
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))


# =====================================================================
# 2. NET-01  骨格生成
# =====================================================================

def build_skeleton(cfg):
    x0, x1 = cfg["x_min"], cfg["x_max"]
    y0, y1 = cfg["y_min"], cfg["y_max"]
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]

    chains = [("perimeter", [corners[i], corners[(i + 1) % 4]]) for i in range(4)]

    if cfg["use_diagonals"]:
        cx = 0.5 * (x0 + x1) + cfg["cross_offset_x"] * 0.5 * (x1 - x0)
        cy = 0.5 * (y0 + y1) + cfg["cross_offset_y"] * 0.5 * (y1 - y0)
        cross = (cx, cy)
        chains.append(("diagonal", [corners[0], cross, corners[2]]))
        chains.append(("diagonal", [corners[1], cross, corners[3]]))
    return corners, chains


# =====================================================================
# 3. NET-02  可変半径ポアソンディスク（ダート投擲）
# =====================================================================

class DensityField(object):
    """節点間隔 r(x, y) を返す場。隅に近いほど小さい（＝密）。"""

    def __init__(self, cfg, corners, rng):
        self.cfg = cfg
        self.corners = corners
        self.x0, self.x1 = cfg["x_min"], cfg["x_max"]
        self.y0, self.y1 = cfg["y_min"], cfg["y_max"]
        w, h = self.x1 - self.x0, self.y1 - self.y0
        self.d_ref = 0.5 * math.hypot(w, h)
        n = max(2, int(cfg["noise_cells"]))
        self.noise = ValueNoise2D(n, max(2, int(n * h / w) + 1), cfg["seed"] * 977 + 13)
        self.quad = [1.0 + cfg["quad_asym"] * (rng.random() * 2 - 1) for _ in range(4)]
        self.r_max = max(cfg["r_near"], cfg["r_far"]) * (1 + cfg["quad_asym"]) * (1 + cfg["noise_amp"])

    def r_at(self, x, y):
        cfg = self.cfg
        d = min(dist((x, y), c) for c in self.corners)
        t = min(1.0, d / self.d_ref) ** cfg["density_exp"]
        r = cfg["r_near"] + (cfg["r_far"] - cfg["r_near"]) * t
        qi = ((0 if x < 0.5 * (self.x0 + self.x1) else 1)
              + (0 if y < 0.5 * (self.y0 + self.y1) else 2))
        r *= self.quad[qi]
        u = (x - self.x0) / (self.x1 - self.x0)
        v = (y - self.y0) / (self.y1 - self.y0)
        r *= 1.0 + cfg["noise_amp"] * (self.noise.at(u, v) * 2 - 1)
        return max(cfg["len_min"], r)


class PointSet(object):
    """空間ハッシュ付きの点集合。可変半径の排他判定を行う。"""

    def __init__(self, cell):
        self.cell = cell
        self.pts, self.rad = [], []
        self.grid = defaultdict(list)

    def _key(self, x, y):
        return (int(math.floor(x / self.cell)), int(math.floor(y / self.cell)))

    def add(self, x, y, r):
        i = len(self.pts)
        self.pts.append((x, y))
        self.rad.append(r)
        self.grid[self._key(x, y)].append(i)
        return i

    def ok(self, x, y, r, r_max):
        span = int(math.ceil(max(r, r_max) / self.cell)) + 1
        gx, gy = self._key(x, y)
        for a in range(gx - span, gx + span + 1):
            for b in range(gy - span, gy + span + 1):
                for j in self.grid.get((a, b), ()):
                    px, py = self.pts[j]
                    lim = max(r, self.rad[j])
                    if (px - x) ** 2 + (py - y) ** 2 < lim * lim:
                        return False
        return True


def sample_points(cfg, corners, chains, field, rng):
    """骨格節点を先に確定し、その後で内部をダート投擲で埋める。"""
    r_max = field.r_max
    ps = PointSet(cell=cfg["len_min"] * 0.75)
    kinds = []

    corner_ids = {}
    for c in corners:
        i = ps.add(c[0], c[1], field.r_at(*c) * 0.9)
        kinds.append("corner")
        corner_ids[(round(c[0], 3), round(c[1], 3))] = i

    # --- 骨格線上に節点を打つ（間隔は密度場に従い、最小/最大長でクランプ）---
    chain_node_ids = []
    for kind, poly in chains:
        ids = []
        for s in range(len(poly) - 1):
            a, b = poly[s], poly[s + 1]
            if s == 0:
                ids.append(corner_ids[(round(a[0], 3), round(a[1], 3))])
            L = dist(a, b)
            t = 0.0
            while True:
                u = t / L
                mx, my = a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u
                step = field.r_at(mx, my) * (1.0 + cfg["skeleton_jitter"] * (rng.random() * 2 - 1))
                step = min(max(step, cfg["len_min"]), cfg["len_max"])
                t += step
                if t >= L - 0.5 * cfg["len_min"]:
                    break
                u = t / L
                x, y = a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u
                ids.append(ps.add(x, y, max(cfg["len_min"], field.r_at(x, y) * 0.8)))
                kinds.append(kind)
            key = (round(b[0], 3), round(b[1], 3))
            if key in corner_ids:
                ids.append(corner_ids[key])
            else:                                    # 対角の折れ点
                ids.append(ps.add(b[0], b[1], max(cfg["len_min"], field.r_at(*b) * 0.8)))
                kinds.append(kind)
        chain_node_ids.append((kind, ids))

    # --- 内部をダート投擲で埋める ---
    x0, x1 = cfg["x_min"], cfg["x_max"]
    y0, y1 = cfg["y_min"], cfg["y_max"]
    area = (x1 - x0) * (y1 - y0)
    r_avg = 0.5 * (cfg["r_near"] + cfg["r_far"])
    expected = int(area / (0.75 * r_avg * r_avg))
    m = cfg["len_min"] * 0.55                       # 外周からの離れ
    for _ in range(cfg["dart_factor"] * expected):
        x = x0 + m + rng.random() * (x1 - x0 - 2 * m)
        y = y0 + m + rng.random() * (y1 - y0 - 2 * m)
        r = field.r_at(x, y)
        if ps.ok(x, y, r, r_max):
            ps.add(x, y, r)
            kinds.append("inner")

    return ps.pts, kinds, chain_node_ids


# =====================================================================
# 4. NET-03  Delaunay（Bowyer-Watson）
# =====================================================================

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

    edges = set()
    for a, b, c in tris:
        if a >= n or b >= n or c >= n:
            continue
        for u, v in ((a, b), (b, c), (c, a)):
            edges.add((min(u, v), max(u, v)))
    return edges


# =====================================================================
# 5. NET-04  幹の抽出（多点 Dijkstra + 流量バンドリング）
# =====================================================================

def shortest_path_tree(n, adj, sources, cost):
    INF = float("inf")
    dist_ = [INF] * n
    parent = [-1] * n
    pq = []
    for s in sources:
        dist_[s] = 0.0
        heapq.heappush(pq, (0.0, s))
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist_[u] + 1e-9:
            continue
        for v, eid in adj[u]:
            nd = d + cost[eid]
            if nd < dist_[v] - 1e-9:
                dist_[v] = nd
                parent[v] = eid
                heapq.heappush(pq, (nd, v))
    return dist_, parent


def accumulate_flow(n, edges, dist_, parent, load):
    """木を葉から根へ辿り、各辺の通過荷重（流量）を積み上げる。"""
    flow = [0.0] * len(edges)
    acc = list(load)
    for u in sorted(range(n), key=lambda i: -dist_[i]):
        eid = parent[u]
        if eid < 0:
            continue
        a, b = edges[eid]
        flow[eid] += acc[u]
        acc[b if a == u else a] += acc[u]
    return flow


def extract_trunks(cfg, pts, edges, adj, sources, load, is_skeleton):
    """流量バンドリング反復。既に流れている辺を安くして幹に束ねる。"""
    n = len(pts)
    base = [dist(pts[a], pts[b]) for a, b in edges]
    cost = [L * (cfg["trunk_discount"] if is_skeleton[i] else 1.0) for i, L in enumerate(base)]
    for _ in range(cfg["bundle_iter"]):
        dist_, parent = shortest_path_tree(n, adj, sources, cost)
        flow = accumulate_flow(n, edges, dist_, parent, load)
        fmax = max(flow) or 1.0
        for i, L in enumerate(base):
            disc = cfg["trunk_discount"] if is_skeleton[i] else 1.0
            cost[i] = L * disc / (1.0 + cfg["bundle_beta"] * (flow[i] / fmax) ** 0.5)
    dist_, parent = shortest_path_tree(n, adj, sources, cost)
    flow = accumulate_flow(n, edges, dist_, parent, load)
    return dist_, parent, flow, base


# =====================================================================
# 6. NET-05 / NET-06  吻合と張力可能性の担保
# =====================================================================

def path_to_root(u, edges, parent, limit=80):
    p = [u]
    for _ in range(limit):
        eid = parent[u]
        if eid < 0:
            break
        a, b = edges[eid]
        u = b if a == u else a
        p.append(u)
    return p


def tree_separation(u, v, edges, parent):
    pu = path_to_root(u, edges, parent)
    pv = path_to_root(v, edges, parent)
    su = {x: i for i, x in enumerate(pu)}
    for j, x in enumerate(pv):
        if x in su:
            return su[x] + j
    return 999


def add_loops(cfg, pts, edges, in_tree, parent, kinds, rng):
    """木以外の Delaunay 辺から弦を選んで閉ループを作り、自由端を消す。"""
    n = len(pts)
    keep = list(in_tree)
    val = [0] * n
    for i, (a, b) in enumerate(edges):
        if keep[i]:
            val[a] += 1
            val[b] += 1

    by_node = defaultdict(list)
    for i, (a, b) in enumerate(edges):
        by_node[a].append((i, b))
        by_node[b].append((i, a))

    cand = sorted((dist(pts[a], pts[b]), i, a, b)
                  for i, (a, b) in enumerate(edges) if not keep[i])

    # (1) 確率的に弦を採用
    for L, i, a, b in cand:
        if L < cfg["len_min"] or L > cfg["len_max"] * 1.6:
            continue
        if val[a] >= cfg["max_valence"] or val[b] >= cfg["max_valence"]:
            continue
        if tree_separation(a, b, edges, parent) < cfg["loop_min_sep"]:
            continue
        if rng.random() > cfg["loop_ratio"]:
            continue
        keep[i] = True
        val[a] += 1
        val[b] += 1

    # (2) 張力可能性: 荷重を受ける節点の辺方向が平面を正に張ること
    #     ＝ 方向の角度ギャップ < 180°。隅と外周は骨格ケーブルで支えられるので除外。
    fixed, unresolved = 0, 0
    for u in range(n):
        if kinds[u] in ("corner", "perimeter"):
            continue
        for _ in range(4):
            dirs = sorted(math.atan2(pts[v][1] - pts[u][1], pts[v][0] - pts[u][0])
                          for i, v in by_node[u] if keep[i])
            mid = None
            if len(dirs) >= 3:
                gaps = [(dirs[(j + 1) % len(dirs)] - dirs[j]) % math.tau for j in range(len(dirs))]
                gmax = max(gaps)
                if gmax < math.pi - 1e-6:
                    break
                mid = (dirs[gaps.index(gmax)] + gmax * 0.5) % math.tau
            best, bscore = None, -1e18
            for i, v in by_node[u]:
                if keep[i] or val[v] >= cfg["max_valence"]:
                    continue
                ang = math.atan2(pts[v][1] - pts[u][1], pts[v][0] - pts[u][0])
                score = 1.0 if mid is None else math.cos(ang - mid)
                if score > bscore:
                    best, bscore = i, score
            if best is None:
                unresolved += 1
                break
            a, b = edges[best]
            keep[best] = True
            val[a] += 1
            val[b] += 1
            fixed += 1

    # (3) 自由端（次数 1）の除去
    changed = True
    while changed:
        changed = False
        for u in range(n):
            if kinds[u] == "corner":
                continue
            live = [i for i, v in by_node[u] if keep[i]]
            if len(live) == 1:
                keep[live[0]] = False
                a, b = edges[live[0]]
                val[a] -= 1
                val[b] -= 1
                changed = True
    return keep, fixed, unresolved


# =====================================================================
# 7. NET-07  力密度法による形状決定
# =====================================================================

def assign_T(cfg, edges, keep, flow, edge_kind):
    """段位（流量）に応じた張力を割り当てる。T_ref が主脈の張力。"""
    fmax = max((flow[i] for i in range(len(edges)) if keep[i]), default=1.0) or 1.0
    T = [0.0] * len(edges)
    for i in range(len(edges)):
        if not keep[i]:
            continue
        ratio = max(flow[i] / fmax, cfg["t_min_ratio"]) ** cfg["t_flow_exp"]
        if edge_kind[i] in ("perimeter", "diagonal"):
            ratio = max(ratio, 1.0)
        T[i] = cfg["T_ref"] * ratio
    return T


def _neighbors(edges, keep, q):
    nb = defaultdict(list)
    for i, (a, b) in enumerate(edges):
        if keep[i]:
            nb[a].append((b, q[i]))
            nb[b].append((a, q[i]))
    return nb


def fdm_plan(cfg, pts, edges, keep, q, fixed_ids):
    """平面 (x, y) を力密度で緩和（Tutte 埋め込み）→ 全辺引張が成立する配置。"""
    n = len(pts)
    nb = _neighbors(edges, keep, q)
    X = [p[0] for p in pts]
    Y = [p[1] for p in pts]
    free = [u for u in range(n) if u not in fixed_ids and nb[u]]
    for _ in range(cfg["relax_iter"]):
        shift = 0.0
        for u in free:
            sw = sx = sy = 0.0
            for v, w in nb[u]:
                sw += w
                sx += w * X[v]
                sy += w * Y[v]
            nx_, ny_ = sx / sw, sy / sw
            shift = max(shift, abs(nx_ - X[u]) + abs(ny_ - Y[u]))
            X[u], Y[u] = nx_, ny_
        if shift < 1e-4:
            break
    bl = cfg["relax_blend"]
    return [(pts[u][0] * (1 - bl) + X[u] * bl,
             pts[u][1] * (1 - bl) + Y[u] * bl) for u in range(n)]


def fdm_z(cfg, edges, keep, q, fixed_ids, load, scale, n):
    nb = _neighbors(edges, keep, [w * scale for w in q])
    Z = [0.0] * n
    free = [u for u in range(n) if u not in fixed_ids and nb[u]]
    for _ in range(cfg["relax_iter"]):
        shift = 0.0
        for u in free:
            sw = sz = 0.0
            for v, w in nb[u]:
                sw += w
                sz += w * Z[v]
            nz = (sz - load[u]) / sw
            shift = max(shift, abs(nz - Z[u]))
            Z[u] = nz
        if shift < 1e-5:
            break
    return Z


def solve_for_sag(cfg, edges, keep, q, fixed_ids, load, n):
    """目標たわみを満たす全体張力スケールを求める（sag ∝ 1/T）。"""
    target = cfg["target_sag"]
    s = 1.0
    Z = fdm_z(cfg, edges, keep, q, fixed_ids, load, s, n)
    sag = -min(Z)
    for _ in range(40):
        if sag <= 1e-9:
            break
        s *= sag / target
        Z = fdm_z(cfg, edges, keep, q, fixed_ids, load, s, n)
        sag = -min(Z)
        if abs(sag - target) / target < 0.005:
            break
    return s, Z, sag


def pick_pe(T):
    need = T * SAFETY / KNOT_EFF
    for name, dia, br in PE_TABLE:
        if br >= need:
            return name, dia, br
    return PE_TABLE[-1][0] + " 超", PE_TABLE[-1][1], PE_TABLE[-1][2]


# =====================================================================
# 8. NET-09  SVG 出力
# =====================================================================

def to_svg(path, cfg, pts2, edges, keep, flow, corners, title, stats):
    x0, x1 = cfg["x_min"], cfg["x_max"]
    y0, y1 = cfg["y_min"], cfg["y_max"]
    pad = 380.0
    W = (x1 - x0) + 2 * pad
    H = (y1 - y0) + 2 * pad + 560

    def X(x):
        return x - x0 + pad

    def Y(y):
        return (y1 - y) + pad

    live = [i for i in range(len(edges)) if keep[i]]
    fmax = max((flow[i] for i in live), default=1.0) or 1.0

    L = ['<svg xmlns="http://www.w3.org/2000/svg" width="%.0f" height="%.0f" '
         'viewBox="0 0 %.0f %.0f">' % (W * 0.17, H * 0.17, W, H),
         '<rect width="%.0f" height="%.0f" fill="#faf8f4"/>' % (W, H),
         '<text x="%.0f" y="%.0f" font-family="sans-serif" font-size="88" fill="#222">%s</text>'
         % (pad, pad * 0.60, title),
         '<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" fill="none" stroke="#cfc8bb" '
         'stroke-width="4" stroke-dasharray="30,18"/>' % (X(x0), Y(y1), x1 - x0, y1 - y0)]

    for i in sorted(live, key=lambda k: flow[k]):
        a, b = edges[i]
        t = (flow[i] / fmax) ** 0.34
        L.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="rgb(%d,%d,%d)" '
                 'stroke-width="%.2f" stroke-linecap="round"/>'
                 % (X(pts2[a][0]), Y(pts2[a][1]), X(pts2[b][0]), Y(pts2[b][1]),
                    int(158 - 96 * t), int(170 - 108 * t), int(148 - 100 * t), 1.5 + 9.5 * t))
    for c in corners:
        L.append('<circle cx="%.1f" cy="%.1f" r="46" fill="none" stroke="#b03a2e" '
                 'stroke-width="11"/>' % (X(c[0]), Y(c[1])))
    ty = Y(y0) + 130
    for line in stats:
        esc = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        L.append('<text x="%.0f" y="%.0f" font-family="monospace" font-size="56" fill="#444">%s</text>'
                 % (pad, ty, esc))
        ty += 72
    L.append('</svg>')
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


# =====================================================================
# 9. メイン
# =====================================================================

def generate(cfg, out_svg, title):
    rng = random.Random(cfg["seed"])

    corners, chains = build_skeleton(cfg)                            # NET-01
    field = DensityField(cfg, corners, rng)
    pts, kinds, chain_ids = sample_points(cfg, corners, chains, field, rng)   # NET-02
    n = len(pts)
    edges_set = delaunay_edges(pts)                                  # NET-03

    # 骨格辺を明示的に追加し、それを横切る Delaunay 辺は捨てる
    skel_pairs, skel_segs = set(), []
    for kind, ids in chain_ids:
        for a, b in zip(ids, ids[1:]):
            if a != b:
                skel_pairs.add((min(a, b), max(a, b)))
                skel_segs.append((pts[a], pts[b]))
    edges_set |= skel_pairs
    edges = [e for e in sorted(edges_set)
             if e in skel_pairs
             or not any(seg_intersect(pts[e[0]], pts[e[1]], s1, s2) for s1, s2 in skel_segs)]

    eidx = {e: i for i, e in enumerate(edges)}
    is_skeleton = [False] * len(edges)
    edge_kind = ["inner"] * len(edges)
    for kind, ids in chain_ids:
        for a, b in zip(ids, ids[1:]):
            k = (min(a, b), max(a, b))
            if k in eidx:
                is_skeleton[eidx[k]] = True
                edge_kind[eidx[k]] = kind

    adj = defaultdict(list)
    for i, (a, b) in enumerate(edges):
        adj[a].append((b, i))
        adj[b].append((a, i))

    inner = [u for u in range(n) if kinds[u] == "inner"]
    w = cfg["W_total"] / max(1, len(inner))
    load = [w if kinds[u] == "inner" else 0.0 for u in range(n)]
    sources = [u for u in range(n) if kinds[u] == "corner"]

    dist_, parent, flow, base_len = extract_trunks(                  # NET-04
        cfg, pts, edges, adj, sources, load, is_skeleton)
    in_tree = [False] * len(edges)
    for u in range(n):
        if parent[u] >= 0:
            in_tree[parent[u]] = True

    keep, fixed_cnt, unresolved = add_loops(                          # NET-05/06
        cfg, pts, edges, in_tree, parent, kinds, rng)

    # 最終トポロジで流量を再計算
    adj2 = defaultdict(list)
    for i, (a, b) in enumerate(edges):
        if keep[i]:
            adj2[a].append((b, i))
            adj2[b].append((a, i))
    d2, p2 = shortest_path_tree(n, adj2, sources, base_len)
    flow = accumulate_flow(n, edges, d2, p2, load)

    T0 = assign_T(cfg, edges, keep, flow, edge_kind)                  # NET-07
    q = [(T0[i] / base_len[i] if keep[i] and base_len[i] > 1e-9 else 0.0)
         for i in range(len(edges))]
    corner_ids = set(sources)
    plan_fixed = (corner_ids | {u for u in range(n) if kinds[u] == "perimeter"}
                  if cfg["plan_fix"] == "frame" else corner_ids)
    pts2 = fdm_plan(cfg, pts, edges, keep, q, plan_fixed)
    scale, Z, sag = solve_for_sag(cfg, edges, keep, q, corner_ids, load, n)

    # NET-08  部材長・張力
    live = [i for i in range(len(edges)) if keep[i]]
    L3, Tn = {}, {}
    for i in live:
        a, b = edges[i]
        L3[i] = math.sqrt((pts2[a][0] - pts2[b][0]) ** 2
                          + (pts2[a][1] - pts2[b][1]) ** 2 + (Z[a] - Z[b]) ** 2)
        Tn[i] = q[i] * scale * L3[i]
    Ls = sorted(L3.values())
    Tmax = max(Tn.values())
    T_trunk = max((Tn[i] for i in live if edge_kind[i] != "inner"), default=0.0)
    T_inner = max((Tn[i] for i in live if edge_kind[i] == "inner"), default=0.0)

    # 外周の内側へのはらみ（矩形辺からの垂直距離）
    bow = 0.0
    for u in range(n):
        if kinds[u] == "perimeter":
            x, y = pts2[u]
            bow = max(bow, min(x - cfg["x_min"], cfg["x_max"] - x,
                               y - cfg["y_min"], cfg["y_max"] - y))

    # 隅の反力
    Rh = Rv = 0.0
    inc = defaultdict(list)
    for i in live:
        a, b = edges[i]
        inc[a].append((b, i))
        inc[b].append((a, i))
    for s in sources:
        fx = fy = fz = 0.0
        for o, i in inc[s]:
            k = q[i] * scale
            fx += k * (pts2[o][0] - pts2[s][0])
            fy += k * (pts2[o][1] - pts2[s][1])
            fz += k * (Z[o] - Z[s])
        Rh = max(Rh, math.hypot(fx, fy))
        Rv = max(Rv, abs(fz))

    # 外周を直線に保つために必要な面内拘束（plan_fix="frame" のときの残差）。
    # これが外周ワイヤ／枠が受け持つべき内向きの引き込み力。
    resid_max = resid_sum = 0.0
    for u in range(n):
        if kinds[u] != "perimeter":
            continue
        fx = fy = 0.0
        for o, i in inc[u]:
            k = q[i] * scale
            fx += k * (pts2[o][0] - pts2[u][0])
            fy += k * (pts2[o][1] - pts2[u][1])
        m = math.hypot(fx, fy)
        resid_max = max(resid_max, m)
        resid_sum += m
    peri_len = 2 * ((cfg["x_max"] - cfg["x_min"]) + (cfg["y_max"] - cfg["y_min"]))
    span_long = cfg["x_max"] - cfg["x_min"]
    bow_allow = 100.0                       # 許容はらみ [mm]
    H_req = (resid_sum / peri_len) * span_long ** 2 / (8 * bow_allow)

    val = defaultdict(int)
    for i in live:
        a, b = edges[i]
        val[a] += 1
        val[b] += 1
    used = [u for u in range(n) if val[u] > 0]
    inner_used = [val[u] for u in used if kinds[u] == "inner"]
    loops = len(live) - len(used) + 1

    short = sum(1 for v in Ls if v < cfg["len_min"])
    long_ = sum(1 for v in Ls if v > cfg["len_max"])

    stats = [
        "nodes %d (inner %d)  members %d  independent loops %d"
        % (len(used), len(inner), len(live), loops),
        "member len  min %.0f / med %.0f / max %.0f mm   total %.1f m   "
        "under%d:%d  over%d:%d"
        % (Ls[0], Ls[len(Ls) // 2], Ls[-1], sum(Ls) / 1000.0,
           cfg["len_min"], short, cfg["len_max"], long_),
        "max sag %.0f mm (span/%.0f)   T trunk %.1f N / inner %.1f N  -> %s / %s"
        % (sag, 7750.0 / max(sag, 1e-6), T_trunk, T_inner,
           pick_pe(T_trunk)[0], pick_pe(T_inner)[0]),
        "corner reaction  H %.0f N (%.1f kgf)  V %.0f N   perimeter bow %.0f mm"
        % (Rh, Rh / 9.81, Rv, bow),
        "perimeter pull-in  total %.0f N / max node %.0f N   -> T needed for bow<=%.0fmm: "
        "%.0f N (%.0f kgf)" % (resid_sum, resid_max, bow_allow, H_req, H_req / 9.81),
        "valence  inner min %d / max %d   corner %s   unspannable %d   plan_fix=%s"
        % (min(inner_used), max(inner_used), [val[s] for s in sources],
           unresolved, cfg["plan_fix"]),
    ]
    to_svg(out_svg, cfg, pts2, edges, keep, flow, corners, title, stats)

    print("### %s" % title)
    for s in stats:
        print("    " + s)
    print("    span-fix chords added: %d" % fixed_cnt)
    print("    -> %s\n" % out_svg)


if __name__ == "__main__":
    import copy
    import sys
    outdir = sys.argv[1] if len(sys.argv) > 1 else "."
    variants = [
        ("A_fine",   dict(seed=1,  r_near=260.0, r_far=520.0, loop_ratio=0.42)),
        ("B_medium", dict(seed=7,  r_near=320.0, r_far=680.0, loop_ratio=0.38)),
        ("C_coarse", dict(seed=23, r_near=400.0, r_far=820.0, loop_ratio=0.34)),
        # 外周も PE ラインとして自由にした場合（＝物理的に純粋な条件）
        ("D_freeedge", dict(seed=7, r_near=320.0, r_far=680.0, loop_ratio=0.38,
                            plan_fix="corners")),
    ]
    for name, over in variants:
        cfg = copy.deepcopy(CONFIG)
        cfg.update(over)
        generate(cfg, "%s/net_%s.svg" % (outdir, name),
                 "net pattern %s  (seed %d)" % (name, cfg["seed"]))

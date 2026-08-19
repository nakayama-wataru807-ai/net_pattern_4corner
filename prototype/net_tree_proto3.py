#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
net_tree_proto3.py
===================
4隅支持ネットの樹状パターン v3：再帰的フラクタル分岐（L-system 型）。

v1（衰弱して育たない）・v2（space colonization。絡まって「きれいな樹状」に
見えない）を経て、分岐角度・長さ比を直接制御できる再帰分割に切り替える。

構成
----
  1. 幹：四隅から中心へ。交点は厳密に中心 1 点（X の交点ズレを解消）
  2. 外周：矩形 4 辺（必須要素として最初から含む）
  3. 各幹の上の複数の位置から側枝を生やし、各側枝が再帰的に
     2〜3 分岐しながら先細りしていく（長さ比 0.6〜0.75・角度に乱数）
  4. 外周・幹・既存枝との交差候補はその手前の現節点で成長停止
  5. 停止した枝先／深さ制限に達した枝先は、交差しない最寄りの別系統
     ノードへ合流（自由端ゼロ・荷重を受けられる状態を保証）
  6. 非対称性は各幹・各側枝の乱数シードを独立させることで作る
     （幹の傾き自体はいじらない＝X はあくまで正確に中心を通る）
"""

import math
import random
from collections import defaultdict

CONFIG = dict(
    hw=3875.0, hh=1309.5,

    # --- 側枝の起点（幹の上）---------------------------------------------
    lateral_step=1350.0,    # 幹上で側枝を生やす間隔（広めに取り、隣の側枝と競合させない）
    lateral_skip_near_hub=420.0,   # 中心にこの距離以内では側枝を生やさない
    lateral_skip_near_corner=380.0,

    # --- 再帰分岐 ------------------------------------------------------------
    len0=560.0,               # 側枝の初期長さ（リーチを起点間隔の半分未満に抑える）
    len0_jitter=0.25,
    length_ratio=0.62,        # 世代ごとの長さ比（速く先細りさせ、リーチを限定）
    length_ratio_jitter=0.10,
    branch_angle_deg=27.0,    # 分岐の開き角（左右への基準角）
    angle_jitter_deg=9.0,
    dir_jitter_deg=6.0,       # 直進時の方向ゆらぎ
    restore_bias=0.35,        # 現在方向を初期方向へ引き戻す強さ（暴走カーブ防止）
    branch_prob=(0.90, 0.80, 0.62, 0.40),   # 世代ごとの分岐確率（尽きたら最後の値）
    max_depth=4,
    len_min=200.0,            # これより短くなる枝は生やさず終端とする
    len_max=1400.0,           # 手編み可能な部材長の上限（溶接辺にも適用）

    # --- 側枝の初期方向 ---------------------------------------------------
    outward_bias_deg=58.0,    # 幹の方向に対してこの角度で開始（左右にランダムで振る）

    # --- 終端処理 --------------------------------------------------------------
    weld_dist=760.0,          # 終端ノードを近傍の別系統ノードへ合流させる距離

    seed=7,
)


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


class Grid(object):
    def __init__(self, cell):
        self.cell = cell
        self.g = defaultdict(list)

    def add(self, i, p):
        self.g[(int(math.floor(p[0] / self.cell)), int(math.floor(p[1] / self.cell)))].append(i)

    def near(self, p, r):
        span = int(math.ceil(r / self.cell))
        gx, gy = int(math.floor(p[0] / self.cell)), int(math.floor(p[1] / self.cell))
        out = []
        for a in range(gx - span, gx + span + 1):
            for b in range(gy - span, gy + span + 1):
                out.extend(self.g.get((a, b), ()))
        return out

    def add_segment(self, i, a, b):
        """線分の AABB が触れる全セルへ登録する（線分用インスタンス専用）。"""
        gx0 = int(math.floor(min(a[0], b[0]) / self.cell))
        gx1 = int(math.floor(max(a[0], b[0]) / self.cell))
        gy0 = int(math.floor(min(a[1], b[1]) / self.cell))
        gy1 = int(math.floor(max(a[1], b[1]) / self.cell))
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                self.g[(gx, gy)].append(i)

    def near_segment(self, a, b):
        """候補線分の AABB と同じセルに登録された id を重複なく返す。"""
        gx0 = int(math.floor(min(a[0], b[0]) / self.cell))
        gx1 = int(math.floor(max(a[0], b[0]) / self.cell))
        gy0 = int(math.floor(min(a[1], b[1]) / self.cell))
        gy1 = int(math.floor(max(a[1], b[1]) / self.cell))
        out, seen = [], set()
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                for i in self.g.get((gx, gy), ()):
                    if i not in seen:
                        seen.add(i)
                        out.append(i)
        return out


EPS = 1.0e-8


def _orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a, b, p):
    return (abs(_orient(a, b, p)) <= EPS and
            min(a[0], b[0]) - EPS <= p[0] <= max(a[0], b[0]) + EPS and
            min(a[1], b[1]) - EPS <= p[1] <= max(a[1], b[1]) + EPS)


def segments_intersect(a, b, c, d):
    """端点接触と共線重複を含む線分交差判定。"""
    o1, o2 = _orient(a, b, c), _orient(a, b, d)
    o3, o4 = _orient(c, d, a), _orient(c, d, b)
    if ((o1 > EPS and o2 < -EPS) or (o1 < -EPS and o2 > EPS)) and \
       ((o3 > EPS and o4 < -EPS) or (o3 < -EPS and o4 > EPS)):
        return True
    return (_on_segment(a, b, c) or _on_segment(a, b, d) or
            _on_segment(c, d, a) or _on_segment(c, d, b))


def line_intersection(a, b, c, d):
    """2直線 ab, cd の交点。X 幹の中心を独立に検証するために用いる。"""
    den = ((a[0] - b[0]) * (c[1] - d[1]) -
           (a[1] - b[1]) * (c[0] - d[0]))
    if abs(den) <= EPS:
        raise ValueError("parallel diagonals")
    ab = a[0] * b[1] - a[1] * b[0]
    cd = c[0] * d[1] - c[1] * d[0]
    x = (ab * (c[0] - d[0]) - (a[0] - b[0]) * cd) / den
    y = (ab * (c[1] - d[1]) - (a[1] - b[1]) * cd) / den
    # -0.0 を表示に持ち込まず、厳密比較も明瞭にする。
    return (0.0 if x == 0.0 else x, 0.0 if y == 0.0 else y)


def _positive_collinear_overlap(a, b, c, d):
    if abs(_orient(a, b, c)) > EPS or abs(_orient(a, b, d)) > EPS:
        return False
    axis = 0 if abs(b[0] - a[0]) >= abs(b[1] - a[1]) else 1
    lo = max(min(a[axis], b[axis]), min(c[axis], d[axis]))
    hi = min(max(a[axis], b[axis]), max(c[axis], d[axis]))
    return hi - lo > EPS


def edges_conflict(nodes, e1, e2):
    """共有節点での単純な接続だけを許し、それ以外の交差・重複を返す。"""
    a, b = e1
    c, d = e2
    pa, pb, pc, pd = nodes[a], nodes[b], nodes[c], nodes[d]
    if not segments_intersect(pa, pb, pc, pd):
        return False
    shared = {a, b}.intersection((c, d))
    if not shared:
        return True
    return _positive_collinear_overlap(pa, pb, pc, pd)


class SegmentIndex(object):
    """生成済み線分を保持する空間ハッシュ。"""
    def __init__(self, nodes, cell=500.0):
        self.nodes = nodes
        self.edges = []
        self.grid = Grid(cell)

    def add(self, edge):
        eid = len(self.edges)
        self.edges.append(edge)
        self.grid.add_segment(eid, self.nodes[edge[0]], self.nodes[edge[1]])

    def conflicts(self, edge):
        a, b = self.nodes[edge[0]], self.nodes[edge[1]]
        for eid in self.grid.near_segment(a, b):
            if edges_conflict(self.nodes, edge, self.edges[eid]):
                return True
        return False


# =====================================================================
def build_skeleton(corners):
    """外周4辺 + X字の幹（交点は厳密に中心）。"""
    nodes, parent, kind = [(0.0, 0.0)], [-1], ["hub"]
    hub = 0
    trunk_roots = []
    extra_edges = []
    trunk_chains = []                          # 各幹：中心寄りの順で node id 列

    for c in corners:
        chain = [hub]
        # 中心から隅へ向かって節点を打つ（後で「幹上のどこから側枝を出すか」に使う）
        # 最初のノード（k=1）は必ず hub を親とする（＝ X はハブで実際に繋がる）
        n = 7
        for k in range(1, n + 1):
            t = k / float(n)
            p = (c[0] * t, c[1] * t)
            nodes.append(p)
            idx = len(nodes) - 1
            parent.append(chain[-1])
            kind.append("trunk")
            chain.append(idx)
        trunk_roots.append(chain[-1])
        trunk_chains.append(chain)             # chain[0]=hub ... chain[-1]=corner

    perim_ids = []
    corner_to_root = dict(zip(corners, trunk_roots))
    perim_step = 480.0
    for i in range(4):
        a, b = corners[i], corners[(i + 1) % 4]
        L = dist(a, b)
        n = max(1, int(round(L / perim_step)))
        ids = [corner_to_root[a]]
        for k in range(1, n):
            t = k / float(n)
            p = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            nodes.append(p)
            parent.append(-1)
            kind.append("perimeter")
            ids.append(len(nodes) - 1)
        ids.append(corner_to_root[b])
        for u, v in zip(ids, ids[1:]):
            extra_edges.append((u, v))
        perim_ids.extend(ids[1:-1])

    fixed = set(range(len(nodes)))
    return nodes, parent, kind, hub, trunk_roots, trunk_chains, perim_ids, extra_edges, fixed


# =====================================================================
def grow_recursive(cfg, nodes, parent, kind, origin, theta, length, depth, rng,
                   tip_ids, segment_index, base_theta=None):
    """再帰的にフラクタル分岐を生成する。

    base_theta：この側枝が最初に出発した方向。世代を経るごとに角度が複利で
    ドリフトして隣の側枝の領域まで巻き込まないよう、常にこの方向へ
    restore_bias の強さで引き戻しながら進む（＝全体としては base_theta を
    軸にした扇形の中に収まる）。
    """
    if base_theta is None:
        base_theta = theta
    hw, hh = cfg["hw"], cfg["hh"]
    x0, y0 = nodes[origin]
    dj = math.radians(cfg["dir_jitter_deg"])

    # 初期方向へのソフトな引き戻し（角度差を最短経路で扱う）
    diff = (theta - base_theta + math.pi) % (2 * math.pi) - math.pi
    theta = theta - diff * cfg["restore_bias"]

    th = theta + rng.uniform(-dj, dj)
    x1, y1 = x0 + math.cos(th) * length, y0 + math.sin(th) * length

    hit_boundary = not (-hw < x1 < hw and -hh < y1 < hh)
    if hit_boundary:
        # 境界との交点までの候補にする。外周線分との端点接触も衝突なので、
        # 通常は下の共通衝突判定で棄却され、現在点が溶接対象になる。
        tmin = 1.0
        if x1 <= -hw or x1 >= hw:
            tx = (( -hw if x1 <= -hw else hw) - x0) / (x1 - x0)
            tmin = min(tmin, tx)
        if y1 <= -hh or y1 >= hh:
            ty = ((-hh if y1 <= -hh else hh) - y0) / (y1 - y0)
            tmin = min(tmin, ty)
        x1, y1 = x0 + (x1 - x0) * tmin, y0 + (y1 - y0) * tmin
    step_len = dist((x0, y0), (x1, y1))
    if step_len < cfg["len_min"] - EPS or step_len > cfg["len_max"] + EPS:
        tip_ids.append(origin)
        return

    nodes.append((x1, y1))
    idx = len(nodes) - 1
    candidate = (origin, idx)
    if segment_index.conflicts(candidate):
        nodes.pop()
        tip_ids.append(origin)
        return
    parent.append(origin)
    kind.append("boundary" if hit_boundary else "branch")
    segment_index.add(candidate)

    if hit_boundary:
        tip_ids.append(idx)
        return

    if length < cfg["len_min"] or depth >= cfg["max_depth"]:
        tip_ids.append(idx)
        return

    p_branch = cfg["branch_prob"][min(depth, len(cfg["branch_prob"]) - 1)]
    lr = cfg["length_ratio"] * rng.uniform(1 - cfg["length_ratio_jitter"], 1 + cfg["length_ratio_jitter"])
    nlen = length * lr

    if rng.random() < p_branch and nlen >= cfg["len_min"]:
        ba = math.radians(cfg["branch_angle_deg"]) * rng.uniform(0.75, 1.3)
        aj = math.radians(cfg["angle_jitter_deg"])
        n_children = 2 if rng.random() < 0.82 else 3
        if n_children == 2:
            offsets = [ba + rng.uniform(-aj, aj), -ba + rng.uniform(-aj, aj)]
        else:
            offsets = [ba * 1.15 + rng.uniform(-aj, aj), rng.uniform(-aj, aj) * 0.6,
                      -ba * 1.15 + rng.uniform(-aj, aj)]
        for off in offsets:
            grow_recursive(cfg, nodes, parent, kind, idx, th + off, nlen,
                           depth + 1, rng, tip_ids, segment_index, base_theta)
    else:
        if nlen >= cfg["len_min"]:
            grow_recursive(cfg, nodes, parent, kind, idx, th, nlen,
                           depth + 1, rng, tip_ids, segment_index, base_theta)
        else:
            tip_ids.append(idx)


def spawn_laterals(cfg, nodes, parent, kind, trunk_chains, hub, corners, rng,
                   tip_ids, segment_index):
    for chain, c in zip(trunk_chains, corners):
        # コーナーごと、さらに各側枝ごとに独立した決定論的 RNG 列を持たせる。
        corner_rng = random.Random(rng.randrange(1 << 63))
        # chain[0]=hub, chain[-1]=corner。中心寄り・隅寄りの一部は側枝を出さない
        trunk_theta = math.atan2(c[1], c[0])
        for idx in chain[1:-1]:
            p = nodes[idx]
            if dist(p, (0.0, 0.0)) < cfg["lateral_skip_near_hub"]:
                continue
            if dist(p, c) < cfg["lateral_skip_near_corner"]:
                continue
            for side in (+1, -1):
                branch_rng = random.Random(corner_rng.randrange(1 << 63))
                base = cfg["outward_bias_deg"] * branch_rng.uniform(0.72, 1.22)
                # 中心から隅への幹方向に対し、左右へ開いた方向へ側枝を出す。
                theta = trunk_theta + side * math.radians(base)
                length = cfg["len0"] * branch_rng.uniform(
                    1 - cfg["len0_jitter"], 1 + cfg["len0_jitter"])
                grow_recursive(cfg, nodes, parent, kind, idx, theta, length, 0,
                               branch_rng, tip_ids, segment_index)


def tree_sep(a, b, parent, limit=64):
    pa, x = [a], a
    for _ in range(limit):
        if parent[x] < 0:
            break
        x = parent[x]
        pa.append(x)
    idx = {v: k for k, v in enumerate(pa)}
    x = b
    for k in range(limit):
        if x in idx:
            return idx[x] + k
        if parent[x] < 0:
            break
        x = parent[x]
    return 999


def weld_tips(cfg, nodes, parent, kind, all_ids, tip_ids, rng, segment_index):
    """終端（分岐しなかった枝先・境界に達しなかった短命な枝先）を
    最寄りの別系統ノードへ接続する。real leaf の areole 閉合に相当。"""
    grid = Grid(cfg["weld_dist"] * 0.6)
    for j in all_ids:
        grid.add(j, nodes[j])
    have = set((min(a, b), max(a, b)) for a, b in segment_index.edges)
    extra = []
    val = defaultdict(int)
    for a, b in segment_index.edges:
        val[a] += 1
        val[b] += 1

    pending = set(i for i in tip_ids if val[i] == 1)

    def visible_candidates(i):
        candidates = []
        for j in grid.near(nodes[i], cfg["len_max"]):
            # 親への折返し（二重辺）だけを避け、祖父母・いとこ枝への短い
            # 三角形状の閉合は許す。候補は後段で必ず交差判定される。
            if j == i or tree_sep(i, j, parent) < 2:
                continue
            k = (min(i, j), max(i, j))
            d = dist(nodes[i], nodes[j])
            if k in have or d < cfg["len_min"] - EPS or d > cfg["len_max"] + EPS:
                continue
            if not segment_index.conflicts(k):
                # 別の自由端同士を一辺で同時に閉じられる候補を優先する。
                candidates.append((0 if val[j] == 1 else 1, d, j, k))
        candidates.sort()
        return candidates

    # 候補が少ない自由端から閉じる。先に容易な溶接辺を張って、狭い場所の
    # 唯一の見通し線を塞いでしまう順序依存を避ける。
    while pending:
        choices = []
        impossible = []
        for i in sorted(pending):
            if val[i] != 1:
                impossible.append(i)
                continue
            candidates = visible_candidates(i)
            if candidates:
                choices.append((len(candidates), candidates[0][0],
                                candidates[0][1], i, candidates))
        for i in impossible:
            pending.discard(i)
        if not choices:
            break
        _, _, _, i, candidates = min(choices)
        accepted = False
        for _, d, j, k in candidates:
            if not segment_index.conflicts(k):
                have.add(k)
                extra.append(k)
                segment_index.add(k)
                val[i] += 1
                val[j] += 1
                pending.discard(i)
                if val[j] != 1:
                    pending.discard(j)
                accepted = True
                break
        if not accepted:
            pending.discard(i)
    return extra


def edges_from_tree(parent):
    return [(i, parent[i]) for i in range(len(parent)) if parent[i] >= 0]


def prune_free_ends(edges, protect):
    """互換用。枝を根元まで連鎖削除した旧挙動は行わない。"""
    return list(edges)


def subtree_flow(parent, n):
    flow = [1] * n
    order = sorted(range(n), key=lambda i: -_depth(i, parent))
    for i in order:
        p = parent[i]
        if p >= 0:
            flow[p] += flow[i]
    return flow


def _depth(i, parent, cap=20000):
    d, seen = 0, 0
    while parent[i] >= 0 and seen < cap:
        i = parent[i]
        d += 1
        seen += 1
    return d


def count_crossings(nodes, edges, cell=500.0):
    """空間ハッシュを用いて、共有端点以外で交差・重複する部材対を数える。"""
    grid = Grid(cell)
    count = 0
    for i, edge in enumerate(edges):
        a, b = edge
        for j in grid.near_segment(nodes[a], nodes[b]):
            if edges_conflict(nodes, edge, edges[j]):
                count += 1
        grid.add_segment(i, nodes[a], nodes[b])
    return count


def component_count(edges):
    used = set(u for e in edges for u in e)
    if not used:
        return 0
    root = {u: u for u in used}

    def find(x):
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            root[rb] = ra

    for a, b in edges:
        union(a, b)
    return len(set(find(u) for u in used))


def mirror_symmetry(nodes, used, digits=6):
    """節点座標集合が左右・上下鏡映で一致するかを調べる。"""
    pts = set((round(nodes[i][0], digits), round(nodes[i][1], digits)) for i in used)
    lr = all((round(-x, digits), y) in pts for x, y in pts)
    ud = all((x, round(-y, digits)) in pts for x, y in pts)
    return lr, ud


# =====================================================================
def build(cfg, out_svg, title):
    rng = random.Random(cfg["seed"])
    hw, hh = cfg["hw"], cfg["hh"]
    corners = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]

    nodes, parent, kind, hub, roots, chains, perim_ids, skel_edges, fixed = build_skeleton(corners)
    n_skel = len(nodes)

    # 外周と X 幹を、枝より先に衝突判定用ハッシュへ登録する。
    skeleton_tree_edges = edges_from_tree(parent)
    segment_index = SegmentIndex(nodes, cfg.get("collision_cell", 500.0))
    for edge in skel_edges + skeleton_tree_edges:
        segment_index.add(edge)

    tip_ids = []
    spawn_laterals(cfg, nodes, parent, kind, chains, hub, corners, rng,
                   tip_ids, segment_index)

    branch_edges = edges_from_tree(parent)
    all_ids = list(range(len(nodes)))
    extra = weld_tips(cfg, nodes, parent, kind, all_ids, tip_ids, rng,
                      segment_index)

    all_edges = skel_edges + branch_edges + extra
    protect = set(range(n_skel))
    all_edges = prune_free_ends(all_edges, protect)

    flow = subtree_flow(parent, len(nodes))
    for h_edge in skel_edges:
        pass

    val = defaultdict(int)
    for a, b in all_edges:
        val[a] += 1
        val[b] += 1
    used = sorted(val)
    Ls = sorted(dist(nodes[a], nodes[b]) for a, b in all_edges)
    free = sum(1 for u in used if val[u] == 1 and u not in protect)
    crossings = count_crossings(nodes, all_edges, cfg.get("collision_cell", 500.0))
    components = component_count(all_edges)
    short_count = sum(1 for L in Ls if L < 200.0)
    long_count = sum(1 for L in Ls if L > 1400.0)
    lr_sym, ud_sym = mirror_symmetry(nodes, used)
    x_center = line_intersection(corners[0], corners[2], corners[1], corners[3])
    x_center_exact = x_center == (0.0, 0.0) and nodes[hub] == x_center
    val_min = min(val[u] for u in used)
    val_max = max(val[u] for u in used)
    total_m = sum(Ls) / 1000.0
    all_targets = (crossings == 0 and components == 1 and free == 0 and
                   short_count == 0 and long_count == 0 and x_center_exact and
                   not lr_sym and not ud_sym)
    stats = [
        "lateral tips %d   nodes %d (skeleton %d)   members %d   loops %d"
        % (len(tip_ids), len(used), n_skel, len(all_edges), len(all_edges) - len(used) + 1),
        "member len  min %.0f / med %.0f / max %.0f mm   total %.1f m"
        % (Ls[0], Ls[len(Ls) // 2], Ls[-1], total_m),
        "crossings %d   components %d   free ends %d   valence %d/%d"
        % (crossings, components, free, val_min, val_max),
        "length violations short %d / long %d   LR symmetric %s / UD symmetric %s"
        % (short_count, long_count, lr_sym, ud_sym),
    ]
    svg(out_svg, cfg, nodes, all_edges, flow, corners, title, stats)
    print("### %s" % title)
    for s in stats:
        print("    " + s)
    print("    nodes: %d" % len(used))
    print("    members: %d" % len(all_edges))
    print("    total member length: %.3f m" % total_m)
    print("    valence range: %d / %d" % (val_min, val_max))
    print("    crossings: %d" % crossings)
    print("    components: %d" % components)
    print("    free-end count among non-skeleton nodes: %d" % free)
    print("    member length violations: <200mm %d / >1400mm %d" %
          (short_count, long_count))
    print("    X diagonal crossing: (%.1f, %.1f); exactly origin: %s" %
          (x_center[0], x_center[1], x_center_exact))
    print("    mirror symmetry: left-right %s / up-down %s" % (lr_sym, ud_sym))
    print("    all verification targets satisfied: %s" % all_targets)
    print("    -> %s\n" % out_svg)
    return dict(nodes=len(used), members=len(all_edges), total_m=total_m,
                valence=(val_min, val_max), crossings=crossings,
                components=components, free_ends=free, short=short_count,
                long=long_count, x_center=x_center, lr_sym=lr_sym,
                ud_sym=ud_sym, all_targets=all_targets)


def svg(path, cfg, nodes, edges, flow, corners, title, stats):
    hw, hh = cfg["hw"], cfg["hh"]
    pad = 360.0
    W, H = 2 * hw + 2 * pad, 2 * hh + 2 * pad + 330

    def X(x):
        return x + hw + pad

    def Y(y):
        return (hh - y) + pad

    fmax = max(flow) or 1
    L = ['<svg xmlns="http://www.w3.org/2000/svg" width="%.0f" height="%.0f" viewBox="0 0 %.0f %.0f">'
         % (W * 0.17, H * 0.17, W, H),
         '<rect width="%.0f" height="%.0f" fill="#faf8f4"/>' % (W, H),
         '<text x="%.0f" y="%.0f" font-family="sans-serif" font-size="86" fill="#222">%s</text>'
         % (pad, pad * 0.58, title)]

    def wt(e):
        f = min(flow[e[0]], flow[e[1]])
        return (f / float(fmax)) ** 0.30

    for e in sorted(edges, key=lambda e: min(flow[e[0]], flow[e[1]])):
        t = wt(e)
        a, b = e
        w = 1.3 + 10.5 * t
        L.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="rgb(%d,%d,%d)" '
                 'stroke-width="%.2f" stroke-linecap="round"/>'
                 % (X(nodes[a][0]), Y(nodes[a][1]), X(nodes[b][0]), Y(nodes[b][1]),
                    int(160 - 98 * t), int(172 - 110 * t), int(150 - 102 * t), w))
    for c in corners:
        L.append('<circle cx="%.1f" cy="%.1f" r="48" fill="none" stroke="#b03a2e" stroke-width="12"/>'
                 % (X(c[0]), Y(c[1])))
    ty = Y(-hh) + 128
    for s in stats:
        L.append('<text x="%.0f" y="%.0f" font-family="monospace" font-size="56" fill="#444">%s</text>'
                 % (pad, ty, s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")))
        ty += 72
    L.append('</svg>')
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


if __name__ == "__main__":
    import copy
    import sys
    outdir = sys.argv[1] if len(sys.argv) > 1 else "."
    for name, over in [
        ("seed07", dict(seed=7)),
        ("seed21_wide", dict(seed=21, branch_angle_deg=34.0, length_ratio=0.64)),
        ("seed33_dense", dict(seed=33, branch_angle_deg=25.0, len0=620.0)),
        ("seed45_open", dict(seed=45, branch_angle_deg=38.0, length_ratio=0.66)),
    ]:
        cfg = copy.deepcopy(CONFIG)
        cfg.update(over)
        build(cfg, "%s/fractal_cable_net_%s.svg" % (outdir, name),
              "Collision-free tree net %s (seed %d)" % (name, cfg["seed"]))

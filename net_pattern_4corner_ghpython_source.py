# ============================================================================
# GH1 "Python 3 Script" コンポーネント本体
# 4隅支持ネットの樹状（フラクタル）パターン生成
# トップレベル変数方式（RunScript関数は使わない）
#
# 入力（Item/List Access は配線時に設定）:
#   corners              (Point, list)  矩形の4隅（順不同・自動で周回順に整列）
#   lateral_step          (float, item)
#   lateral_skip_near_hub (float, item)
#   lateral_skip_near_corner (float, item)
#   len0                   (float, item)
#   len0_jitter            (float, item)
#   length_ratio           (float, item)
#   length_ratio_jitter    (float, item)
#   branch_angle_deg       (float, item)
#   angle_jitter_deg       (float, item)
#   dir_jitter_deg         (float, item)
#   restore_bias           (float, item)
#   max_depth              (int,   item)
#   len_min                (float, item)
#   len_max                (float, item)
#   outward_bias_deg       (float, item)
#   weld_dist              (float, item)
#   seed                   (int,   item)
#
# 出力:
#   lines   (List[Line])  全部材
#   stats   (str)          検証結果サマリ（複数行）
#   ok      (bool)          全検証項目を満たしていれば True
# ============================================================================

import math
import random
from collections import defaultdict
import Rhino.Geometry as rg

EPS = 1.0e-8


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
        gx0 = int(math.floor(min(a[0], b[0]) / self.cell))
        gx1 = int(math.floor(max(a[0], b[0]) / self.cell))
        gy0 = int(math.floor(min(a[1], b[1]) / self.cell))
        gy1 = int(math.floor(max(a[1], b[1]) / self.cell))
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                self.g[(gx, gy)].append(i)

    def near_segment(self, a, b):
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


def _orient(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _on_segment(a, b, p):
    return (abs(_orient(a, b, p)) <= EPS and
            min(a[0], b[0]) - EPS <= p[0] <= max(a[0], b[0]) + EPS and
            min(a[1], b[1]) - EPS <= p[1] <= max(a[1], b[1]) + EPS)


def segments_intersect(a, b, c, d):
    o1, o2 = _orient(a, b, c), _orient(a, b, d)
    o3, o4 = _orient(c, d, a), _orient(c, d, b)
    if ((o1 > EPS and o2 < -EPS) or (o1 < -EPS and o2 > EPS)) and \
       ((o3 > EPS and o4 < -EPS) or (o3 < -EPS and o4 > EPS)):
        return True
    return (_on_segment(a, b, c) or _on_segment(a, b, d) or
            _on_segment(c, d, a) or _on_segment(c, d, b))


def line_intersection(a, b, c, d):
    den = ((a[0] - b[0]) * (c[1] - d[1]) - (a[1] - b[1]) * (c[0] - d[0]))
    if abs(den) <= EPS:
        raise ValueError("parallel diagonals")
    ab = a[0] * b[1] - a[1] * b[0]
    cd = c[0] * d[1] - c[1] * d[0]
    x = (ab * (c[0] - d[0]) - (a[0] - b[0]) * cd) / den
    y = (ab * (c[1] - d[1]) - (a[1] - b[1]) * cd) / den
    return (0.0 if x == 0.0 else x, 0.0 if y == 0.0 else y)


def _positive_collinear_overlap(a, b, c, d):
    if abs(_orient(a, b, c)) > EPS or abs(_orient(a, b, d)) > EPS:
        return False
    axis = 0 if abs(b[0] - a[0]) >= abs(b[1] - a[1]) else 1
    lo = max(min(a[axis], b[axis]), min(c[axis], d[axis]))
    hi = min(max(a[axis], b[axis]), max(c[axis], d[axis]))
    return hi - lo > EPS


def edges_conflict(nodes, e1, e2):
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


def build_skeleton(corners, hub_pt, perim_step=480.0, trunk_n=7):
    nodes, parent, kind = [hub_pt], [-1], ["hub"]
    hub = 0
    trunk_roots = []
    extra_edges = []
    trunk_chains = []

    for c in corners:
        chain = [hub]
        n = trunk_n
        for k in range(1, n + 1):
            t = k / float(n)
            p = (hub_pt[0] + (c[0] - hub_pt[0]) * t, hub_pt[1] + (c[1] - hub_pt[1]) * t)
            nodes.append(p)
            idx = len(nodes) - 1
            parent.append(chain[-1])
            kind.append("trunk")
            chain.append(idx)
        trunk_roots.append(chain[-1])
        trunk_chains.append(chain)

    corner_to_root = dict(zip(corners, trunk_roots))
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

    return nodes, parent, kind, hub, trunk_roots, trunk_chains, extra_edges


def grow_recursive(cfg, nodes, parent, kind, origin, theta, length, depth, rng,
                   tip_ids, segment_index, base_theta=None):
    if base_theta is None:
        base_theta = theta
    x_min, x_max, y_min, y_max = cfg["x_min"], cfg["x_max"], cfg["y_min"], cfg["y_max"]
    x0, y0 = nodes[origin]
    dj = math.radians(cfg["dir_jitter_deg"])

    diff = (theta - base_theta + math.pi) % (2 * math.pi) - math.pi
    theta = theta - diff * cfg["restore_bias"]

    th = theta + rng.uniform(-dj, dj)
    x1, y1 = x0 + math.cos(th) * length, y0 + math.sin(th) * length

    hit_boundary = not (x_min < x1 < x_max and y_min < y1 < y_max)
    if hit_boundary:
        tmin = 1.0
        if x1 <= x_min or x1 >= x_max:
            tx = ((x_min if x1 <= x_min else x_max) - x0) / (x1 - x0)
            tmin = min(tmin, tx)
        if y1 <= y_min or y1 >= y_max:
            ty = ((y_min if y1 <= y_min else y_max) - y0) / (y1 - y0)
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


def spawn_laterals(cfg, nodes, parent, kind, trunk_chains, hub_pt, corners, rng,
                   tip_ids, segment_index):
    for chain, c in zip(trunk_chains, corners):
        corner_rng = random.Random(rng.randrange(1 << 63))
        trunk_theta = math.atan2(c[1] - hub_pt[1], c[0] - hub_pt[0])
        for idx in chain[1:-1]:
            p = nodes[idx]
            if dist(p, hub_pt) < cfg["lateral_skip_near_hub"]:
                continue
            if dist(p, c) < cfg["lateral_skip_near_corner"]:
                continue
            for side in (+1, -1):
                branch_rng = random.Random(corner_rng.randrange(1 << 63))
                base = cfg["outward_bias_deg"] * branch_rng.uniform(0.72, 1.22)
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
            if j == i or tree_sep(i, j, parent) < 2:
                continue
            k = (min(i, j), max(i, j))
            d = dist(nodes[i], nodes[j])
            if k in have or d < cfg["len_min"] - EPS or d > cfg["len_max"] + EPS:
                continue
            if not segment_index.conflicts(k):
                candidates.append((0 if val[j] == 1 else 1, d, j, k))
        candidates.sort()
        return candidates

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


def mirror_symmetry(nodes, used, hub_pt, digits=6):
    pts = set((round(nodes[i][0] - hub_pt[0], digits),
               round(nodes[i][1] - hub_pt[1], digits)) for i in used)
    lr = all((round(-x, digits), y) in pts for x, y in pts)
    ud = all((x, round(-y, digits)) in pts for x, y in pts)
    return lr, ud


# ============================================================================
# 入力の取り込み
# ============================================================================

def _sort_ccw(pts):
    cx = sum(p[0] for p in pts) / float(len(pts))
    cy = sum(p[1] for p in pts) / float(len(pts))
    return sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))


corner_pts = _sort_ccw([(p.X, p.Y) for p in corners])
hub_pt = line_intersection(corner_pts[0], corner_pts[2], corner_pts[1], corner_pts[3])
xs = [p[0] for p in corner_pts]
ys = [p[1] for p in corner_pts]

cfg = dict(
    x_min=min(xs), x_max=max(xs), y_min=min(ys), y_max=max(ys),
    lateral_step=lateral_step,
    lateral_skip_near_hub=lateral_skip_near_hub,
    lateral_skip_near_corner=lateral_skip_near_corner,
    len0=len0,
    len0_jitter=len0_jitter,
    length_ratio=length_ratio,
    length_ratio_jitter=length_ratio_jitter,
    branch_angle_deg=branch_angle_deg,
    angle_jitter_deg=angle_jitter_deg,
    dir_jitter_deg=dir_jitter_deg,
    restore_bias=restore_bias,
    branch_prob=(0.90, 0.80, 0.62, 0.40),
    max_depth=int(max_depth),
    len_min=len_min,
    len_max=len_max,
    outward_bias_deg=outward_bias_deg,
    weld_dist=weld_dist,
    seed=int(seed),
    collision_cell=500.0,
)


def build_all(cfg, corners, hub_pt):
    rng = random.Random(cfg["seed"])
    nodes, parent, kind, hub, roots, chains, skel_edges = build_skeleton(corners, hub_pt)
    n_skel = len(nodes)

    skeleton_tree_edges = edges_from_tree(parent)
    segment_index = SegmentIndex(nodes, cfg["collision_cell"])
    for edge in skel_edges + skeleton_tree_edges:
        segment_index.add(edge)

    tip_ids = []
    spawn_laterals(cfg, nodes, parent, kind, chains, hub_pt, corners, rng,
                   tip_ids, segment_index)

    branch_edges = edges_from_tree(parent)
    all_ids = list(range(len(nodes)))
    extra = weld_tips(cfg, nodes, parent, kind, all_ids, tip_ids, rng, segment_index)

    all_edges = skel_edges + branch_edges + extra

    val = defaultdict(int)
    for a, b in all_edges:
        val[a] += 1
        val[b] += 1
    used = sorted(val)
    Ls = sorted(dist(nodes[a], nodes[b]) for a, b in all_edges)
    free = sum(1 for u in used if val[u] == 1 and u not in set(range(n_skel)))
    crossings = count_crossings(nodes, all_edges, cfg["collision_cell"])
    components = component_count(all_edges)
    short_count = sum(1 for L in Ls if L < cfg["len_min"] - EPS)
    long_count = sum(1 for L in Ls if L > cfg["len_max"] + EPS)
    lr_sym, ud_sym = mirror_symmetry(nodes, used, hub_pt)
    val_min = min(val[u] for u in used)
    val_max = max(val[u] for u in used)
    total_m = sum(Ls) / 1000.0
    all_targets = (crossings == 0 and components == 1 and free == 0 and
                   short_count == 0 and long_count == 0 and not lr_sym and not ud_sym)

    stats_lines = [
        "nodes %d (skeleton %d)   members %d   loops %d"
        % (len(used), n_skel, len(all_edges), len(all_edges) - len(used) + 1),
        "member len  min %.0f / med %.0f / max %.0f mm   total %.1f m"
        % (Ls[0], Ls[len(Ls) // 2], Ls[-1], total_m),
        "crossings %d   components %d   free ends %d   valence %d/%d"
        % (crossings, components, free, val_min, val_max),
        "length violations short %d / long %d   LR symmetric %s / UD symmetric %s"
        % (short_count, long_count, lr_sym, ud_sym),
        "hub (X center) = (%.3f, %.3f)" % (hub_pt[0], hub_pt[1]),
        "ALL VERIFICATION TARGETS SATISFIED: %s" % all_targets,
    ]
    return nodes, all_edges, stats_lines, all_targets


nodes, all_edges, stats_lines, all_targets = build_all(cfg, corner_pts, hub_pt)

lines = [rg.Line(rg.Point3d(nodes[a][0], nodes[a][1], 0.0),
                 rg.Point3d(nodes[b][0], nodes[b][1], 0.0)) for a, b in all_edges]
stats = "\n".join(stats_lines)
ok = all_targets

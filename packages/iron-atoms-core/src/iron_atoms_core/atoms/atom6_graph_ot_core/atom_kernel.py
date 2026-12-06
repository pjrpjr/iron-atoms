"""Atom 6 (L1 1mm Core, <=380 LOC): SPFA Arbitrage, Dinic Max-Flow/Min-Cut + Sensitivity, SSP Min-Cost Flow & Sinkhorn OT."""
from __future__ import annotations

from collections import deque
import heapq
import math
from operator import mul
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ATOM_ID, _INF, _EPS = "atom6_graph_ot_core", 1e18, 1e-12


def _build_graph_meta(nodes: Optional[Sequence[Any]], edges: Sequence[Any], default_cost: float = 0.0) -> Tuple[List[Any], Dict[Any, int], List[Tuple[int, int, float, float]]]:
    idx_of: Dict[Any, int] = {}
    ordered: List[Any] = []
    if nodes is not None:
        for nd in nodes:
            if nd not in idx_of:
                idx_of[nd] = len(ordered); ordered.append(nd)
    parsed: List[Tuple[int, int, float, float]] = []
    for ed in edges:
        if isinstance(ed, (tuple, list)):
            n_t = len(ed)
            u, v = ed[0], ed[1]
            w, c = (1.0, default_cost) if n_t == 2 else ((float(ed[2]), default_cost) if n_t == 3 else (float(ed[2]), float(ed[3])))
        elif isinstance(ed, dict) or isinstance(ed, Mapping):
            u, v, w, c = ed["u"], ed["v"], float(ed.get("weight", ed.get("cap", 0.0))), float(ed.get("cost", default_cost))
        else:
            raise TypeError(f"Unsupported edge format: {type(ed)!r}")
        for nd in (u, v):
            if nd not in idx_of:
                idx_of[nd] = len(ordered); ordered.append(nd)
        parsed.append((idx_of[u], idx_of[v], w, c))
    return ordered, idx_of, parsed


def _extract_parent_cycle(start: int, par: List[int], par_e: List[int], edge_w: List[float], ordered: List[Any]) -> Optional[Dict[str, Any]]:
    x = start
    for _ in range(len(par)):
        if x == -1: return None
        x = par[x]
    if x == -1: return None
    cyc_idx: List[int] = []; edge_idx: List[int] = []; cur = x; seen_pos: Dict[int, int] = {}
    while cur not in seen_pos:
        seen_pos[cur] = len(cyc_idx); cyc_idx.append(cur); edge_idx.append(par_e[cur]); cur = par[cur]
        if cur == -1: return None
    pos = seen_pos[cur]; nodes_ring = cyc_idx[pos:]; e_ring = edge_idx[pos:]
    nodes_ring.reverse(); e_ring.reverse(); e_ring = e_ring[1:] + e_ring[:1]
    total_w = sum(edge_w[ei] for ei in e_ring)
    if total_w >= -_EPS: return None
    return {"cycle_nodes": [ordered[i] for i in nodes_ring] + [ordered[nodes_ring[0]]], "cycle_edge_indices": e_ring, "cycle_weight": round(total_w, 12), "implied_multiplier": math.exp(min(50.0, -total_w))}


def spfa_negative_cycle(edges: Sequence[Any], *, nodes: Optional[Sequence[Any]] = None, source: Optional[Any] = None, eps: float = _EPS) -> Dict[str, Any]:
    """Super-source or single-source SLF-SPFA with periodic parent-chain negative-cycle detection."""
    ordered, idx_of, parsed = _build_graph_meta(nodes, edges)
    n = len(ordered)
    if n == 0:
        return {"has_negative_cycle": False, "cycle_nodes": [], "cycle_edge_indices": [], "cycle_weight": 0.0, "implied_multiplier": 1.0, "dist": {}, "relaxations": 0}
    adj: List[List[Tuple[int, float, int]]] = [[] for _ in range(n)]; edge_w: List[float] = []
    for ei, (u, v, w, _) in enumerate(parsed):
        if not math.isfinite(w): raise ValueError(f"Non-finite edge weight at index {ei}")
        adj[u].append((v, w, ei)); edge_w.append(w)
    if source is None:
        dist, in_q, q = [0.0] * n, [True] * n, deque(range(n))
    else:
        if source not in idx_of: raise ValueError(f"Unknown source node: {source!r}")
        s_idx = idx_of[source]
        dist, in_q, q = [_INF] * n, [False] * n, deque([s_idx]); dist[s_idx], in_q[s_idx] = 0.0, True
    par, par_e, cnt, seen, stamp, relax = [-1] * n, [-1] * n, [0] * n, [0] * n, 0, 0
    while q:
        u = q.popleft(); in_q[u] = False; du = dist[u]
        for v, w, ei in adj[u]:
            nd = du + w
            if nd < dist[v] - eps:
                dist[v], par[v], par_e[v] = nd, u, ei; relax += 1
                if not in_q[v]:
                    cnt[v] += 1
                    if cnt[v] >= n:
                        if (cyc := _extract_parent_cycle(v, par, par_e, edge_w, ordered)) is not None:
                            return {"has_negative_cycle": True, **cyc, "dist": {}, "relaxations": relax}
                    q.appendleft(v) if (q and nd < dist[q[0]]) else q.append(v); in_q[v] = True
                if (relax & 31) == 0:
                    stamp += 1; cur = v
                    for _ in range(n):
                        if cur == -1: break
                        if seen[cur] == stamp:
                            if (cyc := _extract_parent_cycle(cur, par, par_e, edge_w, ordered)) is not None:
                                return {"has_negative_cycle": True, **cyc, "dist": {}, "relaxations": relax}
                            break
                        seen[cur] = stamp; cur = par[cur]
    return {"has_negative_cycle": False, "cycle_nodes": [], "cycle_edge_indices": [], "cycle_weight": 0.0, "implied_multiplier": 1.0, "dist": {ordered[i]: (None if dist[i] >= _INF * 0.5 else dist[i]) for i in range(n)}, "relaxations": relax}


def _dinic_run(adj: List[List[List[Any]]], s_idx: int, t_idx: int, undo: Optional[List[Tuple[List[Any], float]]] = None) -> float:
    n = len(adj); level = [-1] * n; flow = 0.0
    while True:
        for i in range(n): level[i] = -1
        level[s_idx] = 0; q = deque([s_idx])
        while q:
            u = q.popleft(); lu = level[u] + 1
            for e in adj[u]:
                if e[2] > _EPS and level[e[0]] == -1: level[e[0]] = lu; q.append(e[0])
        if level[t_idx] == -1: break
        ptr = [0] * n; stk: List[int] = [s_idx]; pe_stk: List[List[Any]] = []
        while stk:
            u = stk[-1]
            if u == t_idx:
                b = min(e[2] for e in pe_stk); k_sat = -1
                for idx_e, e in enumerate(pe_stk):
                    rev = adj[e[0]][e[1]]
                    if undo is not None: undo.append((e, e[2])); undo.append((rev, rev[2]))
                    e[2] -= b; rev[2] += b
                    if k_sat == -1 and e[2] <= _EPS: k_sat = idx_e
                flow += b
                if k_sat != -1: del stk[k_sat + 1 :]; del pe_stk[k_sat:]
                continue
            au = adj[u]; n_au = len(au); lu = level[u] + 1; pushed_down = False
            while ptr[u] < n_au:
                e = au[ptr[u]]; v = e[0]
                if level[v] == lu and e[2] > _EPS: stk.append(v); pe_stk.append(e); pushed_down = True; break
                ptr[u] += 1
            if not pushed_down:
                level[u] = -1; stk.pop()
                if pe_stk: pe_stk.pop()
    return flow


def max_flow_min_cut(edges: Sequence[Any], source: Any, sink: Any, *, nodes: Optional[Sequence[Any]] = None, compute_sensitivity: bool = False) -> Dict[str, Any]:
    """Dinic max-flow, canonical S-T min-cut, and optional exact residual-bypass SPOF edge sensitivity."""
    ordered, idx_of, parsed = _build_graph_meta(nodes, edges)
    if source not in idx_of or sink not in idx_of: raise ValueError("Source and sink must exist in graph")
    s_idx, t_idx, n = idx_of[source], idx_of[sink], len(ordered)
    if s_idx == t_idx: raise ValueError("Source and sink must be distinct")

    def _build(skip_idx: int = -1) -> Tuple[List[List[List[Any]]], List[Tuple[int, int, List[Any], List[Any], float]]]:
        adj_g: List[List[List[Any]]] = [[] for _ in range(n)]; refs: List[Tuple[int, int, List[Any], List[Any], float]] = []
        for idx, (u, v, cp, _) in enumerate(parsed):
            if cp < -_EPS or not math.isfinite(cp): raise ValueError(f"Invalid capacity {cp} at edge {idx}")
            c = 0.0 if idx == skip_idx else float(cp)
            fwd = [v, len(adj_g[v]), c]; rev = [u, len(adj_g[u]), 0.0]
            adj_g[u].append(fwd); adj_g[v].append(rev); refs.append((u, v, fwd, rev, c))
        return adj_g, refs

    adj, edge_refs = _build(); max_f = _dinic_run(adj, s_idx, t_idx)
    reach = [False] * n; reach[s_idx] = True; q_cut = deque([s_idx])
    while q_cut:
        u = q_cut.popleft()
        for e in adj[u]:
            if e[2] > _EPS and not reach[e[0]]: reach[e[0]] = True; q_cut.append(e[0])
    min_cut_edges, edge_flows = [], []
    for idx, (u, v, fwd, _, cp) in enumerate(edge_refs):
        fl = max(0.0, cp - fwd[2]); edge_flows.append(fl)
        if cp > _EPS and reach[u] and not reach[v]:
            min_cut_edges.append({"edge_index": idx, "u": ordered[u], "v": ordered[v], "capacity": cp, "flow": fl})

    crit_edges: List[Dict[str, Any]] = []
    if compute_sensitivity:
        seen, par_v, par_e, stamp = [0] * n, [-1] * n, [None] * n, [0]

        def _has_bypass(src: int, dst: int, req: float, blk: List[Any]) -> bool:
            stamp[0] += 1; st = stamp[0]; seen[src] = st; q_b = deque([src])
            while q_b:
                u = q_b.popleft()
                for e in adj[u]:
                    if e is not blk and e[2] >= req:
                        v = e[0]
                        if v == dst: return True
                        if seen[v] != st: seen[v] = st; q_b.append(v)
            return False

        def _push_cap(src: int, dst: int, limit: float, undo: List[Tuple[List[Any], float]]) -> float:
            pushed = 0.0
            while pushed < limit - _EPS:
                stamp[0] += 1; st = stamp[0]; seen[src] = st; par_v[src] = src; q_p, found = deque([src]), False
                while q_p and not found:
                    u = q_p.popleft()
                    for e in adj[u]:
                        if e[2] > _EPS and seen[e[0]] != st:
                            v = e[0]; seen[v], par_v[v], par_e[v] = st, u, e
                            if v == dst: found = True; break
                            q_p.append(v)
                if not found: break
                aug, cur = limit - pushed, dst
                while cur != src:
                    if par_e[cur][2] < aug: aug = par_e[cur][2]
                    cur = par_v[cur]
                cur = dst
                while cur != src:
                    e = par_e[cur]; rev = adj[e[0]][e[1]]; undo.append((e, e[2])); undo.append((rev, rev[2]))
                    e[2] -= aug; rev[2] += aug; cur = par_v[cur]
                pushed += aug
            return pushed

        for idx, (u, v, fwd, rev, cp) in enumerate(edge_refs):
            fe = cp - fwd[2]
            if fe <= _EPS or _has_bypass(u, v, fe - _EPS, fwd): continue
            undo: List[Tuple[List[Any], float]] = [(fwd, fwd[2]), (rev, rev[2])]; fwd[2] = rev[2] = 0.0
            d_rem = fe - _push_cap(u, v, fe, undo); drop = 0.0
            if d_rem > _EPS:
                p1 = d_rem if u == s_idx else _push_cap(u, s_idx, d_rem, undo)
                p2 = d_rem if v == t_idx else _push_cap(t_idx, v, d_rem, undo)
                if p1 >= d_rem - _EPS and p2 >= d_rem - _EPS: drop = max(0.0, d_rem - _dinic_run(adj, s_idx, t_idx, undo))
                else: drop = max(0.0, max_f - _dinic_run(_build(skip_idx=idx)[0], s_idx, t_idx))
            if drop > 1e-9: crit_edges.append({"edge_index": idx, "u": ordered[u], "v": ordered[v], "capacity": cp, "flow": fe, "flow_drop": drop})
            for e_obj, old_c in reversed(undo): e_obj[2] = old_c
        crit_edges.sort(key=lambda r: (-r["flow_drop"], r["edge_index"]))

    return {"max_flow": max_f, "min_cut_capacity": sum(e["capacity"] for e in min_cut_edges), "min_cut_edges": min_cut_edges, "source_side_nodes": [ordered[i] for i in range(n) if reach[i]], "sink_side_nodes": [ordered[i] for i in range(n) if not reach[i]], "edge_flows": edge_flows, "critical_edges": crit_edges, "spof_count": len(crit_edges)}


def min_cost_flow(edges: Sequence[Any], source: Any, sink: Any, *, nodes: Optional[Sequence[Any]] = None, target_flow: Optional[float] = None) -> Dict[str, Any]:
    """Successive Shortest Path with SPFA negative-cost initial potentials and early-exit Johnson-Dijkstra."""
    ordered, idx_of, parsed = _build_graph_meta(nodes, edges)
    if source not in idx_of or sink not in idx_of: raise ValueError("Source and sink must exist in graph")
    s_idx, t_idx, n = idx_of[source], idx_of[sink], len(ordered)
    if s_idx == t_idx: raise ValueError("Source and sink must be distinct")
    adj: List[List[List[Any]]] = [[] for _ in range(n)]; refs: List[Tuple[List[Any], float]] = []; has_neg = False
    for idx, (u, v, cp, cs) in enumerate(parsed):
        if cp < -_EPS or not math.isfinite(cp) or not math.isfinite(cs): raise ValueError(f"Invalid capacity/cost at edge {idx}")
        if cp > _EPS and cs < -_EPS: has_neg = True
        fwd = [v, len(adj[v]), cp, cs]; rev = [u, len(adj[u]), 0.0, -cs]
        adj[u].append(fwd); adj[v].append(rev); refs.append((fwd, cp))
    pot = [0.0] * n
    if has_neg:
        pot = [_INF] * n; pot[s_idx] = 0.0; iq, cnt, q = [False] * n, [0] * n, deque([s_idx]); iq[s_idx] = True
        while q:
            u = q.popleft(); iq[u] = False; pu = pot[u]
            for e in adj[u]:
                if e[2] > _EPS and pu + e[3] < pot[e[0]] - _EPS:
                    v = e[0]; pot[v] = pu + e[3]
                    if not iq[v]:
                        cnt[v] += 1
                        if cnt[v] >= n: raise ValueError("Negative-cost residual cycle detected in min_cost_flow")
                        q.append(v); iq[v] = True
        for i in range(n):
            if pot[i] >= _INF * 0.5: pot[i] = 0.0
    rem = _INF if target_flow is None else float(target_flow)
    flow, total_cost = 0.0, 0.0
    while flow < rem - 1e-9:
        dist, pv, pe = [_INF] * n, [-1] * n, [None] * n; dist[s_idx] = 0.0; pq: List[Tuple[float, int]] = [(0.0, s_idx)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist[u] + _EPS: continue
            if u == t_idx: break
            pu = pot[u]
            for e in adj[u]:
                if e[2] > _EPS:
                    v = e[0]; nd = d + e[3] + pu - pot[v]
                    if nd < dist[v] - _EPS: dist[v], pv[v], pe[v] = nd, u, e; heapq.heappush(pq, (nd, v))
        if dist[t_idx] >= _INF * 0.5: break
        dt = dist[t_idx]
        for i in range(n): pot[i] += dist[i] if dist[i] < dt else dt
        push, cur = rem - flow, t_idx
        while cur != s_idx:
            if pe[cur][2] < push: push = pe[cur][2]
            cur = pv[cur]
        flow += push; total_cost += push * (pot[t_idx] - pot[s_idx]); cur = t_idx
        while cur != s_idx:
            e = pe[cur]; e[2] -= push; adj[e[0]][e[1]][2] += push; cur = pv[cur]
    feasible = True if target_flow is None else (flow >= float(target_flow) - 1e-7)
    return {"flow": flow, "total_cost": total_cost, "feasible": feasible, "edge_flows": [max(0.0, cp - f[2]) for f, cp in refs]}


def _normalize_marginals(supply: Sequence[float], demand: Sequence[float]) -> Tuple[List[float], List[float], float]:
    a, b = [float(x) for x in supply], [float(x) for x in demand]
    if not a or not b or any(x < 0.0 for x in a) or any(x < 0.0 for x in b): raise ValueError("Supply and demand must be non-empty and non-negative")
    sa, sb = sum(a), sum(b)
    if sa <= 0.0 or sb <= 0.0 or abs(sa - sb) > 1e-5 * max(sa, sb): raise ValueError(f"Unbalanced positive marginals: sum(a)={sa}, sum(b)={sb}")
    return [x / sa for x in a], [x / sb for x in b], sa


def sinkhorn_ot(
    supply: Sequence[float], demand: Sequence[float], cost_matrix: Sequence[Sequence[float]], *,
    reg: float = 0.05, max_iter: int = 120, tol: float = 1e-6, omega: float = 1.5, log_domain: Optional[bool] = None, return_plan: bool = True,
) -> Dict[str, Any]:
    """Over-relaxed Sinkhorn Optimal Transport with automatic log-domain fallback under extreme regularization."""
    a, b, mass = _normalize_marginals(supply, demand); n, m = len(a), len(b); C = [[float(x) for x in row] for row in cost_matrix]
    if len(C) != n or any(len(r) != m for r in C) or reg <= 0.0: raise ValueError("Invalid cost_matrix dimensions or reg <= 0")
    inv_eps = -1.0 / float(reg); row_mins = [min(r) for r in C]; c_min = min(row_mins)
    use_log = bool(log_domain) or any((row_mins[i] - c_min) * (-inv_eps) > 600.0 for i in range(n))
    if not use_log:
        K = [[math.exp(max(-700.0, (c - c_min) * inv_eps)) for c in r] for r in C]; Kt = [[K[i][j] for i in range(n)] for j in range(m)]
        u, v, iters = [1.0] * n, [1.0] * m, 0
        for it in range(max_iter):
            iters = it + 1
            for i in range(n):
                if (s := sum(map(mul, K[i], v))) <= 1e-300: use_log = True; break
                nu = a[i] / s
                u[i] = (u[i] ** (1.0 - omega)) * (nu ** omega) if (it > 0 and omega != 1.0 and 1e-100 < nu < 1e100 and 1e-100 < u[i] < 1e100) else nu
            if use_log: break
            for j in range(m):
                if (s := sum(map(mul, Kt[j], u))) <= 1e-300: use_log = True; break
                nv = b[j] / s
                v[j] = (v[j] ** (1.0 - omega)) * (nv ** omega) if (it > 0 and omega != 1.0 and 1e-100 < nv < 1e100 and 1e-100 < v[j] < 1e100) else nv
            if use_log: break
            if (it & 3) == 3 and max(abs(u[i] * sum(map(mul, K[i], v)) - a[i]) for i in range(n)) < tol: break
        if not use_log:
            for i in range(n): u[i] = a[i] / max(1e-300, sum(map(mul, K[i], v)))
            row_err = max(abs(u[i] * sum(map(mul, K[i], v)) - a[i]) for i in range(n))
            col_err = max(abs(v[j] * sum(map(mul, Kt[j], u)) - b[j]) for j in range(m))
            t_cost = mass * sum(u[i] * sum(map(mul, map(mul, K[i], v), C[i])) for i in range(n))
            plan = [[mass * u[i] * K[i][j] * v[j] for j in range(m)] for i in range(n)] if return_plan else []
            return {"transport_cost": t_cost, "marginal_error": max(row_err, col_err), "row_error": row_err, "col_error": col_err, "iterations": iters, "mode": "overrelaxed_scaling", "plan": plan}
    la, lb = [math.log(max(x, 1e-300)) for x in a], [math.log(max(x, 1e-300)) for x in b]
    f, g, iters = [0.0] * n, [0.0] * m, 0
    for it in range(max_iter):
        iters = it + 1
        for i in range(n):
            Ci = C[i]; mx = max((g[j] - Ci[j]) / reg for j in range(m))
            f[i] = reg * (la[i] - mx - math.log(sum(math.exp((g[j] - Ci[j]) / reg - mx) for j in range(m))))
        for j in range(m):
            mx = max((f[i] - C[i][j]) / reg for i in range(n))
            g[j] = reg * (lb[j] - mx - math.log(sum(math.exp((f[i] - C[i][j]) / reg - mx) for i in range(n))))
        if (it & 3) == 3 and max(abs(sum(math.exp(max(-700.0, (f[i] + g[j] - C[i][j]) / reg)) for j in range(m)) - a[i]) for i in range(n)) < tol: break
    P = [[mass * math.exp(max(-700.0, (f[i] + g[j] - C[i][j]) / reg)) for j in range(m)] for i in range(n)]
    row_err = max(abs(sum(P[i]) / mass - a[i]) for i in range(n))
    col_err = max(abs(sum(P[i][j] for i in range(n)) / mass - b[j]) for j in range(m))
    return {"transport_cost": sum(P[i][j] * C[i][j] for i in range(n) for j in range(m)), "marginal_error": max(row_err, col_err), "row_error": row_err, "col_error": col_err, "iterations": iters, "mode": "log_domain", "plan": P if return_plan else []}


def sinkhorn_kronecker_ot(
    supply: Sequence[float], demand: Sequence[float], zone_cost: Sequence[Sequence[float]],
    time_cost: Sequence[Sequence[float]], slot_bias: Sequence[float], *, reg: float = 0.011, omega: float = 1.62, max_iter: int = 80, tol: float = 1e-5,
) -> Dict[str, Any]:
    """Separable O(Z*T*(Z+T)) over-relaxed Sinkhorn on Z x T grids, algebraically identical to full (ZT)x(ZT)."""
    a, b, mass = _normalize_marginals(supply, demand); Z, T = len(zone_cost), len(time_cost); N = Z * T
    if len(a) != N or len(b) != N or len(slot_bias) != N or reg <= 0.0 or any(len(r) != Z for r in zone_cost) or any(len(r) != T for r in time_cost): raise ValueError("Kronecker OT dimension mismatch")
    inv_eps = -1.0 / float(reg)
    z_min, t_min, s_min = min(min(r) for r in zone_cost), min(min(r) for r in time_cost), min(slot_bias)
    Kz = [[math.exp(max(-700.0, (c - z_min) * inv_eps)) for c in r] for r in zone_cost]; Kzt = [[Kz[z1][z2] for z1 in range(Z)] for z2 in range(Z)]
    Kt = [[math.exp(max(-700.0, (c - t_min) * inv_eps)) for c in r] for r in time_cost]; Ktt = [[Kt[t1][t2] for t1 in range(T)] for t2 in range(T)]
    w = [math.exp(max(-700.0, (p - s_min) * inv_eps)) for p in slot_bias]
    u, v, iters = [1.0] * N, [1.0] * N, 0
    tmp_tz, u_tz, tmp_zt = [[0.0] * Z for _ in range(T)], [[0.0] * Z for _ in range(T)], [[0.0] * T for _ in range(Z)]
    kv, ktu, wv = [0.0] * N, [0.0] * N, [0.0] * N

    def _mv_k(vec_v: List[float], out: List[float]) -> None:
        for idx in range(N): wv[idx] = w[idx] * vec_v[idx]
        for z2 in range(Z):
            sl = wv[z2 * T : (z2 + 1) * T]
            for t1 in range(T): tmp_tz[t1][z2] = sum(map(mul, Kt[t1], sl))
        for z1 in range(Z):
            kz1, off = Kz[z1], z1 * T
            for t1 in range(T): out[off + t1] = sum(map(mul, kz1, tmp_tz[t1]))

    def _mv_kt(vec_u: List[float], out: List[float]) -> None:
        for z1 in range(Z):
            off = z1 * T
            for t1 in range(T): u_tz[t1][z1] = vec_u[off + t1]
        for t1 in range(T):
            ut1 = u_tz[t1]
            for z2 in range(Z): tmp_zt[z2][t1] = sum(map(mul, Kzt[z2], ut1))
        for z2 in range(Z):
            tz, off = tmp_zt[z2], z2 * T
            for t2 in range(T): out[off + t2] = w[off + t2] * sum(map(mul, Ktt[t2], tz))

    for it in range(max_iter):
        iters = it + 1; _mv_k(v, kv)
        for i in range(N):
            nu = a[i] / (kv[i] if kv[i] > 1e-300 else 1e-300)
            u[i] = (u[i] ** (1.0 - omega)) * (nu ** omega) if (it > 0 and 1e-100 < nu < 1e100 and 1e-100 < u[i] < 1e100) else nu
        _mv_kt(u, ktu)
        for j in range(N):
            nv = b[j] / (ktu[j] if ktu[j] > 1e-300 else 1e-300)
            v[j] = (v[j] ** (1.0 - omega)) * (nv ** omega) if (it > 0 and 1e-100 < nv < 1e100 and 1e-100 < v[j] < 1e100) else nv
        if (it & 3) == 3:
            _mv_k(v, kv)
            if max(abs(u[i] * kv[i] - a[i]) for i in range(N)) < tol: break
    _mv_k(v, kv)
    for i in range(N): u[i] = a[i] / (kv[i] if kv[i] > 1e-300 else 1e-300)
    _mv_kt(u, ktu)
    row_err, col_err = max(abs(u[i] * kv[i] - a[i]) for i in range(N)), max(abs(v[j] * ktu[j] - b[j]) for j in range(N))
    cost_spot = sum(v[j] * ktu[j] * slot_bias[j] for j in range(N))
    for idx in range(N): wv[idx] = w[idx] * v[idx]
    for z2 in range(Z):
        sl = wv[z2 * T : (z2 + 1) * T]
        for t1 in range(T): tmp_zt[z2][t1] = sum(map(mul, Kt[t1], sl))
    cost_zone = sum(zone_cost[z1][z2] * Kz[z1][z2] * sum(map(mul, u[z1 * T : (z1 + 1) * T], tmp_zt[z2])) for z1 in range(Z) for z2 in range(Z))
    for z1 in range(Z):
        off = z1 * T
        for t1 in range(T): u_tz[t1][z1] = u[off + t1]
    cost_time = 0.0
    for z2 in range(Z):
        kz2, wv_sl = Kzt[z2], wv[z2 * T : (z2 + 1) * T]; ut = [sum(map(mul, kz2, u_tz[t1])) for t1 in range(T)]
        for t1 in range(T): cost_time += ut[t1] * sum(map(mul, map(mul, Kt[t1], time_cost[t1]), wv_sl))
    return {"transport_cost": mass * (cost_spot + cost_zone + cost_time), "marginal_error": max(row_err, col_err), "row_error": row_err, "col_error": col_err, "iterations": iters, "z_dim": Z, "t_dim": T, "u": u, "v": v}


class Atom6GraphOTCore:
    """Unified L1 mathematical kernel for graph flow, optimal transport, and multi-hop arbitrage."""
    ATOM_ID = ATOM_ID
    spfa_negative_cycle, max_flow_min_cut = staticmethod(spfa_negative_cycle), staticmethod(max_flow_min_cut)
    min_cost_flow, sinkhorn_ot, sinkhorn_kronecker_ot = staticmethod(min_cost_flow), staticmethod(sinkhorn_ot), staticmethod(sinkhorn_kronecker_ot)

    def execute(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        op = str(payload.get("op", "")).strip().lower()
        if op == "info": return {"atom_id": ATOM_ID, "ops": ["spfa_negative_cycle", "max_flow_min_cut", "min_cost_flow", "sinkhorn_ot", "sinkhorn_kronecker_ot", "info"]}
        if op == "spfa_negative_cycle": return spfa_negative_cycle(payload["edges"], nodes=payload.get("nodes"), source=payload.get("source"), eps=float(payload.get("eps", _EPS)))
        if op == "max_flow_min_cut": return max_flow_min_cut(payload["edges"], payload["source"], payload["sink"], nodes=payload.get("nodes"), compute_sensitivity=bool(payload.get("compute_sensitivity", False)))
        if op == "min_cost_flow": return min_cost_flow(payload["edges"], payload["source"], payload["sink"], nodes=payload.get("nodes"), target_flow=None if payload.get("target_flow") is None else float(payload["target_flow"]))
        if op == "sinkhorn_ot": return sinkhorn_ot(payload["supply"], payload["demand"], payload["cost_matrix"], reg=float(payload.get("reg", 0.05)), max_iter=int(payload.get("max_iter", 120)), tol=float(payload.get("tol", 1e-6)), omega=float(payload.get("omega", 1.5)), log_domain=payload.get("log_domain"), return_plan=bool(payload.get("return_plan", True)))
        if op == "sinkhorn_kronecker_ot": return sinkhorn_kronecker_ot(payload["supply"], payload["demand"], payload["zone_cost"], payload["time_cost"], payload["slot_bias"], reg=float(payload.get("reg", 0.011)), omega=float(payload.get("omega", 1.62)), max_iter=int(payload.get("max_iter", 80)), tol=float(payload.get("tol", 1e-5)))
        raise ValueError(f"Unknown Atom 6 op: {op!r}")


_ATOM = Atom6GraphOTCore()
execute = _ATOM.execute

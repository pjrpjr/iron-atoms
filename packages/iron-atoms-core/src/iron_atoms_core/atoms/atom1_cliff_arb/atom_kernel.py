"""Atom 1 (1mm L1 Core): Universal Nonlinear Cliff Solver & Optimal Dispatch Kernel."""
from __future__ import annotations

import heapq
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

_PHI, _INF = (math.sqrt(5.0) - 1.0) * 0.5, float("inf")


def _median(vals: Sequence[float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    m = len(s) // 2
    return s[m] if (len(s) & 1) else 0.5 * (s[m - 1] + s[m])


def _demurrage(dwell: float, free_days: float, tiers: Sequence[Sequence[float]]) -> float:
    extra = max(0.0, dwell - free_days)
    if extra <= 0.0 or not tiers:
        return 0.0
    cost, prev = 0.0, 0.0
    for cap, rate in tiers:
        c = float(cap)
        cost += max(0.0, min(extra, c) - prev) * float(rate)
        prev = max(prev, c)
        if extra <= prev:
            break
    return cost + max(0.0, extra - prev) * float(tiers[-1][1])


def _build_fn(spec: Mapping[str, Any]) -> Callable[[float], float]:
    kind = str(spec.get("kind", "tender_scoring"))
    if kind == "tender_scoring":
        pb, uc = float(spec["p_bench"]), float(spec["unit_cost"])
        m_sc, t_sc = float(spec.get("max_score", 60.0)), float(spec.get("tech_score", 35.0))
        w_th, w_k = float(spec.get("win_threshold", 88.0)), float(spec.get("win_steepness", 0.9))
        a_lo, b_hi = float(spec.get("alpha_below", 1.0)), float(spec.get("beta_above", 2.0))
        d_fl, c_hi = float(spec.get("dump_floor", 0.85 * pb)), float(spec.get("cap_ceiling", 1.15 * pb))
        kink_drop = float(spec.get("below_opt_penalty", 0.0))

        def _tender(b: float) -> float:
            if b < d_fl or b > c_hi:
                return 0.0
            dev = (b - pb) / pb * 100.0
            pen = b_hi * dev if dev >= 0.0 else a_lo * (-dev) + (kink_drop if dev < -1.0 else 0.0)
            z = max(-40.0, min(40.0, w_k * (t_sc + max(0.0, m_sc - pen) - w_th)))
            return (1.0 / (1.0 + math.exp(-z))) * (b - uc)

        return _tender
    if kind == "piecewise_poly":
        segs = [(float(s["lo"]), float(s["hi"]), [float(c) for c in s["coeffs"]]) for s in spec["segments"]]
        return lambda x: next((sum(c * (x ** i) for i, c in enumerate(cs)) for a, b, cs in segs if a <= x <= b), 0.0)
    raise ValueError(f"Unsupported fn_spec kind: {kind}")


class CliffArbitrageAtom:
    """Universal 1mm solver for nonlinear cliffs, neg-price DP, floor inference & rerouting."""

    def bisect_cliffs(
        self, eval_fn: Callable[[float], float], lo: float, hi: float, *,
        tol: float = 1e-6, coarse_probes: int = 40, max_cliffs: int = 8,
        jump_ratio: float = 4.0, kink_ratio: float = 2.5, optimize: bool = True,
    ) -> Dict[str, Any]:
        if hi <= lo or tol <= 0.0:
            raise ValueError("Require hi > lo and tol > 0")
        m, fn = max(12, int(coarse_probes)), eval_fn
        h = (hi - lo) / m
        xs = [lo + i * h for i in range(m + 1)]
        ys = [float(fn(x)) for x in xs]
        evals = m + 1
        slopes = [(ys[i + 1] - ys[i]) / h for i in range(m)]
        curvs = [abs(slopes[i] - slopes[i - 1]) for i in range(1, m)]
        abs_s = [abs(s) for s in slopes]
        med_s, max_s = _median(abs_s), max(abs_s, default=0.0)
        scale_s = max(med_s, 1e-9 * max(1.0, (max(ys) - min(ys)) / (hi - lo)))
        scale_k = max(_median(curvs), 1e-9 * max(med_s, max_s, 1.0))

        raw: List[Tuple[float, int, int]] = []
        for i, a_s in enumerate(abs_s):
            if a_s > jump_ratio * scale_s and abs(ys[i + 1] - ys[i]) > tol:
                if (i == 0 or a_s >= abs_s[i - 1]) and (i == m - 1 or a_s >= abs_s[i + 1]):
                    raw.append((a_s / scale_s + 1e3, i, i + 1))
        nc = len(curvs)
        for j, c in enumerate(curvs):
            if c > kink_ratio * scale_k and (j == 0 or c >= curvs[j - 1]) and (j == nc - 1 or c >= curvs[j + 1]):
                raw.append((c / scale_k, j, j + 2))
        raw.sort(key=lambda t: t[0], reverse=True)
        brackets: List[Tuple[int, int]] = []
        for _, ia, ib in raw:
            mid = 0.5 * (xs[ia] + xs[ib])
            if len(brackets) >= max_cliffs:
                break
            if not any(xs[pa] <= mid <= xs[pb] for pa, pb in brackets):
                brackets.append((ia, ib))

        cliffs: List[Dict[str, Any]] = []
        for ia, ib in brackets:
            x0, x4, y0, y4 = xs[ia], xs[ib], ys[ia], ys[ib]
            x2 = 0.5 * (x0 + x4)
            y2 = float(fn(x2)); evals += 1
            init_diff: Optional[float] = None
            outer_ref: Optional[float] = None
            step, aborted = 0, False
            while (x4 - x0) > tol:
                x1, x3 = 0.5 * (x0 + x2), 0.5 * (x2 + x4)
                y1, y3 = float(fn(x1)), float(fn(x3)); evals += 2
                q = 0.25 * (x4 - x0)
                d0, d1, d2, d3 = (y1 - y0) / q, (y2 - y1) / q, (y3 - y2) / q, (y4 - y3) / q
                od = abs(d3 - d0)
                if step == 0:
                    init_diff = od
                elif step == 4 and init_diff and od < 0.22 * init_diff and max(abs(d0), abs(d1), abs(d2), abs(d3)) < 3.0 * (abs(d0) + abs(d3) + 1e-9):
                    aborted = True
                    break
                if outer_ref is None and (x4 - x0) <= 32.0 * tol:
                    outer_ref = od
                g0, g1, g2 = abs(d1 - d0), abs(d2 - d1), abs(d3 - d2)
                if g0 >= g1 and g0 >= g2:
                    x4, y4, x2, y2 = x2, y2, x1, y1
                elif g1 >= g2:
                    x0, y0, x4, y4 = x1, y1, x3, y3
                else:
                    x0, y0, x2, y2 = x2, y2, x3, y3
                step += 1
            if aborted:
                continue
            x1, x3 = 0.5 * (x0 + x2), 0.5 * (x2 + x4)
            y1, y3 = float(fn(x1)), float(fn(x3)); evals += 2
            q = max(1e-15, 0.25 * (x4 - x0))
            ds = [(y1 - y0) / q, (y2 - y1) / q, (y3 - y2) / q, (y4 - y3) / q]
            med_d, max_d, outer_diff = _median([abs(d) for d in ds]), max(abs(d) for d in ds), abs(ds[3] - ds[0])
            jump_est = (y4 - y0) - _median(ds) * (x4 - x0)
            is_jump = max_d > 4.0 * max(med_d, 1e-9) and abs(jump_est) > max(1e-5, 2.0 * med_d * (x4 - x0))
            is_kink = (not is_jump) and outer_diff > 1e-5 and (outer_ref is None or outer_ref <= 1e-12 or (outer_diff / outer_ref) > 0.30)
            cx = 0.5 * (x0 + x4)
            if (is_jump or is_kink) and not any(abs(cx - prev["x"]) <= 4.0 * tol for prev in cliffs):
                cliffs.append({"x": cx, "kind": "jump" if is_jump else "kink", "left_val": y0, "right_val": y4,
                               "jump": jump_est if is_jump else 0.0, "left_slope": ds[0], "right_slope": ds[3], "slope_change": ds[3] - ds[0]})
        cliffs.sort(key=lambda c: c["x"])
        cliffs = cliffs[:max_cliffs]

        opt: Optional[Dict[str, float]] = None
        if optimize:
            bi0 = max(range(m + 1), key=ys.__getitem__)
            best_x, best_v = xs[bi0], ys[bi0]
            knots = [lo] + [c["x"] for c in cliffs] + [hi]
            for c in cliffs:
                for pt in (max(lo, c["x"] - tol), c["x"], min(hi, c["x"] + tol)):
                    v = float(fn(pt)); evals += 1
                    if v > best_v:
                        best_x, best_v = pt, v
            for p, q_end in zip(knots, knots[1:]):
                seg_lo, seg_hi = min(hi, p + tol), max(lo, q_end - tol)
                if seg_hi - seg_lo <= 2.0 * tol:
                    continue
                idxs = [i for i in range(m + 1) if seg_lo <= xs[i] <= seg_hi]
                if idxs:
                    bi = max(idxs, key=ys.__getitem__)
                    ga = seg_lo if bi == idxs[0] else max(seg_lo, xs[bi - 1])
                    gb = seg_hi if bi == idxs[-1] else min(seg_hi, xs[bi + 1])
                else:
                    ga, gb = seg_lo, seg_hi
                cp, dp_pt = gb - _PHI * (gb - ga), ga + _PHI * (gb - ga)
                fc, fd = float(fn(cp)), float(fn(dp_pt)); evals += 2
                while (gb - ga) > tol:
                    if fc < fd:
                        ga, cp, fc = cp, dp_pt, fd
                        dp_pt = ga + _PHI * (gb - ga); fd = float(fn(dp_pt)); evals += 1
                    else:
                        gb, dp_pt, fd = dp_pt, cp, fc
                        cp = gb - _PHI * (gb - ga); fc = float(fn(cp)); evals += 1
                xm = 0.5 * (ga + gb)
                vm = float(fn(xm)); evals += 1
                if vm > best_v:
                    best_x, best_v = xm, vm
            opt = {"x": best_x, "value": best_v}
        return {"cliffs": cliffs, "optimum": opt, "evals": evals, "tolerance": tol}

    def solve_negative_price_dispatch(
        self, prices: Sequence[float], power_kw: float, battery_kwh: float,
        min_run_slots: int, fee_per_kwh: float, *, slot_hours: float = 0.25,
        price_scale: float = 0.001, compute_rev_per_kwh: float = 0.0,
        startup_cost: float = 0.0, discharge_eff: float = 0.90, max_soc_steps: int = 20,
    ) -> Dict[str, Any]:
        n = len(prices)
        if n == 0:
            return {"optimal_profit": 0.0, "greedy_profit": 0.0, "dp_advantage_over_greedy": 0.0,
                    "energy_harvested_kwh": 0.0, "negative_slots_total": 0, "negative_slots_captured": 0,
                    "mode_counts": {}, "schedule": [], "states_evaluated": 0}
        m_run, slot_kwh = max(1, int(min_run_slots)), float(power_kw) * float(slot_hours)
        soc_max = min(max_soc_steps, max(1, int(round(battery_kwh / slot_kwh)))) if (battery_kwh > 0.0 and slot_kwh > 0.0) else 0
        step_kwh = (battery_kwh / soc_max) if soc_max > 0 else 0.0
        n_soc, n_st = soc_max + 1, (m_run + 1) * (soc_max + 1)
        dp, b_st, b_md, states_eval = [-_INF] * n_st, [], [], 0
        dp[0] = 0.0

        for raw_p in prices:
            p = float(raw_p) * price_scale
            nxt, bs, bm = [-_INF] * n_st, [-1] * n_st, ["IDLE"] * n_st

            def _upd(dst: int, val: float, src_i: int, mode: str) -> None:
                if val > nxt[dst]:
                    nxt[dst], bs[dst], bm[dst] = val, src_i, mode

            for r in range(m_run + 1):
                base, can_off = r * n_soc, (r == 0 or r == m_run)
                nr_on, sc = (m_run if r + 1 >= m_run else r + 1), (startup_cost if r == 0 else 0.0)
                for s in range(n_soc):
                    cur = dp[base + s]
                    if cur == -_INF:
                        continue
                    states_eval += 1; src = base + s
                    if can_off:
                        _upd(s, cur, src, "IDLE")
                        if s < soc_max:
                            _upd(s + 1, cur - step_kwh * (p + fee_per_kwh), src, "CHARGE")
                        if s > 0:
                            _upd(s - 1, cur + step_kwh * (discharge_eff * p - fee_per_kwh), src, "DISCHARGE")
                    _upd(nr_on * n_soc + s, cur + slot_kwh * (compute_rev_per_kwh - p - fee_per_kwh) - sc, src, "GRID_COMPUTE")
                    if s > 0 and step_kwh > 0.0:
                        rem = max(0.0, slot_kwh - discharge_eff * step_kwh)
                        _upd(nr_on * n_soc + s - 1, cur + slot_kwh * compute_rev_per_kwh - rem * (p + fee_per_kwh) - sc, src, "BATT_COMPUTE")
            dp = nxt; b_st.append(bs); b_md.append(bm)

        best_val, cur_idx = max((dp[r * n_soc + s], r * n_soc + s) for r in (0, m_run) for s in range(n_soc))
        schedule = [""] * n
        for t in range(n - 1, -1, -1):
            schedule[t], cur_idx = b_md[t][cur_idx], b_st[t][cur_idx]

        med_p, g_prof, g_r, g_s = _median([float(x) * price_scale for x in prices]), 0.0, 0, 0
        for t, raw_p in enumerate(prices):
            p = float(raw_p) * price_scale
            gc_val = slot_kwh * (compute_rev_per_kwh - p - fee_per_kwh) - (startup_cost if g_r == 0 else 0.0)
            if (0 < g_r < m_run) or (((g_r == 0 and (n - t) >= m_run) or g_r == m_run) and gc_val > 0.0):
                g_prof += gc_val; g_r = m_run if g_r + 1 >= m_run else g_r + 1
            else:
                g_r = 0
                if g_s < soc_max and (p < -fee_per_kwh or p < med_p * 0.85):
                    g_prof -= step_kwh * (p + fee_per_kwh); g_s += 1
                elif g_s > 0 and (discharge_eff * p - fee_per_kwh) > max(0.0, med_p * 0.95):
                    g_prof += step_kwh * (discharge_eff * p - fee_per_kwh); g_s -= 1

        counts: Dict[str, int] = {}
        harvested, neg_tot, neg_cap = 0.0, 0, 0
        for raw_p, mode in zip(prices, schedule):
            counts[mode] = counts.get(mode, 0) + 1
            if raw_p < 0.0:
                neg_tot += 1; neg_cap += int(mode in ("CHARGE", "GRID_COMPUTE"))
            harvested += slot_kwh if mode == "GRID_COMPUTE" else (step_kwh if mode == "CHARGE" else 0.0)
        return {"optimal_profit": round(best_val, 6), "greedy_profit": round(g_prof, 6),
                "dp_advantage_over_greedy": round(best_val - g_prof, 6), "energy_harvested_kwh": round(harvested, 4),
                "negative_slots_total": neg_tot, "negative_slots_captured": neg_cap,
                "mode_counts": counts, "schedule": schedule, "states_evaluated": states_eval}

    def infer_reservation_floor(
        self, observed_awards: Sequence[Any], target_seats: int, renewal_urgency: float, *,
        list_price_per_seat: Optional[float] = None, reference_seats: int = 100, vendor_pressure: float = 0.70,
    ) -> Dict[str, Any]:
        units = sorted(
            float(it.get("amount", it.get("Award Amount", 0.0))) / float(it.get("seats", reference_seats))
            if isinstance(it, Mapping) else float(it) / max(1, reference_seats)
            for it in observed_awards
            if (isinstance(it, Mapping) and float(it.get("amount", it.get("Award Amount", 0.0))) > 0.0)
            or (not isinstance(it, Mapping) and float(it) > 0.0)
        )
        if not units:
            raise ValueError("observed_awards must contain positive values")
        n, u_min = len(units), units[0]
        k = min(n, max(2, int(math.sqrt(n)) + 1))
        theta_os = (max(0.25 * u_min, u_min - sum((n - j) * (units[j] - units[j - 1]) for j in range(1, k)) / ((k - 1) * n))
                    if n >= 2 else 0.75 * u_min)
        logs = [math.log(u) for u in units]
        mu = sum(logs) / n
        sigma = math.sqrt(sum((x - mu) ** 2 for x in logs) / max(1, n - 1))
        cred, vol_m = n / (n + 5.0), max(0.65, min(1.35, (max(1, target_seats) / max(1, reference_seats)) ** (-0.08)))
        floor_s = min(u_min, cred * theta_os + (1.0 - cred) * math.exp(mu - 1.645 * sigma)) * vol_m
        anchor_s = float(list_price_per_seat) if list_price_per_seat else max(units[int(0.75 * (n - 1))] * vol_m, floor_s * 1.45)

        urg, vp = max(0.0, min(1.0, float(renewal_urgency))), max(0.0, min(1.0, float(vendor_pressure)))
        a_b, a_v = (1.0 - 0.55 * urg) + 0.35 * vp, 0.50 + 0.55 * urg
        nash_s = floor_s + (a_v / (a_v + a_b)) * (anchor_s - floor_s)
        gamma, span = max(0.35, 0.55 + 0.65 * urg - 0.25 * vp), max(1e-6, anchor_s - floor_s)
        cres = self.bisect_cliffs(
            lambda p: 0.0 if p < floor_s else min(1.0, 0.28 + 0.72 * (((p - floor_s) / span) ** gamma)) * max(0.0, anchor_s - p),
            floor_s * 0.7, anchor_s, tol=1e-4, coarse_probes=48)
        opt_s = cres["optimum"]["x"] if cres["optimum"] else nash_s
        final_s = 0.5 * (nash_s + opt_s)
        rounds = [("R1_ANCHOR", floor_s * 0.92), ("R2_BENCHMARK_PUSH", floor_s + 0.35 * (final_s - floor_s)),
                  ("R3_MULTIYEAR_CONDITIONAL", floor_s + 0.72 * (final_s - floor_s)), ("R4_WALKAWAY_FINAL", final_s)]
        return {
            "sample_size": n, "target_seats": int(target_seats), "renewal_urgency": urg,
            "anchor_per_seat_usd": round(anchor_s, 2), "reservation_floor_per_seat_usd": round(floor_s, 2),
            "floor_ci90_per_seat_usd": [round(floor_s * 0.88, 2), round(min(u_min * vol_m, floor_s * 1.12), 2)],
            "nash_equilibrium_per_seat_usd": round(nash_s, 2), "cliff_optimal_offer_per_seat_usd": round(opt_s, 2),
            "detected_floor_cliffs": [round(c["x"], 4) for c in cres["cliffs"]],
            "expected_savings_usd": round(max(0.0, (anchor_s - final_s) * target_seats), 2),
            "counter_offer_curve": [{"round": r, "offer_per_seat": round(px, 2), "total_contract_usd": round(px * target_seats, 2),
                                     "discount_vs_anchor_pct": round((1.0 - px / anchor_s) * 100.0, 2)} for r, px in rounds],
        }

    def solve_reroute_spread(
        self, edges: Sequence[Mapping[str, Any]], origin: str, destination: str,
        deadline_days: float, sla_penalty_usd: float, *, volume_teu: int = 1, ppi_multiplier: float = 1.0,
    ) -> Dict[str, Any]:
        def _pareto(use_ghost: bool) -> List[Dict[str, Any]]:
            adj: Dict[str, List[Tuple[str, float, float, int]]] = {}
            for e in edges:
                dem = _demurrage(float(e.get("dwell_days", 0.0)), float(e.get("free_days", 0.0)), e.get("demurrage_tiers", ()))
                g_cap = int(e.get("ghost_capacity_teu", 0)) if use_ghost else 0
                disc = float(e.get("ghost_slot_discount", 0.0)) if (use_ghost and g_cap > 0) else 0.0
                c = float(e["base_freight_usd"]) * ppi_multiplier * (1.0 - disc) + dem
                adj.setdefault(str(e["src"]), []).append((str(e["dst"]), c, float(e["transit_days"]) + float(e.get("dwell_days", 0.0)), g_cap))
            pq, min_t, front = [(0.0, 0.0, origin, (origin,), 10**9)], {}, []
            while pq:
                cost, arr_t, node, path, g_bot = heapq.heappop(pq)
                if arr_t >= min_t.get(node, _INF):
                    continue
                min_t[node] = arr_t
                if node == destination:
                    sla = sla_penalty_usd if arr_t > deadline_days else 0.0
                    front.append({"path": list(path), "freight_and_demurrage_usd": round(cost, 2), "sla_penalty_usd": round(sla, 2),
                                  "total_cost_per_teu_usd": round(cost + sla, 2), "arrival_days": round(arr_t, 2),
                                  "ghost_bottleneck_teu": 0 if g_bot == 10**9 else g_bot})
                    continue
                for nxt, ec, et, gc in adj.get(node, ()):
                    if nxt not in path:
                        heapq.heappush(pq, (cost + ec, arr_t + et, nxt, path + (nxt,), min(g_bot, gc) if gc > 0 else g_bot))
            front.sort(key=lambda r: (r["total_cost_per_teu_usd"], r["arrival_days"]))
            return front

        g_front, r_front = _pareto(True), _pareto(False)
        if not g_front or not r_front:
            raise ValueError(f"No route found from {origin} to {destination}")
        directs = [
            float(e["base_freight_usd"]) * ppi_multiplier
            + _demurrage(float(e.get("dwell_days", 0.0)), float(e.get("free_days", 0.0)), e.get("demurrage_tiers", ()))
            + (sla_penalty_usd if (float(e["transit_days"]) + float(e.get("dwell_days", 0.0))) > deadline_days else 0.0)
            for e in edges if str(e["src"]) == origin and str(e["dst"]) == destination
        ]
        best_g, best_r = g_front[0], r_front[0]
        direct_c = min(directs) if directs else best_r["total_cost_per_teu_usd"]
        g_teu = min(volume_teu, best_g["ghost_bottleneck_teu"]) if best_g["ghost_bottleneck_teu"] > 0 else volume_teu
        r_teu = max(0, volume_teu - g_teu)
        blended = (g_teu * best_g["total_cost_per_teu_usd"] + r_teu * best_r["total_cost_per_teu_usd"]) / max(1, volume_teu)
        return {"origin": origin, "destination": destination, "ppi_multiplier": round(ppi_multiplier, 4),
                "best_ghost_route": best_g, "best_regular_route": best_r, "congested_direct_cost_usd": round(direct_c, 2),
                "spread_vs_direct_per_teu_usd": round(direct_c - best_g["total_cost_per_teu_usd"], 2),
                "ghost_vs_regular_spread_usd": round(best_r["total_cost_per_teu_usd"] - best_g["total_cost_per_teu_usd"], 2),
                "allocation": {"ghost_teu": g_teu, "regular_teu": r_teu, "blended_cost_per_teu_usd": round(blended, 2)},
                "total_voyage_savings_usd": round((direct_c - blended) * volume_teu, 2), "pareto_frontier_count": len(g_front)}


_ATOM = CliffArbitrageAtom()


def execute(payload: dict) -> dict:
    """Unified Kernel ABI entry point dispatching on payload['op']."""
    op = str(payload.get("op", "")).strip()
    if op == "bisect_cliff":
        fn = payload.get("eval_fn") or _build_fn(payload["fn_spec"])
        return _ATOM.bisect_cliffs(fn, float(payload["lo"]), float(payload["hi"]), tol=float(payload.get("tol", 1e-6)),
                                   coarse_probes=int(payload.get("coarse_probes", 64)), max_cliffs=int(payload.get("max_cliffs", 8)),
                                   optimize=bool(payload.get("optimize", True)))
    if op == "dispatch_neg_price":
        return _ATOM.solve_negative_price_dispatch(
            payload["prices"], float(payload["power_kw"]), float(payload["battery_kwh"]), int(payload["min_run_slots"]),
            float(payload["fee_per_kwh"]), slot_hours=float(payload.get("slot_hours", 0.25)),
            price_scale=float(payload.get("price_scale", 0.001)), compute_rev_per_kwh=float(payload.get("compute_rev_per_kwh", 0.0)),
            startup_cost=float(payload.get("startup_cost", 0.0)), discharge_eff=float(payload.get("discharge_eff", 0.90)))
    if op == "infer_floor":
        return _ATOM.infer_reservation_floor(
            payload["observed_awards"], int(payload["target_seats"]), float(payload["renewal_urgency"]),
            list_price_per_seat=payload.get("list_price_per_seat"), reference_seats=int(payload.get("reference_seats", 100)),
            vendor_pressure=float(payload.get("vendor_pressure", 0.70)))
    if op == "reroute_spread":
        return _ATOM.solve_reroute_spread(
            payload["edges"], str(payload["origin"]), str(payload["destination"]), float(payload["deadline_days"]),
            float(payload["sla_penalty_usd"]), volume_teu=int(payload.get("volume_teu", 1)), ppi_multiplier=float(payload.get("ppi_multiplier", 1.0)))
    raise ValueError(f"Unknown op: {op!r}")

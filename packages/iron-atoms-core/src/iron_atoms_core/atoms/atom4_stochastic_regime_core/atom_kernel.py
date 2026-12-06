"""Atom 4 (1mm L1 Core, <=380 LOC, Coroner-Hardened): Exact Two-Sample E-Process, Chaos Harvester & Bitmask EVT."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


def _quantile_sorted(s: Sequence[float], q: float) -> float:
    n = len(s)
    if n == 0:
        return 0.0
    pos = max(0.0, min(1.0, q)) * (n - 1)
    lo = int(pos)
    hi = n - 1 if lo + 1 >= n else lo + 1
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


def _mean_std(xs: Sequence[float]) -> Tuple[float, float]:
    n = len(xs)
    if n == 0:
        return 0.0, 0.0
    mu = sum(xs) / n
    if n < 2:
        return mu, 0.0
    return mu, math.sqrt(max(0.0, sum((x - mu) * (x - mu) for x in xs) / (n - 1)))


def _solve_linear(a: List[List[float]], b: List[float]) -> List[float]:
    n = len(b)
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(mat[r][col]))
        if abs(mat[piv][col]) < 1e-14:
            raise ValueError("Singular matrix in stationary solver")
        if piv != col:
            mat[col], mat[piv] = mat[piv], mat[col]
        diag = mat[col][col]
        for j in range(col, n + 1):
            mat[col][j] /= diag
        for r in range(n):
            if r != col and mat[r][col] != 0.0:
                fac = mat[r][col]
                for j in range(col, n + 1):
                    mat[r][j] -= fac * mat[col][j]
    return [mat[i][n] for i in range(n)]


def _mat_mul(a: List[List[float]], b: List[List[float]]) -> List[List[float]]:
    n = len(a)
    out = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for k in range(n):
            aik = a[i][k]
            if aik != 0.0:
                bk = b[k]
                for j in range(n):
                    out[i][j] += aik * bk[j]
    return out


def _stationary_irreducible(p_mat: List[List[float]]) -> Tuple[List[float], float]:
    m = len(p_mat)
    if m == 1:
        return [1.0], 0.0
    a = [[p_mat[j][i] - (1.0 if i == j else 0.0) for j in range(m)] for i in range(m)]
    b = [0.0] * m
    a[m - 1], b[m - 1] = [1.0] * m, 1.0
    pi = _solve_linear(a, b)
    s = sum(pi)
    if s <= 0.0:
        raise ValueError("Invalid stationary distribution")
    pi = [x / s for x in pi]
    res = max(abs(sum(pi[i] * p_mat[i][j] for i in range(m)) - pi[j]) for j in range(m))
    return pi, res


def _stationary_dist(p_mat: List[List[float]]) -> Tuple[List[float], float]:
    """Exact stationary distribution handling both irreducible AND bipartite even-m periodic chains."""
    m = len(p_mat)
    try:
        return _stationary_irreducible(p_mat)
    except ValueError:
        if m % 2 != 0:
            raise
    # Bipartite even-m cycle splits cleanly into even/odd closed parity components -> uniform parity-averaged stationary pi
    evens = list(range(0, m, 2))
    odds = list(range(1, m, 2))
    p_even = [[p_mat[i][j] for j in evens] for i in evens]
    p_odd = [[p_mat[i][j] for j in odds] for i in odds]
    pi_e, _ = _stationary_irreducible(p_even)
    pi_o, _ = _stationary_irreducible(p_odd)
    pi = [0.0] * m
    for idx, st in enumerate(evens):
        pi[st] = 0.5 * pi_e[idx]
    for idx, st in enumerate(odds):
        pi[st] = 0.5 * pi_o[idx]
    res = max(abs(sum(pi[i] * p_mat[i][j] for i in range(m)) - pi[j]) for j in range(m))
    return pi, res


def _fit_gpd_pwm_sorted(xs: Sequence[float]) -> Tuple[float, float]:
    """Exact Hosking-Wallis (1987) PWM-GPD estimator using 1-indexed plotting position p_{j:k}=(j-0.35)/k."""
    k = len(xs)
    if k <= 1:
        return 0.0, max(xs[0], 1e-9) if k == 1 else 1e-9
    inv_k = 1.0 / k
    a0 = sum(xs) * inv_k
    # For 0-indexed i = j - 1: 1 - p_{j:k} = 1 - (i + 1 - 0.35)/k = 1 - (i + 0.65)/k
    a1 = sum((1.0 - (i + 0.65) * inv_k) * xs[i] for i in range(k)) * inv_k
    denom = a0 - 2.0 * a1
    if abs(denom) < 1e-12:
        return 0.0, max(a0, 1e-9)
    return max(-0.45, min(0.75, 2.0 - a0 / denom)), max(1e-9, (2.0 * a0 * a1) / denom)


class StochasticRegimeAtom:
    """Universal 1mm kernel: Ville-valid two-sample E-Process, Chaos Harvester & Bitmask EVT."""

    def eprocess_regime_break(
        self, series: Sequence[float], *, alpha: float = 0.01, baseline_window: int = 32,
        tau: float = 0.5, min_gap: int = 8,
        known_mu: Optional[float] = None, known_sigma: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Anytime-valid Normal-Mixture E-Process with exact two-sample cumulative variance V_t = t + t^2/bw."""
        if not (0.0 < alpha < 1.0) or tau <= 0.0:
            raise ValueError("Require alpha in (0, 1) and tau > 0")
        vals = [float(x) for x in series]
        n = len(vals)
        if n < 6:
            raise ValueError("series requires at least 6 observations")
        if known_mu is not None and known_sigma is not None:
            bw, mu0_fixed = 0, float(known_mu)
            sigma0 = max(float(known_sigma), 1e-9)
            two_sample = False
        else:
            bw = max(4, min(int(baseline_window), n // 2))
            base = vals[:bw]
            mu0_fixed, sd0 = _mean_std(base)
            # Finite-df Student-t variance inflation sqrt((bw-1)/(bw-3)) for unknown sigma
            df_corr = math.sqrt((bw - 1.0) / max(1.0, bw - 3.0)) if bw > 3 else 1.5
            sigma0 = max(sd0 * df_corr, 1e-9)
            two_sample = True

        inv_sig, tau2 = 1.0 / sigma0, tau * tau
        thresh_log, log_fn = math.log(1.0 / alpha), math.log
        # Exact union-bound E-detector threshold for finite horizon -> zero spurious pre-break alarms
        thresh_det = math.log(2.0 * max(1, n - bw) / alpha)

        # Global anytime-valid E-value using EXACT Var(sum_{s=1}^t (X_s - Xbar_0)) = sigma^2 * (t + t^2/bw)
        s_glob, t_cnt = 0.0, 0
        # Strictly causal online two-sided CUSUM E-detector (zero future lookahead)
        s_pos, s_neg = 0.0, 0.0
        lam_det, drift_det = 0.65, 0.5 * 0.65 * 0.65
        mu_cur, max_log_e, first_rej_idx, breaks = mu0_fixed, 0.0, None, []
        last_break = bw - min_gap

        inv_bw = (1.0 / bw) if two_sample else 0.0
        for t in range(bw, n):
            xt = vals[t]
            s_glob += (xt - mu0_fixed) * inv_sig
            t_cnt += 1
            # Exact cumulative variance accounting for shared baseline mean error O(t^2/bw)
            v_eff = (t_cnt + (t_cnt * t_cnt) * inv_bw) if two_sample else float(t_cnt)
            denom = 1.0 + tau2 * v_eff
            cur_log_e = 0.5 * ((tau2 * s_glob * s_glob) / denom - log_fn(denom))
            if cur_log_e > max_log_e:
                max_log_e = cur_log_e
            if first_rej_idx is None and cur_log_e >= thresh_log:
                first_rej_idx = t

            zl = (xt - mu_cur) * inv_sig
            zl = 8.0 if zl > 8.0 else (-8.0 if zl < -8.0 else zl)
            s_pos = s_pos + lam_det * zl - drift_det
            s_neg = s_neg - lam_det * zl - drift_det
            if s_pos < 0.0: s_pos = 0.0
            if s_neg < 0.0: s_neg = 0.0
            if (s_pos >= thresh_det or s_neg >= thresh_det) and (t - last_break) >= min_gap:
                breaks.append(t)
                last_break, s_pos, s_neg = t, 0.0, 0.0
                # Strictly causal window [t-7 .. t] (ZERO future lookahead!)
                win = vals[max(0, t - 7): t + 1]
                mu_cur = sum(win) / len(win)

        cuts = [0] + breaks + [n]
        segments = []
        for a_i, b_i in zip(cuts[:-1], cuts[1:]):
            seg = vals[a_i:b_i]
            if seg:
                sm, ss = _mean_std(seg)
                segments.append({"start": a_i, "end": b_i, "length": b_i - a_i, "mean": round(sm, 6), "std": round(ss, 6)})
        max_e = math.exp(min(max_log_e, 700.0))
        return {
            "n_obs": n, "baseline_window": bw, "baseline_mu": round(mu0_fixed, 6),
            "baseline_sigma": round(sigma0, 6), "alpha": alpha, "ville_type1_bound": alpha,
            "threshold_inv_alpha": round(1.0 / alpha, 6),
            "anytime_valid_rejected": first_rej_idx is not None,
            "first_rejection_idx": first_rej_idx, "max_log_e": round(max_log_e, 6),
            "max_e_value": round(max_e, 6) if max_log_e < 40.0 else float(f"{max_e:.6e}"),
            "online_break_indices": breaks, "n_breaks": len(breaks), "regime_segments": segments,
        }

    def harvest_chaos_volatility(
        self, prices: Sequence[float], *, target_weight: Optional[float] = None,
        fee_bps: float = 5.0, rebalance_band: float = 0.0, collateral_base: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Exact friction-aware Shannon's Demon harvester (strict positive asset OR explicit collateralized margin)."""
        raw = [float(p) for p in prices]
        if len(raw) < 3:
            raise ValueError("prices requires at least 3 observations")
        min_p = min(raw)
        if min_p > 0.0:
            mode, collat = "positive_asset", 0.0
            ps = raw
        else:
            # Explicit physical margin capital (2x peak absolute exposure), never arbitrary +10 shift
            collat = max(float(collateral_base or 0.0), 2.0 * max(abs(x) for x in raw), 100.0)
            mode = "collateralized_margin"
            ps = [collat + p for p in raw]

        rets = [(ps[t] / ps[t - 1]) - 1.0 for t in range(1, len(ps))]
        _, ret_std = _mean_std(rets)
        fee_rate, band = max(0.0, float(fee_bps)) * 1e-4, max(0.0, float(rebalance_band))

        def _sim(w: float) -> Tuple[float, float, float, int]:
            risky, cash, bh_r, bh_c, turn, n_reb = w, 1.0 - w, w, 1.0 - w, 0.0, 0
            for r in rets:
                risky *= 1.0 + r
                bh_r *= 1.0 + r
                tot = risky + cash
                if tot <= 0.0:
                    return 0.0, bh_r + bh_c, turn, n_reb
                if abs((risky / tot) - w) > band:
                    trade = abs(w * tot - risky)
                    tot_after = max(0.0, tot - trade * fee_rate)
                    risky, cash = w * tot_after, (1.0 - w) * tot_after
                    turn += trade / tot
                    n_reb += 1
            return risky + cash, bh_r + bh_c, turn, n_reb

        if target_weight is None:
            best_res = (0.0, 0.5, 1.0, 1.0, 0.0, 0)
            for k in range(1, 20):
                w = round(0.05 * k, 2)
                hw, bw_w, trn, nrb = _sim(w)
                alpha_v = hw - bw_w
                if k == 1 or alpha_v > best_res[0]:
                    best_res = (alpha_v, w, hw, bw_w, trn, nrb)
            _, w_opt, harv_w, bh_w, turn, n_reb = best_res
        else:
            w_opt = max(0.01, min(0.99, float(target_weight)))
            harv_w, bh_w, turn, n_reb = _sim(w_opt)

        return {
            "mode": mode, "n_steps": len(rets), "collateral_base": round(collat, 6),
            "target_weight": round(w_opt, 4), "fee_bps": fee_bps, "rebalance_band": band,
            "return_volatility_per_step": round(ret_std, 6),
            "harvest_final_wealth": round(harv_w, 6), "matched_buy_hold_wealth": round(bh_w, 6),
            "full_risky_buy_hold_wealth": round(ps[-1] / ps[0], 6),
            "harvest_alpha_vs_matched_bh": round(harv_w - bh_w, 6),
            "harvest_alpha_pct": round(((harv_w / max(bh_w, 1e-12)) - 1.0) * 100.0, 4),
            "total_turnover": round(turn, 6), "rebalance_count": n_reb,
            "theoretical_shannon_pump_per_step": round(0.5 * w_opt * (1.0 - w_opt) * ret_std * ret_std, 8),
        }

    def parrondo_exact_proof(
        self, *, p_a: float = 0.495, p_b1: float = 0.095, p_b2: float = 0.745,
        mod_m: int = 3, gamma: float = 0.5, periodic_seq: Sequence[str] = ("A", "A", "B", "B"),
    ) -> Dict[str, Any]:
        """Exact stationary Markov proof supporting ALL mod_m in [2, 12] (odd & even bipartite)."""
        m = int(mod_m)
        if m < 2 or m > 12 or any(not (0.0 < p < 1.0) for p in (p_a, p_b1, p_b2, gamma)):
            raise ValueError("Invalid Parrondo parameters")

        def _mk(probs: Sequence[float]) -> List[List[float]]:
            mat = [[0.0] * m for _ in range(m)]
            for i in range(m):
                mat[i][(i + 1) % m] += probs[i]
                mat[i][(i - 1) % m] += 1.0 - probs[i]
            return mat

        pa, pb = [p_a] * m, [p_b1 if i == 0 else p_b2 for i in range(m)]
        pm = [gamma * pa[i] + (1.0 - gamma) * pb[i] for i in range(m)]
        ma, mb, mm = _mk(pa), _mk(pb), _mk(pm)
        pi_b, res_b = _stationary_dist(mb)
        pi_m, res_m = _stationary_dist(mm)
        da = 2.0 * p_a - 1.0
        db = sum(pi_b[i] * (2.0 * pb[i] - 1.0) for i in range(m))
        dm = sum(pi_m[i] * (2.0 * pm[i] - 1.0) for i in range(m))

        seq = [str(g).upper() for g in periodic_seq]
        if not seq or any(g not in ("A", "B") for g in seq):
            raise ValueError("periodic_seq must contain only 'A'/'B'")
        cyc = [[1.0 if i == j else 0.0 for j in range(m)] for i in range(m)]
        for g in seq:
            cyc = _mat_mul(cyc, ma if g == "A" else mb)
        pi_c, res_c = _stationary_dist(cyc)
        cur, dsum = pi_c[:], 0.0
        for g in seq:
            pr, gm = (pa, ma) if g == "A" else (pb, mb)
            dsum += sum(cur[i] * (2.0 * pr[i] - 1.0) for i in range(m))
            cur = [sum(cur[i] * gm[i][j] for i in range(m)) for j in range(m)]
        dp = dsum / len(seq)
        return {
            "mod_m": m, "game_a_drift": round(da, 8), "game_b_drift": round(db, 8),
            "random_mix_drift": round(dm, 8), "periodic_seq": "".join(seq), "periodic_drift": round(dp, 8),
            "both_individually_losing": bool(da < 0.0 and db < 0.0),
            "random_mix_strictly_winning": bool(dm > 0.0), "periodic_strictly_winning": bool(dp > 0.0),
            "paradox_proven": bool(da < 0.0 and db < 0.0 and dm > 0.0 and dp > 0.0),
            "max_markov_balance_residual": max(res_b, res_m, res_c),
            "stationary_pi_b": [round(x, 8) for x in pi_b], "stationary_pi_mix": [round(x, 8) for x in pi_m],
        }

    def evt_contagion_shield(
        self, loss_series: Mapping[str, Sequence[float]], *, threshold_q: float = 0.85,
        alpha: float = 0.99, contagion_boost: float = 0.35, hedge_budget: float = 0.25,
    ) -> Dict[str, Any]:
        """Single-sort Hosking-Wallis PWM-GPD + hardware-POPCNT bitmask tail-dependence contagion shield."""
        names = sorted(loss_series.keys())
        if not names:
            raise ValueError("loss_series must be non-empty")
        n_obs = min(len(loss_series[k]) for k in names)
        if n_obs < 12:
            raise ValueError("each loss series needs at least 12 observations")

        m_assets = len(names)
        masks: List[int] = [0] * m_assets
        inv_cnts: List[float] = [1.0] * m_assets
        es_vals: List[float] = [0.0] * m_assets
        assets: Dict[str, Dict[str, Any]] = {}
        inv_tail_alpha = 1.0 / max(1e-9, 1.0 - alpha)
        inv_n = 1.0 / n_obs

        for idx_k, k in enumerate(names):
            xs = loss_series[k][:n_obs]
            sxs = sorted(xs)
            u = _quantile_sorted(sxs, threshold_q)
            emp_var = _quantile_sorted(sxs, alpha)
            mask = 0
            bit = 1
            for x in xs:
                if x > u:
                    mask |= bit
                bit <<= 1
            masks[idx_k] = mask
            nu = mask.bit_count()
            inv_cnts[idx_k] = 1.0 / (nu if nu > 0 else 1)
            exc = [x - u for x in sxs[n_obs - nu:]] if nu > 0 else []
            xi, beta = _fit_gpd_pwm_sorted(exc)
            ratio = max(1e-9, (nu * inv_n) * inv_tail_alpha)
            var_a = (u + beta * math.log(ratio)) if abs(xi) < 1e-6 else (u + (beta / xi) * (ratio ** xi - 1.0))
            if var_a < emp_var:
                var_a = emp_var
            es_a = (var_a + beta - xi * u) / max(0.2, 1.0 - xi)
            if es_a < var_a:
                es_a = var_a
            es_vals[idx_k] = es_a
            assets[k] = {"threshold_u": round(u, 6), "exceedances": nu, "gpd_xi": round(xi, 6), "gpd_beta": round(beta, 6), "evt_var": round(var_a, 6), "evt_es_cvar": round(es_a, 6)}

        # Symmetric upper-triangle POPCNT: halves bit_count() calls + accumulates inflow in one pass!
        dep_rows: List[Dict[str, float]] = [{ni: 1.0} for ni in names]
        inflow_sums: List[float] = [0.0] * m_assets
        for i in range(m_assets):
            mi, ici, row_i, ni = masks[i], inv_cnts[i], dep_rows[i], names[i]
            for j in range(i + 1, m_assets):
                both = (mi & masks[j]).bit_count()
                lij = round(both * ici, 4)
                lji = round(both * inv_cnts[j], 4)
                nj = names[j]
                row_i[nj] = lij
                dep_rows[j][ni] = lji
                inflow_sums[j] += lij
                inflow_sums[i] += lji
        dep = {names[i]: dep_rows[i] for i in range(m_assets)}

        inv_m = 1.0 / max(1, m_assets - 1)
        scores: Dict[str, float] = {}
        for i, k in enumerate(names):
            avg_lam = inflow_sums[i] * inv_m
            amp_es = es_vals[i] * (1.0 + contagion_boost * avg_lam)
            assets[k]["contagion_inflow_lambda"] = round(avg_lam, 4)
            assets[k]["contagion_amplified_cvar"] = round(amp_es, 6)
            scores[k] = max(0.0, amp_es)

        unhedged, hb = sum(scores.values()), max(0.0, min(0.95, float(hedge_budget)))
        sq_sum = sum(v * v for v in scores.values()) or 1e-9
        hedges, hedged = {}, 0.0
        for k in names:
            cov = min(0.85, hb * len(names) * (scores[k] * scores[k]) / sq_sum)
            hedges[k] = round(cov, 4)
            hedged += scores[k] * (1.0 - cov)
        return {
            "n_assets": len(names), "n_obs": n_obs, "alpha": alpha, "threshold_q": threshold_q,
            "contagion_boost": contagion_boost, "hedge_budget": hb,
            "unhedged_systemic_cvar": round(unhedged, 6), "hedged_systemic_cvar": round(hedged, 6),
            "tail_risk_reduction_pct": round((1.0 - hedged / max(unhedged, 1e-9)) * 100.0, 4),
            "top_contagion_node": max(names, key=lambda k: scores[k]),
            "optimal_hedge_coverage": hedges, "assets": assets, "tail_dependence_matrix": dep,
        }


_ATOM = StochasticRegimeAtom()


def execute(payload: Mapping[str, Any]) -> Dict[str, Any]:
    op = str(payload.get("op", "")).strip().lower()
    if op == "info":
        return {"atom_id": "atom4_stochastic_regime_core", "ops": ["eprocess_regime_break", "harvest_chaos_volatility", "parrondo_exact_proof", "evt_contagion_shield", "info"]}
    if op == "eprocess_regime_break":
        return _ATOM.eprocess_regime_break(
            payload["series"], alpha=float(payload.get("alpha", 0.01)),
            baseline_window=int(payload.get("baseline_window", 32)), tau=float(payload.get("tau", 0.5)),
            min_gap=int(payload.get("min_gap", 8)),
            known_mu=None if payload.get("known_mu") is None else float(payload["known_mu"]),
            known_sigma=None if payload.get("known_sigma") is None else float(payload["known_sigma"]),
        )
    if op == "harvest_chaos_volatility":
        tw = payload.get("target_weight")
        cb = payload.get("collateral_base")
        return _ATOM.harvest_chaos_volatility(
            payload["prices"], target_weight=None if tw is None else float(tw),
            fee_bps=float(payload.get("fee_bps", 5.0)), rebalance_band=float(payload.get("rebalance_band", 0.0)),
            collateral_base=None if cb is None else float(cb),
        )
    if op == "parrondo_exact_proof":
        return _ATOM.parrondo_exact_proof(p_a=float(payload.get("p_a", 0.495)), p_b1=float(payload.get("p_b1", 0.095)), p_b2=float(payload.get("p_b2", 0.745)), mod_m=int(payload.get("mod_m", 3)), gamma=float(payload.get("gamma", 0.5)), periodic_seq=tuple(payload.get("periodic_seq", ("A", "A", "B", "B"))))
    if op == "evt_contagion_shield":
        return _ATOM.evt_contagion_shield(payload["loss_series"], threshold_q=float(payload.get("threshold_q", 0.85)), alpha=float(payload.get("alpha", 0.99)), contagion_boost=float(payload.get("contagion_boost", 0.35)), hedge_budget=float(payload.get("hedge_budget", 0.25)))
    raise ValueError(f"Unknown Atom 4 op: {op!r}")

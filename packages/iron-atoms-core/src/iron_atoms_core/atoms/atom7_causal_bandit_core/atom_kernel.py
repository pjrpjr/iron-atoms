"""Atom 7 (1mm L1 Core, <=380 LOC): Doubly-Robust AIPW/DML, Synthetic Control & Sherman-Morrison Pricing Bandit."""
from __future__ import annotations

import itertools, math, operator, random
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

ATOM_ID = "atom7_causal_bandit_core"
_sumprod = getattr(math, "sumprod", None) or (lambda a, b: sum(map(operator.mul, a, b)))
_sub, _mul, _rep, _exp, _sqrt, _log = operator.sub, operator.mul, itertools.repeat, math.exp, math.sqrt, math.log


def _sig(z: float) -> float:
    return 1.0 / (1.0 + _exp(-35.0 if z > 35.0 else (35.0 if z < -35.0 else -z)))


def _norm_ppf(p: float) -> float:
    if not (0.0 < p < 1.0): raise ValueError("alpha must lie in (0, 1)")
    lo, hi, inv_s2 = -8.0, 8.0, 1.0 / _sqrt(2.0)
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        if 0.5 * math.erfc(-mid * inv_s2) < p: lo = mid
        else: hi = mid
    return 0.5 * (lo + hi)


def _chol_solve_many(a_mat: Sequence[Sequence[float]], b_vecs: Sequence[Sequence[float]], jitter: float = 1e-12) -> List[List[float]]:
    n = len(a_mat)
    if n == 0 or any(len(b) != n for b in b_vecs): raise ValueError("Invalid linear system dimensions")
    l_mat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        ai, li = a_mat[i], l_mat[i]
        for j in range(i):
            lj = l_mat[j]
            li[j] = (ai[j] - _sumprod(li[:j], lj[:j])) / lj[j]
        diag = ai[i] - _sumprod(li[:i], li[:i])
        li[i] = _sqrt(diag if diag > jitter else jitter)
    out: List[List[float]] = []
    for b_vec in b_vecs:
        y_vec = [0.0] * n
        for i in range(n): y_vec[i] = (b_vec[i] - _sumprod(l_mat[i][:i], y_vec[:i])) / l_mat[i][i]
        x_vec = [0.0] * n
        for i in range(n - 1, -1, -1): x_vec[i] = (y_vec[i] - sum(l_mat[j][i] * x_vec[j] for j in range(i + 1, n))) / l_mat[i][i]
        out.append(x_vec)
    return out


def _chol_solve(a_mat: Sequence[Sequence[float]], b_vec: Sequence[float], jitter: float = 1e-12) -> List[float]:
    return _chol_solve_many(a_mat, [b_vec], jitter)[0]


def _pava_nonincreasing(vals: Sequence[float]) -> Tuple[List[float], int]:
    """Exact O(K) Pool Adjacent Violators projecting onto v_0 >= v_1 >= ... >= v_{K-1}."""
    blocks, merges = [], 0
    for v in vals:
        blocks.append([float(v), 1])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) < (blocks[-1][0] / blocks[-1][1]) - 1e-15:
            blocks[-2][0] += blocks[-1][0]; blocks[-2][1] += blocks[-1][1]; blocks.pop(); merges += 1
    out: List[float] = []
    for tot, cnt in blocks: out.extend([tot / cnt] * cnt)
    return out, merges


def _gram_cols(cols: Sequence[Sequence[float]], weights: Optional[Sequence[float]] = None, reg: float = 0.0, skip0: bool = False) -> List[List[float]]:
    p = len(cols)
    g = [[0.0] * p for _ in range(p)]
    for a in range(p):
        ca = cols[a] if weights is None else list(map(_mul, weights, cols[a]))
        for b in range(a, p):
            v = _sumprod(ca, cols[b]) + (reg if a == b and (not skip0 or a > 0) else 0.0)
            g[a][b] = g[b][a] = v
    return g


def _prep_covariates(x: Sequence[Sequence[float]], standardize: bool) -> Tuple[List[List[float]], List[List[float]]]:
    n, p_raw = len(x), len(x[0]) if x else 0
    if any(len(r) != p_raw for r in x): raise ValueError("Inconsistent covariate row lengths")
    cols: List[List[float]] = [[1.0] * n]
    for j in range(p_raw):
        col = [float(x[i][j]) for i in range(n)]
        if not all(math.isfinite(v) for v in col): raise ValueError("Non-finite covariate value")
        mu = sum(col) / n
        var = sum((v - mu) * (v - mu) for v in col) / max(1, n - 1)
        if var <= 1e-18: continue
        inv_sd = (1.0 / _sqrt(var)) if standardize else 1.0
        cols.append([(v - mu) * inv_sd for v in col] if standardize else col)
    return [[cols[c][i] for c in range(len(cols))] for i in range(n)], cols


def _fold_ridge_downdate(xp: Sequence[Sequence[float]], fold_subsets: Sequence[Sequence[int]], eval_folds: Sequence[Sequence[int]], targets: Sequence[Sequence[float]], p: int, lam: float) -> List[List[float]]:
    """Precompute per-fold Gram statistics ONCE and solve all K out-of-fold ridge targets in O(N p^2 + K p^3)."""
    k_cnt, m_tgt = len(fold_subsets), len(targets)
    g_f, gt_f = [], [[] for _ in range(m_tgt)]
    g_tot = [[0.0] * p for _ in range(p)]
    gt_tot = [[0.0] * p for _ in range(m_tgt)]
    for fk in fold_subsets:
        ck = [[xp[i][a] for i in fk] for a in range(p)]
        gk = _gram_cols(ck)
        g_f.append(gk)
        for a in range(p):
            for b in range(p): g_tot[a][b] += gk[a][b]
        for ti, tgt in enumerate(targets):
            gtk = [_sumprod(ck[a], [tgt[i] for i in fk]) for a in range(p)]
            gt_f[ti].append(gtk)
            for a in range(p): gt_tot[ti][a] += gtk[a]
    preds = [[0.0] * len(xp) for _ in range(m_tgt)]
    for k in range(k_cnt):
        ak = [[g_tot[a][b] - g_f[k][a][b] + (lam if a == b else 0.0) for b in range(p)] for a in range(p)]
        betas = _chol_solve_many(ak, [[gt_tot[ti][a] - gt_f[ti][k][a] for a in range(p)] for ti in range(m_tgt)])
        for ti, beta in enumerate(betas):
            for idx in eval_folds[k]: preds[ti][idx] = _sumprod(xp[idx], beta)
    return preds


def _fit_logistic_irls(xp: Sequence[Sequence[float]], c_all: Sequence[Sequence[float]], wp: Sequence[float], lam: float) -> Tuple[List[float], List[float], List[float], List[List[float]], List[float]]:
    p, gam = len(c_all), [0.0] * len(c_all)
    for _ in range(12):
        pr = [_sig(_sumprod(xi, gam)) for xi in xp]
        res, wt = list(map(_sub, wp, pr)), [max(1e-6, p_ * (1.0 - p_)) for p_ in pr]
        g_tot = [_sumprod(c_all[a], res) - (lam * gam[a] if a > 0 else 0.0) for a in range(p)]
        step = _chol_solve(_gram_cols(c_all, wt, reg=lam, skip0=True), g_tot)
        max_s = max(abs(s) for s in step)
        sc = 1.0 if max_s <= 4.0 else 4.0 / max_s
        gam = [gam[a] + sc * step[a] for a in range(p)]
        if max_s < 1e-7: break
    pr = [_sig(_sumprod(xi, gam)) for xi in xp]
    res, wt = list(map(_sub, wp, pr)), [max(1e-6, p_ * (1.0 - p_)) for p_ in pr]
    return gam, res, wt, _gram_cols(c_all, wt, reg=lam, skip0=True), [_sumprod(c_all[a], res) - (lam * gam[a] if a > 0 else 0.0) for a in range(p)]


def aipw_causal_estimate(
    y: Sequence[float], t: Sequence[float], x: Sequence[Sequence[float]], *,
    mode: str = "auto", n_folds: int = 5, prop_clip: Tuple[float, float] = (0.02, 0.98),
    l2_reg: float = 1e-2, alpha: float = 0.05, standardize: bool = True,
) -> Dict[str, Any]:
    """Cross-fitted Doubly-Robust AIPW & Orthogonalized DML estimator with exact EIF CI & overlap diagnostics."""
    n = len(y)
    if n < 6 or len(t) != n or len(x) != n: raise ValueError("Require y, t, x of identical length >= 6")
    yp, tp = [float(v) for v in y], [float(v) for v in t]
    if not (all(math.isfinite(v) for v in yp) and all(math.isfinite(v) for v in tp)): raise ValueError("Non-finite y or t detected")
    clip_lo, clip_hi = float(prop_clip[0]), float(prop_clip[1])
    if not (0.0 < clip_lo < clip_hi < 1.0) or l2_reg <= 0.0: raise ValueError("Require 0 < prop_clip[0] < prop_clip[1] < 1 and l2_reg > 0")
    xp, c_all = _prep_covariates(x, standardize)
    p, k_folds = len(c_all), max(2, min(int(n_folds), n // 3))
    is_bin = (mode == "binary") or (mode == "auto" and all(v in (0.0, 1.0) for v in tp))
    z_crit = _norm_ppf(1.0 - 0.5 * alpha)

    if is_bin:
        idx_t, idx_c = [i for i in range(n) if tp[i] > 0.5], [i for i in range(n) if tp[i] <= 0.5]
        if len(idx_t) < 2 or len(idx_c) < 2: raise ValueError("Binary AIPW requires >= 2 treated and >= 2 control units")
        fold_idx: List[List[int]] = [[] for _ in range(k_folds)]
        for pos, idx in enumerate(idx_t): fold_idx[pos % k_folds].append(idx)
        for pos, idx in enumerate(idx_c): fold_idx[pos % k_folds].append(idx)
        mu1 = _fold_ridge_downdate(xp, [[i for i in fk if tp[i] > 0.5] for fk in fold_idx], fold_idx, [yp], p, l2_reg)[0]
        mu0 = _fold_ridge_downdate(xp, [[i for i in fk if tp[i] <= 0.5] for fk in fold_idx], fold_idx, [yp], p, l2_reg)[0]
        gam, res, wt, h_tot, g_tot = _fit_logistic_irls(xp, c_all, tp, l2_reg)
        e_hat = [0.0] * n
        for fk in fold_idx:
            ck = [[xp[i][a] for i in fk] for a in range(p)]
            hk_sub = _gram_cols(ck, [wt[i] for i in fk])
            hk = [[max(1e-9, h_tot[a][b] - hk_sub[a][b]) if a == b else h_tot[a][b] - hk_sub[a][b] for b in range(p)] for a in range(p)]
            dgam = _chol_solve(hk, [g_tot[a] - _sumprod(ck[a], [res[i] for i in fk]) for a in range(p)])
            gam_k = gam if (any(not math.isfinite(d) for d in dgam) or max(abs(d) for d in dgam) > 10.0) else [gam[a] + dgam[a] for a in range(p)]
            for idx in fk: e_hat[idx] = _sig(_sumprod(xp[idx], gam_k))
        clipped_cnt = sum(1 for e in e_hat if e < clip_lo or e > clip_hi)
        ec = [min(clip_hi, max(clip_lo, e)) for e in e_hat]
        psi = [(mu1[i] - mu0[i]) + tp[i] * (yp[i] - mu1[i]) / ec[i] - (1.0 - tp[i]) * (yp[i] - mu0[i]) / (1.0 - ec[i]) for i in range(n)]
        est = sum(psi) / n
        se_eif = _sqrt(max(1e-24, sum((v - est) * (v - est) for v in psi) / (n * (n - 1))))
        w1, w0 = [tp[i] / ec[i] for i in idx_t], [(1.0 - tp[i]) / (1.0 - ec[i]) for i in idx_c]
        sw1, sw0 = sum(w1), sum(w0)
        ess1, ess0 = (sw1 * sw1) / max(sum(v * v for v in w1), 1e-12), (sw0 * sw0) / max(sum(v * v for v in w0), 1e-12)
        ate_hajek = sum(mu1[i] - mu0[i] for i in range(n)) / n + sum((tp[i] / ec[i]) * (yp[i] - mu1[i]) for i in idx_t) / max(sw1, 1e-12) - sum(((1.0 - tp[i]) / (1.0 - ec[i])) * (yp[i] - mu0[i]) for i in idx_c) / max(sw0, 1e-12)
        t_res = [tp[i] - e_hat[i] for i in range(n)]
        y_res = [yp[i] - (e_hat[i] * mu1[i] + (1.0 - e_hat[i]) * mu0[i]) for i in range(n)]
        theta_dml = _sumprod(t_res, y_res) / max(sum(v * v for v in t_res), 1e-12)
        viol_rate = clipped_cnt / n
        ov_status = "HEALTHY" if (viol_rate <= 0.10 and min(ess1, ess0) >= max(4.0, 0.08 * n)) else ("WARNING_EXTREME_PROPENSITY" if viol_rate <= 0.35 else "SEVERE_POSITIVITY_VIOLATION")
        overlap = {"status": ov_status, "propensity_min": round(min(e_hat), 6), "propensity_max": round(max(e_hat), 6), "clipped_count": clipped_cnt, "overlap_violation_rate": round(viol_rate, 6), "ess_treated": round(ess1, 3), "ess_control": round(ess0, 3), "max_ipw_weight": round(max(max(w1), max(w0)), 4)}
        extra: Dict[str, Any] = {"ate_hajek": round(ate_hajek, 8), "orthogonal_dml_slope": round(theta_dml, 8), "n_treated": len(idx_t), "n_control": len(idx_c)}
    else:
        fold_idx = [list(range(k, n, k_folds)) for k in range(k_folds)]
        y_hat, t_hat = _fold_ridge_downdate(xp, fold_idx, fold_idx, [yp, tp], p, l2_reg)
        y_res, t_res = list(map(_sub, yp, y_hat)), list(map(_sub, tp, t_hat))
        mean_tr_sq = sum(v * v for v in t_res) / n
        if mean_tr_sq <= 1e-12: raise ValueError("Treatment residual variance collapsed (collinear with covariates)")
        est = _sumprod(t_res, y_res) / (n * mean_tr_sq)
        psi = [t_res[i] * (y_res[i] - est * t_res[i]) / mean_tr_sq for i in range(n)]
        se_eif = _sqrt(max(1e-24, sum(v * v for v in psi) / (n * (n - 1))))
        mu_t = sum(tp) / n
        res_ratio = mean_tr_sq / max(1e-12, sum((v - mu_t) * (v - mu_t) for v in tp) / n)
        overlap = {"status": "HEALTHY" if res_ratio >= 0.05 else "WARNING_WEAK_VARIATION", "treatment_residual_var_ratio": round(res_ratio, 6)}
        extra = {"orthogonal_dml_slope": round(est, 8), "mean_treatment_resid_sq": round(mean_tr_sq, 8)}

    z_stat = est / max(se_eif, 1e-12)
    return {
        "mode": "binary_aipw" if is_bin else "continuous_orthogonal_dml", "n_obs": n, "n_features": p, "n_folds": k_folds,
        "estimate": round(est, 8), "se_eif": round(se_eif, 8), "ci_level": 1.0 - alpha,
        "ci_low": round(est - z_crit * se_eif, 8), "ci_high": round(est + z_crit * se_eif, 8),
        "z_stat": round(z_stat, 6), "p_value": math.erfc(abs(z_stat) / _sqrt(2.0)), "overlap": overlap, **extra,
    }


def _solve_simplex_fw(g_mse: Sequence[Sequence[float]], u: int, donors: Sequence[int], lam: float, max_iter: int, tol: float) -> Tuple[List[float], List[int], int]:
    """Simplex-projected Away/Active-Set KKT Frank-Wolfe solver on Delta^{m-1}."""
    m = len(donors)
    gu = [g_mse[u][d] for d in donors]
    best_v = min(range(m), key=lambda k: g_mse[donors[k]][donors[k]] - 2.0 * gu[k])
    w, active, scale, iters = [0.0] * m, [best_v], max(1.0, abs(g_mse[u][u])), 0
    w[best_v] = 1.0
    for it in range(max_iter):
        iters = it + 1
        q = [-gu[r] for r in range(m)]
        for a in active:
            wa, ga = w[a], g_mse[donors[a]]
            for r in range(m): q[r] += wa * ga[donors[r]]
            q[a] += wa * lam
        i_new = q.index(min(q))
        if _sumprod(w, q) - q[i_new] <= tol * scale: break
        if i_new not in active: active.append(i_new)
        for _ in range(len(active) + 2):
            ka = len(active)
            if ka == 1: w[active[0]] = 1.0; break
            gaa = [[g_mse[donors[active[i]]][donors[active[j]]] + (lam if i == j else 0.0) for j in range(ka)] for i in range(ka)]
            uv, vv = _chol_solve_many(gaa, [[gu[idx] for idx in active], [1.0] * ka])
            sv = sum(vv)
            mu = (1.0 - sum(uv)) / (sv if abs(sv) > 1e-15 else 1e-15)
            wc = [uv[i] + mu * vv[i] for i in range(ka)]
            if min(wc) >= -1e-13:
                for i, idx in enumerate(active): w[idx] = max(0.0, wc[i])
                sw = sum(w[idx] for idx in active)
                for idx in active: w[idx] /= sw
                active = [idx for idx in active if w[idx] > 1e-14]
                break
            alpha = min((w[idx] / (w[idx] - wc[i]) for i, idx in enumerate(active) if wc[i] <= 0.0 and w[idx] - wc[i] > 1e-15), default=1.0)
            na = []
            for i, idx in enumerate(active):
                val = w[idx] + alpha * (wc[i] - w[idx])
                if val <= 1e-14: w[idx] = 0.0
                else: w[idx] = val; na.append(idx)
            active = na or [active[0]]
            if not na: w[active[0]] = 1.0
    return w, sorted(active), iters


def synthetic_control_estimate(
    treated_series: Sequence[float], donor_series: Mapping[str, Sequence[float]] | Sequence[Sequence[float]],
    pre_periods: int, *, placebo: bool = True, l2_penalty: float = 1e-6,
    max_iter: int = 400, tol: float = 1e-8, demean: bool = False,
) -> Dict[str, Any]:
    """Gram-collapsed Pairwise Frank-Wolfe Synthetic Control with Abadie Placebo permutation p-value."""
    if l2_penalty < 0.0 or max_iter < 1 or tol <= 0.0: raise ValueError("Require l2_penalty >= 0, max_iter >= 1, tol > 0")
    if isinstance(donor_series, Mapping):
        donor_names = list(donor_series.keys())
        donor_raw = [[float(v) for v in donor_series[k]] for k in donor_names]
    else:
        donor_raw = [[float(v) for v in s] for s in donor_series]
        donor_names = [f"donor_{i}" for i in range(len(donor_raw))]
    tr_raw, j_cnt = [float(v) for v in treated_series], len(donor_raw)
    if j_cnt < 2 or not tr_raw: raise ValueError("Require non-empty treated_series and >= 2 donor series")
    t_tot, t0 = min([len(tr_raw)] + [len(s) for s in donor_raw]), int(pre_periods)
    if not (2 <= t0 < t_tot): raise ValueError(f"Require 2 <= pre_periods < total_periods ({t_tot})")
    t1, m_tot = t_tot - t0, j_cnt + 1
    cols_raw = [tr_raw[:t_tot]] + [s[:t_tot] for s in donor_raw]
    if any(not math.isfinite(v) for col in cols_raw for v in col): raise ValueError("Non-finite value in series")
    pre_means = [sum(c[:t0]) / t0 if demean else 0.0 for c in cols_raw]
    cols_adj = [[c[t] - pre_means[u] for t in range(t_tot)] for u, c in enumerate(cols_raw)] if demean else cols_raw
    gram = _gram_cols([c[:t0] for c in cols_adj])
    inv_t0 = 1.0 / t0
    g_mse = [[v * inv_t0 for v in row] for row in gram]
    gram_post = _gram_cols([c[t0:] for c in cols_adj])
    post_means = [sum(c[t0:]) / t1 for c in cols_adj]

    def _eval_unit(u: int, need_series: bool = False) -> Tuple[List[float], float, float, float, float, List[float], int]:
        donors = [d for d in range(m_tot) if d != u]
        w, act, iters = _solve_simplex_fw(g_mse, u, donors, l2_penalty, max_iter, tol)
        nz = [(donors[r], w[r]) for r in act]
        pre_ss = gram[u][u] - 2.0 * sum(wt * gram[u][i] for i, wt in nz) + sum(w1 * w2 * gram[i1][i2] for i1, w1 in nz for i2, w2 in nz)
        post_ss = gram_post[u][u] - 2.0 * sum(wt * gram_post[u][i] for i, wt in nz) + sum(w1 * w2 * gram_post[i1][i2] for i1, w1 in nz for i2, w2 in nz)
        pre_r, post_r = _sqrt(max(0.0, pre_ss) / t0), _sqrt(max(0.0, post_ss) / t1)
        att = post_means[u] - sum(wt * post_means[i] for i, wt in nz)
        syn_level = [sum(wt * cols_adj[idx][t] for idx, wt in nz) + pre_means[u] for t in range(t_tot)] if need_series else []
        return w, att, pre_r, post_r, post_r / max(pre_r, 1e-9), syn_level, iters

    w0, att0, pre0, post0, ratio0, syn0, iters0 = _eval_unit(0, need_series=True)
    p_ratios, p_atts = [], []
    if placebo:
        for u in range(1, m_tot):
            _, att_u, _, _, r_u, _, _ = _eval_unit(u, need_series=False)
            p_ratios.append(r_u); p_atts.append(att_u)
    return {
        "n_donors": j_cnt, "pre_periods": t0, "post_periods": t1, "demeaned": bool(demean),
        "att_post": round(att0, 6), "cumulative_effect_post": round(att0 * t1, 6),
        "pre_rmspe": round(pre0, 6), "post_rmspe": round(post0, 6), "rmspe_ratio": round(ratio0, 6),
        "placebo_pvalue_rmspe": round((1 + sum(1 for r in p_ratios if r >= ratio0)) / m_tot, 6) if placebo else None,
        "placebo_pvalue_abs_att": round((1 + sum(1 for a in p_atts if abs(a) >= abs(att0))) / m_tot, 6) if placebo else None,
        "fw_iterations": iters0, "donor_weights": {donor_names[i]: round(w0[i], 8) for i in range(j_cnt)},
        "synthetic_series": [round(v, 6) for v in syn0], "causal_gaps": [round(cols_raw[0][t] - syn0[t], 6) for t in range(t_tot)],
        "placebo_rmspe_ratios": [round(r, 4) for r in p_ratios],
    }


def contextual_pricing_bandit(
    contexts: Sequence[Sequence[float]], prices: Sequence[float], *,
    rewards_or_oracle: Any = None, cost_floors: Optional[Sequence[float]] = None,
    mode: str = "linucb", alpha_ucb: float = 1.25, thompson_nu: float = 0.35,
    l2_reg: float = 1.0, delta: float = 0.05, monotone_guardrail: bool = True,
    demand_bounds: Optional[Tuple[float, float]] = (0.0, 1.0), seed: int = 42, record_history: bool = False,
) -> Dict[str, Any]:
    """Sherman-Morrison O(d^2) LinUCB & Discrete Price-Gradient Thompson Sampling with Regret Bound & Monotone Guardrail."""
    t_cnt, k_cnt = len(contexts), len(prices)
    if t_cnt == 0 or k_cnt == 0 or l2_reg <= 0.0 or not (0.0 < delta < 1.0) or mode not in ("linucb", "thompson"):
        raise ValueError("Invalid bandit parameters")
    d = len(contexts[0])
    if d == 0 or any(len(r) != d for r in contexts): raise ValueError("Contexts must have uniform dimension d >= 1")
    if cost_floors is not None and len(cost_floors) != t_cnt: raise ValueError("cost_floors length mismatch")
    p_pairs = sorted(enumerate([float(p) for p in prices]), key=lambda kv: kv[1])
    s_prices, orig_to_s = [kv[1] for kv in p_pairs], {kv[0]: pos for pos, kv in enumerate(p_pairs)}
    ctx = [[float(v) for v in row] for row in contexts]
    floors = [float(cost_floors[t]) for t in range(t_cnt)] if cost_floors is not None else [0.0] * t_cnt
    ainvs = [[[(1.0 / l2_reg if i == j else 0.0) for j in range(d)] for i in range(d)] for _ in range(k_cnt)]
    thetas, log_dets, rng = [[0.0] * d for _ in range(k_cnt)], [0.0] * k_cnt, random.Random(seed)
    is_call, is_tab, is_log = callable(rewards_or_oracle), isinstance(rewards_or_oracle, Sequence) and not isinstance(rewards_or_oracle, (str, bytes)), isinstance(rewards_or_oracle, Mapping)
    if is_tab and (len(rewards_or_oracle) != t_cnt or any(len(r) != k_cnt for r in rewards_or_oracle)):
        raise ValueError("Reward table dimensions must be T x K")
    if is_log:
        c_arms, obs_log = rewards_or_oracle["chosen_arms"], [float(v) for v in rewards_or_oracle["observed_demands"]]
        if len(c_arms) != t_cnt or len(obs_log) != t_cnt or any(not (0 <= int(a) < k_cnt) for a in c_arms):
            raise ValueError("Invalid logged bandit trajectory")
        chosen_log = [orig_to_s[int(a)] for a in c_arms]
    else: chosen_log, obs_log = [], []

    cum_profit, opt_profit, emp_bound, max_u, mono_merges, floor_blocks, floor_fallbacks, history = 0.0, 0.0, 0.0, 0.0, 0, 0, 0, []
    max_margin = max(max(s_prices) - min(floors), 1e-9)
    for t in range(t_cnt):
        x, fl, rx = ctx[t], floors[t], _rep(ctx[t])
        raw_d, sigs = [0.0] * k_cnt, [0.0] * k_cnt
        for k in range(k_cnt):
            mu = _sumprod(thetas[k], x)
            var = _sumprod(x, map(_sumprod, ainvs[k], rx))
            sig = _sqrt(var if var > 0.0 else 0.0)
            sigs[k] = sig
            est_d = (mu + alpha_ucb * sig) if mode == "linucb" else (mu + thompson_nu * sig * rng.gauss(0.0, 1.0))
            if demand_bounds is not None: est_d = min(demand_bounds[1], max(demand_bounds[0], est_d))
            raw_d[k] = est_d
        g_d, mg = _pava_nonincreasing(raw_d) if (monotone_guardrail and k_cnt > 1) else (raw_d, 0)
        mono_merges += mg
        if mode == "thompson" and k_cnt > 1:
            scores = [(s_prices[k] - fl) * g_d[k] + (0.05 * max(0.0, ((s_prices[k + 1] - fl) * g_d[k + 1] - (s_prices[k] - fl) * g_d[k]) / max(s_prices[k + 1] - s_prices[k], 1e-9)) * (s_prices[k] - fl) if k + 1 < k_cnt else 0.0) for k in range(k_cnt)]
        else: scores = [(s_prices[k] - fl) * g_d[k] for k in range(k_cnt)]
        feas = [k for k in range(k_cnt) if s_prices[k] >= fl - 1e-12]
        floor_blocks += k_cnt - len(feas)
        if not feas: feas, floor_fallbacks = [k_cnt - 1], floor_fallbacks + 1
        best_s = max(feas, key=lambda k: scores[k])
        if is_log: upd_k, y_obs = chosen_log[t], obs_log[t]
        else:
            upd_k, orig_k = best_s, p_pairs[best_s][0]
            if is_call: y_obs = float(rewards_or_oracle(t, orig_k, s_prices[best_s], x))
            elif is_tab:
                row_r = rewards_or_oracle[t]; y_obs = float(row_r[orig_k])
                opt_profit += max((s_prices[k] - fl) * float(row_r[p_pairs[k][0]]) for k in feas)
            else: y_obs = g_d[best_s]
        cum_profit += (s_prices[best_s] - fl) * y_obs
        emp_bound += 2.0 * max(0.0, s_prices[best_s] - fl) * alpha_ucb * sigs[best_s]
        ai, th = ainvs[upd_k], thetas[upd_k]
        v = list(map(_sumprod, ai, _rep(x, d)))
        u_q = max(0.0, _sumprod(x, v))
        if u_q > max_u: max_u = u_q
        denom = 1.0 + u_q; log_dets[upd_k] += _log(denom); inv_d = 1.0 / denom
        ed = (y_obs - _sumprod(th, x)) * inv_d
        for i in range(d):
            vi = v[i]; th[i] += ed * vi
            ai[i] = list(map(_sub, ai[i], map(_mul, _rep(vi * inv_d), v)))
        if record_history: history.append({"t": t, "chosen_price": s_prices[best_s], "guarded_demand": round(g_d[best_s], 6), "y_obs": round(y_obs, 6)})

    gamma_tot = sum(log_dets)
    kappa_ell = max(1.0, max_u / max(math.log1p(max_u), 1e-12))
    beta_t = _sqrt(l2_reg) * max(1.0, max(_sqrt(_sumprod(th, th)) for th in thetas)) + _sqrt(2.0 * _log(1.0 / delta) + gamma_tot)
    oful_bound = 2.0 * max_margin * max(alpha_ucb, beta_t) * _sqrt(kappa_ell * t_cnt * max(1e-9, gamma_tot))
    cum_regret = max(0.0, opt_profit - cum_profit) if is_tab else None
    return {
        "mode": mode, "rounds": t_cnt, "n_arms": k_cnt, "context_dim": d, "cumulative_profit": round(cum_profit, 6),
        "oracle_optimal_profit": round(opt_profit, 6) if is_tab else None, "cumulative_regret": round(cum_regret, 6) if cum_regret is not None else None,
        "empirical_ucb_regret_bound": round(emp_bound, 6), "oful_analytical_regret_bound": round(oful_bound, 6),
        "regret_within_bound": (cum_regret <= oful_bound + 1e-9) if cum_regret is not None else True,
        "total_elliptical_info_gain": round(gamma_tot, 6), "monotone_guardrail_merges": mono_merges,
        "floor_guardrail_blocks": floor_blocks, "floor_fallbacks": floor_fallbacks,
        "final_thetas": [[round(v, 12) for v in thetas[orig_to_s[k]]] for k in range(k_cnt)],
        **({"history": history} if record_history else {}),
    }


class CausalBanditAtom:
    """Atom 7 unified 1mm mathematical core."""
    ATOM_ID = ATOM_ID
    aipw_causal_estimate = staticmethod(aipw_causal_estimate)
    synthetic_control_estimate = staticmethod(synthetic_control_estimate)
    contextual_pricing_bandit = staticmethod(contextual_pricing_bandit)

    def execute(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        op = payload.get("op")
        if op == "aipw":
            return aipw_causal_estimate(payload["y"], payload["t"], payload["x"], **{k: payload[k] for k in ("mode", "n_folds", "prop_clip", "l2_reg", "alpha", "standardize") if k in payload})
        if op == "synthetic_control":
            return synthetic_control_estimate(payload["treated_series"], payload["donor_series"], payload["pre_periods"], **{k: payload[k] for k in ("placebo", "l2_penalty", "max_iter", "tol", "demean") if k in payload})
        if op == "pricing_bandit":
            return contextual_pricing_bandit(payload["contexts"], payload["prices"], **{k: payload[k] for k in ("rewards_or_oracle", "cost_floors", "mode", "alpha_ucb", "thompson_nu", "l2_reg", "delta", "monotone_guardrail", "demand_bounds", "seed", "record_history") if k in payload})
        if op == "info": return {"atom_id": self.ATOM_ID, "ops": ["aipw", "synthetic_control", "pricing_bandit", "info"]}
        raise ValueError(f"Unsupported op: {op!r}")


_DEFAULT_ATOM = CausalBanditAtom()
execute = _DEFAULT_ATOM.execute

"""Atom 8 (L1 1mm Core, <=380 LOC): Frequent Directions, Randomized Nystrom & Reorthogonalized Lanczos."""
from __future__ import annotations

import heapq
import math
from operator import itemgetter, mul
import random
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

ATOM_ID, _EPS = "atom8_streaming_spectral_core", 1e-12
_dot: Callable[[Sequence[float], Sequence[float]], float] = getattr(math, "sumprod", lambda a, b: sum(map(mul, a, b)))


def _check_matrix(rows: Sequence[Sequence[float]], name: str = "rows") -> Tuple[List[Sequence[float]], int, int]:
    if not rows: raise ValueError(f"{name} must be non-empty")
    out: List[Sequence[float]] = []; d = -1; isf = math.isfinite
    for i, r in enumerate(rows):
        row = r if isinstance(r, (list, tuple)) else [float(v) for v in r]
        if d < 0:
            d = len(row)
            if d == 0: raise ValueError(f"{name} must have >=1 column")
        elif len(row) != d: raise ValueError(f"{name} ragged at row {i}: {len(row)} != {d}")
        if not all(map(isf, row)): raise ValueError(f"Non-finite value in {name} at row {i}")
        out.append(row)
    return out, len(out), d


def _sym_tridiag_ql(diag: Sequence[float], off: Sequence[float], vecs: Optional[List[List[float]]] = None) -> Tuple[List[float], Optional[List[List[float]]]]:
    """Implicit QL with Wilkinson shift; returns descending eigenvalues and column eigenvectors."""
    n = len(diag)
    if n <= 1: return ([], ([] if vecs is not None else None)) if n == 0 else ([float(diag[0])], vecs)
    d = [float(x) for x in diag]; e = [float(off[i]) if i < len(off) else 0.0 for i in range(n)]; e[n - 1] = 0.0
    hypot, copysign = math.hypot, math.copysign
    for l in range(n):
        iters = 0
        while True:
            m = l
            while m < n - 1:
                dd = abs(d[m]) + abs(d[m + 1])
                if abs(e[m]) <= 1e-15 * dd or (dd == 0.0 and e[m] == 0.0): break
                m += 1
            if m == l: break
            if iters >= 80: raise RuntimeError(f"Implicit QL failed to converge at index {l}")
            iters += 1; g = (d[l + 1] - d[l]) / (2.0 * e[l])
            g = d[m] - d[l] + e[l] / (g + copysign(hypot(g, 1.0), g)); s = c = 1.0; p = 0.0
            for i in range(m - 1, l - 1, -1):
                f, b = s * e[i], c * e[i]; r = hypot(f, g); e[i + 1] = r
                if r == 0.0: d[i + 1] -= p; e[m] = 0.0; break
                s, c = f / r, g / r; g = d[i + 1] - p
                r = (d[i] - g) * s + 2.0 * c * b; p = s * r; d[i + 1] = g + p; g = c * r - b
                if vecs is not None:
                    vi, vi1 = vecs[i], vecs[i + 1]
                    for k in range(n): a0, a1 = vi[k], vi1[k]; vi[k] = c * a0 - s * a1; vi1[k] = s * a0 + c * a1
            else: d[l] -= p; e[l] = g; e[m] = 0.0
    order = sorted(range(n), key=d.__getitem__, reverse=True)
    return [d[i] for i in order], ([vecs[i] for i in order] if vecs is not None else None)


def _sym_eigh(mat: Sequence[Sequence[float]]) -> Tuple[List[float], List[List[float]]]:
    """Householder tridiagonalization (tred2) + implicit QL for small symmetric matrices."""
    n = len(mat)
    if n <= 1: return ([], []) if n == 0 else ([float(mat[0][0])], [[1.0]])
    a = [[0.5 * (float(mat[i][j]) + float(mat[j][i])) for j in range(n)] for i in range(n)]
    d, e = [0.0] * n, [0.0] * n
    for i in range(n - 1, 0, -1):
        l, h = i - 1, 0.0
        if l > 0:
            ai = a[i]; sc = 0.0
            for k in range(i): sc += abs(ai[k])
            if sc == 0.0: e[l] = ai[l]
            else:
                inv_sc = 1.0 / sc
                for k in range(i): ai[k] *= inv_sc; h += ai[k] * ai[k]
                f = ai[l]; g = -math.copysign(math.sqrt(h), f)
                e[l] = sc * g; h -= f * g; ai[l] = f - g; p = [0.0] * i; inv_h = 1.0 / h
                for j in range(i):
                    a[j][i] = ai[j] * inv_h; gv = _dot(a[j][: j + 1], ai[: j + 1])
                    for k in range(j + 1, i): gv += a[k][j] * ai[k]
                    p[j] = gv * inv_h
                hh = _dot(ai[:i], p) * (0.5 * inv_h)
                for j in range(i): p[j] -= hh * ai[j]
                for j in range(i):
                    fj, gj, aj = ai[j], p[j], a[j]
                    for k in range(j + 1): aj[k] -= fj * p[k] + gj * ai[k]
        else: e[0] = a[1][0]
        d[i] = h
    d[0] = 0.0
    for i in range(n):
        if d[i] != 0.0:
            ai = a[i]
            for j in range(i):
                g = 0.0
                for k in range(i): g += ai[k] * a[k][j]
                for k in range(i): a[k][j] -= g * a[k][i]
        d[i] = a[i][i]; a[i][i] = 1.0
        for j in range(i): a[j][i] = a[i][j] = 0.0
    vals, sorted_vecs = _sym_tridiag_ql(d, e, [[a[r][c] for r in range(n)] for c in range(n)])
    return vals, (sorted_vecs if sorted_vecs is not None else [])


def _gram_of_rows(buf: Sequence[Sequence[float]]) -> List[List[float]]:
    r = len(buf); g = [[0.0] * r for _ in range(r)]
    for i in range(r):
        bi = buf[i]; g[i][i] = _dot(bi, bi)
        for j in range(i + 1, r): g[i][j] = g[j][i] = _dot(bi, buf[j])
    return g


def frequent_directions_sketch(rows: Sequence[Sequence[float]], sketch_size: int, *, top_k: Optional[int] = None, decay: float = 1.0, checkpoint_stride: int = 0) -> Dict[str, Any]:
    """Fast Incremental-Gram Frequent Directions (2*ell doubling) with exact covariance & Frobenius bounds."""
    mat, t_rows, d = _check_matrix(rows, "rows"); ell = int(sketch_size)
    if ell < 1 or not (0.0 < decay <= 1.0) or not math.isfinite(decay): raise ValueError("Invalid sketch_size or decay")
    k = min(ell, d) if top_k is None else int(top_k)
    if k < 1 or k > ell: raise ValueError(f"top_k={k} must lie in [1, sketch_size={ell}]")
    cap, sqrt_dec = 2 * ell, (math.sqrt(decay) if decay < 1.0 else 1.0)
    buf: List[Sequence[float]] = []; gram: List[List[float]] = []
    delta_total, total_frob_sq, compressions, dirty = 0.0, 0.0, 0, False
    checkpoints: List[Dict[str, Any]] = []; v1_ref: Optional[List[float]] = None

    def compress() -> None:
        nonlocal buf, gram, delta_total, compressions, dirty
        if len(buf) <= ell: return
        vals, vecs = _sym_eigh(gram); dj = max(0.0, vals[ell]); delta_total += dj
        cols = list(zip(*buf)); new_buf: List[Sequence[float]] = []; new_lams: List[float] = []
        for i in range(ell):
            li = vals[i]
            if li > dj + 1e-18:
                sc = math.sqrt((li - dj) / li); wi = [sc * u for u in vecs[i]]
                new_buf.append([_dot(wi, col) for col in cols]); new_lams.append(li - dj)
        buf = new_buf; compressions += 1; dirty = False
        if (compressions & 15) == 0: gram = _gram_of_rows(buf)
        else: r_n = len(new_lams); gram = [[new_lams[i] if i == j else 0.0 for j in range(r_n)] for i in range(r_n)]

    def snapshot(step: int) -> None:
        nonlocal v1_ref
        if not buf: return
        if not dirty:
            sigs = [math.sqrt(max(0.0, gram[i][i])) if i < len(gram) else 0.0 for i in range(k)]
            v1 = [x / sigs[0] for x in buf[0]] if sigs and sigs[0] > _EPS else [0.0] * d
        else:
            vals, vecs = _sym_eigh(gram)
            sigs = [math.sqrt(max(0.0, vals[i])) if i < len(vals) else 0.0 for i in range(k)]
            v1 = [(_dot(vecs[0], col) / sigs[0]) for col in zip(*buf)] if sigs and sigs[0] > _EPS else [0.0] * d
        if v1_ref is None and any(abs(x) > 0.0 for x in v1): v1_ref = v1
        sin_t = math.sqrt(max(0.0, 1.0 - min(1.0, abs(_dot(v1_ref, v1))) ** 2)) if v1_ref is not None else 0.0
        checkpoints.append({"step": step, "singular_values": sigs, "delta_bound": delta_total, "pc1_sin_theta": sin_t})

    for idx, row in enumerate(mat):
        if decay < 1.0:
            if buf: buf = [[sqrt_dec * x for x in b] for b in buf]; gram = [[decay * x for x in gr] for gr in gram]
            total_frob_sq *= decay; delta_total *= decay
        dots = [_dot(b, row) for b in buf]; rr = _dot(row, row)
        for i, dv in enumerate(dots): gram[i].append(dv)
        gram.append(dots + [rr]); buf.append(row); total_frob_sq += rr; dirty = True
        if len(buf) >= cap: compress()
        if checkpoint_stride > 0 and (idx + 1) % checkpoint_stride == 0: snapshot(idx + 1)
    if len(buf) > ell: compress()
    sing_vals: List[float] = []; v_rows: List[List[float]] = []; sketch_frob_sq = 0.0
    if buf:
        vals, vecs = _sym_eigh(gram); cols = list(zip(*buf))
        for i in range(min(len(vals), ell)):
            li = max(0.0, vals[i]); sketch_frob_sq += li
            if i < k:
                si = math.sqrt(li); sing_vals.append(si)
                if si > _EPS: vr = [_dot(vecs[i], col) / si for col in cols]; vn = math.sqrt(_dot(vr, vr)); v_rows.append([x / vn for x in vr] if vn > _EPS else [0.0] * d)
                else: v_rows.append([0.0] * d)
    while len(sing_vals) < k: sing_vals.append(0.0); v_rows.append([0.0] * d)
    removed_sq = max(0.0, total_frob_sq - sketch_frob_sq)
    return {"n_rows": t_rows, "dim": d, "sketch_size": ell, "singular_values": sing_vals, "right_singular_vectors": v_rows, "sketch_rows": [[float(x) for x in r] for r in buf], "compressions": compressions, "total_frob_sq": total_frob_sq, "sketch_frob_sq": sketch_frob_sq, "energy_retained_ratio": (sketch_frob_sq / total_frob_sq) if total_frob_sq > _EPS else 1.0, "spectral_cov_error_bound": delta_total, "frobenius_cov_error_bound": math.sqrt(max(0.0, delta_total * removed_sq)), "projection_frob_factor": (ell + 1.0) / float(ell + 1 - k), "projection_additive_bound_sq": k * delta_total, "checkpoints": checkpoints}


def randomized_nystrom_krr(x_rows: Sequence[Sequence[float]], y: Optional[Sequence[float]] = None, *, n_landmarks: int = 24, rank: Optional[int] = None, kernel: str = "rbf", gamma: Optional[float] = None, lam: float = 1e-2, seed: int = 42, sampling: str = "leverage_mix", jitter: float = 1e-10, return_scores: bool = False) -> Dict[str, Any]:
    """Column-major Randomized Nystrom low-rank covariance factorization & Woodbury Kernel Ridge Regression."""
    x_mat, n, d = _check_matrix(x_rows, "x_rows")
    if kernel not in ("rbf", "linear", "poly") or lam <= 0.0 or not math.isfinite(lam): raise ValueError("Invalid kernel or lam")
    m = min(int(n_landmarks), n)
    if m < 1: raise ValueError("n_landmarks must be >= 1")
    y_vec = [float(v) for v in y] if y is not None else None
    if y_vec is not None and (len(y_vec) != n or not all(map(math.isfinite, y_vec))): raise ValueError("Invalid y vector")
    norms, rng = [_dot(r, r) for r in x_mat], random.Random(int(seed))
    if gamma is None:
        if kernel == "rbf":
            idx_s = rng.sample(range(n), min(n, 48))
            dists = sorted(max(0.0, norms[idx_s[a]] + norms[idx_s[b]] - 2.0 * _dot(x_mat[idx_s[a]], x_mat[idx_s[b]])) for a in range(len(idx_s)) for b in range(a + 1, len(idx_s)))
            gamma_val = 0.5 / max(dists[len(dists) // 2] if dists else 1.0, 1e-6)
        else: gamma_val = 1.0 / float(d)
    else:
        gamma_val = float(gamma)
        if gamma_val <= 0.0 or not math.isfinite(gamma_val): raise ValueError("gamma must be finite and > 0")
    if m == n: landmarks = list(range(n))
    elif sampling == "uniform": landmarks = rng.sample(range(n), m)
    elif sampling == "leverage_mix":
        inv_n = 1.0 / n; mean_x = [sum(col) * inv_n for col in zip(*x_mat)]; m_sq = _dot(mean_x, mean_x); chosen = set(rng.sample(range(n), m // 2))
        top_w = heapq.nlargest(m - len(chosen), ((rng.random() ** (1.0 / (max(0.0, norms[i] + m_sq - 2.0 * _dot(x_mat[i], mean_x)) + 1e-6)), i) for i in range(n) if i not in chosen))
        landmarks = sorted(chosen) + [i for _, i in top_w]
    else: raise ValueError(f"Unsupported sampling mode: {sampling!r}")
    if kernel == "rbf":
        exp, g_norms, two_g = math.exp, [-gamma_val * ni for ni in norms], 2.0 * gamma_val
        c_cols = [[exp(g_ni + g_ns + _dot(xi, xs2)) for xi, g_ni in zip(x_mat, g_norms)] for s in landmarks for g_ns, xs2 in ((g_norms[s], [two_g * v for v in x_mat[s]]),)]
        for a, s in enumerate(landmarks): c_cols[a][s] = 1.0
        diag_k = [1.0] * n
    elif kernel == "linear": c_cols = [[_dot(xi, x_mat[s]) for xi in x_mat] for s in landmarks]; diag_k = norms
    else:
        c_cols = [[(gamma_val * _dot(xi, x_mat[s]) + 1.0) ** 2 for xi in x_mat] for s in landmarks]; diag_k = [(gamma_val * ni + 1.0) ** 2 for ni in norms]
    w_vals, w_vecs = _sym_eigh([[0.5 * (c_cols[b][landmarks[a]] + c_cols[a][landmarks[b]]) for b in range(m)] for a in range(m)])
    cut = max(jitter, 1e-12 * max(w_vals[0] if w_vals else 1.0, 1.0))
    active = [j for j in range(m) if w_vals[j] > cut][: (m if rank is None else min(m, max(1, int(rank))))]
    r_eff = len(active); v_w = [[w_vecs[j][a] / math.sqrt(w_vals[j]) for a in range(m)] for j in active]
    gc = _gram_of_rows(c_cols); gv = [[_dot(gc[a], v_w[j]) for a in range(m)] for j in range(r_eff)]
    eig_vals, q_vecs = _sym_eigh([[_dot(v_w[i], gv[j]) for j in range(r_eff)] for i in range(r_eff)])
    eig_vals = [max(0.0, ev) for ev in eig_vals]; trace_k, trace_khat = sum(diag_k), sum(eig_vals); trace_err = max(0.0, trace_k - trace_khat)
    out: Dict[str, Any] = {
        "n_samples": n, "n_features": d, "n_landmarks": m, "effective_rank": r_eff, "kernel": kernel, "gamma": gamma_val, "lam": lam,
        "landmark_indices": landmarks, "eigenvalues": eig_vals, "trace_k": trace_k, "trace_k_hat": trace_khat, "trace_error_bound": trace_err,
        "relative_trace_error": trace_err / max(trace_k, _EPS), "effective_dof": sum(ev / (ev + lam) for ev in eig_vals),
    }
    if y_vec is not None:
        cy = [_dot(c_cols[a], y_vec) for a in range(m)]; zy = [_dot(v_w[j], cy) for j in range(r_eff)]
        wp = [_dot(q_vecs[j], zy) / (eig_vals[j] + lam) for j in range(r_eff)]
        q_wp = [sum(q_vecs[j][i] * wp[j] for j in range(r_eff)) for i in range(r_eff)]
        theta = [sum(v_w[i][a] * q_wp[i] for i in range(r_eff)) for a in range(m)]; y_hat = [_dot(theta, cr) for cr in zip(*c_cols)]
        out.update({"predictions": y_hat, "dual_weights": [(yi - yhi) / lam for yi, yhi in zip(y_vec, y_hat)], "landmark_weights": theta, "train_rmse": math.sqrt(sum((yi - yhi) ** 2 for yi, yhi in zip(y_vec, y_hat)) / n)})
    if return_scores:
        out["diag_residuals"] = [max(0.0, dk - sum(_dot(cr, v_w[j]) ** 2 for j in range(r_eff))) for dk, cr in zip(diag_k, zip(*c_cols))] if r_eff > 0 else list(diag_k)
    return out


def _compile_srow(row: Sequence[Tuple[int, float]]) -> Tuple[Tuple[float, ...], Any]:
    m = len(row)
    if m > 1: cols, ws = zip(*row); return ws, itemgetter(*cols)
    if m == 1: return (row[0][1], 0.0), itemgetter(row[0][0], 0)
    return (0.0, 0.0), itemgetter(0, 0)


def _parse_srows(op: Mapping[str, Any]) -> Tuple[int, List[Sequence[Tuple[int, float]]], List[Tuple[Tuple[float, ...], Any]]]:
    n, srows, isf = int(op["n"]), op["rows"], math.isfinite
    if len(srows) != n or n < 1: raise ValueError("sparse_rows length mismatch")
    for row in srows:
        for c, w in row:
            if type(c) is not int or not (0 <= c < n) or not isf(w): raise ValueError("Invalid sparse_rows entry")
    return n, srows, [_compile_srow(row) for row in srows]


def _sparse_mv(pairs: List[Tuple[Tuple[float, ...], Any]]) -> Callable[[List[float]], List[float]]:
    return lambda x, sp=_dot: [sp(w, g(x)) for w, g in pairs]


def _build_operator(op: Any) -> Tuple[int, Callable[[List[float]], List[float]]]:
    if isinstance(op, Mapping):
        kind = str(op.get("kind", "dense"))
        if kind == "sparse_rows":
            n, _, pairs = _parse_srows(op); return n, _sparse_mv(pairs)
        if kind == "rect":
            x_mat, _, d = _check_matrix(op["rows"], "rect.rows"); x_cols = list(zip(*x_mat))
            return d, lambda x: (lambda y: [_dot(col, y) for col in x_cols])([_dot(r, x) for r in x_mat])
        if kind == "callable":
            n = int(op["n"])
            if n < 1 or not callable(op.get("matvec")): raise ValueError("callable operator requires n >= 1 and matvec")
            return n, op["matvec"]
        op = op["matrix"]
    mat, n, d = _check_matrix(op, "operator_matrix")
    if n != d: raise ValueError(f"Dense symmetric operator must be square, got {n}x{d}")
    return n, lambda x: [_dot(row, x) for row in mat]


def _lanczos_top_k(n: int, matvec: Callable[[List[float]], List[float]], k: int, max_steps: int, tol: float, seed: int, v0: Optional[List[float]] = None) -> Dict[str, Any]:
    m_lim, rng = min(n, max(k, int(max_steps))), random.Random(int(seed))
    q0 = list(v0) if (v0 is not None and len(v0) == n) else [rng.gauss(0.0, 1.0) for _ in range(n)]
    n0 = math.sqrt(_dot(q0, q0)); q0 = [x / n0 for x in q0] if n0 > 1e-300 else [1.0 / math.sqrt(n)] * n
    q_basis: List[List[float]] = [q0]; alphas: List[float] = []; betas: List[float] = []
    norm_est, beta_prev, converged = 0.0, 0.0, False
    ritz_vals: List[float] = []; ritz_s: List[List[float]] = []; res_list: List[float] = []
    for j in range(m_lim):
        qj = q_basis[j]; w = matvec(qj)
        if j > 0 and beta_prev > 0.0: w = [wi - beta_prev * qpi for wi, qpi in zip(w, q_basis[j - 1])]
        aj = _dot(qj, w); alphas.append(aj); norm_est = max(norm_est, abs(aj))
        w = [wi - aj * qji for wi, qji in zip(w, qj)]; wn0 = math.sqrt(_dot(w, w))
        for _ in range(2):
            hs = [_dot(qi, w) for qi in q_basis]; thr = 1e-14 * wn0; changed = False
            for qi, h in zip(q_basis, hs):
                if abs(h) > thr: w = [wi - h * qik for wi, qik in zip(w, qi)]; changed = True
            if not changed: break
            wn1 = math.sqrt(_dot(w, w))
            if wn1 >= 0.70710678 * wn0 or wn1 <= 1e-300: break
            wn0 = wn1
        bj = math.sqrt(_dot(w, w)); norm_est = max(norm_est, bj); steps_now = j + 1
        bd = (bj <= 1e-13 * norm_est) if norm_est > 0.0 else (bj == 0.0)
        if steps_now == m_lim or (steps_now >= k + 2 and (steps_now - k) % 2 == 0) or bd:
            rv, rs = _sym_tridiag_ql(alphas, betas + [0.0], [[1.0 if r == c else 0.0 for r in range(steps_now)] for c in range(steps_now)])
            ritz_vals, ritz_s = rv, (rs if rs is not None else [])
            res_list = [abs(bj * ritz_s[p][steps_now - 1]) if p < len(ritz_s) else 0.0 for p in range(min(k, steps_now))]
            scale = max(abs(ritz_vals[0]), norm_est)
            if steps_now >= k and (scale == 0.0 or max(res_list, default=0.0) <= tol * scale): converged = True; break
        if steps_now >= m_lim: break
        if bd:
            betas.append(0.0); beta_prev = 0.0; cand: Optional[List[float]] = None
            for _ in range(4):
                z = [rng.gauss(0.0, 1.0) for _ in range(n)]
                for _ in range(2):
                    for qi in q_basis: h = _dot(qi, z); z = [zi - h * qik for zi, qik in zip(z, qi)]
                zn = math.sqrt(_dot(z, z))
                if zn > 1e-11: cand = [zi / zn for zi in z]; break
            if cand is None: converged = True; break
            q_basis.append(cand)
        else: betas.append(bj); beta_prev = bj; inv_b = 1.0 / bj; q_basis.append([wi * inv_b for wi in w])
    m_fin = len(alphas); last_bj = betas[-1] if (len(betas) == m_fin) else (bj if m_lim > 0 else 0.0)
    if len(ritz_vals) != m_fin:
        rv, rs = _sym_tridiag_ql(alphas, betas + [0.0], [[1.0 if r == c else 0.0 for r in range(m_fin)] for c in range(m_fin)])
        ritz_vals, ritz_s, res_list = rv, (rs if rs is not None else []), [0.0] * min(k, m_fin)
    k_eff = min(k, m_fin); q_cols = list(zip(*q_basis)); u_vecs: List[List[float]] = []
    for p in range(k_eff):
        sp = ritz_s[p]; up = [_dot(sp, col) for col in q_cols]; un = math.sqrt(_dot(up, up))
        u_vecs.append([x / un for x in up] if un > 1e-300 else up)
    orth_err = max((abs(_dot(u_vecs[a], u_vecs[b]) - (1.0 if a == b else 0.0)) for a in range(k_eff) for b in range(a, k_eff)), default=0.0)
    nxt_up = (ritz_vals[k] + abs(last_bj * ritz_s[k][m_fin - 1])) if (m_fin > k and len(ritz_s) > k) else None
    return {"eigenvalues": ritz_vals[:k_eff], "eigenvectors": u_vecs, "residuals": res_list[:k_eff], "max_residual": max(res_list[:k_eff], default=0.0), "next_eig_upper": nxt_up, "steps": m_fin, "orthogonality_error": orth_err, "converged": converged}


def _subspace_sin_theta(u0: List[List[float]], u1: List[List[float]]) -> Tuple[float, float]:
    k = min(len(u0), len(u1))
    if k == 0: return 0.0, 0.0
    if len(u0[0]) != len(u1[0]): raise ValueError(f"Subspace ambient dimension mismatch: {len(u0[0])} != {len(u1[0])}")
    r_vecs: List[List[float]] = []
    for j in range(k):
        rj = list(u1[j])
        for i in range(k):
            h = _dot(u0[i], rj)
            if h != 0.0: rj = [a - h * b for a, b in zip(rj, u0[i])]
        r_vecs.append(rj)
    sin2, _ = _sym_eigh(_gram_of_rows(r_vecs))
    sin2 = [max(0.0, min(1.0, s2)) for s2 in sin2]
    return math.sqrt(max(sin2, default=0.0)), math.sqrt(sum(sin2))


def lanczos_spectral_drift(windows: Sequence[Any], *, k: int = 4, max_steps: int = 32, tol: float = 1e-9, mode: str = "eig", drift_threshold: float = 0.15, eig_drift_threshold: float = 0.20, cert_tol: float = 1e-4, seed: int = 42, warm_start: bool = True) -> Dict[str, Any]:
    """Full-reorthogonalized Lanczos + Weyl/Davis-Kahan certified incremental spectral drift detector."""
    if not windows or k < 1 or tol <= 0.0 or not math.isfinite(tol) or mode not in ("eig", "svd"): raise ValueError("Invalid Lanczos params")
    results: List[Dict[str, Any]] = []; base_eigs: Optional[List[float]] = None; base_vecs: Optional[List[List[float]]] = None
    prev_vecs: Optional[List[List[float]]] = None; base_n: Optional[int] = None; rng = random.Random(int(seed) + 997)
    cur_sparse: Optional[List[Dict[int, float]]] = None; cur_pairs: Optional[List[Tuple[Tuple[float, ...], Any]]] = None; anc_diff: Dict[int, float] = {}; ad_get = anc_diff.get
    anc_vals: List[float] = []; anc_vecs: List[List[float]] = []; anc_un: List[float] = []; anc_gap = 0.0; anc_sin_base = 0.0; dfrob_sq = 0.0; rr_b = 0.0; c_rel = 0.0; certified_skips = 0; anc_fast: Optional[Dict[str, Any]] = None
    isf, msqrt, k_rng, a0_sc, b0_sc = math.isfinite, math.sqrt, range(k), 1e-300, 1e-300
    for w_idx, op in enumerate(windows):
        if (type(op) is dict or isinstance(op, Mapping)) and op.get("kind") == "sparse_delta":
            if cur_sparse is None or cur_pairs is None or base_n is None: raise ValueError("sparse_delta requires preceding sparse_rows window")
            n = base_n
            for r, c, dv in op["changes"]:
                if type(r) is not int or type(c) is not int or not (0 <= r < n and 0 <= c < n) or not isf(dv): raise ValueError("Invalid sparse_delta entry")
                ek = r * n + c; old = ad_get(ek, 0.0); anc_diff[ek] = old + dv; dfrob_sq = max(0.0, dfrob_sq + dv * (2.0 * old + dv))
                if dv != 0.0 and anc_un: rr_b += (dv if dv > 0.0 else -dv) * anc_un[r] * anc_un[c]
            dfrob = msqrt(dfrob_sq); dk_b = (dfrob / (anc_gap - dfrob)) if anc_gap > dfrob + 1e-15 else 1.0; quad_b = dfrob_sq / max(anc_gap - dfrob, 1e-300)
            if anc_fast is not None and anc_gap > 2.0 * dfrob and dk_b < 0.05 and abs(anc_sin_base - drift_threshold) > dk_b + 1e-9 and quad_b <= 0.5 * cert_tol * a0_sc:
                sh_err = (dfrob / b0_sc) if mode == "eig" else (msqrt(dfrob) / b0_sc); fast_rr = (rr_b + quad_b) <= 0.5 * cert_tol * a0_sc
                if fast_rr: rel_s, rr_vals, vals = c_rel, anc_vals, anc_fast["values"]
                else:
                    h_mat = [[anc_vals[p] if p == q else 0.0 for q in k_rng] for p in k_rng]
                    for ek, dv_tot in anc_diff.items():
                        if dv_tot != 0.0:
                            r_i, c_i = divmod(ek, n)
                            for p in k_rng:
                                up_r = anc_vecs[p][r_i] * dv_tot
                                if up_r != 0.0:
                                    hp = h_mat[p]
                                    for q in k_rng: hp[q] += up_r * anc_vecs[q][c_i]
                    rr_vals = _sym_eigh(h_mat)[0]; vals = [msqrt(max(0.0, ev)) for ev in rr_vals] if mode == "svd" else rr_vals
                    rel_s = max(abs(vals[p] - base_eigs[p]) for p in k_rng) / b0_sc if base_eigs else 0.0
                if abs(rel_s - eig_drift_threshold) > sh_err + 1e-9:
                    certified_skips += 1; rec = anc_fast.copy(); rec["window"] = w_idx; rec["max_residual"] = dfrob
                    rec["sin_theta_max"] = min(1.0, anc_sin_base + dk_b) if anc_sin_base == 0.0 else anc_sin_base
                    if not fast_rr: rec["values"], rec["eigenvalues"], rec["rel_eig_shift"], rec["drift_detected"] = vals, rr_vals, rel_s, (anc_sin_base >= drift_threshold) or (rel_s >= eig_drift_threshold)
                    results.append(rec); continue
            touched = set()
            for ek, dv_tot in anc_diff.items():
                if dv_tot != 0.0: r_i, c_i = divmod(ek, n); cur_sparse[r_i][c_i] = cur_sparse[r_i].get(c_i, 0.0) + dv_tot; touched.add(r_i)
            for r_i in touched: cur_pairs[r_i] = _compile_srow(list(cur_sparse[r_i].items()))
            mv = _sparse_mv(cur_pairs)
        else:
            if (type(op) is dict or isinstance(op, Mapping)) and op.get("kind") == "sparse_rows": n, srows, cur_pairs = _parse_srows(op); cur_sparse = [dict(row) for row in srows]; mv = _sparse_mv(cur_pairs)
            else: n, mv = _build_operator(op); cur_sparse = None; cur_pairs = None
            if base_n is None: base_n = n
            elif n != base_n: raise ValueError(f"Window {w_idx} dimension {n} != baseline dimension {base_n}")
        if k > n: raise ValueError(f"k={k} exceeds operator dimension {n}")
        v0: Optional[List[float]] = None
        if warm_start and prev_vecs is not None and len(prev_vecs[0]) == n:
            v0 = [1e-3 * rng.gauss(0.0, 1.0) for _ in range(n)]
            for p, up in enumerate(prev_vecs[:k]): wt = 1.0 / float(p + 1); v0 = [a + wt * b for a, b in zip(v0, up)]
        res = _lanczos_top_k(n, mv, k, max_steps, tol, seed + w_idx * 17, v0=v0)
        ev_k, vec_k = res["eigenvalues"], res["eigenvectors"]
        vals = [msqrt(max(0.0, ev)) for ev in ev_k] if mode == "svd" else ev_k
        if base_eigs is None: base_eigs, base_vecs = vals, vec_k; b0_sc = max(abs(base_eigs[0]) if base_eigs else 0.0, 1e-300)
        sin_max, sin_frob = _subspace_sin_theta(base_vecs, vec_k) if base_vecs else (0.0, 0.0)
        b_den = max(abs(base_eigs[0]), 1e-300) if base_eigs else 1.0
        rel_shift = max((abs(a - b) / b_den for a, b in zip(vals, base_eigs)), default=0.0) if (base_eigs and abs(base_eigs[0]) > 0.0) else 0.0
        pos_sum = sum(max(0.0, v) for v in vals)
        rec_now = {"window": w_idx, "values": vals, "eigenvalues": ev_k, "eigenvectors": vec_k, "residuals": res["residuals"], "max_residual": res["max_residual"], "steps": res["steps"], "orthogonality_error": res["orthogonality_error"], "converged": res["converged"], "certified_fast_path": False, "sin_theta_max": sin_max, "sin_theta_frob": sin_frob, "rel_eig_shift": rel_shift, "leading_concentration": (max(0.0, vals[0]) / pos_sum) if (vals and pos_sum > 1e-300) else 0.0, "spectral_gap_ratio": (vals[0] / max(abs(vals[1]), 1e-300)) if len(vals) >= 2 else 1.0, "drift_detected": (w_idx > 0) and (sin_max >= drift_threshold or rel_shift >= eig_drift_threshold)}
        if cur_sparse is not None:
            anc_vals, anc_vecs, anc_diff, anc_sin_base, dfrob_sq, rr_b, c_rel = ev_k, vec_k, {}, sin_max, 0.0, 0.0, rel_shift
            anc_un = [msqrt(_dot(col, col)) for col in zip(*vec_k)]; anc_fast = {**rec_now, "steps": 0, "certified_fast_path": True}
            ad_get, a0_sc, nu = anc_diff.get, max(abs(ev_k[0]) if ev_k else 0.0, 1e-300), res.get("next_eig_upper")
            anc_gap = max(0.0, (ev_k[k - 1] - res["residuals"][k - 1]) - nu) if (nu is not None and len(ev_k) >= k) else 0.0
        results.append(rec_now); prev_vecs = vec_k
    return {"mode": mode, "k": k, "n_windows": len(results), "certified_fast_path_windows": certified_skips, "baseline_values": base_eigs or [], "windows": results, "drift_windows": [r["window"] for r in results if r["drift_detected"]], "max_sin_theta": max((r["sin_theta_max"] for r in results), default=0.0), "max_rel_eig_shift": max((r["rel_eig_shift"] for r in results), default=0.0), "max_orthogonality_error": max((r["orthogonality_error"] for r in results), default=0.0)}


def execute(payload: Mapping[str, Any]) -> Dict[str, Any]:
    """Unified V5 Kernel ABI entrypoint for Atom 8 (atom8_streaming_spectral_core)."""
    op = str(payload.get("op", "info")).strip().lower()
    if op == "info": return {"atom_id": ATOM_ID, "primitives": ["frequent_directions", "randomized_nystrom", "lanczos_spectral_drift"]}
    if op == "frequent_directions": return frequent_directions_sketch(payload["rows"], int(payload["sketch_size"]), top_k=payload.get("top_k"), decay=float(payload.get("decay", 1.0)), checkpoint_stride=int(payload.get("checkpoint_stride", 0)))
    if op == "randomized_nystrom": return randomized_nystrom_krr(payload["x_rows"], payload.get("y"), n_landmarks=int(payload.get("n_landmarks", 24)), rank=payload.get("rank"), kernel=str(payload.get("kernel", "rbf")), gamma=payload.get("gamma"), lam=float(payload.get("lam", 1e-2)), seed=int(payload.get("seed", 42)), sampling=str(payload.get("sampling", "leverage_mix")), jitter=float(payload.get("jitter", 1e-10)), return_scores=bool(payload.get("return_scores", False)))
    if op == "lanczos_spectral_drift": return lanczos_spectral_drift(payload["windows"], k=int(payload.get("k", 4)), max_steps=int(payload.get("max_steps", 32)), tol=float(payload.get("tol", 1e-9)), mode=str(payload.get("mode", "eig")), drift_threshold=float(payload.get("drift_threshold", 0.15)), eig_drift_threshold=float(payload.get("eig_drift_threshold", 0.20)), cert_tol=float(payload.get("cert_tol", 1e-4)), seed=int(payload.get("seed", 42)), warm_start=bool(payload.get("warm_start", True)))
    raise ValueError(f"Unsupported op for {ATOM_ID}: {op!r}")

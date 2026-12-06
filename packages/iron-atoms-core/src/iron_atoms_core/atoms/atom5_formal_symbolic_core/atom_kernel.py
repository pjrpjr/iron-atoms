"""Atom 5 (1mm L1 Core, <=380 LOC): Exact Rational Polytopes, Conservation Proofs & Symbolic Rule Equivalence."""
from __future__ import annotations

import functools, itertools, math, operator
from decimal import Decimal
from fractions import Fraction
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Set, Tuple

ATOM_ID = "atom5_formal_symbolic_core"
INT64_MAX = (1 << 63) - 1
_CMP_OPS = {"==": operator.eq, "!=": operator.ne, "<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge}
_BIN_OPS = {"sub": operator.sub, "mul": operator.mul, "min": min, "max": max, "and": lambda a, b: int(bool(a and b)), "or": lambda a, b: int(bool(a or b))}


def exact_frac(val: Any) -> Fraction:
    """Lossless conversion to Fraction without IEEE-754 binary float drift."""
    if isinstance(val, bool): raise TypeError("Boolean cannot be coerced to exact Fraction")
    if isinstance(val, (Fraction, int)) or (isinstance(val, Decimal) and val.is_finite()): return Fraction(val)
    if isinstance(val, float) and math.isfinite(val): return Fraction(str(val))
    if isinstance(val, str) and val.strip(): return Fraction(val.strip())
    raise ValueError(f"Unsupported rational value: {val!r}")


def _fstr(f: Fraction) -> str: return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def _clear_matrix(rows: Sequence[Sequence[Any]]) -> Tuple[List[List[int]], int]:
    if not rows: return [], 1
    nd = [[_to_nd(x) for x in r] for r in rows]; ld = math.lcm(*(d for r in nd for _, d in r)) if any(nd) else 1
    return [[n * (ld // d) for n, d in r] for r in nd], ld


def _to_nd(v: Any) -> Tuple[int, int]:
    if type(v) is int: return v, 1
    if isinstance(v, Fraction): return v.numerator, v.denominator
    if isinstance(v, str):
        if (s := v.strip()).isdigit(): return int(s), 1
        if "." in s and "/" not in s and "e" not in s.lower():
            a, b = s.split(".", 1)
            if b.isdigit() and (a.lstrip("-+").isdigit() or a == ""): return (-int((a[1:] or "0") + b) if a.startswith("-") else int((a or "0") + b)), 10 ** len(b)
    f = exact_frac(v); return f.numerator, f.denominator


def rref_rational(matrix: Sequence[Sequence[Any]]) -> Tuple[List[List[Fraction]], List[int]]:
    """Exact fraction-free Gauss-Jordan RREF over Q."""
    if not matrix: return [], []
    mat, _ = _clear_matrix(matrix); m, n, pivs, r = len(mat), len(mat[0]), [], 0
    for c in range(n):
        if r >= m: break
        if (piv := next((i for i in range(r, m) if mat[i][c] != 0), -1)) == -1: continue
        mat[r], mat[piv] = mat[piv], mat[r]; pv = mat[r][c]
        for i in range(m):
            if i != r and mat[i][c] != 0:
                fac, row_i, row_r = mat[i][c], mat[i], mat[r]
                for j in range(n): row_i[j] = row_i[j] * pv - fac * row_r[j]
                if (nz := [abs(x) for x in row_i if x != 0]) and (g := math.gcd(*nz)) > 1: mat[i] = [x // g for x in row_i]
        pivs.append(c); r += 1
    return [[Fraction(x, row[pivs[i]]) for x in row] if i < len(pivs) else [Fraction(0, 1)] * n for i, row in enumerate(mat)], pivs


def nullspace_rational(matrix: Sequence[Sequence[Any]]) -> List[List[Fraction]]:
    """Exact rational basis of ker(A) over Q."""
    if not matrix: return []
    rref, pivs = rref_rational(matrix); n, piv_set, basis = len(matrix[0]), set(pivs), []
    for fc in range(n):
        if fc in piv_set: continue
        vec = [Fraction(0, 1)] * n; vec[fc] = Fraction(1, 1)
        for ri, pc in enumerate(pivs): vec[pc] = -rref[ri][fc]
        basis.append(vec)
    return basis


def _pivot_bareiss(tab: List[List[int]], pr: int, pc: int, det: int) -> int:
    piv, row_p = tab[pr][pc], tab[pr]; ncols = len(row_p)
    for r, row_r in enumerate(tab):
        if r != pr:
            fac = row_r[pc]
            for j in range(ncols): row_r[j] = (row_r[j] * piv - fac * row_p[j]) // det
    return piv


def _simplex_phase(tab: List[List[int]], basis: List[int], obj_row: int, rhs: int, det: int) -> Tuple[str, int]:
    m = len(basis)
    while (enter := next((j for j in range(rhs) if tab[obj_row][j] < 0), -1)) != -1:
        leave, bn, bd = -1, 0, 1
        for i in range(m):
            if (aij := tab[i][enter]) > 0 and (leave == -1 or (bv := tab[i][rhs]) * bd < bn * aij or (bv * bd == bn * aij and basis[i] < basis[leave])):
                leave, bn, bd = i, tab[i][rhs], aij
        if leave == -1: return "unbounded", det
        det = _pivot_bareiss(tab, leave, enter, det); basis[leave] = enter
    return "optimal", det


def exact_rational_lp(c: Sequence[Any], a_ub: Sequence[Sequence[Any]] = (), b_ub: Sequence[Any] = (), a_eq: Sequence[Sequence[Any]] = (), b_eq: Sequence[Any] = ()) -> Dict[str, Any]:
    """Exact 2-phase Bareiss integer Simplex maximizing c^T x s.t. A_ub x <= b_ub, A_eq x == b_eq, x >= 0."""
    n, c_nd = len(c), [_to_nd(v) for v in c]
    rows_nd = [([(-nu, de) for nu, de in rf], (-bn, bd), ">=" if k == "<=" else "==") if bn < 0 else (rf, (bn, bd), k) for sa, sb, k in ((a_ub, b_ub, "<="), (a_eq, b_eq, "==")) for rf, (bn, bd) in (([_to_nd(v) for v in r], _to_nd(b)) for r, b in zip(sa, sb))]
    n_sl, n_su, n_ar = sum(1 for _, _, op in rows_nd if op == "<="), sum(1 for _, _, op in rows_nd if op == ">="), sum(1 for _, _, op in rows_nd if op in (">=", "=="))
    tot_v, m, dens = n + n_sl + n_su + n_ar, len(rows_nd), {d for r, b, _ in rows_nd for _, d in r + [b]} | {d for _, d in c_nd}
    ld, tab, basis, si, pi, ai = (math.lcm(*dens) if dens else 1), [[0] * (n + n_sl + n_su + n_ar + 1) for _ in range(len(rows_nd) + 2)], [0] * len(rows_nd), n, n + n_sl, n + n_sl + n_su
    for i, (rf, (bn, bd), op) in enumerate(rows_nd):
        for j, (nu, de) in enumerate(rf): tab[i][j] = nu * (ld // de) if nu else 0
        tab[i][tot_v] = bn * (ld // bd) if bn else 0
        if op == "<=": tab[i][si], basis[i], si = ld, si, si + 1
        elif op == ">=": tab[i][pi], tab[i][ai], basis[i], pi, ai = -ld, ld, ai, pi + 1, ai + 1
        else: tab[i][ai], basis[i], ai = ld, ai, ai + 1
    for j, (nu, de) in enumerate(c_nd): tab[m][j] = -(nu * (ld // de)) if nu else 0
    if n_ar > 0:
        a0 = n + n_sl + n_su; tab[m + 1][a0:tot_v] = [ld] * (tot_v - a0)
        for i in range(m):
            if basis[i] >= a0: tab[m + 1] = [tab[m + 1][j] - tab[i][j] for j in range(tot_v + 1)]
        st1, det = _simplex_phase(tab, basis, m + 1, tot_v, 1)
        if st1 != "optimal" or tab[m + 1][tot_v] != 0: return {"status": "infeasible", "objective": None, "x": []}
        for i in range(m):
            if basis[i] >= a0 and (pc := next((j for j in range(a0) if tab[i][j] != 0), -1)) != -1:
                if tab[i][pc] < 0: tab[i] = [-v for v in tab[i]]
                det = _pivot_bareiss(tab, i, pc, det); basis[i] = pc
        for r in range(m + 1): tab[r][a0:tot_v] = [0] * (tot_v - a0)
    else: det = 1
    st2, det = _simplex_phase(tab, basis, m, tot_v, det)
    if st2 != "optimal": return {"status": st2, "objective": None, "x": []}
    x_out = [Fraction(0, 1)] * n
    for i, bi in enumerate(basis):
        if 0 <= bi < n: x_out[bi] = Fraction(tab[i][tot_v], tab[i][bi])
    return {"status": "optimal", "objective": (obj := Fraction(tab[m][tot_v], det * ld)), "x": x_out, "objective_str": _fstr(obj)}


def verify_polytope_arbitrage(legs: Sequence[Mapping[str, Any]], *, exhaustive: bool = True, mutually_exclusive: bool = True, payoff_matrix: Optional[Sequence[Sequence[Any]]] = None, max_budget: Any = 1) -> Dict[str, Any]:
    """Exact rational multi-leg arbitrage & zero-leakage verifier (O(k) mutex or exact LP fallback)."""
    if not legs: raise ValueError("Require at least 1 market leg")
    if mutually_exclusive and payoff_matrix is None:
        a_nds, b_nds = [(_to_nd(lg["ask"]), _to_nd(lg.get("ask_fee", 0))) for lg in legs], [(_to_nd(lg["bid"]), _to_nd(lg.get("bid_fee", 0))) for lg in legs]
        dens = {d for pair in a_nds + b_nds for _, d in pair}; ld = next(iter(dens)) if len(dens) == 1 else math.lcm(*dens)
        sa_num = sum(an + fn for (an, _), (fn, _) in a_nds) if len(dens) == 1 else sum(an * (ld // ad) + fn * (ld // fd) for (an, ad), (fn, fd) in a_nds)
        sb_num = sum(bn - fn for (bn, _), (fn, _) in b_nds) if len(dens) == 1 else sum(bn * (ld // bd) - fn * (ld // fd) for (bn, bd), (fn, fd) in b_nds)
        sum_ask, sum_bid = Fraction(sa_num, ld), Fraction(sb_num, ld)
        short_e, long_e = sum_bid - 1, (1 - sum_ask) if exhaustive else None
        use_long = long_e is not None and long_e >= short_e
        side, edge, sk = ("EXHAUSTIVE_LONG_ALL_YES", long_e, "ask_size") if use_long else ("GUARANTEED_SHORT_MUTEX_YES", short_e, "bid_size")
        fe = (1.0 - sum(an / ad + fn / fd for (an, ad), (fn, fd) in a_nds)) if use_long else (sum(bn / bd - fn / fd for (bn, bd), (fn, fd) in b_nds) - 1.0)
        fn0, fd0 = 0, -1
        for lg in legs:
            if (nd := _to_nd(lg.get(sk, 0)))[1] and (fd0 < 0 or nd[0] * fd0 < fn0 * nd[1]): fn0, fd0 = nd
        fill = Fraction(fn0, fd0)
        return {"mode": "exact_mutex_polytope", "exhaustive_partition": bool(exhaustive), "long_blocked_reason": None if exhaustive else "NON_EXHAUSTIVE_LEAKAGE_RISK", "strategy": side, "sum_ask": _fstr(sum_ask), "sum_bid": _fstr(sum_bid), "best_edge": _fstr(edge), "best_edge_float": float(edge), "has_positive_arb": edge > 0, "fillable_sets": _fstr(fill), "max_guaranteed_profit": _fstr(edge * fill), "float_ulp_drift": abs(fe - float(edge))}
    asks, bids = [exact_frac(lg["ask"]) + exact_frac(lg.get("ask_fee", 0)) for lg in legs], [exact_frac(lg["bid"]) - exact_frac(lg.get("bid_fee", 0)) for lg in legs]
    ask_sz, bid_sz = [exact_frac(lg.get("ask_size", 0)) for lg in legs], [exact_frac(lg.get("bid_size", 0)) for lg in legs]
    if not (mat := [[exact_frac(v) for v in row] for row in (payoff_matrix or [])]): raise ValueError("payoff_matrix required when mutually_exclusive=False")
    k, nv = len(legs), 2 * len(legs) + 2
    a_ub = [[-(row[i] - asks[i]) for i in range(k)] + [row[i] - bids[i] for i in range(k)] + [1, -1] for row in mat] + [[1] * (2 * k) + [0, 0]]
    b_ub: List[Any] = [0] * len(mat) + [exact_frac(max_budget)]
    for i in range(k):
        for col, key, sz in ((i, "ask_size", ask_sz[i]), (k + i, "bid_size", bid_sz[i])):
            if sz > 0 or key in legs[i]: a_ub.append([int(c == col) for c in range(nv)]); b_ub.append(sz)
    lp = exact_rational_lp([0] * (2 * k) + [1, -1], a_ub, b_ub)
    obj = lp["objective"] if lp["status"] == "optimal" else Fraction(0, 1)
    return {"mode": "exact_rational_lp_polytope", "lp_status": lp["status"], "strategy": "GENERAL_COMBINATORIAL_ARB" if obj > 0 else "NO_ARB", "best_edge": _fstr(obj), "best_edge_float": float(obj), "has_positive_arb": obj > 0, "weights_pos": [_fstr(v) for v in lp["x"][:k]], "weights_neg": [_fstr(v) for v in lp["x"][k:2 * k]]}


def audit_ledger_conservation(spec: Mapping[str, Any]) -> Dict[str, Any]:
    """Exact cleared-denominator algebraic conservation + nullspace synthesis over ledger transitions."""
    accounts = [str(a) for a in spec["accounts"]]
    n, acc_idx, raw_w, txs = len(accounts), {a: i for i, a in enumerate(accounts)}, spec.get("invariant_weights"), spec["transitions"]
    if raw_w is not None and all(type(w) is int for w in raw_w) and all(type(cf) is int for tx in txs for pm in tx["deltas"].values() for cf in pm.values()):
        wv, viols, gissues = list(raw_w), [], []
        for tx in txs:
            tn, by_p, guarded = str(tx["name"]), {}, {str(g) for g in tx.get("nonneg_guards", ())}
            for acc, pmap in tx["deltas"].items():
                ai = acc_idx[str(acc)]
                for pn, cf in pmap.items(): by_p.setdefault(pn, [0] * n)[ai] += cf
                if any(cf < 0 for cf in pmap.values()) and str(acc) not in guarded: gissues.append({"transition": tn, "account": str(acc), "issue": "MISSING_NONNEG_GUARD"})
            for pn, vec in by_p.items():
                if (dot := sum(wv[i] * vec[i] for i in range(n))) != 0: viols.append({"transition": tn, "param": pn, "weighted_leak": str(dot), "delta": [str(x) for x in vec]})
        return {"conserved": not viols and not gissues, "accounts": accounts, "weights": [str(w) for w in wv], "synthesized_invariants": [], "transitions_checked": len(txs), "violations": viols, "guard_issues": gissues}
    tx_rows, tx_entries = [], []
    for tx in txs:
        by_p_f: Dict[str, List[Fraction]] = {}
        for acc, pmap in tx["deltas"].items():
            ai = acc_idx[str(acc)]
            for pname, coef in pmap.items(): vec = by_p_f.setdefault(str(pname), [Fraction(0, 1)] * n); vec[ai] += exact_frac(coef)
        for pname, vec in by_p_f.items(): tx_rows.append(vec); tx_entries.append((str(tx["name"]), pname, vec))
    basis = nullspace_rational(tx_rows) if (raw_w is None and tx_rows) else []
    if raw_w is None:
        if not basis: return {"conserved": False, "synthesized_invariants": [], "violations": [{"reason": "EMPTY_NULLSPACE"}], "guard_issues": []}
        weights = list(basis[0])
    else: weights = [exact_frac(w) for w in raw_w]
    w_int, _ = _clear_matrix([weights] + [v for _, _, v in tx_entries]); wv_i = w_int[0]
    violations = [{"transition": tn, "param": pn, "weighted_leak": _fstr(sum(weights[i] * vec[i] for i in range(n))), "delta": [_fstr(x) for x in vec]} for idx, (tn, pn, vec) in enumerate(tx_entries) if sum(wv_i[i] * w_int[1 + idx][i] for i in range(n)) != 0]
    guard_issues = [{"transition": str(tx["name"]), "account": str(acc), "issue": "MISSING_NONNEG_GUARD"} for tx in txs for acc, pmap in tx["deltas"].items() if any(exact_frac(v) < 0 for v in pmap.values()) and str(acc) not in {str(g) for g in tx.get("nonneg_guards", ())}]
    return {"conserved": not violations and not guard_issues, "accounts": accounts, "weights": [_fstr(w) for w in weights], "synthesized_invariants": [[_fstr(x) for x in b] for b in basis], "transitions_checked": len(txs), "violations": violations, "guard_issues": guard_issues}


def emit_lean4_conservation_proof(spec: Mapping[str, Any], *, include_illegal_mutant: bool = True) -> Dict[str, str]:
    """Emit self-contained Lean 4.36.0 theorem module (0 sorryAx) + illegal-mint compile-rejection mutant."""
    accounts = [str(a) for a in spec["accounts"]]
    wv = _clear_matrix([[exact_frac(w) for w in (spec.get("invariant_weights") or [1] * len(accounts))]])[0][0]
    hdr = ["structure LedgerState (total : Int) where"] + [ln for a in accounts for ln in (f"  {a} : Int", f"  nonneg_{a} : 0 <= {a}")]
    hdr.append("  inv : " + " + ".join(f"({w}) * {a}" for w, a in zip(wv, accounts)) + " = total")

    def _term(pn: str, cf: Any) -> str:
        if (ci := exact_frac(cf)).denominator != 1: raise ValueError(f"Lean Int proof requires integer coeff, got {ci}")
        return f"({ci.numerator})" if pn == "_const" else f"({ci.numerator}) * {pn}"
    def _emit_tx(tx: Mapping[str, Any], corrupt: bool = False) -> List[str]:
        tn, params, guards = str(tx["name"]), [str(p) for p in tx.get("params", ("amt",))], [str(g) for g in tx.get("nonneg_guards", ())]
        p_sig, g_sig = " ".join(f"({p} : Int) (hp_{p} : 0 <= {p})" for p in params), " ".join(f"(hg_{g} : 0 <= s.{g}" + "".join(f" + {_term(pn, cf)}" for pn, cf in tx["deltas"].get(g, {}).items()) + ")" for g in guards)
        body = [ln for ia, a in enumerate(accounts) for ln in (f"    {a} := " + " + ".join([f"s.{a}"] + [_term(pn, cf) for pn, cf in tx["deltas"].get(a, {}).items()] + (["1"] if (corrupt and ia == 0) else [])) + ",", f"    nonneg_{a} := by have h := s.nonneg_{a}; omega,")]
        out = [f"def tx_{tn} {{total : Int}} (s : LedgerState total) {p_sig} {g_sig} : LedgerState total :=", "  {", *body, "    inv := by have hi := s.inv; omega", "  }"]
        if not corrupt:
            call = f"tx_{tn} s " + " ".join(f"{p} hp_{p}" for p in params) + " " + " ".join(f"hg_{g}" for g in guards)
            out += [f"theorem conserve_{tn} {{total : Int}} (s : LedgerState total) {p_sig} {g_sig} : " + " + ".join(f"({w}) * ({call}).{a}" for w, a in zip(wv, accounts)) + f" = total := ({call}).inv", f"#print axioms conserve_{tn}"]
        return out
    res = {"valid_lean": "\n".join([*hdr, *(ln for tx in spec["transitions"] for ln in _emit_tx(tx, False))]) + "\n"}
    if include_illegal_mutant and spec["transitions"]: res["illegal_mutant_lean"] = "\n".join([*hdr, *_emit_tx(spec["transitions"][0], True)]) + "\n"
    return res


def _eval_ir(nd: Any, env: Mapping[str, int]) -> int:
    op = nd[0]
    if op == "const": return int(nd[1])
    if op == "var": return int(env[nd[1]])
    if op == "table": return int(nd[2][_eval_ir(nd[1], env)])
    if op == "cmp": return int(_CMP_OPS[nd[1]](_eval_ir(nd[2], env), _eval_ir(nd[3], env)))
    if op == "not": return int(not _eval_ir(nd[1], env))
    if op == "ite": return _eval_ir(nd[2], env) if _eval_ir(nd[1], env) else _eval_ir(nd[3], env)
    if op == "add":
        acc = 0
        for t in nd[1]: acc += _eval_ir(t, env)
        return acc
    if op == "clamp": return max(int(nd[2]), min(int(nd[3]), _eval_ir(nd[1], env)))
    if op == "scale_round": return (_eval_ir(nd[1], env) * _eval_ir(nd[2], env) + int(nd[3])) // int(nd[4])
    return _BIN_OPS[op](_eval_ir(nd[1], env), _eval_ir(nd[2], env))


def _ir_info(node: Any, vars_out: Set[str], cuts: Optional[Dict[str, Set[int]]] = None, counts: Optional[Dict[str, int]] = None) -> None:
    op = node[0]
    if op == "var":
        vars_out.add(node[1])
        if counts is not None: counts[node[1]] = counts.get(node[1], 0) + 1
    elif op == "cmp":
        if cuts is not None:
            for vs, cs, fl in ((node[2], node[3], False), (node[3], node[2], True)):
                if vs[0] == "var" and cs[0] == "const":
                    c, cop, s = int(cs[1]), node[1], cuts.setdefault(vs[1], set())
                    s.update((c - 1, c) if (cop in ("<", ">=") and not fl) or (cop in (">", "<=") and fl) else ((c, c + 1) if (cop in ("<=", ">") and not fl) or (cop in (">=", "<") and fl) else (c - 1, c, c + 1)))
        _ir_info(node[2], vars_out, cuts, counts); _ir_info(node[3], vars_out, cuts, counts)
    elif op in ("table", "not", "clamp"): _ir_info(node[1], vars_out, cuts, counts)
    elif op in ("ite", "add"):
        for ch in (node[1:] if op == "ite" else node[1]): _ir_info(ch, vars_out, cuts, counts)
    elif op != "const": _ir_info(node[1], vars_out, cuts, counts); _ir_info(node[2], vars_out, cuts, counts)


def _domain_points(vnames: Sequence[str], domains: Mapping[str, Mapping[str, Any]], cuts: Mapping[str, Set[int]]) -> List[List[int]]:
    return [list(domains[vn]["values"]) if domains[vn]["kind"] == "enum" else sorted({int(domains[vn].get("lo", 0)), int(domains[vn].get("hi", 10**9))} | {c for c in cuts.get(vn, set()) if int(domains[vn].get("lo", 0)) <= c <= int(domains[vn].get("hi", 10**9))}) for vn in vnames]


def _flat_terms(node: Any, op: str = "add") -> List[Any]:
    out: List[Any] = []
    for t in (node[1] if op == "add" else node[1:]):
        out.extend(_flat_terms(t, op)) if t[0] == op else out.append(t)
    return out


def _sum_ir(ts: Sequence[Any]) -> Any: return ts[0] if len(ts) == 1 else (("add", tuple(ts)) if ts else ("const", 0))


def _split_add_blocks(terms_a: Sequence[Any], terms_b: Sequence[Any]) -> List[Tuple[Set[str], List[Any], List[Any]]]:
    parent: Dict[str, str] = {}
    def _find(x: str) -> str:
        while parent.setdefault(x, x) != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    tagged, groups = [], {}
    for side, lst in ((0, _flat_terms(("add", terms_a))), (1, _flat_terms(("add", terms_b)))):
        for t in lst:
            _ir_info(t, vs := set()); vl = sorted(vs)
            for v in vl:
                ra, rb = _find(vl[0]), _find(v)
                if ra != rb: parent[rb] = ra
            tagged.append((side, vs, t))
    for side, vs, t in tagged:
        grp = groups.setdefault(_find(next(iter(vs))) if vs else "__const__", (set(), [], [])); grp[0].update(vs); grp[1 + side].append(t)
    return list(groups.values())


def _pe(nd: Any, v: str, val: int) -> Any:
    op = nd[0]
    if op == "var": return ("const", val) if nd[1] == v else nd
    if op == "const": return nd
    if op in ("table", "not", "clamp"):
        if (a := _pe(nd[1], v, val)) is nd[1]: return nd
        return ("const", nd[2][a[1]] if op == "table" else (int(not a[1]) if op == "not" else max(nd[2], min(nd[3], a[1])))) if a[0] == "const" else (op, a, *nd[2:])
    if op == "cmp":
        a, b = _pe(nd[2], v, val), _pe(nd[3], v, val)
        if a is nd[2] and b is nd[3]: return nd
        return ("const", int(_CMP_OPS[nd[1]](a[1], b[1]))) if a[0] == "const" == b[0] else ("cmp", nd[1], a, b)
    if op == "ite":
        if (c := _pe(nd[1], v, val))[0] == "const": return _pe(nd[2] if c[1] else nd[3], v, val)
        a, b = _pe(nd[2], v, val), _pe(nd[3], v, val)
        return nd if (c is nd[1] and a is nd[2] and b is nd[3]) else ("ite", c, a, b)
    if op == "add":
        csum, ts = 0, []
        for t in nd[1]:
            if (s := _pe(t, v, val))[0] == "const": csum += s[1]
            else: ts.append(s)
        if csum: ts.append(("const", csum))
        return ("const", 0) if not ts else (ts[0] if len(ts) == 1 else ("add", tuple(ts)))
    a, b = _pe(nd[1], v, val), _pe(nd[2], v, val)
    if a[0] == "const" == b[0]: return ("const", (a[1] * b[1] + nd[3]) // nd[4] if op == "scale_round" else _BIN_OPS[op](a[1], b[1]))
    if op == "mul":
        if a == ("const", 0) or b == ("const", 0): return ("const", 0)
        if a == ("const", 1) or b == ("const", 1): return b if a == ("const", 1) else a
    if op in ("and", "or") and (a[0] == "const" or b[0] == "const"):
        cv, oth = (a[1], b) if a[0] == "const" else (b[1], a)
        if bool(cv) == (op == "or"): return ("const", int(bool(cv)))
        return oth if oth[0] in ("cmp", "and", "or", "not") else ("cmp", "!=", oth, ("const", 0))
    if a is nd[1] and b is nd[2]: return nd
    return (op, a, b, *nd[3:])


def _norm_minmax(nd: Any) -> Any:
    op = nd[0]
    if op == "ite" and nd[1][0] == "cmp":
        cop, ca, cb = nd[1][1], nd[1][2], nd[1][3]
        if (cop in ("<", "<=") and nd[2] == ca and nd[3] == cb) or (cop in (">", ">=") and nd[2] == cb and nd[3] == ca): return ("min", ca, cb)
        if (cop in (">", ">=") and nd[2] == ca and nd[3] == cb) or (cop in ("<", "<=") and nd[2] == cb and nd[3] == ca): return ("max", ca, cb)
        if cop == "<" and cb[0] == "const" and nd[2] == cb and nd[3][0] == "ite" and nd[3][1][:3] == ("cmp", ">", ca) and nd[3][1][3][0] == "const" and nd[3][2] == nd[3][1][3] and nd[3][3] == ca: return ("clamp", ca, cb[1], nd[3][2][1])
    if op == "mul" and nd[1][0] in ("cmp", "and", "or", "not"): return ("ite", nd[1], nd[2], ("const", 0))
    return nd


def _cancel_eq(fa: List[Any], fb: List[Any]) -> Tuple[List[Any], List[Any]]:
    rem = list(fb)
    return [t for t in fa if (t not in rem) or (rem.remove(t) and False)], rem


def _prove_node_eq(na: Any, nb: Any, domains: Mapping[str, Mapping[str, Any]], split_add: bool = True, memo: Optional[Set[Tuple[Any, Any]]] = None, offset: int = 0) -> Tuple[bool, Optional[Dict[str, int]], int]:
    if na[0] in ("ite", "mul"): na = _norm_minmax(na)
    if nb[0] in ("ite", "mul"): nb = _norm_minmax(nb)
    if offset == 0 and na == nb: return True, None, 1
    m0, key = (memo if offset == 0 else None), (na, nb)
    def _done(cells: int) -> Tuple[bool, Optional[Dict[str, int]], int]:
        if m0 is not None: m0.add(key)
        return True, None, cells
    if m0 is not None and key in m0: return True, None, 1
    if offset == 0 and na[0] == nb[0]:
        op = na[0]
        if op in ("and", "or") and len(fa := _flat_terms(na, op)) + len(fb := _flat_terms(nb, op)) > 2:
            nfa, rem_f = _cancel_eq(fa, fb)
            if len(nfa) < len(fa):
                u = ("const", 1 if op == "and" else 0)
                ea, eb = (functools.reduce(lambda x, y: (op, x, y), nfa) if nfa else u), (functools.reduce(lambda x, y: (op, x, y), rem_f) if rem_f else u)
                if (ok_b := _prove_node_eq(ea, eb, domains, True, m0))[0]: return _done(ok_b[2])
        idxs = (1,) if op == "not" or (op == "clamp" and na[2:] == nb[2:]) else ((1, 2) if op in ("min", "max", "sub", "mul", "and", "or") or (op == "scale_round" and na[3:] == nb[3:]) else ((1, 2, 3) if op == "ite" else ((2, 3) if op == "cmp" and na[1] == nb[1] else ())))
        if idxs:
            tot_c, all_ok = 0, True
            for ci in idxs:
                ok_i, _, ni = _prove_node_eq(na[ci], nb[ci], domains, True, m0); tot_c += ni
                if not ok_i: all_ok = False; break
            if all_ok: return _done(tot_c)
    if split_add and na[0] == "add" and nb[0] == "add":
        fa, fb = [_norm_minmax(t) for t in _flat_terms(na)], [_norm_minmax(t) for t in _flat_terms(nb)]
        before_n = len(fa); fa, fb = _cancel_eq(fa, fb)
        if offset == 0 and len(fa) > 1 and len(fb) > 1:
            ga: Dict[FrozenSet[str], List[Any]] = {}; gb: Dict[FrozenSet[str], List[Any]] = {}
            for dst, lst in ((ga, fa), (gb, fb)):
                for t in lst: _ir_info(t, s := set()); dst.setdefault(frozenset(s), []).append(t)
            all_u, drop_a, drop_b = set().union(*ga, *gb), set(), set()
            for sg in ga:
                if sg and sg in gb and len(sg) < len(all_u) and _prove_node_eq(_sum_ir(ga[sg]), _sum_ir(gb[sg]), domains, False, m0, 0)[0]:
                    drop_a.update(id(t) for t in ga[sg]); drop_b.update(id(t) for t in gb[sg])
            if drop_a: fa, fb = [t for t in fa if id(t) not in drop_a], [t for t in fb if id(t) not in drop_b]
        if len(fa) < before_n:
            if not fa and not fb: return _done(1) if offset == 0 else (False, {}, 1)
            ok_c, cx_c, n_c = _prove_node_eq(_sum_ir(fa), _sum_ir(fb), domains, True, m0, offset)
            return _done(n_c) if ok_c else (False, cx_c, n_c)
        all_b = _split_add_blocks(fa, fb)
        if len(blocks := [b for b in all_b if b[0]]) > 1:
            anchor = {vn: (dm["values"][0] if dm["kind"] == "enum" else int(dm.get("lo", 0))) for vn, dm in domains.items()}
            total_cells, cand_cx, base_diff = 0, None, sum(_eval_ir(t, anchor) for b in all_b if not b[0] for t in b[1]) - sum(_eval_ir(t, anchor) for b in all_b if not b[0] for t in b[2])
            for _, ta, tb in blocks:
                ea, eb = _sum_ir(ta), _sum_ir(tb); ba, bb = _eval_ir(ea, anchor), _eval_ir(eb, anchor); base_diff += ba - bb
                ok_b, cx_b, n_b = _prove_node_eq(ea, eb, domains, False, memo if ba == bb else None, ba - bb); total_cells += n_b
                if not ok_b: cand_cx = {**anchor, **(cx_b or {})}; break
            if cand_cx is None: return _done(total_cells) if base_diff == offset else (False, anchor, total_cells)
            if _eval_ir(na, cand_cx) - _eval_ir(nb, cand_cx) != offset: return False, cand_cx, total_cells
    vs_all: Set[str] = set(); cuts_all: Dict[str, Set[int]] = {}; vcnt: Dict[str, int] = {}
    _ir_info(na, vs_all, cuts_all, vcnt); _ir_info(nb, vs_all, cuts_all, vcnt)
    vlist, pts_all = sorted(vs_all), _domain_points(sorted(vs_all), domains, cuts_all); enums = [vn for vn in vlist if domains[vn]["kind"] == "enum"]
    if len(vlist) >= 2 and enums and math.prod(len(p) for p in pts_all) > 80:
        pv, tot = max(enums, key=lambda vn: (vcnt.get(vn, 0), -len(domains[vn]["values"]))), 0
        for val in domains[pv]["values"]:
            ok_s, cx_s, n_s = _prove_node_eq(_pe(na, pv, val), _pe(nb, pv, val), domains, True, m0, offset); tot += n_s
            if not ok_s: return False, dict(cx_s or {}) | {pv: val}, tot
        return _done(tot)
    cells = 0
    for cells, tup in enumerate(itertools.product(*pts_all), 1):
        env = dict(zip(vlist, tup))
        if _eval_ir(na, env) - _eval_ir(nb, env) != offset: return False, env, cells
    return _done(cells)


def prove_rule_equivalence(prog_a: Mapping[str, Any], prog_b: Mapping[str, Any]) -> Dict[str, Any]:
    """Compositional cone-of-influence symbolic rule equivalence prover with concrete witness synthesis."""
    domains, total_cells, memo = prog_a["domains"], 0, set()
    for sa, sb in zip(prog_a["stages"], prog_b["stages"]):
        for out_k in sa["outputs"]:
            ok, cx, cells = _prove_node_eq(na := sa["outputs"][out_k], nb := sb["outputs"][out_k], domains, True, memo); total_cells += cells
            if not ok:
                witness = {vn: (dm["values"][0] if dm["kind"] == "enum" else int(dm.get("lo", 0))) for vn, dm in domains.items()} | (cx or {})
                return {"equivalent": False, "mismatch_stage": str(sa["name"]), "mismatch_output": out_k, "counterexample": witness, "val_a": _eval_ir(na, witness), "val_b": _eval_ir(nb, witness), "symbolic_cells_verified": total_cells}
    return {"equivalent": True, "stages_verified": len(prog_a["stages"]), "symbolic_cells_verified": total_cells, "counterexample": None}


def emit_smtlib2_equivalence(prog: Mapping[str, Any]) -> str:
    """Emit SMT-LIB2 declarations and domain constraints for Z3 cross-verification."""
    decls = [ln for vn, dm in prog["domains"].items() for lo, hi in ((min(dm["values"]), max(dm["values"])) if dm["kind"] == "enum" else (int(dm.get("lo", 0)), int(dm.get("hi", 10**9))),) for ln in (f"(declare-const {vn} Int)", f"(assert (and (>= {vn} {lo}) (<= {vn} {hi})))")]
    return "\n".join(["(set-logic QF_NIA)", *decls, "(check-sat)"]) + "\n"


class Atom5FormalSymbolicCore:
    """Unified L1 Symbolic Proof & Exact Conservation Atom."""
    ATOM_ID = ATOM_ID

    def execute(self, payload: Mapping[str, Any]) -> Dict[str, Any]:
        op, p = str(payload.get("op", "")).strip().lower(), payload
        if op == "info": return {"atom_id": self.ATOM_ID, "ops": ["verify_polytope_arb", "exact_lp", "audit_conservation", "emit_lean4", "prove_rule_equiv", "emit_smtlib2", "info"]}
        if op == "verify_polytope_arb": return verify_polytope_arbitrage(p["legs"], exhaustive=bool(p.get("exhaustive", True)), mutually_exclusive=bool(p.get("mutually_exclusive", True)), payoff_matrix=p.get("payoff_matrix"), max_budget=p.get("max_budget", 1))
        if op == "exact_lp": return exact_rational_lp(p["c"], p.get("a_ub", ()), p.get("b_ub", ()), p.get("a_eq", ()), p.get("b_eq", ()))
        if op == "audit_conservation": return audit_ledger_conservation(p["spec"])
        if op == "emit_lean4": return emit_lean4_conservation_proof(p["spec"], include_illegal_mutant=bool(p.get("include_illegal_mutant", True)))
        if op == "prove_rule_equiv": return prove_rule_equivalence(p["prog_a"], p["prog_b"])
        if op == "emit_smtlib2": return {"smtlib2": emit_smtlib2_equivalence(p["prog"])}
        raise ValueError(f"Unsupported op: {op!r}")


_ATOM = Atom5FormalSymbolicCore(); execute = _ATOM.execute

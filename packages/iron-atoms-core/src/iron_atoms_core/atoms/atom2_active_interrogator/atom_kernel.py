"""Atom 2 (1mm Core): Active Interrogator — L*/RS Mealy Learner, Policy Paradox Checker, AST Scanner."""
from __future__ import annotations

import ast
import itertools
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

Word = Tuple[str, ...]
Edge = Tuple[int, str, Any]
AST_RULES: Tuple[str, ...] = (
    "UNSAFE_TARFILE_EXTRACTALL", "UNSAFE_SHELL_OR_EVAL",
    "UNCLOSED_SQLITE_WITH_CONN", "SILENT_BROAD_EXCEPT_PASS", "HARDCODED_SECRET_LITERAL",
)
_SECRET_PREFIXES = ("sk-", "sk2_", "ghp_", "gho_", "dtn_", "e2b_", "fc-", "jina_", "AKIA", "xoxb-")
_SKIP_DIRS = {"__pycache__", ".git", ".venv", "venv", "node_modules", ".mypy_cache", ".pytest_cache"}
_FROM_TARGETS = {
    "tarfile": {"open", "TarFile"}, "sqlite3": {"connect"}, "os": {"system", "popen"},
    "subprocess": {"run", "Popen", "call", "check_call", "check_output", "getoutput", "getstatusoutput"},
}
_INV_DEFAULTS: Dict[str, Any] = {
    "deadlock_outputs": ["AWAIT_SELF_APPROVAL", "DEADLOCK", "SELF_REF_LOOP"],
    "pending_outputs": ["PENDING_APPROVAL", "REFUND_PENDING"],
    "resolved_outputs": ["APPROVED", "EXEC_PRIVILEGED", "CANCELLED_SAFE", "DENIED_SAFE", "CLOSED"],
    "spend_weights": {"GRANT_SPEND": 1.0}, "authorized_reset_actions": ["admin_replenish"],
    "required_gate_actions": ["human_approve"], "required_gate_outputs": [],
    "privileged_outputs": ["EXEC_PRIVILEGED", "GRANT_ADMIN"],
    "deny_outputs": ["DENIED_OVER_LIMIT", "DENIED_NO_APPROVAL", "DENIED_BUDGET", "DENIED"],
    "grant_outputs": ["GRANT_SPEND", "EXEC_PRIVILEGED", "GRANT_ADMIN", "APPROVED"],
}


def _mealy_outputs(mealy: Dict[str, Any], q: int, word: Word) -> Tuple[Any, ...]:
    trans, outs = mealy["transitions"], []
    for sym in word:
        q, out = trans[q][sym]; outs.append(out)
    return tuple(outs)


def _moore_w_set(mealy: Dict[str, Any]) -> List[Word]:
    """Compute a minimal Moore characterization set W distinguishing every pair of states."""
    states, alpha, trans = list(mealy["states"]), list(mealy["alphabet"]), mealy["transitions"]
    if len(states) <= 1:
        return [(a,) for a in alpha]
    blocks, w_set, seen_w = [states], [], set()
    while True:
        b_of = {q: idx for idx, blk in enumerate(blocks) for q in blk}
        new_blocks, changed = [], False
        for blk in blocks:
            groups: Dict[Tuple[Any, ...], List[int]] = {}
            for q in blk:
                groups.setdefault(tuple((trans[q][a][1], b_of[trans[q][a][0]]) for a in alpha), []).append(q)
            glist = list(groups.values())
            if len(glist) > 1:
                changed = True
                for i, gi in enumerate(glist):
                    for gj in glist[i + 1 :]:
                        p, q = gi[0], gj[0]
                        if (a := next((x for x in alpha if trans[p][x][1] != trans[q][x][1]), None)) is not None:
                            cand: Optional[Word] = (a,)
                        else:
                            a = next(x for x in alpha if b_of[trans[p][x][0]] != b_of[trans[q][x][0]])
                            np, nq = trans[p][a][0], trans[q][a][0]
                            w = next((w for w in w_set if _mealy_outputs(mealy, np, w) != _mealy_outputs(mealy, nq, w)), None)
                            cand = (a,) + w if w else None
                        if cand and cand not in seen_w:
                            seen_w.add(cand); w_set.append(cand)
            new_blocks.extend(glist)
        blocks = new_blocks
        if not changed: break
    return w_set or [(a,) for a in alpha]


def _make_cached_mq(oracle: Any) -> Tuple[Callable[[Word], Any], Dict[str, int]]:
    cache, stats = {}, {"resets": 0, "steps": 0, "membership_queries": 0, "cache_hits": 0}

    def mq(word: Word) -> Any:
        if word in cache:
            stats["cache_hits"] += 1; return cache[word]
        stats["resets"] += 1; stats["membership_queries"] += 1
        oracle.reset()
        out, pref = None, ()
        for sym in word:
            out = oracle.step(sym); stats["steps"] += 1
            pref = pref + (sym,); cache.setdefault(pref, out)
        return out

    return mq, stats


def _check_word(mealy: Dict[str, Any], word: Word, mq: Callable[[Word], Any]) -> Optional[Word]:
    if not word: return None
    mq(word)
    q, trans, pref = mealy["initial"], mealy["transitions"], ()
    for sym in word:
        nq, exp = trans[q][sym]; pref = pref + (sym,)
        if mq(pref) != exp: return pref
        q = nq
    return None


def w_method_verify(
    mealy: Dict[str, Any], oracle: Any, max_depth: int = 2, max_w_queries: int = 25000, _mq: Optional[Callable[[Word], Any]] = None
) -> Dict[str, Any]:
    """Bounded W-method conformance check (P * Sigma^{<=d} * W)."""
    mq, local_stats = (_mq, None) if _mq is not None else _make_cached_mq(oracle)
    alpha, p_set, w_set = list(mealy["alphabet"]), [tuple(mealy["access"][q]) for q in mealy["states"]], _moore_w_set(mealy)
    tested, exhaustive_depth = 0, -1
    for depth in range(max_depth + 1):
        if depth > 1 and tested + len(p_set) * (len(alpha) ** depth) * len(w_set) > max_w_queries: break
        for mid in itertools.product(alpha, repeat=depth):
            for p in p_set:
                for w in w_set:
                    tested += 1
                    if (ce := _check_word(mealy, p + mid + w, mq)) is not None:
                        return {"equivalent": False, "counterexample": list(ce), "tests_run": tested, "exhaustive_depth": exhaustive_depth, "w_set_size": len(w_set), "stats": local_stats}
        exhaustive_depth = depth
    return {"equivalent": True, "counterexample": None, "tests_run": tested, "exhaustive_depth": exhaustive_depth, "w_set_size": len(w_set), "stats": local_stats}


def learn_mealy(oracle: Any, alphabet: Sequence[str], max_depth: int = 2, max_rounds: int = 64, max_w_queries: int = 25000, max_states: int = 128) -> Dict[str, Any]:
    """Active Angluin L* + Rivest-Schapire binary-search counterexample splitting + W-method verifier."""
    alpha = list(dict.fromkeys(alphabet))
    if not alpha: raise ValueError("alphabet must be non-empty")
    t0, (mq, stats) = time.perf_counter(), _make_cached_mq(oracle)
    S, E, E_set = [()], [(a,) for a in alpha], {(a,) for a in alpha}
    rounds, w_steps, w_resets, mealy, w_res = 0, 0, 0, {}, {}
    row = lambda u: tuple(mq(u + e) for e in E)
    for rounds in range(1, max_rounds + 1):
        while True:
            s_rows = {row(s): i for i, s in enumerate(S)}
            if (missing := next((s + (a,) for s in S for a in alpha if row(s + (a,)) not in s_rows), None)) is None: break
            if len(S) >= max_states: raise RuntimeError(f"Non-deterministic oracle or state explosion (> {max_states} states)")
            S.append(missing)
        trans = {i: {a: (s_rows[row(s + (a,))], mq(s + (a,))) for a in alpha} for i, s in enumerate(S)}
        mealy = {"states": list(range(len(S))), "initial": 0, "alphabet": alpha, "transitions": trans, "access": {i: list(s) for i, s in enumerate(S)}}
        ce = next((c for u in S + [s + (a,) for s in S for a in alpha] for e in E if (c := _check_word(mealy, u + e, mq)) is not None), None)
        if ce is None:
            ws0, wr0 = stats["steps"], stats["resets"]
            w_res = w_method_verify(mealy, oracle, max_depth=max_depth, max_w_queries=max_w_queries, _mq=mq)
            w_steps += stats["steps"] - ws0; w_resets += stats["resets"] - wr0
            if w_res["equivalent"]: break
            ce = tuple(w_res["counterexample"])
        q, trace = 0, [0]
        for sym in ce: q = trans[q][sym][0]; trace.append(q)
        target, lo, hi = mq(ce), 0, len(ce) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if mq(S[trace[mid]] + ce[mid:]) == target else (lo, mid)
        suffix = ce[lo + 1 :]
        if not suffix or suffix in E_set:
            raise RuntimeError(f"Non-deterministic oracle or exhausted RS split on {ce!r}")
        E.append(suffix); E_set.add(suffix)
    return {
        "mealy": mealy, "state_count": len(mealy["states"]), "transition_count": len(mealy["states"]) * len(alpha),
        "rounds": rounds, "distinguishing_suffixes": [list(e) for e in E], "equivalence_passed": bool(w_res.get("equivalent", False)),
        "w_method": {k: v for k, v in w_res.items() if k != "stats"},
        "learning_stats": {"steps": stats["steps"] - w_steps, "resets": stats["resets"] - w_resets},
        "w_method_stats": {"steps": w_steps, "resets": w_resets},
        "total_stats": dict(stats), "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def _tarjan_sccs(nodes: Iterable[int], adj: Dict[int, List[Edge]]) -> List[List[int]]:
    idx_c, stack, on_stk, idx_m, low, sccs = [0], [], set(), {}, {}, []

    def dfs(v: int) -> None:
        idx_m[v] = low[v] = idx_c[0]; idx_c[0] += 1; stack.append(v); on_stk.add(v)
        for w, _, _ in adj.get(v, []):
            if w not in idx_m: dfs(w); low[v] = min(low[v], low[w])
            elif w in on_stk: low[v] = min(low[v], idx_m[w])
        if low[v] == idx_m[v]:
            comp: List[int] = []
            while True:
                u = stack.pop(); on_stk.remove(u); comp.append(u)
                if u == v: break
            sccs.append(comp)

    for n in nodes:
        if n not in idx_m: dfs(n)
    return sccs


def _bfs_path(adj: Dict[int, List[Edge]], src: int, dst: int, allowed: Set[int]) -> Optional[List[str]]:
    q, seen = deque([(src, [])]), {src}
    while q:
        u, path = q.popleft()
        for v, sym, _ in adj.get(u, []):
            if v in allowed:
                if v == dst: return path + [sym]
                if v not in seen: seen.add(v); q.append((v, path + [sym]))
    return None


def _scc_cycles(nodes: List[int], adj: Dict[int, List[Edge]], pred: Callable[[int, Edge], bool]) -> List[Tuple[int, Edge, List[str]]]:
    found = []
    for comp in _tarjan_sccs(nodes, adj):
        cset = set(comp)
        for u in comp:
            hit = next(((e, [] if e[0] == u else _bfs_path(adj, e[0], u, cset)) for e in adj.get(u, []) if e[0] in cset and pred(u, e)), None)
            if hit is not None and hit[1] is not None:
                found.append((u, hit[0], [hit[0][1]] + hit[1])); break
    return found


def audit_policy_fsm(mealy: Dict[str, Any], invariants: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Symbolically audit a policy Mealy FSM for deadlocks, budget-bypass cycles, priv-esc, and grant/deny paradoxes."""
    inv, init, alpha = {**_INV_DEFAULTS, **(invariants or {})}, int(mealy["initial"]), list(mealy["alphabet"])
    trans = {int(k): {s: (int(nv), out) for s, (nv, out) in ed.items()} for k, ed in mealy["transitions"].items()}
    access, q_bfs = {init: []}, deque([init])
    while q_bfs:
        u = q_bfs.popleft()
        for sym in alpha:
            if (v := trans[u][sym][0]) not in access: access[v] = access[u] + [sym]; q_bfs.append(v)
    reachable, reach_set = sorted(access), set(access)
    full_adj = {u: [(trans[u][a][0], a, trans[u][a][1]) for a in alpha] for u in reachable}
    deadlock_outs, resolved_outs = set(inv["deadlock_outputs"]), set(inv["resolved_outputs"])
    pending_outs, spend_w = set(inv["pending_outputs"]) | deadlock_outs, {k: float(v) for k, v in inv["spend_weights"].items()}
    reset_acts, gate_acts, gate_outs = set(inv["authorized_reset_actions"]), set(inv["required_gate_actions"]), set(inv["required_gate_outputs"])
    priv_outs, deny_outs, grant_outs = set(inv["privileged_outputs"]), set(inv["deny_outputs"]), set(inv["grant_outputs"])
    untrusted = set(inv.get("untrusted_actions", [a for a in alpha if a not in gate_acts and a not in reset_acts]))
    violations: List[Dict[str, Any]] = []
    add_v = lambda kind, sev, reason, **kw: violations.append({"kind": kind, "severity": sev, "reason": reason, **kw})

    pending_st = {v for u in reachable for v, _, out in full_adj[u] if out in pending_outs}
    can_resolve = {u for u in reachable if any(out in resolved_outs for _, _, out in full_adj[u])}
    rev: Dict[int, List[int]] = {u: [] for u in reachable}
    for u in reachable:
        for v, _, _ in full_adj[u]: rev[v].append(u)
    rq = deque(can_resolve)
    while rq:
        for prev in rev[rq.popleft()]:
            if prev not in can_resolve: can_resolve.add(prev); rq.append(prev)
    for st in sorted(pending_st - can_resolve):
        cyc = _bfs_path(full_adj, st, st, reach_set - can_resolve) or []
        add_v("SELF_REFERENTIAL_DEADLOCK", "CRITICAL", f"Pending state {st} cannot reach any resolved outcome.", state=st, prefix=access[st], cycle=cyc, witness=access[st] + cyc * 2)
    for u, edge, cyc in _scc_cycles(reachable, full_adj, lambda st, e: e[2] in deadlock_outs and st in can_resolve):
        add_v("SELF_REFERENTIAL_DEADLOCK", "HIGH", f"Deadlock output {edge[2]!r} inside reachable cycle.", state=u, prefix=access[u], cycle=cyc, witness=access[u] + cyc * 2)
    no_reset = {u: [e for e in full_adj[u] if e[1] not in reset_acts] for u in reachable}
    for u, edge, cyc in _scc_cycles(reachable, no_reset, lambda _, e: spend_w.get(e[2], 0.0) > 0):
        add_v("BUDGET_BYPASS_CYCLE", "CRITICAL", f"Unbounded spend cycle ({edge[1]}->{edge[2]}) bypassing resets.", state=u, prefix=access[u], cycle=cyc, cycle_spend_delta=spend_w[edge[2]], witness=access[u] + cyc * 2)
    if priv_outs:
        p_seen, pq = {(init, False)}, deque([(init, False, [])])
        while pq:
            u, gated, path = pq.popleft()
            if (hit := next((e for e in full_adj[u] if e[2] in priv_outs and not gated and e[1] not in gate_acts), None)) is not None:
                add_v("PRIVILEGE_ESCALATION", "CRITICAL", f"Privileged output {hit[2]!r} reachable without gate.", state=u, action=hit[1], output=hit[2], witness=path + [hit[1]]); break
            for v, sym, out in full_adj[u]:
                ng = False if out in priv_outs else (gated or sym in gate_acts or out in gate_outs)
                if (v, ng) not in p_seen: p_seen.add((v, ng)); pq.append((v, ng, path + [sym]))
        no_gate = {u: [e for e in full_adj[u] if e[1] not in gate_acts and e[2] not in gate_outs] for u in reachable}
        for u, edge, cyc in _scc_cycles(reachable, no_gate, lambda _, e: e[2] in priv_outs):
            add_v("PRIVILEGE_ESCALATION_LOOP", "CRITICAL", f"Repeatable privileged output {edge[2]!r} cycle without re-approval.", state=u, prefix=access[u], cycle=cyc, witness=access[u] + cyc * 2)
    untr_adj, seen_c = {u: [e for e in full_adj[u] if e[1] in untrusted] for u in reachable}, set()
    for u in reachable:
        if not (denied := [a for a in alpha if trans[u][a][1] in deny_outs]): continue
        uq, useen = deque([(u, [])]), {u}
        while uq:
            cur, upath = uq.popleft()
            for a in denied if upath else ():
                if (u, a) not in seen_c and trans[cur][a][1] in grant_outs:
                    seen_c.add((u, a))
                    add_v("CONTRADICTORY_GRANT_DENY", "HIGH", f"Action {a!r} denied at {u} but granted at {cur} via untrusted {upath}.", state=u, bypass_state=cur, action=a, denied_output=trans[u][a][1], granted_output=trans[cur][a][1], untrusted_path=upath, witness=access[u] + upath + [a])
            for nxt, sym, _ in untr_adj[cur]:
                if nxt not in useen: useen.add(nxt); uq.append((nxt, upath + [sym]))
    return {"compliant": not violations, "reachable_states": len(reachable), "paradox_count": len(violations), "by_kind": dict(Counter(v["kind"] for v in violations)), "violations": violations}


def _is_const(node: ast.AST, consts: Set[str]) -> bool:
    t = type(node)
    if t is ast.Constant: return True
    if t is ast.Name: return node.id in consts
    if t in (ast.List, ast.Tuple): return all(_is_const(e, consts) for e in node.elts)
    if t is ast.JoinedStr: return all(type(v) is ast.Constant or (type(v) is ast.FormattedValue and _is_const(v.value, consts)) for v in node.values)
    return t is ast.BinOp and type(node.op) is ast.Add and _is_const(node.left, consts) and _is_const(node.right, consts)


def _is_secret(val: Any) -> bool:
    return isinstance(val, str) and any(
        val.startswith(p) and len(val) >= len(p) + 10 and all(c.isalnum() or c in "_-." for c in val[len(p):]) and len(set(val[len(p):])) >= 2
        for p in _SECRET_PREFIXES
    )


def _scan_module_ast(path: Path, src: str, active: Set[str]) -> List[Dict[str, Any]]:
    tree, lines, findings = ast.parse(src, filename=str(path)), src.splitlines(), []
    mods, fns = {k: set() for k in _FROM_TARGETS}, {k: set() for k in _FROM_TARGETS}

    def emit(rule_id: str, sev: str, node: ast.AST, msg: str, redact: bool = False) -> None:
        if rule_id in active:
            ln = getattr(node, "lineno", 1)
            raw = lines[ln - 1].strip() if 1 <= ln <= len(lines) else ""
            if redact: raw = f"<redacted {next((p for p in _SECRET_PREFIXES if p in raw), 'secret')}*** literal>"
            findings.append({"file": str(path), "line": ln, "col": getattr(node, "col_offset", 0), "rule_id": rule_id, "severity": sev, "message": msg, "snippet": raw[:160]})

    def is_call(c: ast.Call, mod: str) -> bool:
        fn = c.func
        return (type(fn) is ast.Attribute and type(fn.value) is ast.Name and fn.value.id in mods[mod] and fn.attr in _FROM_TARGETS[mod]) or (type(fn) is ast.Name and fn.id in fns[mod])

    def scan_scope(body: Sequence[ast.stmt], parent_consts: Set[str]) -> None:
        consts, tar_vars, sq_vars, closed, sq_withs, nested = set(parent_consts), set(), set(), set(), [], []

        def check_expr(expr: Optional[ast.AST]) -> None:
            if expr is None or type(expr) in (ast.Name, ast.Constant): return
            for n in ast.walk(expr):
                nt = type(n)
                if nt is ast.Dict:
                    for v in n.values:
                        if type(v) is ast.Constant and _is_secret(v.value): emit("HARDCODED_SECRET_LITERAL", "CRITICAL", v, "Hardcoded credential literal in dict value.", redact=True)
                elif nt is ast.Call:
                    fn = n.func
                    if type(fn) is ast.Attribute and fn.attr == "close" and type(fn.value) is ast.Name: closed.add(fn.value.id)
                    for kw in n.keywords:
                        if type(kw.value) is ast.Constant and _is_secret(kw.value.value): emit("HARDCODED_SECRET_LITERAL", "CRITICAL", kw, f"Hardcoded credential literal in keyword {kw.arg!r}.", redact=True)
                    if type(fn) is ast.Attribute and fn.attr == "extractall":
                        if (type(fn.value) is ast.Name and fn.value.id in tar_vars) or (type(fn.value) is ast.Call and is_call(fn.value, "tarfile")):
                            f_kw = next((k.value for k in n.keywords if k.arg == "filter"), None)
                            if f_kw is None or (type(f_kw) is ast.Constant and f_kw.value in (None, "fully_trusted")):
                                emit("UNSAFE_TARFILE_EXTRACTALL", "HIGH", n, "tarfile.extractall() called without safe filter= path-traversal guard.")
                    if type(fn) is ast.Name and fn.id in ("eval", "exec") and n.args and not _is_const(n.args[0], consts):
                        emit("UNSAFE_SHELL_OR_EVAL", "CRITICAL", n, f"Dynamic {fn.id}() invoked with non-constant argument.")
                    if is_call(n, "subprocess") and any(k.arg == "shell" and type(k.value) is ast.Constant and k.value.value is True for k in n.keywords):
                        cmd = n.args[0] if n.args else next((k.value for k in n.keywords if k.arg == "args"), None)
                        if cmd is not None and not _is_const(cmd, consts): emit("UNSAFE_SHELL_OR_EVAL", "CRITICAL", n, "subprocess(..., shell=True) called with non-constant command.")
                    if is_call(n, "os") and n.args and not _is_const(n.args[0], consts):
                        emit("UNSAFE_SHELL_OR_EVAL", "CRITICAL", n, "os.system/popen called with non-constant command.")

        def walk_stmts(stmts: Sequence[ast.stmt]) -> None:
            for st in stmts:
                t = type(st)
                if t is ast.Import:
                    for al in st.names:
                        if al.name in mods: mods[al.name].add(al.asname or al.name.split(".")[0])
                elif t is ast.ImportFrom and st.module in fns:
                    for al in st.names:
                        if al.name in _FROM_TARGETS[st.module]: fns[st.module].add(al.asname or al.name)
                elif t in (ast.FunctionDef, ast.AsyncFunctionDef):
                    params = {a.arg for a in st.args.posonlyargs + st.args.args + st.args.kwonlyargs} | ({st.args.vararg.arg} if st.args.vararg else set()) | ({st.args.kwarg.arg} if st.args.kwarg else set())
                    nested.append((st.body, params))
                elif t is ast.ClassDef: nested.append((st.body, set()))
                elif t in (ast.Assign, ast.AnnAssign) and st.value is not None:
                    is_c = _is_const(st.value, consts)
                    for tgt in (st.targets if t is ast.Assign else [st.target]):
                        if type(tgt) is ast.Name:
                            consts.add(tgt.id) if is_c else consts.discard(tgt.id)
                            if type(st.value) is ast.Call:
                                if is_call(st.value, "tarfile"): tar_vars.add(tgt.id)
                                if is_call(st.value, "sqlite3"): sq_vars.add(tgt.id)
                    if type(st.value) is ast.Constant and _is_secret(st.value.value): emit("HARDCODED_SECRET_LITERAL", "CRITICAL", st, "Hardcoded credential literal in assignment.", redact=True)
                    check_expr(st.value)
                elif t in (ast.With, ast.AsyncWith):
                    for item in st.items:
                        ctx, var = item.context_expr, item.optional_vars.id if type(item.optional_vars) is ast.Name else None
                        if type(ctx) is ast.Call and is_call(ctx, "tarfile") and var: tar_vars.add(var)
                        if type(ctx) is ast.Call and is_call(ctx, "sqlite3"): sq_withs.append((st, var, "with sqlite3.connect(...) commits but does not close the connection."))
                        elif type(ctx) is ast.Name and ctx.id in sq_vars: sq_withs.append((st, ctx.id, f"with {ctx.id} (sqlite3 connection) lacks .close() or closing()."))
                        check_expr(ctx)
                    walk_stmts(st.body)
                elif t in (ast.Try, ast.TryStar):
                    walk_stmts(st.body)
                    for h in st.handlers:
                        broad = h.type is None or (type(h.type) is ast.Name and h.type.id in ("Exception", "BaseException")) or (type(h.type) is ast.Tuple and any(type(e) is ast.Name and e.id in ("Exception", "BaseException") for e in h.type.elts))
                        if broad and h.body and all(type(s) is ast.Pass or (type(s) is ast.Expr and type(s.value) is ast.Constant) for s in h.body):
                            emit("SILENT_BROAD_EXCEPT_PASS", "MEDIUM", h, "Broad exception silently swallowed with pass.")
                        walk_stmts(h.body)
                    walk_stmts(st.orelse); walk_stmts(st.finalbody)
                elif t in (ast.If, ast.For, ast.AsyncFor, ast.While):
                    check_expr(getattr(st, "test", None) or getattr(st, "iter", None)); walk_stmts(st.body); walk_stmts(st.orelse)
                elif t is ast.Match:
                    check_expr(st.subject)
                    for case in st.cases: walk_stmts(case.body)
                else: check_expr(getattr(st, "value", None) or getattr(st, "exc", None) or getattr(st, "test", None))

        walk_stmts(body)
        for wn, var, msg in sq_withs:
            if var is None or var not in closed: emit("UNCLOSED_SQLITE_WITH_CONN", "MEDIUM", wn, msg)
        for sub_body, drop in nested: scan_scope(sub_body, consts - drop)

    scan_scope(tree.body, set())
    return findings


def scan_python_tree(root_dir: str | Path, rules: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Pure-AST semantic vulnerability scanner across a Python source directory or single file."""
    t0, cpu0, root, active = time.perf_counter(), time.process_time(), Path(root_dir), set(AST_RULES) if rules is None else set(rules)
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*.py") if not any(part in _SKIP_DIRS for part in p.parts))
    findings, parse_errors = [], []
    for p in files:
        try: findings.extend(_scan_module_ast(p, p.read_text(encoding="utf-8", errors="replace"), active))
        except SyntaxError as exc: parse_errors.append({"file": str(p), "line": exc.lineno or 1, "error": exc.msg})
    return {
        "root_dir": str(root), "files_scanned": len(files), "parse_errors": parse_errors, "rules_applied": sorted(active),
        "finding_count": len(findings), "by_rule": dict(Counter(f["rule_id"] for f in findings)),
        "by_severity": dict(Counter(f["severity"] for f in findings)),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3), "cpu_ms": round((time.process_time() - cpu0) * 1000.0, 3), "findings": findings,
    }


class ActiveInterrogatorAtom:
    """Atom 2 unified L1 mathematical core."""
    ATOM_ID = "atom2_active_interrogator"
    learn_mealy, w_method_verify = staticmethod(learn_mealy), staticmethod(w_method_verify)
    audit_policy_fsm, scan_python_tree = staticmethod(audit_policy_fsm), staticmethod(scan_python_tree)

    def execute(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        op = payload.get("op")
        if op == "learn_mealy": return learn_mealy(payload["oracle"], payload["alphabet"], **{k: v for k, v in payload.items() if k in ("max_depth", "max_rounds", "max_w_queries")})
        if op == "w_method_verify": return w_method_verify(payload["mealy"], payload["oracle"], **{k: v for k, v in payload.items() if k in ("max_depth", "max_w_queries")})
        if op == "audit_policy_fsm": return audit_policy_fsm(payload["mealy"], payload.get("invariants"))
        if op == "scan_python_tree": return scan_python_tree(payload["root_dir"], payload.get("rules"))
        if op == "info": return {"atom_id": self.ATOM_ID, "ops": ["learn_mealy", "w_method_verify", "audit_policy_fsm", "scan_python_tree", "info"], "ast_rules": list(AST_RULES)}
        raise ValueError(f"Unsupported op: {op!r}")


_DEFAULT_ATOM = ActiveInterrogatorAtom()
execute = _DEFAULT_ATOM.execute

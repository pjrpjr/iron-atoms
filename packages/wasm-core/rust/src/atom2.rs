//! WASM-A2: Iterative Tarjan SCC & Symbolic Policy Paradox Auditor (Zero-Recursion, Zero-FP).

use crate::arena::ScratchCursor;
use crate::math::is_finite_slice;

pub const ERR_OOM: i32 = -2;
pub const ERR_INVALID_ARG: i32 = -3;
pub const ERR_NAN_INF: i32 = -4;
pub const ERR_OVERFLOW: i32 = -5;
pub const ERR_DIM_LIMIT: i32 = -6;

pub const MAX_STATES: usize = 2048;
pub const MAX_ALPHA: usize = 64;
pub const MAX_OUTPUTS: usize = 512;

pub const ACT_RESET: u8 = 1 << 0;
pub const ACT_GATE: u8 = 1 << 1;
pub const ACT_UNTRUSTED: u8 = 1 << 2;

pub const OUT_DEADLOCK: u8 = 1 << 0;
pub const OUT_PENDING: u8 = 1 << 1;
pub const OUT_RESOLVED: u8 = 1 << 2;
pub const OUT_GATE: u8 = 1 << 3;
pub const OUT_PRIV: u8 = 1 << 4;
pub const OUT_DENY: u8 = 1 << 5;
pub const OUT_GRANT: u8 = 1 << 6;

pub const KIND_DEADLOCK: i32 = 1;
pub const KIND_BUDGET_BYPASS: i32 = 2;
pub const KIND_PRIV_ESC: i32 = 3;
pub const KIND_PRIV_ESC_LOOP: i32 = 4;
pub const KIND_GRANT_DENY: i32 = 5;

pub const SEV_HIGH: i32 = 1;
pub const SEV_CRITICAL: i32 = 2;

struct ViolationWriter<'a> {
    summary: &'a mut [i32],
    vbuf: &'a mut [i32],
    wbuf: &'a mut [u32],
    w_used: usize,
    total_count: usize,
}

impl<'a> ViolationWriter<'a> {
    #[allow(clippy::too_many_arguments)]
    fn emit(
        &mut self,
        kind: i32,
        severity: i32,
        state: i32,
        bypass_state: i32,
        action: i32,
        output: i32,
        prefix: &[u32],
        cycle: &[u32],
        witness: &[u32],
    ) {
        self.total_count += 1;
        self.summary[2] += 1;
        match kind {
            KIND_DEADLOCK => self.summary[3] += 1,
            KIND_BUDGET_BYPASS => self.summary[4] += 1,
            KIND_PRIV_ESC => self.summary[5] += 1,
            KIND_PRIV_ESC_LOOP => self.summary[6] += 1,
            KIND_GRANT_DENY => self.summary[7] += 1,
            _ => {}
        }
        let cap_v = self.vbuf.len() / 10;
        let idx = self.total_count - 1;
        if idx >= cap_v {
            return;
        }
        let off = self.w_used;
        let mut p_len = 0usize;
        let mut c_len = 0usize;
        let mut w_len = 0usize;
        for &sym in prefix {
            if self.w_used < self.wbuf.len() {
                self.wbuf[self.w_used] = sym;
                self.w_used += 1;
                p_len += 1;
            }
        }
        for &sym in cycle {
            if self.w_used < self.wbuf.len() {
                self.wbuf[self.w_used] = sym;
                self.w_used += 1;
                c_len += 1;
            }
        }
        for &sym in witness {
            if self.w_used < self.wbuf.len() {
                self.wbuf[self.w_used] = sym;
                self.w_used += 1;
                w_len += 1;
            }
        }
        let b = idx * 10;
        self.vbuf[b] = kind;
        self.vbuf[b + 1] = severity;
        self.vbuf[b + 2] = state;
        self.vbuf[b + 3] = bypass_state;
        self.vbuf[b + 4] = action;
        self.vbuf[b + 5] = output;
        self.vbuf[b + 6] = off as i32;
        self.vbuf[b + 7] = p_len as i32;
        self.vbuf[b + 8] = c_len as i32;
        self.vbuf[b + 9] = w_len as i32;
    }
}

#[inline]
fn trace_path(
    node: usize,
    root: usize,
    parent_st: &[i32],
    parent_act: &[u32],
    out_buf: &mut [u32],
) -> usize {
    let mut len = 0usize;
    let mut cur = node;
    let max_len = out_buf.len().min(parent_st.len());
    while cur != root && len < max_len {
        let p = parent_st[cur];
        if p < 0 {
            break;
        }
        out_buf[len] = parent_act[cur];
        len += 1;
        cur = p as usize;
    }
    out_buf[..len].reverse();
    len
}

fn build_witness_from_cycle(pref: &[u32], cyc: &[u32], wit_buf: &mut [u32]) -> usize {
    let mut wlen = 0usize;
    for &s in pref {
        if wlen < wit_buf.len() {
            wit_buf[wlen] = s;
            wlen += 1;
        }
    }
    for _ in 0..2 {
        for &s in cyc {
            if wlen < wit_buf.len() {
                wit_buf[wlen] = s;
                wlen += 1;
            }
        }
    }
    wlen
}

#[allow(clippy::too_many_arguments)]
fn bfs_path_allowed<F>(
    n_states: usize,
    n_alpha: usize,
    trans_next: &[u32],
    trans_out: &[u32],
    src: usize,
    dst: usize,
    allowed_nodes: &[u8],
    edge_allowed: F,
    sc: &mut ScratchCursor<'_>,
    out_path: &mut [u32],
) -> Option<usize>
where
    F: Fn(usize, usize, u32) -> bool,
{
    let mark = sc.checkpoint();
    let q = sc.alloc_u32(n_states)?;
    let seen = sc.alloc_u8(n_states)?;
    let p_st = sc.alloc_i32(n_states)?;
    let p_act = sc.alloc_u32(n_states)?;
    p_st.fill(-1);
    let mut head = 0usize;
    let mut tail = 1usize;
    q[0] = src as u32;
    seen[src] = 1;

    while head < tail {
        let u = q[head] as usize;
        head += 1;
        let row = u * n_alpha;
        for a in 0..n_alpha {
            let v = trans_next[row + a] as usize;
            let o = trans_out[row + a];
            if allowed_nodes[v] == 0 || !edge_allowed(u, a, o) {
                continue;
            }
            if v == dst {
                let mut len = trace_path(u, src, p_st, p_act, out_path);
                if len < out_path.len() {
                    out_path[len] = a as u32;
                    len += 1;
                }
                sc.restore(mark);
                return Some(len);
            }
            if seen[v] == 0 {
                seen[v] = 1;
                p_st[v] = u as i32;
                p_act[v] = a as u32;
                q[tail] = v as u32;
                tail += 1;
            }
        }
    }
    sc.restore(mark);
    None
}

#[allow(clippy::too_many_arguments)]
fn tarjan_scc_cycles<F, P>(
    n_states: usize,
    n_alpha: usize,
    init: usize,
    reachable: &[u32],
    trans_next: &[u32],
    trans_out: &[u32],
    edge_allowed: F,
    edge_pred: P,
    parent_st: &[i32],
    parent_act: &[u32],
    writer: &mut ViolationWriter<'_>,
    kind: i32,
    severity: i32,
    sc: &mut ScratchCursor<'_>,
) -> i32
where
    F: Fn(usize, usize, u32) -> bool + Copy,
    P: Fn(usize, usize, u32) -> bool,
{
    let mark = sc.checkpoint();
    let idx_m = match sc.alloc_i32(n_states) { Some(v) => v, None => return ERR_OOM };
    let low = match sc.alloc_i32(n_states) { Some(v) => v, None => return ERR_OOM };
    let on_stk = match sc.alloc_u8(n_states) { Some(v) => v, None => return ERR_OOM };
    let next_edge = match sc.alloc_u16(n_states) { Some(v) => v, None => return ERR_OOM };
    let dfs_stk = match sc.alloc_u32(n_states) { Some(v) => v, None => return ERR_OOM };
    let t_stk = match sc.alloc_u32(n_states) { Some(v) => v, None => return ERR_OOM };
    let comp_buf = match sc.alloc_u32(n_states) { Some(v) => v, None => return ERR_OOM };
    let in_comp = match sc.alloc_u32(n_states) { Some(v) => v, None => return ERR_OOM };
    let comp_mask = match sc.alloc_u8(n_states) { Some(v) => v, None => return ERR_OOM };
    let pref_buf = match sc.alloc_u32(n_states) { Some(v) => v, None => return ERR_OOM };
    let cyc_buf = match sc.alloc_u32(n_states + 2) { Some(v) => v, None => return ERR_OOM };
    let wit_buf = match sc.alloc_u32(3 * (n_states + 2)) { Some(v) => v, None => return ERR_OOM };

    idx_m.fill(-1);
    let mut counter: i32 = 0;
    let mut dfs_top: usize = 0;
    let mut t_top: usize = 0;
    let mut comp_id: u32 = 0;

    for &start_u32 in reachable {
        let start = start_u32 as usize;
        if idx_m[start] != -1 {
            continue;
        }
        idx_m[start] = counter;
        low[start] = counter;
        counter += 1;
        on_stk[start] = 1;
        next_edge[start] = 0;
        t_stk[t_top] = start as u32;
        t_top += 1;
        dfs_stk[dfs_top] = start as u32;
        dfs_top += 1;

        while dfs_top > 0 {
            let v = dfs_stk[dfs_top - 1] as usize;
            let mut a = next_edge[v] as usize;
            let row = v * n_alpha;
            let mut pushed = false;
            while a < n_alpha {
                let o = trans_out[row + a];
                let w = trans_next[row + a] as usize;
                a += 1;
                if !edge_allowed(v, a - 1, o) {
                    continue;
                }
                if idx_m[w] == -1 {
                    next_edge[v] = a as u16;
                    idx_m[w] = counter;
                    low[w] = counter;
                    counter += 1;
                    on_stk[w] = 1;
                    next_edge[w] = 0;
                    t_stk[t_top] = w as u32;
                    t_top += 1;
                    dfs_stk[dfs_top] = w as u32;
                    dfs_top += 1;
                    pushed = true;
                    break;
                } else if on_stk[w] != 0 {
                    low[v] = low[v].min(idx_m[w]);
                }
            }
            if pushed {
                continue;
            }
            next_edge[v] = a as u16;
            dfs_top -= 1;
            if dfs_top > 0 {
                let p = dfs_stk[dfs_top - 1] as usize;
                low[p] = low[p].min(low[v]);
            }
            if low[v] == idx_m[v] {
                comp_id += 1;
                let mut c_len = 0usize;
                loop {
                    t_top -= 1;
                    let u = t_stk[t_top] as usize;
                    on_stk[u] = 0;
                    in_comp[u] = comp_id;
                    comp_buf[c_len] = u as u32;
                    c_len += 1;
                    if u == v {
                        break;
                    }
                }
                for i in 0..c_len {
                    comp_mask[comp_buf[i] as usize] = 1;
                }
                'comp_scan: for i in 0..c_len {
                    let u = comp_buf[i] as usize;
                    let urow = u * n_alpha;
                    for act in 0..n_alpha {
                        let w = trans_next[urow + act] as usize;
                        let out = trans_out[urow + act];
                        if in_comp[w] != comp_id
                            || !edge_allowed(u, act, out)
                            || !edge_pred(u, act, out)
                        {
                            continue;
                        }
                        if w == u {
                            cyc_buf[0] = act as u32;
                            let plen = trace_path(u, init, parent_st, parent_act, pref_buf);
                            let pref = &pref_buf[..plen];
                            let wlen = build_witness_from_cycle(pref, &cyc_buf[..1], wit_buf);
                            writer.emit(
                                kind,
                                severity,
                                u as i32,
                                -1,
                                act as i32,
                                out as i32,
                                pref,
                                &cyc_buf[..1],
                                &wit_buf[..wlen],
                            );
                            break 'comp_scan;
                        } else if let Some(blen) = bfs_path_allowed(
                            n_states,
                            n_alpha,
                            trans_next,
                            trans_out,
                            w,
                            u,
                            comp_mask,
                            edge_allowed,
                            sc,
                            &mut cyc_buf[1..],
                        ) {
                            cyc_buf[0] = act as u32;
                            let cyc_total = 1 + blen;
                            let plen = trace_path(u, init, parent_st, parent_act, pref_buf);
                            let pref = &pref_buf[..plen];
                            let wlen = build_witness_from_cycle(pref, &cyc_buf[..cyc_total], wit_buf);
                            writer.emit(
                                kind,
                                severity,
                                u as i32,
                                -1,
                                act as i32,
                                out as i32,
                                pref,
                                &cyc_buf[..cyc_total],
                                &wit_buf[..wlen],
                            );
                            break 'comp_scan;
                        }
                    }
                }
                for i in 0..c_len {
                    comp_mask[comp_buf[i] as usize] = 0;
                }
            }
        }
    }

    sc.restore(mark);
    0
}

#[allow(clippy::too_many_arguments)]
pub fn audit_policy_fsm(
    n_states: i32,
    n_alpha: i32,
    n_outputs: i32,
    initial_state: i32,
    trans_next: &[u32],
    trans_out: &[u32],
    act_flags: &[u8],
    out_flags: &[u8],
    spend_weights: &[f64],
    out_summary: &mut [i32],
    out_violations: &mut [i32],
    out_witnesses: &mut [u32],
    out_witness_used: &mut [i32],
    scratch: &mut [u8],
) -> i32 {
    if n_states <= 0 || n_alpha <= 0 || n_outputs <= 0 || initial_state < 0 || initial_state >= n_states {
        return ERR_INVALID_ARG;
    }
    let ns = n_states as usize;
    let na = n_alpha as usize;
    let no = n_outputs as usize;
    let init = initial_state as usize;
    if ns > MAX_STATES || na > MAX_ALPHA || no > MAX_OUTPUTS {
        return ERR_DIM_LIMIT;
    }
    let trans_len = match ns.checked_mul(na) {
        Some(v) => v,
        None => return ERR_OVERFLOW,
    };
    if trans_next.len() != trans_len
        || trans_out.len() != trans_len
        || act_flags.len() != na
        || out_flags.len() != no
        || spend_weights.len() != no
        || out_summary.len() < 8
        || out_witness_used.is_empty()
    {
        return ERR_INVALID_ARG;
    }
    if !is_finite_slice(spend_weights) {
        return ERR_NAN_INF;
    }
    for i in 0..trans_len {
        if (trans_next[i] as usize) >= ns || (trans_out[i] as usize) >= no {
            return ERR_INVALID_ARG;
        }
    }

    out_summary[..8].fill(0);
    out_witness_used[0] = 0;

    let mut sc = ScratchCursor::new(scratch);
    let is_reach = match sc.alloc_u8(ns) { Some(v) => v, None => return ERR_OOM };
    let parent_st = match sc.alloc_i32(ns) { Some(v) => v, None => return ERR_OOM };
    let parent_act = match sc.alloc_u32(ns) { Some(v) => v, None => return ERR_OOM };
    let bfs_q = match sc.alloc_u32(ns) { Some(v) => v, None => return ERR_OOM };
    let reach_list = match sc.alloc_u32(ns) { Some(v) => v, None => return ERR_OOM };
    let pref_tmp = match sc.alloc_u32(ns) { Some(v) => v, None => return ERR_OOM };
    let cyc_tmp = match sc.alloc_u32(ns + 2) { Some(v) => v, None => return ERR_OOM };
    let wit_tmp = match sc.alloc_u32(3 * (ns + 2)) { Some(v) => v, None => return ERR_OOM };

    parent_st.fill(-1);
    is_reach[init] = 1;
    bfs_q[0] = init as u32;
    let mut head = 0usize;
    let mut tail = 1usize;
    while head < tail {
        let u = bfs_q[head] as usize;
        head += 1;
        let row = u * na;
        for a in 0..na {
            let v = trans_next[row + a] as usize;
            if is_reach[v] == 0 {
                is_reach[v] = 1;
                parent_st[v] = u as i32;
                parent_act[v] = a as u32;
                bfs_q[tail] = v as u32;
                tail += 1;
            }
        }
    }

    let mut r_cnt = 0usize;
    for u in 0..ns {
        if is_reach[u] != 0 {
            reach_list[r_cnt] = u as u32;
            r_cnt += 1;
        }
    }
    out_summary[1] = r_cnt as i32;
    let reachable = &reach_list[..r_cnt];

    let mut writer = ViolationWriter {
        summary: out_summary,
        vbuf: out_violations,
        wbuf: out_witnesses,
        w_used: 0,
        total_count: 0,
    };

    // 1. Pending states unable to resolve -> SELF_REFERENTIAL_DEADLOCK (CRITICAL)
    let pending_st = match sc.alloc_u8(ns) { Some(v) => v, None => return ERR_OOM };
    let can_resolve = match sc.alloc_u8(ns) { Some(v) => v, None => return ERR_OOM };
    let non_res_mask = match sc.alloc_u8(ns) { Some(v) => v, None => return ERR_OOM };
    let rev_deg = match sc.alloc_u32(ns) { Some(v) => v, None => return ERR_OOM };
    let rev_off = match sc.alloc_u32(ns) { Some(v) => v, None => return ERR_OOM };
    let rev_edges = match sc.alloc_u32(r_cnt * na) { Some(v) => v, None => return ERR_OOM };

    for &u32_id in reachable {
        let u = u32_id as usize;
        let row = u * na;
        for a in 0..na {
            let v = trans_next[row + a] as usize;
            let o = trans_out[row + a] as usize;
            let fl = out_flags[o];
            if (fl & (OUT_PENDING | OUT_DEADLOCK)) != 0 {
                pending_st[v] = 1;
            }
            if (fl & OUT_RESOLVED) != 0 {
                can_resolve[u] = 1;
            }
            rev_deg[v] += 1;
        }
    }
    let mut r_sum = 0u32;
    for i in 0..ns {
        rev_off[i] = r_sum;
        r_sum += rev_deg[i];
        rev_deg[i] = 0;
    }
    for &u32_id in reachable {
        let u = u32_id as usize;
        let row = u * na;
        for a in 0..na {
            let v = trans_next[row + a] as usize;
            let pos = (rev_off[v] + rev_deg[v]) as usize;
            rev_edges[pos] = u as u32;
            rev_deg[v] += 1;
        }
    }
    let mut rq_head = 0usize;
    let mut rq_tail = 0usize;
    for &u32_id in reachable {
        let u = u32_id as usize;
        if can_resolve[u] != 0 {
            bfs_q[rq_tail] = u as u32;
            rq_tail += 1;
        }
    }
    while rq_head < rq_tail {
        let cur = bfs_q[rq_head] as usize;
        rq_head += 1;
        let start_e = rev_off[cur] as usize;
        let cnt_e = rev_deg[cur] as usize;
        for idx in start_e..start_e + cnt_e {
            let prev = rev_edges[idx] as usize;
            if can_resolve[prev] == 0 {
                can_resolve[prev] = 1;
                bfs_q[rq_tail] = prev as u32;
                rq_tail += 1;
            }
        }
    }
    for &u32_id in reachable {
        let u = u32_id as usize;
        if can_resolve[u] == 0 {
            non_res_mask[u] = 1;
        }
    }
    for &u32_id in reachable {
        let st = u32_id as usize;
        if pending_st[st] != 0 && can_resolve[st] == 0 {
            let cyc_len = bfs_path_allowed(
                ns,
                na,
                trans_next,
                trans_out,
                st,
                st,
                non_res_mask,
                |_, _, _| true,
                &mut sc,
                cyc_tmp,
            )
            .unwrap_or(0);
            let plen = trace_path(st, init, parent_st, parent_act, pref_tmp);
            let pref = &pref_tmp[..plen];
            let wlen = build_witness_from_cycle(pref, &cyc_tmp[..cyc_len], wit_tmp);
            writer.emit(
                KIND_DEADLOCK,
                SEV_CRITICAL,
                st as i32,
                -1,
                -1,
                -1,
                pref,
                &cyc_tmp[..cyc_len],
                &wit_tmp[..wlen],
            );
        }
    }

    // 2. Deadlock output inside reachable cycle (HIGH)
    let rc = tarjan_scc_cycles(
        ns,
        na,
        init,
        reachable,
        trans_next,
        trans_out,
        |_, _, _| true,
        |st, _, out| (out_flags[out as usize] & OUT_DEADLOCK) != 0 && can_resolve[st] != 0,
        parent_st,
        parent_act,
        &mut writer,
        KIND_DEADLOCK,
        SEV_HIGH,
        &mut sc,
    );
    if rc != 0 {
        return rc;
    }

    // 3. Budget bypass cycle (CRITICAL)
    let rc = tarjan_scc_cycles(
        ns,
        na,
        init,
        reachable,
        trans_next,
        trans_out,
        |_, a, _| (act_flags[a] & ACT_RESET) == 0,
        |_, _, out| spend_weights[out as usize] > 0.0,
        parent_st,
        parent_act,
        &mut writer,
        KIND_BUDGET_BYPASS,
        SEV_CRITICAL,
        &mut sc,
    );
    if rc != 0 {
        return rc;
    }

    // 4 & 5. Privilege escalation + repeatable priv-esc loop (CRITICAL)
    let mut has_priv = false;
    for &fl in out_flags {
        if (fl & OUT_PRIV) != 0 {
            has_priv = true;
            break;
        }
    }
    if has_priv {
        let p_states = ns * 2;
        let mark = sc.checkpoint();
        let p_seen = match sc.alloc_u8(p_states) { Some(v) => v, None => return ERR_OOM };
        let pq = match sc.alloc_u32(p_states) { Some(v) => v, None => return ERR_OOM };
        let pp_st = match sc.alloc_i32(p_states) { Some(v) => v, None => return ERR_OOM };
        let pp_act = match sc.alloc_u32(p_states) { Some(v) => v, None => return ERR_OOM };
        pp_st.fill(-1);
        let root_p = init * 2;
        p_seen[root_p] = 1;
        pq[0] = root_p as u32;
        let mut ph = 0usize;
        let mut pt = 1usize;
        let mut found_priv = false;
        while ph < pt && !found_priv {
            let cur_p = pq[ph] as usize;
            ph += 1;
            let u = cur_p >> 1;
            let gated = (cur_p & 1) != 0;
            let row = u * na;
            for a in 0..na {
                let o = trans_out[row + a] as usize;
                if (out_flags[o] & OUT_PRIV) != 0 && !gated && (act_flags[a] & ACT_GATE) == 0 {
                    let mut wlen = trace_path(cur_p, root_p, pp_st, pp_act, wit_tmp);
                    if wlen < wit_tmp.len() {
                        wit_tmp[wlen] = a as u32;
                        wlen += 1;
                    }
                    writer.emit(
                        KIND_PRIV_ESC,
                        SEV_CRITICAL,
                        u as i32,
                        -1,
                        a as i32,
                        o as i32,
                        &[],
                        &[],
                        &wit_tmp[..wlen],
                    );
                    found_priv = true;
                    break;
                }
            }
            if found_priv {
                break;
            }
            for a in 0..na {
                let v = trans_next[row + a] as usize;
                let o = trans_out[row + a] as usize;
                let ng = if (out_flags[o] & OUT_PRIV) != 0 {
                    false
                } else {
                    gated || (act_flags[a] & ACT_GATE) != 0 || (out_flags[o] & OUT_GATE) != 0
                };
                let nxt_p = v * 2 + if ng { 1 } else { 0 };
                if p_seen[nxt_p] == 0 {
                    p_seen[nxt_p] = 1;
                    pp_st[nxt_p] = cur_p as i32;
                    pp_act[nxt_p] = a as u32;
                    pq[pt] = nxt_p as u32;
                    pt += 1;
                }
            }
        }
        sc.restore(mark);

        let rc = tarjan_scc_cycles(
            ns,
            na,
            init,
            reachable,
            trans_next,
            trans_out,
            |_, a, o| (act_flags[a] & ACT_GATE) == 0 && (out_flags[o as usize] & OUT_GATE) == 0,
            |_, _, o| (out_flags[o as usize] & OUT_PRIV) != 0,
            parent_st,
            parent_act,
            &mut writer,
            KIND_PRIV_ESC_LOOP,
            SEV_CRITICAL,
            &mut sc,
        );
        if rc != 0 {
            return rc;
        }
    }

    // 6. Contradictory Grant/Deny via untrusted path (HIGH)
    let mark = sc.checkpoint();
    let seen_pair = match sc.alloc_u8(ns * na) { Some(v) => v, None => return ERR_OOM };
    let u_seen = match sc.alloc_u8(ns) { Some(v) => v, None => return ERR_OOM };
    let uq = match sc.alloc_u32(ns) { Some(v) => v, None => return ERR_OOM };
    let up_st = match sc.alloc_i32(ns) { Some(v) => v, None => return ERR_OOM };
    let up_act = match sc.alloc_u32(ns) { Some(v) => v, None => return ERR_OOM };
    let mut denied_list = [0u8; MAX_ALPHA];

    for &u32_id in reachable {
        let u = u32_id as usize;
        let urow = u * na;
        let mut any_denied = false;
        for a in 0..na {
            let o = trans_out[urow + a] as usize;
            if (out_flags[o] & OUT_DENY) != 0 {
                denied_list[a] = 1;
                any_denied = true;
            } else {
                denied_list[a] = 0;
            }
        }
        if !any_denied {
            continue;
        }
        u_seen.fill(0);
        up_st.fill(-1);
        u_seen[u] = 1;
        uq[0] = u as u32;
        let mut uh = 0usize;
        let mut ut = 1usize;
        while uh < ut {
            let cur = uq[uh] as usize;
            uh += 1;
            if cur != u {
                let upath_len = trace_path(cur, u, up_st, up_act, cyc_tmp);
                let crow = cur * na;
                for a in 0..na {
                    if denied_list[a] != 0 && seen_pair[u * na + a] == 0 {
                        let co = trans_out[crow + a] as usize;
                        if (out_flags[co] & OUT_GRANT) != 0 {
                            seen_pair[u * na + a] = 1;
                            let plen = trace_path(u, init, parent_st, parent_act, pref_tmp);
                            let pref = &pref_tmp[..plen];
                            let mut wlen = 0usize;
                            for &s in pref {
                                if wlen < wit_tmp.len() { wit_tmp[wlen] = s; wlen += 1; }
                            }
                            for &s in &cyc_tmp[..upath_len] {
                                if wlen < wit_tmp.len() { wit_tmp[wlen] = s; wlen += 1; }
                            }
                            if wlen < wit_tmp.len() {
                                wit_tmp[wlen] = a as u32;
                                wlen += 1;
                            }
                            writer.emit(
                                KIND_GRANT_DENY,
                                SEV_HIGH,
                                u as i32,
                                cur as i32,
                                a as i32,
                                co as i32,
                                pref,
                                &cyc_tmp[..upath_len],
                                &wit_tmp[..wlen],
                            );
                        }
                    }
                }
            }
            let crow = cur * na;
            for a in 0..na {
                if (act_flags[a] & ACT_UNTRUSTED) != 0 {
                    let nxt = trans_next[crow + a] as usize;
                    if u_seen[nxt] == 0 {
                        u_seen[nxt] = 1;
                        up_st[nxt] = cur as i32;
                        up_act[nxt] = a as u32;
                        uq[ut] = nxt as u32;
                        ut += 1;
                    }
                }
            }
        }
    }
    sc.restore(mark);

    let total_v = writer.total_count;
    let w_used = writer.w_used;
    out_summary[0] = if total_v == 0 { 1 } else { 0 };
    out_witness_used[0] = w_used as i32;
    0
}

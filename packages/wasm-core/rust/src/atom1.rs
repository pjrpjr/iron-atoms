//! WASM-A1: Nonlinear Cliff Bisection & Exact Fixed-Point + Float-Verified Negative-Price DP.

use crate::arena::ScratchCursor;
use crate::math::{
    exp_f64, is_finite_slice, median_scratch, pow_f64, round_ties_even_f64,
};

pub const ERR_INVALID_ARG: i32 = -3;
pub const ERR_NAN_INF: i32 = -4;
pub const ERR_OVERFLOW: i32 = -5;
pub const ERR_DIM_LIMIT: i32 = -6;
pub const ERR_OOM: i32 = -2;

const PHI: f64 = 0.6180339887498949; // (sqrt(5) - 1) / 2
const MAX_CLIFFS_CAP: usize = 64;
const MAX_PROBES_CAP: usize = 4096;
const MAX_MIN_RUN: usize = 256;
const MAX_SOC_STEPS: usize = 128;
const FP_SCALE: f64 = 1_000_000_000.0;
const FP_INV: f64 = 1e-9;

#[derive(Clone, Copy)]
struct CliffRec {
    x: f64,
    is_jump: bool,
    left_val: f64,
    right_val: f64,
    jump: f64,
    left_slope: f64,
    right_slope: f64,
    slope_change: f64,
}

#[derive(Clone, Copy)]
struct RawCand {
    score: f64,
    ia: usize,
    ib: usize,
}

#[inline]
fn eval_fn_spec(kind: i32, params: &[f64], x: f64) -> f64 {
    match kind {
        // 1: tender_scoring
        // [p_bench, unit_cost, max_score, tech_score, win_threshold, win_steepness,
        //  alpha_below, beta_above, dump_floor, cap_ceiling, below_opt_penalty]
        1 => {
            if params.len() < 11 {
                return 0.0;
            }
            let pb = params[0];
            let uc = params[1];
            let m_sc = params[2];
            let t_sc = params[3];
            let w_th = params[4];
            let w_k = params[5];
            let a_lo = params[6];
            let b_hi = params[7];
            let d_fl = params[8];
            let c_hi = params[9];
            let kink_drop = params[10];
            if x < d_fl || x > c_hi || pb == 0.0 {
                return 0.0;
            }
            let dev = (x - pb) / pb * 100.0;
            let pen = if dev >= 0.0 {
                b_hi * dev
            } else {
                a_lo * (-dev) + if dev < -1.0 { kink_drop } else { 0.0 }
            };
            let rem = (m_sc - pen).max(0.0);
            let z = (w_k * (t_sc + rem - w_th)).clamp(-40.0, 40.0);
            (1.0 / (1.0 + exp_f64(-z))) * (x - uc)
        }
        // 2: piecewise_poly
        // Segments of stride 11: [lo, hi, deg, c0, c1, c2, c3, c4, c5, c6, c7]
        2 => {
            let n_segs = params.len() / 11;
            let mut s = 0;
            while s < n_segs {
                let base = s * 11;
                let a = params[base];
                let b = params[base + 1];
                if x >= a && x <= b {
                    let deg = (params[base + 2] as isize).clamp(0, 7) as usize;
                    // Horner's method from highest degree down
                    let mut acc = params[base + 3 + deg];
                    let mut i = deg;
                    while i > 0 {
                        i -= 1;
                        acc = acc * x + params[base + 3 + i];
                    }
                    return acc;
                }
                s += 1;
            }
            0.0
        }
        // 3: demurrage_buffer (L2-M2)
        // [base_dwell, holding_rate, free_days, tier1_cap, tier1_rate, tier2_rate, transit_days, deadline_days, sla_penalty]
        3 => {
            if params.len() < 9 {
                return 0.0;
            }
            let eff_dwell = (params[0] - x).max(0.0);
            let holding = params[1] * x;
            let extra = (eff_dwell - params[2]).max(0.0);
            let dem = if extra <= 0.0 {
                0.0
            } else {
                let t1 = extra.min(params[3]) * params[4];
                let t2 = (extra - params[3]).max(0.0) * params[5];
                t1 + t2
            };
            let sla = if (params[6] + eff_dwell) > params[7] {
                params[8]
            } else {
                0.0
            };
            -(holding + dem + sla)
        }
        // 4: floor_bid_curve (L2-M4)
        // [floor_s, anchor_s, span, gamma]
        4 => {
            if params.len() < 4 {
                return 0.0;
            }
            let floor_s = params[0];
            let anchor_s = params[1];
            let span = params[2].max(1e-6);
            let gamma = params[3];
            if x < floor_s {
                0.0
            } else {
                let ratio = ((x - floor_s) / span).max(0.0);
                let prob = (0.28 + 0.72 * pow_f64(ratio, gamma)).min(1.0);
                prob * (anchor_s - x).max(0.0)
            }
        }
        _ => 0.0,
    }
}

fn validate_fn_spec(kind: i32, params: &[f64]) -> i32 {
    if !is_finite_slice(params) {
        return ERR_NAN_INF;
    }
    match kind {
        1 => {
            if params.len() != 11 || params[0] <= 0.0 {
                return ERR_INVALID_ARG;
            }
        }
        2 => {
            if params.is_empty() || (params.len() % 11) != 0 {
                return ERR_INVALID_ARG;
            }
            let n_segs = params.len() / 11;
            let mut s = 0;
            while s < n_segs {
                let deg = params[s * 11 + 2];
                if deg < 0.0 || deg > 7.0 {
                    return ERR_INVALID_ARG;
                }
                s += 1;
            }
        }
        3 => {
            if params.len() != 9 {
                return ERR_INVALID_ARG;
            }
        }
        4 => {
            if params.len() != 4 || params[2] <= 0.0 || params[3] <= 0.0 {
                return ERR_INVALID_ARG;
            }
        }
        _ => return ERR_INVALID_ARG,
    }
    0
}

pub fn bisect_cliffs(
    fn_kind: i32,
    fn_params: &[f64],
    lo: f64,
    hi: f64,
    tol: f64,
    coarse_probes: i32,
    max_cliffs: i32,
    jump_ratio: f64,
    kink_ratio: f64,
    optimize: bool,
    out_summary: &mut [f64],
    out_cliffs: &mut [f64],
    scratch: &mut [u8],
) -> i32 {
    if !lo.is_finite()
        || !hi.is_finite()
        || !tol.is_finite()
        || !jump_ratio.is_finite()
        || !kink_ratio.is_finite()
    {
        return ERR_NAN_INF;
    }
    if hi <= lo || tol <= 0.0 || jump_ratio <= 0.0 || kink_ratio <= 0.0 || out_summary.len() < 5 {
        return ERR_INVALID_ARG;
    }
    let spec_err = validate_fn_spec(fn_kind, fn_params);
    if spec_err != 0 {
        return spec_err;
    }
    if coarse_probes < 1 || max_cliffs < 1 {
        return ERR_INVALID_ARG;
    }

    let m = (coarse_probes as usize).clamp(12, MAX_PROBES_CAP);
    let max_c = (max_cliffs as usize).min(MAX_CLIFFS_CAP);
    let out_cap = out_cliffs.len() / 8;

    let mut sc = ScratchCursor::new(scratch);
    let xs = match sc.alloc_f64(m + 1) {
        Some(v) => v,
        None => return ERR_OOM,
    };
    let ys = match sc.alloc_f64(m + 1) {
        Some(v) => v,
        None => return ERR_OOM,
    };
    let slopes = match sc.alloc_f64(m) {
        Some(v) => v,
        None => return ERR_OOM,
    };
    let abs_s = match sc.alloc_f64(m) {
        Some(v) => v,
        None => return ERR_OOM,
    };
    let curvs = match sc.alloc_f64(m - 1) {
        Some(v) => v,
        None => return ERR_OOM,
    };
    let med_tmp = match sc.alloc_f64(m + 1) {
        Some(v) => v,
        None => return ERR_OOM,
    };

    let h = (hi - lo) / (m as f64);
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for i in 0..=m {
        let x = lo + (i as f64) * h;
        let y = eval_fn_spec(fn_kind, fn_params, x);
        if !y.is_finite() {
            return ERR_NAN_INF;
        }
        xs[i] = x;
        ys[i] = y;
        if y < min_y {
            min_y = y;
        }
        if y > max_y {
            max_y = y;
        }
    }
    let mut evals: usize = m + 1;

    let mut max_s = 0.0_f64;
    for i in 0..m {
        let s = (ys[i + 1] - ys[i]) / h;
        let a = s.abs();
        slopes[i] = s;
        abs_s[i] = a;
        if a > max_s {
            max_s = a;
        }
    }
    let nc = m - 1;
    for i in 0..nc {
        curvs[i] = (slopes[i + 1] - slopes[i]).abs();
    }

    let med_s = median_scratch(abs_s, med_tmp);
    let med_k = median_scratch(curvs, med_tmp);
    let scale_s = med_s.max(1e-9 * 1.0_f64.max((max_y - min_y) / (hi - lo)));
    let scale_k = med_k.max(1e-9 * med_s.max(max_s).max(1.0));

    let mut raw_buf = [RawCand {
        score: 0.0,
        ia: 0,
        ib: 0,
    }; 256];
    let mut raw_len: usize = 0;

    for i in 0..m {
        let a_s = abs_s[i];
        if a_s > jump_ratio * scale_s && (ys[i + 1] - ys[i]).abs() > tol {
            let left_ok = i == 0 || a_s >= abs_s[i - 1];
            let right_ok = i == m - 1 || a_s >= abs_s[i + 1];
            if left_ok && right_ok && raw_len < raw_buf.len() {
                raw_buf[raw_len] = RawCand {
                    score: a_s / scale_s + 1e3,
                    ia: i,
                    ib: i + 1,
                };
                raw_len += 1;
            }
        }
    }
    for j in 0..nc {
        let c = curvs[j];
        if c > kink_ratio * scale_k {
            let left_ok = j == 0 || c >= curvs[j - 1];
            let right_ok = j == nc - 1 || c >= curvs[j + 1];
            if left_ok && right_ok && raw_len < raw_buf.len() {
                raw_buf[raw_len] = RawCand {
                    score: c / scale_k,
                    ia: j,
                    ib: j + 2,
                };
                raw_len += 1;
            }
        }
    }

    // Insertion sort descending on raw_buf[..raw_len] (<= 256 items)
    for i in 1..raw_len {
        let key = raw_buf[i];
        let mut j = i;
        while j > 0 && raw_buf[j - 1].score < key.score {
            raw_buf[j] = raw_buf[j - 1];
            j -= 1;
        }
        raw_buf[j] = key;
    }

    let mut brackets = [(0usize, 0usize); MAX_CLIFFS_CAP];
    let mut br_len: usize = 0;
    for k in 0..raw_len {
        if br_len >= max_c {
            break;
        }
        let cand = raw_buf[k];
        let mid = 0.5 * (xs[cand.ia] + xs[cand.ib]);
        let mut overlaps = false;
        for b in 0..br_len {
            let (pa, pb) = brackets[b];
            if xs[pa] <= mid && mid <= xs[pb] {
                overlaps = true;
                break;
            }
        }
        if !overlaps {
            brackets[br_len] = (cand.ia, cand.ib);
            br_len += 1;
        }
    }

    let mut cliffs = [CliffRec {
        x: 0.0,
        is_jump: false,
        left_val: 0.0,
        right_val: 0.0,
        jump: 0.0,
        left_slope: 0.0,
        right_slope: 0.0,
        slope_change: 0.0,
    }; MAX_CLIFFS_CAP];
    let mut cliffs_len: usize = 0;

    for b in 0..br_len {
        let (ia, ib) = brackets[b];
        let mut x0 = xs[ia];
        let mut x4 = xs[ib];
        let mut y0 = ys[ia];
        let mut y4 = ys[ib];
        let mut x2 = 0.5 * (x0 + x4);
        let mut y2 = eval_fn_spec(fn_kind, fn_params, x2);
        if !y2.is_finite() {
            return ERR_NAN_INF;
        }
        evals += 1;

        let mut init_diff: Option<f64> = None;
        let mut outer_ref: Option<f64> = None;
        let mut step: usize = 0;
        let mut aborted = false;

        while (x4 - x0) > tol && step < 128 {
            let x1 = 0.5 * (x0 + x2);
            let x3 = 0.5 * (x2 + x4);
            if x1 <= x0 || x1 >= x2 || x3 <= x2 || x3 >= x4 {
                break; // ULP resolution floor reached
            }
            let y1 = eval_fn_spec(fn_kind, fn_params, x1);
            let y3 = eval_fn_spec(fn_kind, fn_params, x3);
            if !y1.is_finite() || !y3.is_finite() {
                return ERR_NAN_INF;
            }
            evals += 2;
            let q = 0.25 * (x4 - x0);
            let d0 = (y1 - y0) / q;
            let d1 = (y2 - y1) / q;
            let d2 = (y3 - y2) / q;
            let d3 = (y4 - y3) / q;
            let od = (d3 - d0).abs();

            if step == 0 {
                init_diff = Some(od);
            } else if step == 4 {
                if let Some(idiff) = init_diff {
                    if idiff != 0.0
                        && od < 0.22 * idiff
                        && d0.abs().max(d1.abs()).max(d2.abs()).max(d3.abs())
                            < 3.0 * (d0.abs() + d3.abs() + 1e-9)
                    {
                        aborted = true;
                        break;
                    }
                }
            }
            if outer_ref.is_none() && (x4 - x0) <= 32.0 * tol {
                outer_ref = Some(od);
            }
            let g0 = (d1 - d0).abs();
            let g1 = (d2 - d1).abs();
            let g2 = (d3 - d2).abs();
            if g0 >= g1 && g0 >= g2 {
                x4 = x2;
                y4 = y2;
                x2 = x1;
                y2 = y1;
            } else if g1 >= g2 {
                x0 = x1;
                y0 = y1;
                x4 = x3;
                y4 = y3;
            } else {
                x0 = x2;
                y0 = y2;
                x2 = x3;
                y2 = y3;
            }
            step += 1;
        }
        if aborted {
            continue;
        }
        let x1 = 0.5 * (x0 + x2);
        let x3 = 0.5 * (x2 + x4);
        let y1 = eval_fn_spec(fn_kind, fn_params, x1);
        let y3 = eval_fn_spec(fn_kind, fn_params, x3);
        if !y1.is_finite() || !y3.is_finite() {
            return ERR_NAN_INF;
        }
        evals += 2;
        let q = (0.25 * (x4 - x0)).max(1e-15);
        let ds = [(y1 - y0) / q, (y2 - y1) / q, (y3 - y2) / q, (y4 - y3) / q];
        let ads = [ds[0].abs(), ds[1].abs(), ds[2].abs(), ds[3].abs()];
        let mut tmp4 = [0.0; 4];
        let med_d = median_scratch(&ads, &mut tmp4);
        let max_d = ads[0].max(ads[1]).max(ads[2]).max(ads[3]);
        let outer_diff = (ds[3] - ds[0]).abs();
        let med_ds = median_scratch(&ds, &mut tmp4);
        let jump_est = (y4 - y0) - med_ds * (x4 - x0);
        let is_jump = max_d > 4.0 * med_d.max(1e-9)
            && jump_est.abs() > (2.0 * med_d * (x4 - x0)).max(1e-5);
        let outer_ok = match outer_ref {
            None => true,
            Some(oref) => oref <= 1e-12 || (outer_diff / oref) > 0.30,
        };
        let is_kink = !is_jump && outer_diff > 1e-5 && outer_ok;
        let cx = 0.5 * (x0 + x4);
        let mut dup = false;
        for p in 0..cliffs_len {
            if (cx - cliffs[p].x).abs() <= 4.0 * tol {
                dup = true;
                break;
            }
        }
        if (is_jump || is_kink) && !dup && cliffs_len < MAX_CLIFFS_CAP {
            cliffs[cliffs_len] = CliffRec {
                x: cx,
                is_jump,
                left_val: y0,
                right_val: y4,
                jump: if is_jump { jump_est } else { 0.0 },
                left_slope: ds[0],
                right_slope: ds[3],
                slope_change: ds[3] - ds[0],
            };
            cliffs_len += 1;
        }
    }

    // Sort detected cliffs ascending by x
    for i in 1..cliffs_len {
        let key = cliffs[i];
        let mut j = i;
        while j > 0 && cliffs[j - 1].x > key.x {
            cliffs[j] = cliffs[j - 1];
            j -= 1;
        }
        cliffs[j] = key;
    }
    if cliffs_len > max_c {
        cliffs_len = max_c;
    }

    let mut best_x = 0.0;
    let mut best_v = 0.0;
    if optimize {
        let mut bi0 = 0;
        for i in 1..=m {
            if ys[i] > ys[bi0] {
                bi0 = i;
            }
        }
        best_x = xs[bi0];
        best_v = ys[bi0];

        for k in 0..cliffs_len {
            let cx = cliffs[k].x;
            let pts = [(cx - tol).max(lo), cx, (cx + tol).min(hi)];
            for &pt in &pts {
                let v = eval_fn_spec(fn_kind, fn_params, pt);
                if !v.is_finite() {
                    return ERR_NAN_INF;
                }
                evals += 1;
                if v > best_v {
                    best_x = pt;
                    best_v = v;
                }
            }
        }

        let mut knots = [0.0; MAX_CLIFFS_CAP + 2];
        knots[0] = lo;
        for k in 0..cliffs_len {
            knots[k + 1] = cliffs[k].x;
        }
        knots[cliffs_len + 1] = hi;

        for k in 0..=cliffs_len {
            let seg_lo = (knots[k] + tol).min(hi);
            let seg_hi = (knots[k + 1] - tol).max(lo);
            if seg_hi - seg_lo <= 2.0 * tol {
                continue;
            }
            let mut has_idx = false;
            let mut first_idx = 0;
            let mut last_idx = 0;
            let mut bi = 0;
            for i in 0..=m {
                if xs[i] >= seg_lo && xs[i] <= seg_hi {
                    if !has_idx {
                        has_idx = true;
                        first_idx = i;
                        bi = i;
                    } else if ys[i] > ys[bi] {
                        bi = i;
                    }
                    last_idx = i;
                }
            }
            let (mut ga, mut gb) = if has_idx {
                let a = if bi == first_idx {
                    seg_lo
                } else {
                    seg_lo.max(xs[bi - 1])
                };
                let b = if bi == last_idx {
                    seg_hi
                } else {
                    seg_hi.min(xs[bi + 1])
                };
                (a, b)
            } else {
                (seg_lo, seg_hi)
            };

            let mut cp = gb - PHI * (gb - ga);
            let mut dp_pt = ga + PHI * (gb - ga);
            let mut fc = eval_fn_spec(fn_kind, fn_params, cp);
            let mut fd = eval_fn_spec(fn_kind, fn_params, dp_pt);
            if !fc.is_finite() || !fd.is_finite() {
                return ERR_NAN_INF;
            }
            evals += 2;
            let mut g_iter = 0usize;
            while (gb - ga) > tol && g_iter < 128 {
                if fc < fd {
                    ga = cp;
                    cp = dp_pt;
                    fc = fd;
                    dp_pt = ga + PHI * (gb - ga);
                    if dp_pt >= gb {
                        break;
                    }
                    fd = eval_fn_spec(fn_kind, fn_params, dp_pt);
                    if !fd.is_finite() {
                        return ERR_NAN_INF;
                    }
                    evals += 1;
                } else {
                    gb = dp_pt;
                    dp_pt = cp;
                    fd = fc;
                    cp = gb - PHI * (gb - ga);
                    if cp <= ga {
                        break;
                    }
                    fc = eval_fn_spec(fn_kind, fn_params, cp);
                    if !fc.is_finite() {
                        return ERR_NAN_INF;
                    }
                    evals += 1;
                }
                g_iter += 1;
            }
            let xm = 0.5 * (ga + gb);
            let vm = eval_fn_spec(fn_kind, fn_params, xm);
            if !vm.is_finite() {
                return ERR_NAN_INF;
            }
            evals += 1;
            if vm > best_v {
                best_x = xm;
                best_v = vm;
            }
        }
    }

    if !best_x.is_finite() || !best_v.is_finite() {
        return ERR_NAN_INF;
    }

    out_summary[0] = cliffs_len as f64;
    out_summary[1] = evals as f64;
    out_summary[2] = if optimize { 1.0 } else { 0.0 };
    out_summary[3] = best_x;
    out_summary[4] = best_v;

    let write_c = cliffs_len.min(out_cap);
    for k in 0..write_c {
        let c = cliffs[k];
        let base = k * 8;
        out_cliffs[base] = c.x;
        out_cliffs[base + 1] = if c.is_jump { 1.0 } else { 0.0 };
        out_cliffs[base + 2] = c.left_val;
        out_cliffs[base + 3] = c.right_val;
        out_cliffs[base + 4] = c.jump;
        out_cliffs[base + 5] = c.left_slope;
        out_cliffs[base + 6] = c.right_slope;
        out_cliffs[base + 7] = c.slope_change;
    }
    0
}

pub fn dispatch_neg_price(
    prices: &[f64],
    power_kw: f64,
    battery_kwh: f64,
    min_run_slots: i32,
    fee_per_kwh: f64,
    slot_hours: f64,
    price_scale: f64,
    compute_rev_per_kwh: f64,
    startup_cost: f64,
    discharge_eff: f64,
    max_soc_steps: i32,
    out_summary: &mut [f64],
    out_schedule: &mut [u8],
    scratch: &mut [u8],
) -> i32 {
    if out_summary.len() < 16 || out_schedule.len() < prices.len() {
        return ERR_INVALID_ARG;
    }
    if !power_kw.is_finite()
        || !battery_kwh.is_finite()
        || !fee_per_kwh.is_finite()
        || !slot_hours.is_finite()
        || !price_scale.is_finite()
        || !compute_rev_per_kwh.is_finite()
        || !startup_cost.is_finite()
        || !discharge_eff.is_finite()
        || !is_finite_slice(prices)
    {
        return ERR_NAN_INF;
    }
    if power_kw < 0.0
        || battery_kwh < 0.0
        || fee_per_kwh < 0.0
        || slot_hours <= 0.0
        || price_scale <= 0.0
        || compute_rev_per_kwh < 0.0
        || startup_cost < 0.0
        || discharge_eff < 0.0
        || discharge_eff > 1.0
        || min_run_slots < 1
        || max_soc_steps < 1
    {
        return ERR_INVALID_ARG;
    }

    let n = prices.len();
    for v in out_summary[..16].iter_mut() {
        *v = 0.0;
    }
    if n == 0 {
        return 0;
    }
    if min_run_slots as usize > MAX_MIN_RUN || max_soc_steps as usize > MAX_SOC_STEPS {
        return ERR_DIM_LIMIT;
    }

    let m_run = (min_run_slots as usize).max(1);
    let slot_kwh = power_kw * slot_hours;
    let soc_max = if battery_kwh > 0.0 && slot_kwh > 0.0 {
        let cap = max_soc_steps as usize;
        let ratio = round_ties_even_f64((battery_kwh / slot_kwh).min((cap as f64) + 1.0)) as usize;
        ratio.max(1).min(cap)
    } else {
        0
    };
    let step_kwh = if soc_max > 0 {
        battery_kwh / (soc_max as f64)
    } else {
        0.0
    };
    let n_soc = soc_max + 1;
    let n_st = match (m_run + 1).checked_mul(n_soc) {
        Some(v) if v <= 65535 => v,
        _ => return ERR_DIM_LIMIT,
    };
    let total_cells = match n.checked_mul(n_st) {
        Some(v) => v,
        None => return ERR_OVERFLOW,
    };

    let mut sc = ScratchCursor::new(scratch);
    let b_st = match sc.alloc_u16(total_cells) {
        Some(v) => v,
        None => return ERR_OOM,
    };
    let b_md = match sc.alloc_u8(total_cells) {
        Some(v) => v,
        None => return ERR_OOM,
    };
    let dp_f = match sc.alloc_f64(n_st) {
        Some(v) => v,
        None => return ERR_OOM,
    };
    let nxt_f = match sc.alloc_f64(n_st) {
        Some(v) => v,
        None => return ERR_OOM,
    };
    let dp_i = match sc.alloc_i64(n_st) {
        Some(v) => v,
        None => return ERR_OOM,
    };
    let nxt_i = match sc.alloc_i64(n_st) {
        Some(v) => v,
        None => return ERR_OOM,
    };
    let med_tmp = match sc.alloc_f64(n) {
        Some(v) => v,
        None => return ERR_OOM,
    };

    // Determine whether exact i64 fixed-point (1e-9 units) is strictly overflow-free across all N slots
    let mut max_step_abs = startup_cost;
    for &raw_p in prices {
        let p = raw_p * price_scale;
        let c1 = (step_kwh * (p + fee_per_kwh)).abs();
        let c2 = (step_kwh * (discharge_eff * p - fee_per_kwh)).abs();
        let c3 = (slot_kwh * (compute_rev_per_kwh - p - fee_per_kwh)).abs() + startup_cost;
        let rem = (slot_kwh - discharge_eff * step_kwh).max(0.0);
        let c4 = (slot_kwh * compute_rev_per_kwh - rem * (p + fee_per_kwh)).abs() + startup_cost;
        max_step_abs = max_step_abs.max(c1).max(c2).max(c3).max(c4);
    }
    let use_fixed_point =
        max_step_abs.is_finite() && (max_step_abs * FP_SCALE * ((n as f64) + 4.0)) < 2.0e18;

    const NEG_INF_I64: i64 = i64::MIN / 4;
    for v in dp_f.iter_mut() {
        *v = f64::NEG_INFINITY;
    }
    dp_f[0] = 0.0;
    if use_fixed_point {
        for v in dp_i.iter_mut() {
            *v = NEG_INF_I64;
        }
        dp_i[0] = 0;
    }

    let mut states_eval: usize = 0;
    let rem_batt = (slot_kwh - discharge_eff * step_kwh).max(0.0);

    for (t, &raw_p) in prices.iter().enumerate() {
        let p = raw_p * price_scale;
        let chg_f = -step_kwh * (p + fee_per_kwh);
        let dis_f = step_kwh * (discharge_eff * p - fee_per_kwh);
        let gc_base_f = slot_kwh * (compute_rev_per_kwh - p - fee_per_kwh);
        let bc_base_f = slot_kwh * compute_rev_per_kwh - rem_batt * (p + fee_per_kwh);
        if !p.is_finite()
            || !chg_f.is_finite()
            || !dis_f.is_finite()
            || !gc_base_f.is_finite()
            || !bc_base_f.is_finite()
        {
            return ERR_NAN_INF;
        }

        let (chg_i, dis_i, gc_base_i, bc_base_i) = if use_fixed_point {
            (
                round_ties_even_f64(chg_f * FP_SCALE) as i64,
                round_ties_even_f64(dis_f * FP_SCALE) as i64,
                round_ties_even_f64(gc_base_f * FP_SCALE) as i64,
                round_ties_even_f64(bc_base_f * FP_SCALE) as i64,
            )
        } else {
            (0, 0, 0, 0)
        };

        for v in nxt_f.iter_mut() {
            *v = f64::NEG_INFINITY;
        }
        if use_fixed_point {
            for v in nxt_i.iter_mut() {
                *v = NEG_INF_I64;
            }
        }
        let row_off = t * n_st;
        let row_bs = &mut b_st[row_off..row_off + n_st];
        let row_bm = &mut b_md[row_off..row_off + n_st];
        for v in row_bs.iter_mut() {
            *v = u16::MAX;
        }
        for v in row_bm.iter_mut() {
            *v = 0;
        }

        for r in 0..=m_run {
            let base = r * n_soc;
            let can_off = r == 0 || r == m_run;
            let nr_on = if r + 1 >= m_run { m_run } else { r + 1 };
            let sc_f = if r == 0 { startup_cost } else { 0.0 };
            let sc_i = if r == 0 && use_fixed_point {
                round_ties_even_f64(startup_cost * FP_SCALE) as i64
            } else {
                0
            };
            let on_base = nr_on * n_soc;

            for s in 0..n_soc {
                let src = base + s;
                let cur_f = dp_f[src];
                if cur_f == f64::NEG_INFINITY {
                    continue;
                }
                states_eval += 1;
                let cur_i = dp_i[src];

                // Update helper macros inline
                macro_rules! relax {
                    ($dst:expr, $df:expr, $di:expr, $mode:expr) => {{
                        let d: usize = $dst;
                        let vf = cur_f + $df;
                        if !vf.is_finite() {
                            return ERR_NAN_INF;
                        }
                        if vf > nxt_f[d] {
                            nxt_f[d] = vf;
                            if !use_fixed_point {
                                row_bs[d] = src as u16;
                                row_bm[d] = $mode;
                            }
                        }
                        if use_fixed_point && cur_i > NEG_INF_I64 {
                            let vi = cur_i.saturating_add($di);
                            if vi > nxt_i[d] {
                                nxt_i[d] = vi;
                                row_bs[d] = src as u16;
                                row_bm[d] = $mode;
                            }
                        }
                    }};
                }

                if can_off {
                    relax!(s, 0.0, 0, 0); // IDLE
                    if s < soc_max {
                        relax!(s + 1, chg_f, chg_i, 1); // CHARGE
                    }
                    if s > 0 {
                        relax!(s - 1, dis_f, dis_i, 2); // DISCHARGE
                    }
                }
                relax!(on_base + s, gc_base_f - sc_f, gc_base_i - sc_i, 3); // GRID_COMPUTE
                if s > 0 && step_kwh > 0.0 {
                    relax!(on_base + s - 1, bc_base_f - sc_f, bc_base_i - sc_i, 4); // BATT_COMPUTE
                }
            }
        }
        dp_f.copy_from_slice(nxt_f);
        if use_fixed_point {
            dp_i.copy_from_slice(nxt_i);
        }
    }

    let mut best_f = f64::NEG_INFINITY;
    let mut best_i = NEG_INF_I64;
    let mut cur_idx_f = 0usize;
    let mut cur_idx_i = 0usize;

    for &r in &[0usize, m_run] {
        let base = r * n_soc;
        for s in 0..n_soc {
            let idx = base + s;
            if dp_f[idx] > best_f {
                best_f = dp_f[idx];
                cur_idx_f = idx;
            }
            if use_fixed_point && dp_i[idx] > best_i {
                best_i = dp_i[idx];
                cur_idx_i = idx;
            }
        }
    }

    let mut cur_idx = if use_fixed_point { cur_idx_i } else { cur_idx_f };
    let mut t = n;
    while t > 0 {
        t -= 1;
        let row_off = t * n_st;
        let mode = b_md[row_off + cur_idx];
        let prev = b_st[row_off + cur_idx];
        out_schedule[t] = mode;
        if (prev as usize) >= n_st {
            return ERR_OVERFLOW;
        }
        cur_idx = prev as usize;
    }

    // Floating-point replay verification of the chosen schedule
    let mut replay_f = 0.0_f64;
    let mut prev_on = false;
    for (t_idx, &raw_p) in prices.iter().enumerate() {
        let p = raw_p * price_scale;
        let md = out_schedule[t_idx];
        let sc = if !prev_on { startup_cost } else { 0.0 };
        match md {
            0 => prev_on = false,
            1 => {
                replay_f -= step_kwh * (p + fee_per_kwh);
                prev_on = false;
            }
            2 => {
                replay_f += step_kwh * (discharge_eff * p - fee_per_kwh);
                prev_on = false;
            }
            3 => {
                replay_f += slot_kwh * (compute_rev_per_kwh - p - fee_per_kwh) - sc;
                prev_on = true;
            }
            4 => {
                replay_f += slot_kwh * compute_rev_per_kwh - rem_batt * (p + fee_per_kwh) - sc;
                prev_on = true;
            }
            _ => {}
        }
        if !replay_f.is_finite() {
            return ERR_NAN_INF;
        }
    }

    // Greedy baseline (exact parity with Python atom_kernel.py lines 232-243)
    for i in 0..n {
        med_tmp[i] = prices[i] * price_scale;
    }
    med_tmp[..n].sort_unstable_by(|a, b| a.total_cmp(b));
    let med_p = if (n & 1) == 1 {
        med_tmp[n >> 1]
    } else {
        0.5 * (med_tmp[(n >> 1) - 1] + med_tmp[n >> 1])
    };
    let mut g_prof = 0.0_f64;
    let mut g_r = 0usize;
    let mut g_s = 0usize;
    for (t_idx, &raw_p) in prices.iter().enumerate() {
        let p = raw_p * price_scale;
        let gc_val =
            slot_kwh * (compute_rev_per_kwh - p - fee_per_kwh) - if g_r == 0 { startup_cost } else { 0.0 };
        if !gc_val.is_finite() {
            return ERR_NAN_INF;
        }
        if (0 < g_r && g_r < m_run)
            || (((g_r == 0 && (n - t_idx) >= m_run) || g_r == m_run) && gc_val > 0.0)
        {
            g_prof += gc_val;
            g_r = if g_r + 1 >= m_run { m_run } else { g_r + 1 };
        } else {
            g_r = 0;
            if g_s < soc_max && (p < -fee_per_kwh || p < med_p * 0.85) {
                g_prof -= step_kwh * (p + fee_per_kwh);
                g_s += 1;
            } else if g_s > 0 && (discharge_eff * p - fee_per_kwh) > (med_p * 0.95).max(0.0) {
                g_prof += step_kwh * (discharge_eff * p - fee_per_kwh);
                g_s -= 1;
            }
        }
    }

    let mut counts = [0u32; 5];
    let mut harvested = 0.0_f64;
    let mut neg_tot = 0u32;
    let mut neg_cap = 0u32;
    for (t_idx, &raw_p) in prices.iter().enumerate() {
        let md = out_schedule[t_idx] as usize;
        if md < 5 {
            counts[md] += 1;
        }
        if raw_p < 0.0 {
            neg_tot += 1;
            if md == 1 || md == 3 {
                neg_cap += 1;
            }
        }
        if md == 3 {
            harvested += slot_kwh;
        } else if md == 1 {
            harvested += step_kwh;
        }
    }

    let fp_val = if use_fixed_point {
        (best_i as f64) * FP_INV
    } else {
        best_f
    };
    let fp_diff = (best_f - fp_val).abs().max((best_f - replay_f).abs());
    if !best_f.is_finite()
        || !replay_f.is_finite()
        || !g_prof.is_finite()
        || !harvested.is_finite()
        || !fp_val.is_finite()
        || !fp_diff.is_finite()
    {
        return ERR_NAN_INF;
    }

    out_summary[0] = replay_f;
    out_summary[1] = g_prof;
    out_summary[2] = replay_f - g_prof;
    out_summary[3] = harvested;
    out_summary[4] = neg_tot as f64;
    out_summary[5] = neg_cap as f64;
    out_summary[6] = states_eval as f64;
    out_summary[7] = if use_fixed_point && fp_diff <= 1e-4_f64.max(1e-8 * replay_f.abs()) {
        1.0
    } else {
        0.0
    };
    out_summary[8] = fp_val;
    out_summary[9] = fp_diff;
    for i in 0..5 {
        out_summary[10 + i] = counts[i] as f64;
    }
    out_summary[15] = best_f;
    0
}

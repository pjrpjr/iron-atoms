//! WASM-A4: Ville-Valid Two-Sample E-Process & Multi-Word POPCNT Hosking-Wallis PWM-GPD EVT Shield.

use crate::arena::ScratchCursor;
use crate::math::{
    exp_f64, is_finite_slice, ln_f64, mean_std, pow_f64, quantile_sorted, round_4dp, sort_f64_total,
    sqrt_f64,
};

pub const ERR_OOM: i32 = -2;
pub const ERR_INVALID_ARG: i32 = -3;
pub const ERR_NAN_INF: i32 = -4;
pub const ERR_OVERFLOW: i32 = -5;
pub const ERR_DIM_LIMIT: i32 = -6;

pub const MAX_ASSETS: usize = 256;

#[inline]
fn fit_gpd_pwm_sorted(xs: &[f64]) -> (f64, f64) {
    let k = xs.len();
    if k <= 1 {
        return (0.0, if k == 1 { xs[0].max(1e-9) } else { 1e-9 });
    }
    let inv_k = 1.0 / (k as f64);
    let mut sum0 = 0.0;
    let mut sum1 = 0.0;
    for (i, &x) in xs.iter().enumerate() {
        sum0 += x;
        sum1 += (1.0 - ((i as f64) + 0.65) * inv_k) * x;
    }
    let a0 = sum0 * inv_k;
    let a1 = sum1 * inv_k;
    let denom = a0 - 2.0 * a1;
    if denom.abs() < 1e-12 {
        return (0.0, a0.max(1e-9));
    }
    let xi = (2.0 - a0 / denom).clamp(-0.45, 0.75);
    let beta = ((2.0 * a0 * a1) / denom).max(1e-9);
    (xi, beta)
}

#[allow(clippy::too_many_arguments)]
pub fn eprocess_regime_break(
    series: &[f64],
    alpha: f64,
    baseline_window: i32,
    tau: f64,
    min_gap: i32,
    use_known: bool,
    known_mu: f64,
    known_sigma: f64,
    out_summary: &mut [f64],
    out_breaks: &mut [i32],
    out_segments: &mut [f64],
) -> i32 {
    if out_summary.len() < 9 {
        return ERR_INVALID_ARG;
    }
    if !alpha.is_finite() || !tau.is_finite() || !is_finite_slice(series) {
        return ERR_NAN_INF;
    }
    if use_known && (!known_mu.is_finite() || !known_sigma.is_finite()) {
        return ERR_NAN_INF;
    }
    if use_known && known_sigma < 0.0 {
        return ERR_INVALID_ARG;
    }
    if !(alpha > 0.0 && alpha < 1.0) || tau <= 0.0 || min_gap < 1 || series.len() < 6 {
        return ERR_INVALID_ARG;
    }

    let n = series.len();
    let (bw, mu0_fixed, sigma0, two_sample) = if use_known {
        (0usize, known_mu, known_sigma.max(1e-9), false)
    } else {
        let bw_clamped = baseline_window.min((n / 2) as i32).max(4) as usize;
        let (mu0, sd0) = mean_std(&series[..bw_clamped]);
        if !mu0.is_finite() || !sd0.is_finite() {
            return ERR_NAN_INF;
        }
        let df_corr = if bw_clamped > 3 {
            sqrt_f64(((bw_clamped - 1) as f64) / ((bw_clamped - 3) as f64).max(1.0))
        } else {
            1.5
        };
        (bw_clamped, mu0, (sd0 * df_corr).max(1e-9), true)
    };

    let inv_sig = 1.0 / sigma0;
    let tau2 = tau * tau;
    let thresh_log = ln_f64(1.0 / alpha);
    let thresh_det = ln_f64(2.0 * ((n - bw).max(1) as f64) / alpha);

    let mut s_glob = 0.0_f64;
    let mut t_cnt = 0usize;
    let mut s_pos = 0.0_f64;
    let mut s_neg = 0.0_f64;
    let lam_det = 0.65_f64;
    let drift_det = 0.5 * 0.65 * 0.65;
    let mut mu_cur = mu0_fixed;
    let mut max_log_e = 0.0_f64;
    let mut first_rej_idx: i32 = -1;
    let mut n_breaks: usize = 0;
    let mut last_break: isize = (bw as isize) - (min_gap as isize);
    let inv_bw = if two_sample { 1.0 / (bw as f64) } else { 0.0 };

    // First pass: detect breaks and optionally record segment stats
    let seg_cap = out_segments.len() / 5;
    let mut seg_start = 0usize;
    let mut n_segs = 0usize;

    for t in bw..n {
        let xt = series[t];
        s_glob += (xt - mu0_fixed) * inv_sig;
        t_cnt += 1;
        let tf = t_cnt as f64;
        let v_eff = if two_sample { tf + tf * tf * inv_bw } else { tf };
        let denom = 1.0 + tau2 * v_eff;
        let cur_log_e = 0.5 * ((tau2 * s_glob * s_glob) / denom - ln_f64(denom));
        if cur_log_e > max_log_e {
            max_log_e = cur_log_e;
        }
        if first_rej_idx < 0 && cur_log_e >= thresh_log {
            first_rej_idx = t as i32;
        }

        let zl = ((xt - mu_cur) * inv_sig).clamp(-8.0, 8.0);
        s_pos = (s_pos + lam_det * zl - drift_det).max(0.0);
        s_neg = (s_neg - lam_det * zl - drift_det).max(0.0);
        if (s_pos >= thresh_det || s_neg >= thresh_det) && ((t as isize) - last_break) >= (min_gap as isize) {
            if n_breaks < out_breaks.len() {
                out_breaks[n_breaks] = t as i32;
            }
            if n_segs < seg_cap && t > seg_start {
                let (sm, ss) = mean_std(&series[seg_start..t]);
                let b = n_segs * 5;
                out_segments[b] = seg_start as f64;
                out_segments[b + 1] = t as f64;
                out_segments[b + 2] = (t - seg_start) as f64;
                out_segments[b + 3] = sm;
                out_segments[b + 4] = ss;
                n_segs += 1;
            }
            seg_start = t;
            n_breaks += 1;
            last_break = t as isize;
            s_pos = 0.0;
            s_neg = 0.0;
            let w0 = t.saturating_sub(7);
            let win = &series[w0..=t];
            let mut wsum = 0.0;
            for &wv in win {
                wsum += wv;
            }
            mu_cur = wsum / (win.len() as f64);
        }
    }
    if n_segs < seg_cap && n > seg_start {
        let (sm, ss) = mean_std(&series[seg_start..n]);
        let b = n_segs * 5;
        out_segments[b] = seg_start as f64;
        out_segments[b + 1] = n as f64;
        out_segments[b + 2] = (n - seg_start) as f64;
        out_segments[b + 3] = sm;
        out_segments[b + 4] = ss;
    }

    if !max_log_e.is_finite() {
        return ERR_NAN_INF;
    }
    let max_e = exp_f64(max_log_e.min(700.0));
    out_summary[0] = n as f64;
    out_summary[1] = bw as f64;
    out_summary[2] = mu0_fixed;
    out_summary[3] = sigma0;
    out_summary[4] = if first_rej_idx >= 0 { 1.0 } else { 0.0 };
    out_summary[5] = first_rej_idx as f64;
    out_summary[6] = max_log_e;
    out_summary[7] = max_e;
    out_summary[8] = n_breaks as f64;
    0
}

#[allow(clippy::too_many_arguments)]
pub fn evt_contagion_shield(
    losses: &[f64],
    m_assets: i32,
    n_obs: i32,
    threshold_q: f64,
    alpha: f64,
    contagion_boost: f64,
    hedge_budget: f64,
    out_summary: &mut [f64],
    out_assets: &mut [f64],
    out_dep: &mut [f64],
    scratch: &mut [u8],
) -> i32 {
    if m_assets <= 0 || n_obs < 12 {
        return ERR_INVALID_ARG;
    }
    let m = m_assets as usize;
    let n = n_obs as usize;
    if m > MAX_ASSETS {
        return ERR_DIM_LIMIT;
    }
    let total_losses = match m.checked_mul(n) {
        Some(v) => v,
        None => return ERR_OVERFLOW,
    };
    let dep_len = match m.checked_mul(m) {
        Some(v) => v,
        None => return ERR_OVERFLOW,
    };
    let assets_len = match m.checked_mul(9) {
        Some(v) => v,
        None => return ERR_OVERFLOW,
    };
    if losses.len() != total_losses
        || out_summary.len() < 5
        || out_assets.len() < assets_len
        || out_dep.len() < dep_len
    {
        return ERR_INVALID_ARG;
    }
    if !threshold_q.is_finite()
        || !alpha.is_finite()
        || !contagion_boost.is_finite()
        || !hedge_budget.is_finite()
        || !is_finite_slice(losses)
    {
        return ERR_NAN_INF;
    }
    if !(threshold_q > 0.0 && threshold_q < 1.0)
        || !(alpha > 0.0 && alpha < 1.0)
        || contagion_boost < 0.0
    {
        return ERR_INVALID_ARG;
    }

    let words = (n + 63) / 64;
    let mask_words_total = match m.checked_mul(words) {
        Some(v) => v,
        None => return ERR_OVERFLOW,
    };

    let mut sc = ScratchCursor::new(scratch);
    let sxs = match sc.alloc_f64(n) { Some(v) => v, None => return ERR_OOM };
    let exc = match sc.alloc_f64(n) { Some(v) => v, None => return ERR_OOM };
    let masks = match sc.alloc_u64(mask_words_total) { Some(v) => v, None => return ERR_OOM };
    let inv_cnts = match sc.alloc_f64(m) { Some(v) => v, None => return ERR_OOM };
    let es_vals = match sc.alloc_f64(m) { Some(v) => v, None => return ERR_OOM };
    let inflow_sums = match sc.alloc_f64(m) { Some(v) => v, None => return ERR_OOM };
    let scores = match sc.alloc_f64(m) { Some(v) => v, None => return ERR_OOM };

    let inv_tail_alpha = 1.0 / (1.0 - alpha).max(1e-9);
    let inv_n = 1.0 / (n as f64);

    for k in 0..m {
        let xs = &losses[k * n..(k + 1) * n];
        sxs.copy_from_slice(xs);
        sort_f64_total(sxs);
        let u = quantile_sorted(sxs, threshold_q);
        let emp_var = quantile_sorted(sxs, alpha);

        let mslice = &mut masks[k * words..(k + 1) * words];
        let mut nu = 0usize;
        for (t, &x) in xs.iter().enumerate() {
            if x > u {
                mslice[t >> 6] |= 1u64 << (t & 63);
                nu += 1;
            }
        }
        inv_cnts[k] = 1.0 / ((if nu > 0 { nu } else { 1 }) as f64);

        let (xi, beta) = if nu > 0 {
            for j in 0..nu {
                exc[j] = sxs[n - nu + j] - u;
            }
            fit_gpd_pwm_sorted(&exc[..nu])
        } else {
            fit_gpd_pwm_sorted(&[])
        };

        let ratio = ((nu as f64) * inv_n * inv_tail_alpha).max(1e-9);
        let mut var_a = if xi.abs() < 1e-6 {
            u + beta * ln_f64(ratio)
        } else {
            u + (beta / xi) * (pow_f64(ratio, xi) - 1.0)
        };
        if var_a < emp_var {
            var_a = emp_var;
        }
        let mut es_a = (var_a + beta - xi * u) / (1.0 - xi).max(0.2);
        if es_a < var_a {
            es_a = var_a;
        }
        if !var_a.is_finite() || !es_a.is_finite() {
            return ERR_NAN_INF;
        }
        es_vals[k] = es_a;

        let abase = k * 9;
        out_assets[abase] = u;
        out_assets[abase + 1] = nu as f64;
        out_assets[abase + 2] = xi;
        out_assets[abase + 3] = beta;
        out_assets[abase + 4] = var_a;
        out_assets[abase + 5] = es_a;
    }

    // Upper-triangle multi-word POPCNT tail-dependence matrix
    for i in 0..m {
        out_dep[i * m + i] = 1.0;
        let mi = &masks[i * words..(i + 1) * words];
        let ici = inv_cnts[i];
        for j in (i + 1)..m {
            let mj = &masks[j * words..(j + 1) * words];
            let mut both = 0u32;
            for w in 0..words {
                both += (mi[w] & mj[w]).count_ones();
            }
            let bf = both as f64;
            let lij = round_4dp(bf * ici);
            let lji = round_4dp(bf * inv_cnts[j]);
            out_dep[i * m + j] = lij;
            out_dep[j * m + i] = lji;
            inflow_sums[j] += lij;
            inflow_sums[i] += lji;
        }
    }

    let inv_m = 1.0 / (m.saturating_sub(1).max(1) as f64);
    let mut unhedged = 0.0_f64;
    let mut max_sc = 0.0_f64;
    let mut top_idx = 0usize;
    let mut top_score = f64::NEG_INFINITY;

    for i in 0..m {
        let avg_lam = inflow_sums[i] * inv_m;
        let amp_es = es_vals[i] * (1.0 + contagion_boost * avg_lam);
        if !amp_es.is_finite() {
            return ERR_NAN_INF;
        }
        let sc_v = amp_es.max(0.0);
        scores[i] = sc_v;
        unhedged += sc_v;
        if sc_v > max_sc {
            max_sc = sc_v;
        }
        if sc_v > top_score {
            top_score = sc_v;
            top_idx = i;
        }
        let abase = i * 9;
        out_assets[abase + 6] = avg_lam;
        out_assets[abase + 7] = amp_es;
    }

    let hb = hedge_budget.clamp(0.0, 0.95);
    // Scale-invariant normalization prevents score^2 overflow (Inf/Inf -> NaN -> 0.85) on huge losses
    let mut norm_sq_sum = 0.0_f64;
    if max_sc > 0.0 {
        let inv_max = 1.0 / max_sc;
        for i in 0..m {
            let sn = scores[i] * inv_max;
            norm_sq_sum += sn * sn;
        }
    }
    let mut hedged = 0.0_f64;
    for i in 0..m {
        let cov = if max_sc > 0.0 && norm_sq_sum > 0.0 {
            let sn = scores[i] / max_sc;
            (hb * (m as f64) * (sn * sn) / norm_sq_sum).min(0.85)
        } else {
            0.0
        };
        out_assets[i * 9 + 8] = cov;
        hedged += scores[i] * (1.0 - cov);
    }

    let red_pct = (1.0 - hedged / unhedged.max(1e-9)) * 100.0;
    if !unhedged.is_finite() || !hedged.is_finite() || !red_pct.is_finite() {
        return ERR_NAN_INF;
    }
    out_summary[0] = unhedged;
    out_summary[1] = hedged;
    out_summary[2] = red_pct;
    out_summary[3] = top_idx as f64;
    out_summary[4] = hb;
    0
}

//! Pure-core IEEE-754 floating-point math & statistics helpers (#![no_std], zero crates).

const LN2_HI: f64 = 0.6931471803691238;
const LN2_LO: f64 = 1.9082149292705877e-10;
const INV_LN2: f64 = 1.4426950408889634;
const SQRT2: f64 = 1.4142135623730951;
const TWO_54: f64 = 18014398509481984.0; // 2^54
const TWO_M27: f64 = 7.450580596923828e-9; // 2^-27
const SIGN_MASK: u64 = 1u64 << 63;

#[inline]
pub fn is_finite_slice(xs: &[f64]) -> bool {
    let mut i = 0;
    while i < xs.len() {
        if !xs[i].is_finite() {
            return false;
        }
        i += 1;
    }
    true
}

#[inline]
pub fn trunc_f64(x: f64) -> f64 {
    let b = x.to_bits();
    let e = ((b >> 52) & 0x7ff) as i32 - 1023;
    if e < 0 {
        return f64::from_bits(b & SIGN_MASK);
    }
    if e >= 52 {
        return x;
    }
    let mask = (1u64 << (52 - e)) - 1;
    f64::from_bits(b & !mask)
}

#[inline]
pub fn round_ties_even_f64(x: f64) -> f64 {
    if !x.is_finite() || x.abs() >= 4503599627370496.0 {
        return x;
    }
    let t = trunc_f64(x);
    let frac = (x - t).abs();
    if frac < 0.5 {
        t
    } else if frac > 0.5 {
        if x >= 0.0 { t + 1.0 } else { t - 1.0 }
    } else {
        // Exact .5: round to even integer
        let half_t = t * 0.5;
        if trunc_f64(half_t) * 2.0 == t {
            t
        } else if x >= 0.0 {
            t + 1.0
        } else {
            t - 1.0
        }
    }
}

#[inline]
pub fn round_4dp(x: f64) -> f64 {
    round_ties_even_f64(x * 10000.0) / 10000.0
}

#[inline]
pub fn sqrt_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 || x.is_infinite() {
        return x;
    }
    let mut nx = x;
    let mut scale = 1.0;
    if nx < 2.2250738585072014e-308 {
        nx *= TWO_54;
        scale = TWO_M27;
    }
    let mut y = f64::from_bits((nx.to_bits() >> 1) + 0x1ff8_0000_0000_0000);
    // 6 Newton steps -> full 53-bit IEEE-754 accuracy
    y = 0.5 * (y + nx / y);
    y = 0.5 * (y + nx / y);
    y = 0.5 * (y + nx / y);
    y = 0.5 * (y + nx / y);
    y = 0.5 * (y + nx / y);
    y = 0.5 * (y + nx / y);
    y * scale
}

#[inline]
fn scale_pow2(x: f64, k: i32) -> f64 {
    if k > 1023 {
        let mut r = x * f64::from_bits((1023 + 1023) as u64 * (1u64 << 52));
        let rem = k - 1023;
        if rem > 1023 {
            return f64::INFINITY;
        }
        r *= f64::from_bits(((rem + 1023) as u64) << 52);
        return r;
    }
    if k < -1022 {
        let mut r = x * f64::from_bits(1u64 << 52); // * 2^-1022
        let rem = k + 1022;
        if rem < -1022 {
            return 0.0;
        }
        r *= f64::from_bits(((rem + 1023) as u64) << 52);
        return r;
    }
    x * f64::from_bits(((k + 1023) as u64) << 52)
}

#[inline]
pub fn exp_f64(x: f64) -> f64 {
    if x.is_nan() {
        return f64::NAN;
    }
    if x >= 709.782712893384 {
        return f64::INFINITY;
    }
    if x <= -745.1332191019412 {
        return 0.0;
    }
    if x == 0.0 {
        return 1.0;
    }
    let kf = round_ties_even_f64(x * INV_LN2);
    let k = kf as i32;
    let r = (x - kf * LN2_HI) - kf * LN2_LO;
    // Degree-13 Taylor polynomial for exp(r), |r| <= 0.3466 -> remainder < 5e-18
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0
                    + r * (1.0 / 24.0
                        + r * (1.0 / 120.0
                            + r * (1.0 / 720.0
                                + r * (1.0 / 5040.0
                                    + r * (1.0 / 40320.0
                                        + r * (1.0 / 362880.0
                                            + r * (1.0 / 3628800.0
                                                + r * (1.0 / 39916800.0
                                                    + r * (1.0 / 479001600.0
                                                        + r * (1.0 / 6227020800.0)))))))))))));
    scale_pow2(p, k)
}

#[inline]
pub fn ln_f64(x: f64) -> f64 {
    if x.is_nan() || x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    if x == 1.0 {
        return 0.0;
    }
    let mut nx = x;
    let mut k: i32 = 0;
    if nx < 2.2250738585072014e-308 {
        nx *= TWO_54;
        k -= 54;
    }
    let bits = nx.to_bits();
    k += ((bits >> 52) & 0x7ff) as i32 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m >= SQRT2 {
        m *= 0.5;
        k += 1;
    }
    let f = m - 1.0;
    let s = f / (2.0 + f);
    let s2 = s * s;
    let poly = 1.0
        + s2 * (1.0 / 3.0
            + s2 * (1.0 / 5.0
                + s2 * (1.0 / 7.0
                    + s2 * (1.0 / 9.0
                        + s2 * (1.0 / 11.0
                            + s2 * (1.0 / 13.0
                                + s2 * (1.0 / 15.0 + s2 * (1.0 / 17.0 + s2 * (1.0 / 19.0)))))))));
    let ln_m = 2.0 * s * poly;
    let kf = k as f64;
    kf * LN2_HI + (kf * LN2_LO + ln_m)
}

#[inline]
pub fn pow_f64(base: f64, exp: f64) -> f64 {
    if exp == 0.0 || base == 1.0 {
        return 1.0;
    }
    if base.is_nan() || exp.is_nan() {
        return f64::NAN;
    }
    if base == 0.0 {
        return if exp > 0.0 { 0.0 } else { f64::INFINITY };
    }
    if base < 0.0 {
        let t = trunc_f64(exp);
        if t == exp {
            let p = exp_f64(exp * ln_f64(-base));
            return if trunc_f64(t * 0.5) * 2.0 == t { p } else { -p };
        }
        return f64::NAN;
    }
    exp_f64(exp * ln_f64(base))
}

#[inline]
pub fn sort_f64_total(xs: &mut [f64]) {
    xs.sort_unstable_by(|a, b| a.total_cmp(b));
}

#[inline]
pub fn median_scratch(vals: &[f64], scratch: &mut [f64]) -> f64 {
    let n = vals.len();
    if n == 0 || scratch.len() < n {
        return 0.0;
    }
    scratch[..n].copy_from_slice(vals);
    sort_f64_total(&mut scratch[..n]);
    let m = n >> 1;
    if (n & 1) == 1 {
        scratch[m]
    } else {
        0.5 * (scratch[m - 1] + scratch[m])
    }
}

#[inline]
pub fn quantile_sorted(sorted: &[f64], q: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    let qc = q.clamp(0.0, 1.0);
    let pos = qc * ((n - 1) as f64);
    let lo = pos as usize;
    let hi = if lo + 1 >= n { n - 1 } else { lo + 1 };
    sorted[lo] + (pos - (lo as f64)) * (sorted[hi] - sorted[lo])
}

#[inline]
pub fn mean_std(xs: &[f64]) -> (f64, f64) {
    let n = xs.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let mut sum = 0.0;
    let mut i = 0;
    while i < n {
        sum += xs[i];
        i += 1;
    }
    let mu = sum / (n as f64);
    if n < 2 || !mu.is_finite() {
        return (mu, 0.0);
    }
    let mut max_dev = 0.0_f64;
    i = 0;
    while i < n {
        let ad = (xs[i] - mu).abs();
        if ad > max_dev {
            max_dev = ad;
        }
        i += 1;
    }
    if max_dev == 0.0 {
        return (mu, 0.0);
    }
    let inv_s = 1.0 / max_dev;
    let mut ss = 0.0;
    i = 0;
    while i < n {
        let d = (xs[i] - mu) * inv_s;
        ss += d * d;
        i += 1;
    }
    (mu, max_dev * sqrt_f64((ss / ((n - 1) as f64)).max(0.0)))
}

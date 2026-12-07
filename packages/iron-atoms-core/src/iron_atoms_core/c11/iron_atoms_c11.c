/*
 * Iron Atoms Core — ISO C11 Native Atomic Kernels Implementation.
 *
 * Strictly conforming ISO C11 (-std=c11 -Wall -Wextra -Wpedantic -Werror).
 * Zero external dependencies beyond C11 standard library and libm.
 * Zero-trust validation on all pointers, lengths, finite values, overflows,
 * and input/output buffer aliasing. Optional AVX2 SIMD fast-paths with
 * exact portable scalar fallbacks.
 */
#include "iron_atoms_c11.h"

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

#if defined(__AVX2__) && !defined(IA_C11_NO_SIMD)
#include <immintrin.h>
#define IA_C11_HAS_AVX2 1
#else
#define IA_C11_HAS_AVX2 0
#endif

static const double IA_PHI = 0.6180339887498949; /* (sqrt(5) - 1) / 2 */

/* =========================================================================
 * ABI Introspection
 * ========================================================================= */

uint32_t ia_c11_abi_version(void) {
    return IA_C11_ABI_VERSION;
}

const char *ia_c11_simd_mode(void) {
#if IA_C11_HAS_AVX2
    return "avx2";
#elif (defined(__ARM_NEON) || defined(__aarch64__)) && !defined(IA_C11_NO_SIMD)
    return "neon";
#else
    return "scalar";
#endif
}

/* =========================================================================
 * Overflow-Safe Math, Aliasing, Sorting & SIMD Helpers
 * ========================================================================= */

static inline bool ia_checked_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > (SIZE_MAX / a)) {
        return false;
    }
    *out = a * b;
    return true;
}

static inline bool ia_ranges_overlap(
    const void *a, size_t na, const void *b, size_t nb
) {
    if (na == 0u || nb == 0u || a == NULL || b == NULL) {
        return false;
    }
    uintptr_t sa = (uintptr_t)a;
    uintptr_t sb = (uintptr_t)b;
    if (na > (UINTPTR_MAX - sa) || nb > (UINTPTR_MAX - sb)) {
        return true; /* Treat wrapping address ranges conservatively as aliased */
    }
    uintptr_t ea = sa + na;
    uintptr_t eb = sb + nb;
    return (sa < eb) && (sb < ea);
}

static inline bool ia_is_finite_slice(const double *xs, size_t n) {
    for (size_t i = 0u; i < n; ++i) {
        if (!isfinite(xs[i])) {
            return false;
        }
    }
    return true;
}

static inline double ia_round_ties_even(double x) {
    if (!isfinite(x) || fabs(x) >= 4503599627370496.0) {
        return x;
    }
    double t = trunc(x);
    double frac = fabs(x - t);
    if (frac < 0.5) {
        return t;
    }
    if (frac > 0.5) {
        return (x >= 0.0) ? (t + 1.0) : (t - 1.0);
    }
    double half_t = t * 0.5;
    if (trunc(half_t) * 2.0 == t) {
        return t;
    }
    return (x >= 0.0) ? (t + 1.0) : (t - 1.0);
}

static inline double ia_round_4dp(double x) {
    return ia_round_ties_even(x * 10000.0) / 10000.0;
}

static inline uint32_t ia_popcount64(uint64_t x) {
#if defined(__GNUC__) || defined(__clang__)
    return (uint32_t)__builtin_popcountll(x);
#else
    x = x - ((x >> 1) & 0x5555555555555555ULL);
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    return (uint32_t)((((x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL) * 0x0101010101010101ULL) >> 56);
#endif
}

/* Deterministic in-place O(n log n) introsort (median-of-3 qsort + heapsort fallback, zero recursion). */
static void ia_heapsort_f64(double *a, size_t n) {
    if (n <= 1u) {
        return;
    }
    size_t start = n / 2u;
    size_t end = n;
    while (end > 1u) {
        if (start > 0u) {
            --start;
        } else {
            --end;
            double tmp = a[end];
            a[end] = a[0];
            a[0] = tmp;
        }
        size_t root = start;
        while ((root * 2u + 1u) < end) {
            size_t child = root * 2u + 1u;
            if ((child + 1u) < end && a[child] < a[child + 1u]) {
                ++child;
            }
            if (a[root] < a[child]) {
                double tmp = a[root];
                a[root] = a[child];
                a[child] = tmp;
                root = child;
            } else {
                break;
            }
        }
    }
}

static void ia_insertion_sort_f64(double *a, size_t n) {
    for (size_t i = 1u; i < n; ++i) {
        double key = a[i];
        size_t j = i;
        while (j > 0u && a[j - 1u] > key) {
            a[j] = a[j - 1u];
            --j;
        }
        a[j] = key;
    }
}

static void ia_sort_f64(double *a, size_t n) {
    if (n <= 1u) {
        return;
    }
    if (n <= 24u) {
        ia_insertion_sort_f64(a, n);
        return;
    }
    size_t depth_lim = 0u;
    for (size_t tmp_n = n; tmp_n > 1u; tmp_n >>= 1u) {
        depth_lim += 2u;
    }
    size_t stk_lo[128];
    size_t stk_hi[128];
    size_t stk_dp[128];
    size_t sp = 0u;
    stk_lo[sp] = 0u;
    stk_hi[sp] = n;
    stk_dp[sp] = depth_lim;
    ++sp;

    while (sp > 0u) {
        --sp;
        size_t lo = stk_lo[sp];
        size_t hi = stk_hi[sp];
        size_t dp = stk_dp[sp];

        while ((hi - lo) > 24u) {
            size_t len = hi - lo;
            if (dp == 0u || sp + 2u >= 128u) {
                ia_heapsort_f64(a + lo, len);
                lo = hi;
                break;
            }
            --dp;
            size_t mid = lo + (len >> 1u);
            size_t last = hi - 1u;
            /* Median-of-three pivot selection */
            if (a[mid] < a[lo]) { double t = a[lo]; a[lo] = a[mid]; a[mid] = t; }
            if (a[last] < a[lo]) { double t = a[lo]; a[lo] = a[last]; a[last] = t; }
            if (a[last] < a[mid]) { double t = a[mid]; a[mid] = a[last]; a[last] = t; }
            double pivot = a[mid];

            /* Hoare partition */
            size_t i = lo;
            size_t j = last;
            for (;;) {
                while (a[i] < pivot) { ++i; }
                while (a[j] > pivot) { --j; }
                if (i >= j) {
                    break;
                }
                double t = a[i];
                a[i] = a[j];
                a[j] = t;
                ++i;
                --j;
            }
            size_t split = j + 1u;
            if (split <= lo || split >= hi) {
                ia_heapsort_f64(a + lo, len);
                lo = hi;
                break;
            }
            size_t left_len = split - lo;
            size_t right_len = hi - split;
            /* Push larger partition, loop on smaller -> stack depth <= log2(n) */
            if (left_len > right_len) {
                if (left_len > 1u) {
                    stk_lo[sp] = lo;
                    stk_hi[sp] = split;
                    stk_dp[sp] = dp;
                    ++sp;
                }
                lo = split;
            } else {
                if (right_len > 1u) {
                    stk_lo[sp] = split;
                    stk_hi[sp] = hi;
                    stk_dp[sp] = dp;
                    ++sp;
                }
                hi = split;
            }
        }
        if (hi > lo && (hi - lo) > 1u) {
            ia_insertion_sort_f64(a + lo, hi - lo);
        }
    }
}

static double ia_median_scratch(const double *vals, size_t n, double *scratch) {
    if (n == 0u) {
        return 0.0;
    }
    memcpy(scratch, vals, n * sizeof(double));
    ia_sort_f64(scratch, n);
    size_t m = n >> 1u;
    if ((n & 1u) == 1u) {
        return scratch[m];
    }
    return 0.5 * (scratch[m - 1u] + scratch[m]);
}

static inline double ia_quantile_sorted(const double *s, size_t n, double q) {
    if (n == 0u) {
        return 0.0;
    }
    double qc = (q < 0.0) ? 0.0 : ((q > 1.0) ? 1.0 : q);
    double pos = qc * (double)(n - 1u);
    size_t lo = (size_t)pos;
    if (lo >= n) {
        lo = n - 1u;
    }
    size_t hi = (lo + 1u >= n) ? (n - 1u) : (lo + 1u);
    return s[lo] + (pos - (double)lo) * (s[hi] - s[lo]);
}

static void ia_mean_std(const double *xs, size_t n, double *out_mu, double *out_sd) {
    if (n == 0u) {
        *out_mu = 0.0;
        *out_sd = 0.0;
        return;
    }
    double sum = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        sum += xs[i];
    }
    double mu = sum / (double)n;
    *out_mu = mu;
    if (n < 2u || !isfinite(mu)) {
        *out_sd = 0.0;
        return;
    }
    double max_dev = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double ad = fabs(xs[i] - mu);
        if (ad > max_dev) {
            max_dev = ad;
        }
    }
    if (max_dev == 0.0) {
        *out_sd = 0.0;
        return;
    }
    double inv_s = 1.0 / max_dev;
    double ss = 0.0;
    for (size_t i = 0u; i < n; ++i) {
        double d = (xs[i] - mu) * inv_s;
        ss += d * d;
    }
    double var = ss / (double)(n - 1u);
    *out_sd = max_dev * sqrt(var > 0.0 ? var : 0.0);
}

static inline double ia_dot_f64(const double *a, const double *b, size_t n) {
    size_t i = 0u;
    double acc = 0.0;
#if IA_C11_HAS_AVX2
    if (n >= 4u) {
        __m256d vacc = _mm256_setzero_pd();
        for (; i + 4u <= n; i += 4u) {
            __m256d va = _mm256_loadu_pd(a + i);
            __m256d vb = _mm256_loadu_pd(b + i);
            vacc = _mm256_add_pd(vacc, _mm256_mul_pd(va, vb));
        }
        double lanes[4];
        _mm256_storeu_pd(lanes, vacc);
        acc = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    }
#endif
    for (; i < n; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

static inline void ia_rank1_sub_f64(
    double *row, const double *v, double coef, size_t n
) {
    size_t j = 0u;
#if IA_C11_HAS_AVX2
    if (n >= 4u) {
        __m256d vcoef = _mm256_set1_pd(coef);
        for (; j + 4u <= n; j += 4u) {
            __m256d vr = _mm256_loadu_pd(row + j);
            __m256d vv = _mm256_loadu_pd(v + j);
            vr = _mm256_sub_pd(vr, _mm256_mul_pd(vcoef, vv));
            _mm256_storeu_pd(row + j, vr);
        }
    }
#endif
    for (; j < n; ++j) {
        row[j] -= coef * v[j];
    }
}

/* =========================================================================
 * Atom 1: Negative-Price + BESS Exact Bellman DP
 * ========================================================================= */

int32_t ia_c11_dispatch_neg_price(
    const double *prices,
    int32_t n,
    double power_kw,
    double battery_kwh,
    int32_t min_run_slots,
    double fee_per_kwh,
    double slot_hours,
    double price_scale,
    double compute_rev_per_kwh,
    double startup_cost,
    double discharge_eff,
    int32_t max_soc_steps,
    double *out_summary,
    uint8_t *out_schedule
) {
    if (out_summary == NULL) {
        return IA_C11_ERR_INVALID_PTR;
    }
    if (n < 0) {
        return IA_C11_ERR_INVALID_ARG;
    }
    if (n > 0 && (prices == NULL || out_schedule == NULL)) {
        return IA_C11_ERR_INVALID_PTR;
    }
    if (!isfinite(power_kw) || !isfinite(battery_kwh) || !isfinite(fee_per_kwh)
        || !isfinite(slot_hours) || !isfinite(price_scale)
        || !isfinite(compute_rev_per_kwh) || !isfinite(startup_cost)
        || !isfinite(discharge_eff)) {
        return IA_C11_ERR_NAN_INF;
    }
    if (power_kw < 0.0 || battery_kwh < 0.0 || fee_per_kwh < 0.0
        || slot_hours <= 0.0 || price_scale <= 0.0 || compute_rev_per_kwh < 0.0
        || startup_cost < 0.0 || discharge_eff < 0.0 || discharge_eff > 1.0
        || min_run_slots < 1 || max_soc_steps < 1) {
        return IA_C11_ERR_INVALID_ARG;
    }
    if (min_run_slots > IA_C11_MAX_MIN_RUN || max_soc_steps > IA_C11_MAX_SOC_STEPS) {
        return IA_C11_ERR_DIM_LIMIT;
    }

    size_t un = (size_t)n;
    size_t prices_bytes = 0u;
    if (!ia_checked_mul_size(un, sizeof(double), &prices_bytes)) {
        return IA_C11_ERR_OVERFLOW;
    }
    size_t sum_bytes = 16u * sizeof(double);
    if (ia_ranges_overlap(prices, prices_bytes, out_summary, sum_bytes)
        || ia_ranges_overlap(prices, prices_bytes, out_schedule, un)
        || ia_ranges_overlap(out_summary, sum_bytes, out_schedule, un)) {
        return IA_C11_ERR_ALIASING;
    }
    if (un > 0u && !ia_is_finite_slice(prices, un)) {
        return IA_C11_ERR_NAN_INF;
    }

    for (size_t i = 0u; i < 16u; ++i) {
        out_summary[i] = 0.0;
    }
    if (un == 0u) {
        return IA_C11_OK;
    }

    size_t m_run = (size_t)min_run_slots;
    double slot_kwh = power_kw * slot_hours;
    if (!isfinite(slot_kwh)) {
        return IA_C11_ERR_NAN_INF;
    }

    size_t soc_max = 0u;
    if (battery_kwh > 0.0 && slot_kwh > 0.0) {
        double raw_ratio = battery_kwh / slot_kwh;
        double cap_d = (double)max_soc_steps;
        double clamped = (raw_ratio > cap_d + 1.0) ? (cap_d + 1.0) : raw_ratio;
        double rounded = ia_round_ties_even(clamped);
        size_t r_sz = (rounded < 1.0) ? 1u : (size_t)rounded;
        soc_max = (r_sz > (size_t)max_soc_steps) ? (size_t)max_soc_steps : r_sz;
    }
    double step_kwh = (soc_max > 0u) ? (battery_kwh / (double)soc_max) : 0.0;
    size_t n_soc = soc_max + 1u;
    size_t n_st = 0u;
    if (!ia_checked_mul_size(m_run + 1u, n_soc, &n_st) || n_st > 65535u) {
        return IA_C11_ERR_DIM_LIMIT;
    }
    size_t total_cells = 0u;
    if (!ia_checked_mul_size(un, n_st, &total_cells)) {
        return IA_C11_ERR_OVERFLOW;
    }
    size_t bst_bytes = 0u;
    size_t dp_bytes = 0u;
    size_t med_bytes = 0u;
    if (!ia_checked_mul_size(total_cells, sizeof(uint16_t), &bst_bytes)
        || !ia_checked_mul_size(n_st, sizeof(double), &dp_bytes)
        || !ia_checked_mul_size(un, sizeof(double), &med_bytes)) {
        return IA_C11_ERR_OVERFLOW;
    }

    uint16_t *b_st = (uint16_t *)malloc(bst_bytes);
    uint8_t *b_md = (uint8_t *)malloc(total_cells);
    double *dp = (double *)malloc(dp_bytes);
    double *nxt = (double *)malloc(dp_bytes);
    double *med_tmp = (double *)malloc(med_bytes);
    if (b_st == NULL || b_md == NULL || dp == NULL || nxt == NULL || med_tmp == NULL) {
        free(b_st);
        free(b_md);
        free(dp);
        free(nxt);
        free(med_tmp);
        return IA_C11_ERR_OOM;
    }

    int32_t rc = IA_C11_OK;
    for (size_t i = 0u; i < n_st; ++i) {
        dp[i] = -INFINITY;
    }
    dp[0] = 0.0;

    double rem_batt = slot_kwh - discharge_eff * step_kwh;
    if (rem_batt < 0.0) {
        rem_batt = 0.0;
    }
    uint64_t states_eval = 0u;

    for (size_t t = 0u; t < un; ++t) {
        double p = prices[t] * price_scale;
        double chg_d = -step_kwh * (p + fee_per_kwh);
        double dis_d = step_kwh * (discharge_eff * p - fee_per_kwh);
        double gc_base = slot_kwh * (compute_rev_per_kwh - p - fee_per_kwh);
        double bc_base = slot_kwh * compute_rev_per_kwh - rem_batt * (p + fee_per_kwh);
        if (!isfinite(p) || !isfinite(chg_d) || !isfinite(dis_d)
            || !isfinite(gc_base) || !isfinite(bc_base)) {
            rc = IA_C11_ERR_NAN_INF;
            goto cleanup;
        }

        for (size_t i = 0u; i < n_st; ++i) {
            nxt[i] = -INFINITY;
        }
        uint16_t *row_bs = b_st + t * n_st;
        uint8_t *row_bm = b_md + t * n_st;
        memset(row_bs, 0xFF, n_st * sizeof(uint16_t));
        memset(row_bm, 0, n_st);

        for (size_t r = 0u; r <= m_run; ++r) {
            size_t base = r * n_soc;
            bool can_off = (r == 0u || r == m_run);
            size_t nr_on = (r + 1u >= m_run) ? m_run : (r + 1u);
            double sc = (r == 0u) ? startup_cost : 0.0;
            size_t on_base = nr_on * n_soc;

            for (size_t s = 0u; s < n_soc; ++s) {
                size_t src = base + s;
                double cur = dp[src];
                if (cur == -INFINITY) {
                    continue;
                }
                ++states_eval;

                if (can_off) {
                    if (cur > nxt[s]) {
                        nxt[s] = cur;
                        row_bs[s] = (uint16_t)src;
                        row_bm[s] = IA_MODE_IDLE;
                    }
                    if (s < soc_max) {
                        double v = cur + chg_d;
                        if (!isfinite(v)) { rc = IA_C11_ERR_NAN_INF; goto cleanup; }
                        if (v > nxt[s + 1u]) {
                            nxt[s + 1u] = v;
                            row_bs[s + 1u] = (uint16_t)src;
                            row_bm[s + 1u] = IA_MODE_CHARGE;
                        }
                    }
                    if (s > 0u) {
                        double v = cur + dis_d;
                        if (!isfinite(v)) { rc = IA_C11_ERR_NAN_INF; goto cleanup; }
                        if (v > nxt[s - 1u]) {
                            nxt[s - 1u] = v;
                            row_bs[s - 1u] = (uint16_t)src;
                            row_bm[s - 1u] = IA_MODE_DISCHARGE;
                        }
                    }
                }
                {
                    size_t dst = on_base + s;
                    double v = cur + gc_base - sc;
                    if (!isfinite(v)) { rc = IA_C11_ERR_NAN_INF; goto cleanup; }
                    if (v > nxt[dst]) {
                        nxt[dst] = v;
                        row_bs[dst] = (uint16_t)src;
                        row_bm[dst] = IA_MODE_GRID_COMPUTE;
                    }
                }
                if (s > 0u && step_kwh > 0.0) {
                    size_t dst = on_base + s - 1u;
                    double v = cur + bc_base - sc;
                    if (!isfinite(v)) { rc = IA_C11_ERR_NAN_INF; goto cleanup; }
                    if (v > nxt[dst]) {
                        nxt[dst] = v;
                        row_bs[dst] = (uint16_t)src;
                        row_bm[dst] = IA_MODE_BATT_COMPUTE;
                    }
                }
            }
        }
        double *tmp_p = dp;
        dp = nxt;
        nxt = tmp_p;
    }

    double best_val = -INFINITY;
    size_t cur_idx = 0u;
    bool has_best = false;
    size_t term_r[2] = {0u, m_run};
    for (int ri = 0; ri < 2; ++ri) {
        size_t base = term_r[ri] * n_soc;
        for (size_t s = 0u; s < n_soc; ++s) {
            size_t idx = base + s;
            double v = dp[idx];
            if (!has_best || v > best_val || (v == best_val && idx > cur_idx)) {
                best_val = v;
                cur_idx = idx;
                has_best = true;
            }
        }
    }

    if (!isfinite(best_val)) {
        rc = IA_C11_ERR_NAN_INF;
        goto cleanup;
    }

    for (size_t t = un; t > 0u; --t) {
        size_t ti = t - 1u;
        size_t off = ti * n_st + cur_idx;
        out_schedule[ti] = b_md[off];
        uint16_t prev = b_st[off];
        if ((size_t)prev >= n_st) {
            rc = IA_C11_ERR_OVERFLOW;
            goto cleanup;
        }
        cur_idx = (size_t)prev;
    }

    /* Independent forward replay verification + summary stats */
    double replay_f = 0.0;
    bool prev_on = false;
    uint32_t counts[5] = {0u, 0u, 0u, 0u, 0u};
    double harvested = 0.0;
    uint32_t neg_tot = 0u;
    uint32_t neg_cap = 0u;
    for (size_t t = 0u; t < un; ++t) {
        double raw_p = prices[t];
        double p = raw_p * price_scale;
        uint8_t md = out_schedule[t];
        double sc = prev_on ? 0.0 : startup_cost;
        if (md < 5u) {
            counts[md] += 1u;
        }
        if (raw_p < 0.0) {
            ++neg_tot;
            if (md == IA_MODE_CHARGE || md == IA_MODE_GRID_COMPUTE) {
                ++neg_cap;
            }
        }
        switch (md) {
            case IA_MODE_IDLE:
                prev_on = false;
                break;
            case IA_MODE_CHARGE:
                replay_f -= step_kwh * (p + fee_per_kwh);
                harvested += step_kwh;
                prev_on = false;
                break;
            case IA_MODE_DISCHARGE:
                replay_f += step_kwh * (discharge_eff * p - fee_per_kwh);
                prev_on = false;
                break;
            case IA_MODE_GRID_COMPUTE:
                replay_f += slot_kwh * (compute_rev_per_kwh - p - fee_per_kwh) - sc;
                harvested += slot_kwh;
                prev_on = true;
                break;
            case IA_MODE_BATT_COMPUTE:
                replay_f += slot_kwh * compute_rev_per_kwh - rem_batt * (p + fee_per_kwh) - sc;
                prev_on = true;
                break;
            default:
                break;
        }
        med_tmp[t] = p;
    }

    /* Greedy baseline (exact parity with Python atom1_cliff_arb) */
    ia_sort_f64(med_tmp, un);
    double med_p = ((un & 1u) == 1u)
        ? med_tmp[un >> 1u]
        : (0.5 * (med_tmp[(un >> 1u) - 1u] + med_tmp[un >> 1u]));

    double g_prof = 0.0;
    size_t g_r = 0u;
    size_t g_s = 0u;
    for (size_t t = 0u; t < un; ++t) {
        double p = prices[t] * price_scale;
        double gc_val = slot_kwh * (compute_rev_per_kwh - p - fee_per_kwh)
            - ((g_r == 0u) ? startup_cost : 0.0);
        if (!isfinite(gc_val)) {
            rc = IA_C11_ERR_NAN_INF;
            goto cleanup;
        }
        if ((0u < g_r && g_r < m_run)
            || (((g_r == 0u && (un - t) >= m_run) || g_r == m_run) && gc_val > 0.0)) {
            g_prof += gc_val;
            g_r = (g_r + 1u >= m_run) ? m_run : (g_r + 1u);
        } else {
            g_r = 0u;
            if (g_s < soc_max && (p < -fee_per_kwh || p < med_p * 0.85)) {
                g_prof -= step_kwh * (p + fee_per_kwh);
                ++g_s;
            } else if (g_s > 0u) {
                double thr = (med_p * 0.95 > 0.0) ? (med_p * 0.95) : 0.0;
                if ((discharge_eff * p - fee_per_kwh) > thr) {
                    g_prof += step_kwh * (discharge_eff * p - fee_per_kwh);
                    --g_s;
                }
            }
        }
    }

    if (!isfinite(replay_f) || !isfinite(g_prof) || !isfinite(harvested)) {
        rc = IA_C11_ERR_NAN_INF;
        goto cleanup;
    }

    out_summary[0] = best_val;
    out_summary[1] = g_prof;
    out_summary[2] = best_val - g_prof;
    out_summary[3] = harvested;
    out_summary[4] = (double)neg_tot;
    out_summary[5] = (double)neg_cap;
    out_summary[6] = (double)states_eval;
    out_summary[7] = replay_f;
    out_summary[8] = fabs(best_val - replay_f);
    out_summary[9] = (double)soc_max;
    for (int i = 0; i < 5; ++i) {
        out_summary[10 + i] = (double)counts[i];
    }
    out_summary[15] = step_kwh;

cleanup:
    free(b_st);
    free(b_md);
    free(dp);
    free(nxt);
    free(med_tmp);
    return rc;
}

/* =========================================================================
 * Atom 1: Piecewise Nonlinear Cliff Bisection + Golden-Section Optimizer
 * ========================================================================= */

typedef struct {
    double score;
    size_t ia;
    size_t ib;
} IaRawCand;

typedef struct {
    double x;
    int is_jump;
    double left_val;
    double right_val;
    double jump;
    double left_slope;
    double right_slope;
    double slope_change;
} IaCliffRec;

static double ia_eval_fn_spec(
    int32_t kind, const double *params, size_t n_params, double x
) {
    if (kind == IA_FN_TENDER_SCORING) {
        if (n_params < 11u) {
            return 0.0;
        }
        double pb = params[0];
        double uc = params[1];
        double m_sc = params[2];
        double t_sc = params[3];
        double w_th = params[4];
        double w_k = params[5];
        double a_lo = params[6];
        double b_hi = params[7];
        double d_fl = params[8];
        double c_hi = params[9];
        double kink_drop = params[10];
        if (x < d_fl || x > c_hi || pb == 0.0) {
            return 0.0;
        }
        double dev = (x - pb) / pb * 100.0;
        double pen = (dev >= 0.0)
            ? (b_hi * dev)
            : (a_lo * (-dev) + ((dev < -1.0) ? kink_drop : 0.0));
        double rem = m_sc - pen;
        if (rem < 0.0) {
            rem = 0.0;
        }
        double z = w_k * (t_sc + rem - w_th);
        if (z < -40.0) {
            z = -40.0;
        } else if (z > 40.0) {
            z = 40.0;
        }
        return (1.0 / (1.0 + exp(-z))) * (x - uc);
    }
    if (kind == IA_FN_PIECEWISE_POLY) {
        size_t n_segs = n_params / 11u;
        for (size_t s = 0u; s < n_segs; ++s) {
            size_t base = s * 11u;
            double a = params[base];
            double b = params[base + 1u];
            if (x >= a && x <= b) {
                int deg = (int)params[base + 2u];
                if (deg < 0) deg = 0;
                if (deg > 7) deg = 7;
                double acc = params[base + 3u + (size_t)deg];
                for (int i = deg; i > 0; --i) {
                    acc = acc * x + params[base + 3u + (size_t)(i - 1)];
                }
                return acc;
            }
        }
        return 0.0;
    }
    return 0.0;
}

static int32_t ia_validate_fn_spec(
    int32_t kind, const double *params, int32_t n_params
) {
    if (n_params <= 0) {
        return IA_C11_ERR_INVALID_ARG;
    }
    if (params == NULL) {
        return IA_C11_ERR_INVALID_PTR;
    }
    size_t np = (size_t)n_params;
    if (!ia_is_finite_slice(params, np)) {
        return IA_C11_ERR_NAN_INF;
    }
    if (kind == IA_FN_TENDER_SCORING) {
        if (np != 11u || params[0] <= 0.0) {
            return IA_C11_ERR_INVALID_ARG;
        }
        return IA_C11_OK;
    }
    if (kind == IA_FN_PIECEWISE_POLY) {
        if ((np % 11u) != 0u) {
            return IA_C11_ERR_INVALID_ARG;
        }
        size_t n_segs = np / 11u;
        for (size_t s = 0u; s < n_segs; ++s) {
            double deg = params[s * 11u + 2u];
            if (deg < 0.0 || deg > 7.0) {
                return IA_C11_ERR_INVALID_ARG;
            }
        }
        return IA_C11_OK;
    }
    return IA_C11_ERR_INVALID_ARG;
}

int32_t ia_c11_bisect_cliffs(
    int32_t fn_kind,
    const double *fn_params,
    int32_t fn_params_len,
    double lo,
    double hi,
    double tol,
    int32_t coarse_probes,
    int32_t max_cliffs,
    double jump_ratio,
    double kink_ratio,
    int32_t optimize,
    double *out_summary,
    double *out_cliffs,
    int32_t out_cliffs_cap
) {
    if (out_summary == NULL || (out_cliffs_cap > 0 && out_cliffs == NULL)) {
        return IA_C11_ERR_INVALID_PTR;
    }
    if (out_cliffs_cap < 0 || out_cliffs_cap > IA_C11_MAX_CLIFFS) {
        return IA_C11_ERR_INVALID_ARG;
    }
    if (!isfinite(lo) || !isfinite(hi) || !isfinite(tol)
        || !isfinite(jump_ratio) || !isfinite(kink_ratio)) {
        return IA_C11_ERR_NAN_INF;
    }
    if (hi <= lo || tol <= 0.0 || jump_ratio <= 0.0 || kink_ratio <= 0.0
        || coarse_probes < 1 || max_cliffs < 1) {
        return IA_C11_ERR_INVALID_ARG;
    }
    int32_t spec_rc = ia_validate_fn_spec(fn_kind, fn_params, fn_params_len);
    if (spec_rc != IA_C11_OK) {
        return spec_rc;
    }

    size_t np = (size_t)fn_params_len;
    size_t params_bytes = np * sizeof(double);
    size_t sum_bytes = 5u * sizeof(double);
    size_t cliffs_bytes = (size_t)out_cliffs_cap * 8u * sizeof(double);
    if (ia_ranges_overlap(fn_params, params_bytes, out_summary, sum_bytes)
        || ia_ranges_overlap(fn_params, params_bytes, out_cliffs, cliffs_bytes)
        || ia_ranges_overlap(out_summary, sum_bytes, out_cliffs, cliffs_bytes)) {
        return IA_C11_ERR_ALIASING;
    }

    size_t m = (size_t)coarse_probes;
    if (m < 12u) m = 12u;
    if (m > (size_t)IA_C11_MAX_PROBES) m = (size_t)IA_C11_MAX_PROBES;
    size_t max_c = (size_t)max_cliffs;
    if (max_c > (size_t)IA_C11_MAX_CLIFFS) max_c = (size_t)IA_C11_MAX_CLIFFS;

    double *xs = (double *)malloc((m + 1u) * sizeof(double));
    double *ys = (double *)malloc((m + 1u) * sizeof(double));
    double *slopes = (double *)malloc(m * sizeof(double));
    double *abs_s = (double *)malloc(m * sizeof(double));
    double *curvs = (double *)malloc((m - 1u) * sizeof(double));
    double *med_tmp = (double *)malloc((m + 1u) * sizeof(double));
    IaRawCand *raw_buf = (IaRawCand *)malloc((2u * m) * sizeof(IaRawCand));
    if (!xs || !ys || !slopes || !abs_s || !curvs || !med_tmp || !raw_buf) {
        free(xs); free(ys); free(slopes); free(abs_s);
        free(curvs); free(med_tmp); free(raw_buf);
        return IA_C11_ERR_OOM;
    }

    int32_t rc = IA_C11_OK;
    double h = (hi - lo) / (double)m;
    double min_y = INFINITY;
    double max_y = -INFINITY;
    for (size_t i = 0u; i <= m; ++i) {
        double x = lo + (double)i * h;
        double y = ia_eval_fn_spec(fn_kind, fn_params, np, x);
        if (!isfinite(y)) {
            rc = IA_C11_ERR_NAN_INF;
            goto cleanup;
        }
        xs[i] = x;
        ys[i] = y;
        if (y < min_y) min_y = y;
        if (y > max_y) max_y = y;
    }
    size_t evals = m + 1u;

    double max_s = 0.0;
    for (size_t i = 0u; i < m; ++i) {
        double s = (ys[i + 1u] - ys[i]) / h;
        double a = fabs(s);
        slopes[i] = s;
        abs_s[i] = a;
        if (a > max_s) max_s = a;
    }
    size_t nc = m - 1u;
    for (size_t i = 0u; i < nc; ++i) {
        curvs[i] = fabs(slopes[i + 1u] - slopes[i]);
    }

    double med_s = ia_median_scratch(abs_s, m, med_tmp);
    double med_k = ia_median_scratch(curvs, nc, med_tmp);
    double span_y = (max_y - min_y) / (hi - lo);
    double s_ref = (span_y > 1.0) ? span_y : 1.0;
    double scale_s = (med_s > 1e-9 * s_ref) ? med_s : (1e-9 * s_ref);
    double k_ref = med_s;
    if (max_s > k_ref) k_ref = max_s;
    if (1.0 > k_ref) k_ref = 1.0;
    double scale_k = (med_k > 1e-9 * k_ref) ? med_k : (1e-9 * k_ref);

    size_t raw_len = 0u;
    for (size_t i = 0u; i < m; ++i) {
        double a_s = abs_s[i];
        if (a_s > jump_ratio * scale_s && fabs(ys[i + 1u] - ys[i]) > tol) {
            bool left_ok = (i == 0u) || (a_s >= abs_s[i - 1u]);
            bool right_ok = (i == m - 1u) || (a_s >= abs_s[i + 1u]);
            if (left_ok && right_ok) {
                raw_buf[raw_len].score = a_s / scale_s + 1e3;
                raw_buf[raw_len].ia = i;
                raw_buf[raw_len].ib = i + 1u;
                ++raw_len;
            }
        }
    }
    for (size_t j = 0u; j < nc; ++j) {
        double c = curvs[j];
        if (c > kink_ratio * scale_k) {
            bool left_ok = (j == 0u) || (c >= curvs[j - 1u]);
            bool right_ok = (j == nc - 1u) || (c >= curvs[j + 1u]);
            if (left_ok && right_ok) {
                raw_buf[raw_len].score = c / scale_k;
                raw_buf[raw_len].ia = j;
                raw_buf[raw_len].ib = j + 2u;
                ++raw_len;
            }
        }
    }

    /* Stable descending insertion sort on raw_buf */
    for (size_t i = 1u; i < raw_len; ++i) {
        IaRawCand key = raw_buf[i];
        size_t j = i;
        while (j > 0u && raw_buf[j - 1u].score < key.score) {
            raw_buf[j] = raw_buf[j - 1u];
            --j;
        }
        raw_buf[j] = key;
    }

    size_t br_ia[IA_C11_MAX_CLIFFS];
    size_t br_ib[IA_C11_MAX_CLIFFS];
    size_t br_len = 0u;
    for (size_t k = 0u; k < raw_len && br_len < max_c; ++k) {
        double mid = 0.5 * (xs[raw_buf[k].ia] + xs[raw_buf[k].ib]);
        bool overlaps = false;
        for (size_t b = 0u; b < br_len; ++b) {
            if (xs[br_ia[b]] <= mid && mid <= xs[br_ib[b]]) {
                overlaps = true;
                break;
            }
        }
        if (!overlaps) {
            br_ia[br_len] = raw_buf[k].ia;
            br_ib[br_len] = raw_buf[k].ib;
            ++br_len;
        }
    }

    IaCliffRec cliffs[IA_C11_MAX_CLIFFS];
    size_t cliffs_len = 0u;

    for (size_t b = 0u; b < br_len; ++b) {
        double x0 = xs[br_ia[b]];
        double x4 = xs[br_ib[b]];
        double y0 = ys[br_ia[b]];
        double y4 = ys[br_ib[b]];
        double x2 = 0.5 * (x0 + x4);
        double y2 = ia_eval_fn_spec(fn_kind, fn_params, np, x2);
        if (!isfinite(y2)) { rc = IA_C11_ERR_NAN_INF; goto cleanup; }
        ++evals;

        bool has_init_diff = false;
        double init_diff = 0.0;
        bool has_outer_ref = false;
        double outer_ref = 0.0;
        size_t step = 0u;
        bool aborted = false;

        while ((x4 - x0) > tol && step < 128u) {
            double x1 = 0.5 * (x0 + x2);
            double x3 = 0.5 * (x2 + x4);
            if (x1 <= x0 || x1 >= x2 || x3 <= x2 || x3 >= x4) {
                break;
            }
            double y1 = ia_eval_fn_spec(fn_kind, fn_params, np, x1);
            double y3 = ia_eval_fn_spec(fn_kind, fn_params, np, x3);
            if (!isfinite(y1) || !isfinite(y3)) { rc = IA_C11_ERR_NAN_INF; goto cleanup; }
            evals += 2u;
            double q = 0.25 * (x4 - x0);
            double d0 = (y1 - y0) / q;
            double d1 = (y2 - y1) / q;
            double d2 = (y3 - y2) / q;
            double d3 = (y4 - y3) / q;
            double od = fabs(d3 - d0);

            if (step == 0u) {
                has_init_diff = true;
                init_diff = od;
            } else if (step == 4u && has_init_diff && init_diff != 0.0) {
                double m_d = fabs(d0);
                if (fabs(d1) > m_d) m_d = fabs(d1);
                if (fabs(d2) > m_d) m_d = fabs(d2);
                if (fabs(d3) > m_d) m_d = fabs(d3);
                if (od < 0.22 * init_diff && m_d < 3.0 * (fabs(d0) + fabs(d3) + 1e-9)) {
                    aborted = true;
                    break;
                }
            }
            if (!has_outer_ref && (x4 - x0) <= 32.0 * tol) {
                has_outer_ref = true;
                outer_ref = od;
            }
            double g0 = fabs(d1 - d0);
            double g1 = fabs(d2 - d1);
            double g2 = fabs(d3 - d2);
            if (g0 >= g1 && g0 >= g2) {
                x4 = x2; y4 = y2; x2 = x1; y2 = y1;
            } else if (g1 >= g2) {
                x0 = x1; y0 = y1; x4 = x3; y4 = y3;
            } else {
                x0 = x2; y0 = y2; x2 = x3; y2 = y3;
            }
            ++step;
        }
        if (aborted) {
            continue;
        }
        double x1 = 0.5 * (x0 + x2);
        double x3 = 0.5 * (x2 + x4);
        double y1 = ia_eval_fn_spec(fn_kind, fn_params, np, x1);
        double y3 = ia_eval_fn_spec(fn_kind, fn_params, np, x3);
        if (!isfinite(y1) || !isfinite(y3)) { rc = IA_C11_ERR_NAN_INF; goto cleanup; }
        evals += 2u;
        double q = 0.25 * (x4 - x0);
        if (q < 1e-15) q = 1e-15;
        double ds[4] = {(y1 - y0) / q, (y2 - y1) / q, (y3 - y2) / q, (y4 - y3) / q};
        double ads[4] = {fabs(ds[0]), fabs(ds[1]), fabs(ds[2]), fabs(ds[3])};
        double tmp4[4];
        double med_d = ia_median_scratch(ads, 4u, tmp4);
        double max_d = ads[0];
        for (int i = 1; i < 4; ++i) {
            if (ads[i] > max_d) max_d = ads[i];
        }
        double outer_diff = fabs(ds[3] - ds[0]);
        double med_ds = ia_median_scratch(ds, 4u, tmp4);
        double jump_est = (y4 - y0) - med_ds * (x4 - x0);
        double med_d_cl = (med_d > 1e-9) ? med_d : 1e-9;
        double jump_thr = 2.0 * med_d * (x4 - x0);
        if (jump_thr < 1e-5) jump_thr = 1e-5;
        bool is_jump = (max_d > 4.0 * med_d_cl) && (fabs(jump_est) > jump_thr);
        bool outer_ok = (!has_outer_ref) || (outer_ref <= 1e-12) || ((outer_diff / outer_ref) > 0.30);
        bool is_kink = (!is_jump) && (outer_diff > 1e-5) && outer_ok;
        double cx = 0.5 * (x0 + x4);

        bool dup = false;
        for (size_t p = 0u; p < cliffs_len; ++p) {
            if (fabs(cx - cliffs[p].x) <= 4.0 * tol) {
                dup = true;
                break;
            }
        }
        if ((is_jump || is_kink) && !dup && cliffs_len < (size_t)IA_C11_MAX_CLIFFS) {
            cliffs[cliffs_len].x = cx;
            cliffs[cliffs_len].is_jump = is_jump ? 1 : 0;
            cliffs[cliffs_len].left_val = y0;
            cliffs[cliffs_len].right_val = y4;
            cliffs[cliffs_len].jump = is_jump ? jump_est : 0.0;
            cliffs[cliffs_len].left_slope = ds[0];
            cliffs[cliffs_len].right_slope = ds[3];
            cliffs[cliffs_len].slope_change = ds[3] - ds[0];
            ++cliffs_len;
        }
    }

    for (size_t i = 1u; i < cliffs_len; ++i) {
        IaCliffRec key = cliffs[i];
        size_t j = i;
        while (j > 0u && cliffs[j - 1u].x > key.x) {
            cliffs[j] = cliffs[j - 1u];
            --j;
        }
        cliffs[j] = key;
    }
    if (cliffs_len > max_c) {
        cliffs_len = max_c;
    }

    double best_x = 0.0;
    double best_v = 0.0;
    if (optimize != 0) {
        size_t bi0 = 0u;
        for (size_t i = 1u; i <= m; ++i) {
            if (ys[i] > ys[bi0]) bi0 = i;
        }
        best_x = xs[bi0];
        best_v = ys[bi0];

        for (size_t k = 0u; k < cliffs_len; ++k) {
            double cx = cliffs[k].x;
            double pts[3];
            pts[0] = ((cx - tol) > lo) ? (cx - tol) : lo;
            pts[1] = cx;
            pts[2] = ((cx + tol) < hi) ? (cx + tol) : hi;
            for (int pi = 0; pi < 3; ++pi) {
                double v = ia_eval_fn_spec(fn_kind, fn_params, np, pts[pi]);
                if (!isfinite(v)) { rc = IA_C11_ERR_NAN_INF; goto cleanup; }
                ++evals;
                if (v > best_v) {
                    best_x = pts[pi];
                    best_v = v;
                }
            }
        }

        double knots[IA_C11_MAX_CLIFFS + 2];
        knots[0] = lo;
        for (size_t k = 0u; k < cliffs_len; ++k) {
            knots[k + 1u] = cliffs[k].x;
        }
        knots[cliffs_len + 1u] = hi;

        for (size_t k = 0u; k <= cliffs_len; ++k) {
            double seg_lo = (knots[k] + tol < hi) ? (knots[k] + tol) : hi;
            double seg_hi = (knots[k + 1u] - tol > lo) ? (knots[k + 1u] - tol) : lo;
            if ((seg_hi - seg_lo) <= 2.0 * tol) {
                continue;
            }
            bool has_idx = false;
            size_t first_idx = 0u, last_idx = 0u, bi = 0u;
            for (size_t i = 0u; i <= m; ++i) {
                if (xs[i] >= seg_lo && xs[i] <= seg_hi) {
                    if (!has_idx) {
                        has_idx = true;
                        first_idx = i;
                        bi = i;
                    } else if (ys[i] > ys[bi]) {
                        bi = i;
                    }
                    last_idx = i;
                }
            }
            double ga = seg_lo;
            double gb = seg_hi;
            if (has_idx) {
                if (bi != first_idx && xs[bi - 1u] > seg_lo) ga = xs[bi - 1u];
                if (bi != last_idx && xs[bi + 1u] < seg_hi) gb = xs[bi + 1u];
            }
            double cp = gb - IA_PHI * (gb - ga);
            double dp_pt = ga + IA_PHI * (gb - ga);
            double fc = ia_eval_fn_spec(fn_kind, fn_params, np, cp);
            double fd = ia_eval_fn_spec(fn_kind, fn_params, np, dp_pt);
            if (!isfinite(fc) || !isfinite(fd)) { rc = IA_C11_ERR_NAN_INF; goto cleanup; }
            evals += 2u;
            size_t g_iter = 0u;
            while ((gb - ga) > tol && g_iter < 128u) {
                if (fc < fd) {
                    ga = cp; cp = dp_pt; fc = fd;
                    dp_pt = ga + IA_PHI * (gb - ga);
                    if (dp_pt >= gb) break;
                    fd = ia_eval_fn_spec(fn_kind, fn_params, np, dp_pt);
                    if (!isfinite(fd)) { rc = IA_C11_ERR_NAN_INF; goto cleanup; }
                    ++evals;
                } else {
                    gb = dp_pt; dp_pt = cp; fd = fc;
                    cp = gb - IA_PHI * (gb - ga);
                    if (cp <= ga) break;
                    fc = ia_eval_fn_spec(fn_kind, fn_params, np, cp);
                    if (!isfinite(fc)) { rc = IA_C11_ERR_NAN_INF; goto cleanup; }
                    ++evals;
                }
                ++g_iter;
            }
            double xm = 0.5 * (ga + gb);
            double vm = ia_eval_fn_spec(fn_kind, fn_params, np, xm);
            if (!isfinite(vm)) { rc = IA_C11_ERR_NAN_INF; goto cleanup; }
            ++evals;
            if (vm > best_v) {
                best_x = xm;
                best_v = vm;
            }
        }
    }

    if (!isfinite(best_x) || !isfinite(best_v)) {
        rc = IA_C11_ERR_NAN_INF;
        goto cleanup;
    }

    out_summary[0] = (double)cliffs_len;
    out_summary[1] = (double)evals;
    out_summary[2] = (optimize != 0) ? 1.0 : 0.0;
    out_summary[3] = best_x;
    out_summary[4] = best_v;

    size_t write_c = (cliffs_len < (size_t)out_cliffs_cap) ? cliffs_len : (size_t)out_cliffs_cap;
    for (size_t k = 0u; k < write_c; ++k) {
        size_t base = k * 8u;
        out_cliffs[base] = cliffs[k].x;
        out_cliffs[base + 1u] = (double)cliffs[k].is_jump;
        out_cliffs[base + 2u] = cliffs[k].left_val;
        out_cliffs[base + 3u] = cliffs[k].right_val;
        out_cliffs[base + 4u] = cliffs[k].jump;
        out_cliffs[base + 5u] = cliffs[k].left_slope;
        out_cliffs[base + 6u] = cliffs[k].right_slope;
        out_cliffs[base + 7u] = cliffs[k].slope_change;
    }

cleanup:
    free(xs);
    free(ys);
    free(slopes);
    free(abs_s);
    free(curvs);
    free(med_tmp);
    free(raw_buf);
    return rc;
}

/* =========================================================================
 * Atom 3: SIMD-Accelerated Branchless Rule-Engine Batch Scorer (int64)
 * ========================================================================= */

int32_t ia_c11_score_batch_i64(
    const int64_t *values,
    int32_t n,
    int64_t *out_score
) {
    if (out_score == NULL) {
        return IA_C11_ERR_INVALID_PTR;
    }
    if (n < 0) {
        return IA_C11_ERR_INVALID_ARG;
    }
    if (n == 0) {
        *out_score = 0;
        return IA_C11_OK;
    }
    if (values == NULL) {
        return IA_C11_ERR_INVALID_PTR;
    }
    size_t un = (size_t)n;
    size_t in_bytes = 0u;
    if (!ia_checked_mul_size(un, sizeof(int64_t), &in_bytes)) {
        return IA_C11_ERR_OVERFLOW;
    }
    if (ia_ranges_overlap(values, in_bytes, out_score, sizeof(int64_t))) {
        return IA_C11_ERR_ALIASING;
    }

    /* Guarantee zero signed-int64 overflow across all n elements & SIMD lanes. */
    int64_t per_elem_budget = INT64_MAX / (int64_t)n;
    int64_t lim = (per_elem_budget > 67) ? ((per_elem_budget - 67) / 3) : 0;
    int64_t neg_lim = -lim;

    size_t i = 0u;
    int64_t acc = 0;

#if IA_C11_HAS_AVX2
    if (un >= 4u) {
        const __m256i v_lim = _mm256_set1_epi64x(lim);
        const __m256i v_neglim = _mm256_set1_epi64x(neg_lim);
        const __m256i v_500 = _mm256_set1_epi64x(500);
        const __m256i v_100 = _mm256_set1_epi64x(100);
        const __m256i v_50 = _mm256_set1_epi64x(50);
        const __m256i v_10 = _mm256_set1_epi64x(10);
        const __m256i v_17 = _mm256_set1_epi64x(17);
        const __m256i v_7 = _mm256_set1_epi64x(7);
        const __m256i v_zero = _mm256_setzero_si256();
        const __m256i v_all1 = _mm256_set1_epi64x(-1);
        __m256i v_acc = _mm256_setzero_si256();

        for (; i + 4u <= un; i += 4u) {
            __m256i vx = _mm256_loadu_si256((const __m256i *)(values + i));
            __m256i oob = _mm256_or_si256(
                _mm256_cmpgt_epi64(vx, v_lim),
                _mm256_cmpgt_epi64(v_neglim, vx)
            );
            if (_mm256_movemask_epi8(oob) != 0) {
                return IA_C11_ERR_OVERFLOW;
            }
            __m256i m_high = _mm256_cmpgt_epi64(vx, v_500);
            __m256i m_gt100 = _mm256_cmpgt_epi64(vx, v_100);
            __m256i m_mid = _mm256_andnot_si256(m_high, m_gt100);
            __m256i m_low = _mm256_andnot_si256(_mm256_or_si256(m_high, m_mid), v_all1);
            __m256i m_pen = _mm256_cmpeq_epi64(_mm256_and_si256(vx, v_7), v_zero);

            __m256i vx2 = _mm256_add_epi64(vx, vx);
            __m256i vx3 = _mm256_add_epi64(vx2, vx);

            __m256i t_hi = _mm256_and_si256(m_high, _mm256_sub_epi64(vx3, v_50));
            __m256i t_mid = _mm256_and_si256(m_mid, _mm256_add_epi64(vx2, v_10));
            __m256i t_lo = _mm256_and_si256(m_low, vx);
            __m256i t_pen = _mm256_and_si256(m_pen, v_17);

            __m256i base = _mm256_or_si256(_mm256_or_si256(t_hi, t_mid), t_lo);
            __m256i elem = _mm256_sub_epi64(base, t_pen);
            v_acc = _mm256_add_epi64(v_acc, elem);
        }
        int64_t lanes[4];
        _mm256_storeu_si256((__m256i *)lanes, v_acc);
        acc = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    }
#endif

    for (; i < un; ++i) {
        int64_t x = values[i];
        if (x > lim || x < neg_lim) {
            return IA_C11_ERR_OVERFLOW;
        }
        int64_t high = (x > 500) ? 1 : 0;
        int64_t mid = (x > 100 && x <= 500) ? 1 : 0;
        int64_t pen = (((uint64_t)x & 7ULL) == 0ULL) ? 1 : 0;
        acc += high * (x * 3 - 50) + mid * (x * 2 + 10) + (1 - high - mid) * x - pen * 17;
    }

    *out_score = acc;
    return IA_C11_OK;
}

/* =========================================================================
 * Atom 4: Ville Two-Sample E-Process + Strictly Causal CUSUM Detector
 * ========================================================================= */

int32_t ia_c11_eprocess_regime_break(
    const double *series,
    int32_t n,
    double alpha,
    int32_t baseline_window,
    double tau,
    int32_t min_gap,
    int32_t use_known,
    double known_mu,
    double known_sigma,
    double *out_summary,
    int32_t *out_breaks,
    int32_t out_breaks_cap,
    double *out_segments,
    int32_t out_segments_cap
) {
    if (series == NULL || out_summary == NULL
        || (out_breaks_cap > 0 && out_breaks == NULL)
        || (out_segments_cap > 0 && out_segments == NULL)) {
        return IA_C11_ERR_INVALID_PTR;
    }
    if (n < 6 || min_gap < 1 || out_breaks_cap < 0 || out_segments_cap < 0) {
        return IA_C11_ERR_INVALID_ARG;
    }
    if (!isfinite(alpha) || !isfinite(tau)) {
        return IA_C11_ERR_NAN_INF;
    }
    if (use_known != 0 && (!isfinite(known_mu) || !isfinite(known_sigma))) {
        return IA_C11_ERR_NAN_INF;
    }
    if (use_known != 0 && known_sigma < 0.0) {
        return IA_C11_ERR_INVALID_ARG;
    }
    if (!(alpha > 0.0 && alpha < 1.0) || tau <= 0.0) {
        return IA_C11_ERR_INVALID_ARG;
    }

    size_t un = (size_t)n;
    size_t ser_bytes = 0u;
    size_t brk_bytes = 0u;
    size_t seg_bytes = 0u;
    if (!ia_checked_mul_size(un, sizeof(double), &ser_bytes)
        || !ia_checked_mul_size((size_t)out_breaks_cap, sizeof(int32_t), &brk_bytes)
        || !ia_checked_mul_size((size_t)out_segments_cap, 5u * sizeof(double), &seg_bytes)) {
        return IA_C11_ERR_OVERFLOW;
    }
    size_t sum_bytes = 9u * sizeof(double);
    if (ia_ranges_overlap(series, ser_bytes, out_summary, sum_bytes)
        || ia_ranges_overlap(series, ser_bytes, out_breaks, brk_bytes)
        || ia_ranges_overlap(series, ser_bytes, out_segments, seg_bytes)
        || ia_ranges_overlap(out_summary, sum_bytes, out_breaks, brk_bytes)
        || ia_ranges_overlap(out_summary, sum_bytes, out_segments, seg_bytes)
        || ia_ranges_overlap(out_breaks, brk_bytes, out_segments, seg_bytes)) {
        return IA_C11_ERR_ALIASING;
    }
    if (!ia_is_finite_slice(series, un)) {
        return IA_C11_ERR_NAN_INF;
    }

    size_t bw = 0u;
    double mu0_fixed = 0.0;
    double sigma0 = 1e-9;
    bool two_sample = false;

    if (use_known != 0) {
        bw = 0u;
        mu0_fixed = known_mu;
        sigma0 = (known_sigma > 1e-9) ? known_sigma : 1e-9;
        two_sample = false;
    } else {
        int32_t half_n = n / 2;
        int32_t bw_i = (baseline_window < half_n) ? baseline_window : half_n;
        if (bw_i < 4) bw_i = 4;
        bw = (size_t)bw_i;
        double mu0 = 0.0, sd0 = 0.0;
        ia_mean_std(series, bw, &mu0, &sd0);
        if (!isfinite(mu0) || !isfinite(sd0)) {
            return IA_C11_ERR_NAN_INF;
        }
        double df_corr = 1.5;
        if (bw > 3u) {
            double denom_df = (double)(bw - 3u);
            if (denom_df < 1.0) denom_df = 1.0;
            df_corr = sqrt((double)(bw - 1u) / denom_df);
        }
        mu0_fixed = mu0;
        sigma0 = sd0 * df_corr;
        if (sigma0 < 1e-9) sigma0 = 1e-9;
        two_sample = true;
    }

    double inv_sig = 1.0 / sigma0;
    double tau2 = tau * tau;
    double thresh_log = log(1.0 / alpha);
    size_t horizon = (un > bw) ? (un - bw) : 1u;
    double thresh_det = log(2.0 * (double)horizon / alpha);

    double s_glob = 0.0;
    size_t t_cnt = 0u;
    double s_pos = 0.0;
    double s_neg = 0.0;
    const double lam_det = 0.65;
    const double drift_det = 0.5 * 0.65 * 0.65;
    double mu_cur = mu0_fixed;
    double max_log_e = 0.0;
    int32_t first_rej_idx = -1;
    size_t n_breaks = 0u;
    int64_t last_break = (int64_t)bw - (int64_t)min_gap;
    double inv_bw = two_sample ? (1.0 / (double)bw) : 0.0;

    size_t seg_start = 0u;
    size_t n_segs = 0u;
    size_t seg_cap = (size_t)out_segments_cap;
    size_t brk_cap = (size_t)out_breaks_cap;

    for (size_t t = bw; t < un; ++t) {
        double xt = series[t];
        s_glob += (xt - mu0_fixed) * inv_sig;
        ++t_cnt;
        double tf = (double)t_cnt;
        double v_eff = two_sample ? (tf + tf * tf * inv_bw) : tf;
        double denom = 1.0 + tau2 * v_eff;
        double cur_log_e = 0.5 * ((tau2 * s_glob * s_glob) / denom - log(denom));
        if (!isfinite(cur_log_e)) {
            return IA_C11_ERR_NAN_INF;
        }
        if (cur_log_e > max_log_e) {
            max_log_e = cur_log_e;
        }
        if (first_rej_idx < 0 && cur_log_e >= thresh_log) {
            first_rej_idx = (int32_t)t;
        }

        double zl = (xt - mu_cur) * inv_sig;
        if (zl > 8.0) zl = 8.0;
        else if (zl < -8.0) zl = -8.0;
        s_pos = s_pos + lam_det * zl - drift_det;
        s_neg = s_neg - lam_det * zl - drift_det;
        if (s_pos < 0.0) s_pos = 0.0;
        if (s_neg < 0.0) s_neg = 0.0;

        if ((s_pos >= thresh_det || s_neg >= thresh_det)
            && ((int64_t)t - last_break) >= (int64_t)min_gap) {
            if (n_breaks < brk_cap) {
                out_breaks[n_breaks] = (int32_t)t;
            }
            if (n_segs < seg_cap && t > seg_start) {
                double sm = 0.0, ss = 0.0;
                ia_mean_std(series + seg_start, t - seg_start, &sm, &ss);
                size_t b = n_segs * 5u;
                out_segments[b] = (double)seg_start;
                out_segments[b + 1u] = (double)t;
                out_segments[b + 2u] = (double)(t - seg_start);
                out_segments[b + 3u] = sm;
                out_segments[b + 4u] = ss;
                ++n_segs;
            }
            seg_start = t;
            ++n_breaks;
            last_break = (int64_t)t;
            s_pos = 0.0;
            s_neg = 0.0;
            size_t w0 = (t >= 7u) ? (t - 7u) : 0u;
            double wsum = 0.0;
            for (size_t wi = w0; wi <= t; ++wi) {
                wsum += series[wi];
            }
            mu_cur = wsum / (double)(t - w0 + 1u);
        }
    }

    if (n_segs < seg_cap && un > seg_start) {
        double sm = 0.0, ss = 0.0;
        ia_mean_std(series + seg_start, un - seg_start, &sm, &ss);
        size_t b = n_segs * 5u;
        out_segments[b] = (double)seg_start;
        out_segments[b + 1u] = (double)un;
        out_segments[b + 2u] = (double)(un - seg_start);
        out_segments[b + 3u] = sm;
        out_segments[b + 4u] = ss;
    }

    if (!isfinite(max_log_e)) {
        return IA_C11_ERR_NAN_INF;
    }
    double max_e = exp((max_log_e < 700.0) ? max_log_e : 700.0);

    out_summary[0] = (double)un;
    out_summary[1] = (double)bw;
    out_summary[2] = mu0_fixed;
    out_summary[3] = sigma0;
    out_summary[4] = (first_rej_idx >= 0) ? 1.0 : 0.0;
    out_summary[5] = (double)first_rej_idx;
    out_summary[6] = max_log_e;
    out_summary[7] = max_e;
    out_summary[8] = (double)n_breaks;
    return IA_C11_OK;
}

/* =========================================================================
 * Atom 4: Hosking-Wallis PWM-GPD + 64-bit POPCNT EVT Contagion Shield
 * ========================================================================= */

static void ia_fit_gpd_pwm_sorted(
    const double *xs, size_t k, double *out_xi, double *out_beta
) {
    if (k <= 1u) {
        *out_xi = 0.0;
        double b = (k == 1u && xs[0] > 1e-9) ? xs[0] : 1e-9;
        *out_beta = b;
        return;
    }
    double inv_k = 1.0 / (double)k;
    double sum0 = 0.0;
    double sum1 = 0.0;
    for (size_t i = 0u; i < k; ++i) {
        sum0 += xs[i];
        sum1 += (1.0 - ((double)i + 0.65) * inv_k) * xs[i];
    }
    double a0 = sum0 * inv_k;
    double a1 = sum1 * inv_k;
    double denom = a0 - 2.0 * a1;
    if (fabs(denom) < 1e-12) {
        *out_xi = 0.0;
        *out_beta = (a0 > 1e-9) ? a0 : 1e-9;
        return;
    }
    double xi = 2.0 - a0 / denom;
    if (xi < -0.45) xi = -0.45;
    else if (xi > 0.75) xi = 0.75;
    double beta = (2.0 * a0 * a1) / denom;
    if (beta < 1e-9) beta = 1e-9;
    *out_xi = xi;
    *out_beta = beta;
}

int32_t ia_c11_evt_contagion_shield(
    const double *losses,
    int32_t m_assets,
    int32_t n_obs,
    double threshold_q,
    double alpha,
    double contagion_boost,
    double hedge_budget,
    double *out_summary,
    double *out_assets,
    double *out_dep
) {
    if (losses == NULL || out_summary == NULL || out_assets == NULL || out_dep == NULL) {
        return IA_C11_ERR_INVALID_PTR;
    }
    if (m_assets <= 0 || n_obs < 12) {
        return IA_C11_ERR_INVALID_ARG;
    }
    if (m_assets > IA_C11_MAX_ASSETS) {
        return IA_C11_ERR_DIM_LIMIT;
    }
    if (!isfinite(threshold_q) || !isfinite(alpha)
        || !isfinite(contagion_boost) || !isfinite(hedge_budget)) {
        return IA_C11_ERR_NAN_INF;
    }
    if (!(threshold_q > 0.0 && threshold_q < 1.0)
        || !(alpha > 0.0 && alpha < 1.0)
        || contagion_boost < 0.0) {
        return IA_C11_ERR_INVALID_ARG;
    }

    size_t m = (size_t)m_assets;
    size_t n = (size_t)n_obs;
    size_t total_losses = 0u, dep_len = 0u, assets_len = 0u;
    size_t loss_bytes = 0u, dep_bytes = 0u, assets_bytes = 0u;
    if (!ia_checked_mul_size(m, n, &total_losses)
        || !ia_checked_mul_size(m, m, &dep_len)
        || !ia_checked_mul_size(m, 9u, &assets_len)
        || !ia_checked_mul_size(total_losses, sizeof(double), &loss_bytes)
        || !ia_checked_mul_size(dep_len, sizeof(double), &dep_bytes)
        || !ia_checked_mul_size(assets_len, sizeof(double), &assets_bytes)) {
        return IA_C11_ERR_OVERFLOW;
    }
    size_t sum_bytes = 5u * sizeof(double);
    if (ia_ranges_overlap(losses, loss_bytes, out_summary, sum_bytes)
        || ia_ranges_overlap(losses, loss_bytes, out_assets, assets_bytes)
        || ia_ranges_overlap(losses, loss_bytes, out_dep, dep_bytes)
        || ia_ranges_overlap(out_summary, sum_bytes, out_assets, assets_bytes)
        || ia_ranges_overlap(out_summary, sum_bytes, out_dep, dep_bytes)
        || ia_ranges_overlap(out_assets, assets_bytes, out_dep, dep_bytes)) {
        return IA_C11_ERR_ALIASING;
    }
    if (!ia_is_finite_slice(losses, total_losses)) {
        return IA_C11_ERR_NAN_INF;
    }

    size_t words = (n + 63u) / 64u;
    size_t mask_words_total = 0u;
    size_t mask_bytes = 0u;
    if (!ia_checked_mul_size(m, words, &mask_words_total)
        || !ia_checked_mul_size(mask_words_total, sizeof(uint64_t), &mask_bytes)) {
        return IA_C11_ERR_OVERFLOW;
    }

    double *sxs = (double *)malloc(n * sizeof(double));
    double *exc = (double *)malloc(n * sizeof(double));
    uint64_t *masks = (uint64_t *)calloc(mask_words_total, sizeof(uint64_t));
    double *inv_cnts = (double *)malloc(m * sizeof(double));
    double *es_vals = (double *)malloc(m * sizeof(double));
    double *inflow_sums = (double *)calloc(m, sizeof(double));
    double *scores = (double *)malloc(m * sizeof(double));
    if (!sxs || !exc || !masks || !inv_cnts || !es_vals || !inflow_sums || !scores) {
        free(sxs); free(exc); free(masks); free(inv_cnts);
        free(es_vals); free(inflow_sums); free(scores);
        return IA_C11_ERR_OOM;
    }

    int32_t rc = IA_C11_OK;
    double one_minus_a = 1.0 - alpha;
    if (one_minus_a < 1e-9) one_minus_a = 1e-9;
    double inv_tail_alpha = 1.0 / one_minus_a;
    double inv_n = 1.0 / (double)n;

    for (size_t k = 0u; k < m; ++k) {
        const double *xs = losses + k * n;
        memcpy(sxs, xs, n * sizeof(double));
        ia_sort_f64(sxs, n);
        double u = ia_quantile_sorted(sxs, n, threshold_q);
        double emp_var = ia_quantile_sorted(sxs, n, alpha);

        uint64_t *mslice = masks + k * words;
        size_t nu = 0u;
        for (size_t t = 0u; t < n; ++t) {
            if (xs[t] > u) {
                mslice[t >> 6u] |= (1ULL << (t & 63u));
                ++nu;
            }
        }
        inv_cnts[k] = 1.0 / (double)((nu > 0u) ? nu : 1u);

        double xi = 0.0, beta = 1e-9;
        if (nu > 0u) {
            for (size_t j = 0u; j < nu; ++j) {
                exc[j] = sxs[n - nu + j] - u;
            }
            ia_fit_gpd_pwm_sorted(exc, nu, &xi, &beta);
        } else {
            ia_fit_gpd_pwm_sorted(exc, 0u, &xi, &beta);
        }

        double ratio = ((double)nu * inv_n) * inv_tail_alpha;
        if (ratio < 1e-9) ratio = 1e-9;
        double var_a = (fabs(xi) < 1e-6)
            ? (u + beta * log(ratio))
            : (u + (beta / xi) * (pow(ratio, xi) - 1.0));
        if (var_a < emp_var) var_a = emp_var;
        double es_denom = (1.0 - xi > 0.2) ? (1.0 - xi) : 0.2;
        double es_a = (var_a + beta - xi * u) / es_denom;
        if (es_a < var_a) es_a = var_a;
        if (!isfinite(var_a) || !isfinite(es_a)) {
            rc = IA_C11_ERR_NAN_INF;
            goto cleanup;
        }
        es_vals[k] = es_a;

        size_t abase = k * 9u;
        out_assets[abase] = u;
        out_assets[abase + 1u] = (double)nu;
        out_assets[abase + 2u] = xi;
        out_assets[abase + 3u] = beta;
        out_assets[abase + 4u] = var_a;
        out_assets[abase + 5u] = es_a;
    }

    for (size_t i = 0u; i < m; ++i) {
        out_dep[i * m + i] = 1.0;
        const uint64_t *mi = masks + i * words;
        double ici = inv_cnts[i];
        for (size_t j = i + 1u; j < m; ++j) {
            const uint64_t *mj = masks + j * words;
            uint32_t both = 0u;
            size_t w = 0u;
#if IA_C11_HAS_AVX2
            for (; w + 4u <= words; w += 4u) {
                __m256i va = _mm256_loadu_si256((const __m256i *)(mi + w));
                __m256i vb = _mm256_loadu_si256((const __m256i *)(mj + w));
                __m256i vand = _mm256_and_si256(va, vb);
                uint64_t tmp[4];
                _mm256_storeu_si256((__m256i *)tmp, vand);
                both += ia_popcount64(tmp[0]) + ia_popcount64(tmp[1])
                      + ia_popcount64(tmp[2]) + ia_popcount64(tmp[3]);
            }
#endif
            for (; w < words; ++w) {
                both += ia_popcount64(mi[w] & mj[w]);
            }
            double bf = (double)both;
            double lij = ia_round_4dp(bf * ici);
            double lji = ia_round_4dp(bf * inv_cnts[j]);
            out_dep[i * m + j] = lij;
            out_dep[j * m + i] = lji;
            inflow_sums[j] += lij;
            inflow_sums[i] += lji;
        }
    }

    double inv_m = 1.0 / (double)((m > 1u) ? (m - 1u) : 1u);
    double unhedged = 0.0;
    double max_sc = 0.0;
    size_t top_idx = 0u;
    double top_score = -INFINITY;

    for (size_t i = 0u; i < m; ++i) {
        double avg_lam = inflow_sums[i] * inv_m;
        double amp_es = es_vals[i] * (1.0 + contagion_boost * avg_lam);
        if (!isfinite(amp_es)) {
            rc = IA_C11_ERR_NAN_INF;
            goto cleanup;
        }
        double sc_v = (amp_es > 0.0) ? amp_es : 0.0;
        scores[i] = sc_v;
        unhedged += sc_v;
        if (sc_v > max_sc) max_sc = sc_v;
        if (sc_v > top_score) {
            top_score = sc_v;
            top_idx = i;
        }
        size_t abase = i * 9u;
        out_assets[abase + 6u] = avg_lam;
        out_assets[abase + 7u] = amp_es;
    }

    double hb = hedge_budget;
    if (hb < 0.0) hb = 0.0;
    else if (hb > 0.95) hb = 0.95;

    double norm_sq_sum = 0.0;
    if (max_sc > 0.0) {
        double inv_max = 1.0 / max_sc;
        for (size_t i = 0u; i < m; ++i) {
            double sn = scores[i] * inv_max;
            norm_sq_sum += sn * sn;
        }
    }
    double hedged = 0.0;
    for (size_t i = 0u; i < m; ++i) {
        double cov = 0.0;
        if (max_sc > 0.0 && norm_sq_sum > 0.0) {
            double sn = scores[i] / max_sc;
            cov = hb * (double)m * (sn * sn) / norm_sq_sum;
            if (cov > 0.85) cov = 0.85;
        }
        out_assets[i * 9u + 8u] = cov;
        hedged += scores[i] * (1.0 - cov);
    }

    double unh_denom = (unhedged > 1e-9) ? unhedged : 1e-9;
    double red_pct = (1.0 - hedged / unh_denom) * 100.0;
    if (!isfinite(unhedged) || !isfinite(hedged) || !isfinite(red_pct)) {
        rc = IA_C11_ERR_NAN_INF;
        goto cleanup;
    }

    out_summary[0] = unhedged;
    out_summary[1] = hedged;
    out_summary[2] = red_pct;
    out_summary[3] = (double)top_idx;
    out_summary[4] = hb;

cleanup:
    free(sxs);
    free(exc);
    free(masks);
    free(inv_cnts);
    free(es_vals);
    free(inflow_sums);
    free(scores);
    return rc;
}

/* =========================================================================
 * Atom 7: Sherman-Morrison O(d^2) LinUCB Pricing Bandit + PAVA Guardrail
 * ========================================================================= */

typedef struct {
    double price;
    size_t orig;
} IaPricePair;

typedef struct {
    double sum;
    size_t cnt;
} IaPavaBlock;

static size_t ia_pava_nonincreasing(
    const double *vals, size_t k, double *out, IaPavaBlock *blocks
) {
    size_t nb = 0u;
    size_t merges = 0u;
    for (size_t i = 0u; i < k; ++i) {
        blocks[nb].sum = vals[i];
        blocks[nb].cnt = 1u;
        ++nb;
        while (nb >= 2u) {
            double m_prev = blocks[nb - 2u].sum / (double)blocks[nb - 2u].cnt;
            double m_last = blocks[nb - 1u].sum / (double)blocks[nb - 1u].cnt;
            if (m_prev < m_last - 1e-15) {
                blocks[nb - 2u].sum += blocks[nb - 1u].sum;
                blocks[nb - 2u].cnt += blocks[nb - 1u].cnt;
                --nb;
                ++merges;
            } else {
                break;
            }
        }
    }
    size_t pos = 0u;
    for (size_t b = 0u; b < nb; ++b) {
        double mean = blocks[b].sum / (double)blocks[b].cnt;
        for (size_t c = 0u; c < blocks[b].cnt; ++c) {
            out[pos++] = mean;
        }
    }
    return merges;
}

int32_t ia_c11_bandit_linucb(
    const double *contexts,
    int32_t t_rounds,
    int32_t d,
    const double *prices,
    int32_t k_arms,
    const double *rewards,
    const double *cost_floors,
    double alpha_ucb,
    double l2_reg,
    double delta,
    int32_t monotone_guardrail,
    int32_t use_demand_bounds,
    double demand_lo,
    double demand_hi,
    double *out_summary,
    double *out_final_thetas
) {
    if (contexts == NULL || prices == NULL || rewards == NULL
        || out_summary == NULL || out_final_thetas == NULL) {
        return IA_C11_ERR_INVALID_PTR;
    }
    if (t_rounds <= 0 || d <= 0 || k_arms <= 0) {
        return IA_C11_ERR_INVALID_ARG;
    }
    if (d > IA_C11_MAX_BANDIT_D || k_arms > IA_C11_MAX_BANDIT_K) {
        return IA_C11_ERR_DIM_LIMIT;
    }
    if (!isfinite(alpha_ucb) || !isfinite(l2_reg) || !isfinite(delta)) {
        return IA_C11_ERR_NAN_INF;
    }
    if (use_demand_bounds != 0 && (!isfinite(demand_lo) || !isfinite(demand_hi))) {
        return IA_C11_ERR_NAN_INF;
    }
    if (l2_reg <= 0.0 || !(delta > 0.0 && delta < 1.0) || alpha_ucb < 0.0
        || (use_demand_bounds != 0 && demand_lo > demand_hi)) {
        return IA_C11_ERR_INVALID_ARG;
    }

    size_t ut = (size_t)t_rounds;
    size_t ud = (size_t)d;
    size_t uk = (size_t)k_arms;
    size_t ctx_len = 0u, rew_len = 0u, th_len = 0u, ainv_len = 0u, dd = 0u;
    size_t ctx_bytes = 0u, pr_bytes = 0u, rew_bytes = 0u, fl_bytes = 0u, th_bytes = 0u, ainv_bytes = 0u;
    if (!ia_checked_mul_size(ut, ud, &ctx_len)
        || !ia_checked_mul_size(ut, uk, &rew_len)
        || !ia_checked_mul_size(uk, ud, &th_len)
        || !ia_checked_mul_size(ud, ud, &dd)
        || !ia_checked_mul_size(uk, dd, &ainv_len)
        || !ia_checked_mul_size(ctx_len, sizeof(double), &ctx_bytes)
        || !ia_checked_mul_size(uk, sizeof(double), &pr_bytes)
        || !ia_checked_mul_size(rew_len, sizeof(double), &rew_bytes)
        || !ia_checked_mul_size(ut, sizeof(double), &fl_bytes)
        || !ia_checked_mul_size(th_len, sizeof(double), &th_bytes)
        || !ia_checked_mul_size(ainv_len, sizeof(double), &ainv_bytes)) {
        return IA_C11_ERR_OVERFLOW;
    }
    size_t sum_bytes = 10u * sizeof(double);
    if (ia_ranges_overlap(contexts, ctx_bytes, out_summary, sum_bytes)
        || ia_ranges_overlap(contexts, ctx_bytes, out_final_thetas, th_bytes)
        || ia_ranges_overlap(prices, pr_bytes, out_summary, sum_bytes)
        || ia_ranges_overlap(prices, pr_bytes, out_final_thetas, th_bytes)
        || ia_ranges_overlap(rewards, rew_bytes, out_summary, sum_bytes)
        || ia_ranges_overlap(rewards, rew_bytes, out_final_thetas, th_bytes)
        || (cost_floors != NULL && (
            ia_ranges_overlap(cost_floors, fl_bytes, out_summary, sum_bytes)
            || ia_ranges_overlap(cost_floors, fl_bytes, out_final_thetas, th_bytes)))
        || ia_ranges_overlap(out_summary, sum_bytes, out_final_thetas, th_bytes)) {
        return IA_C11_ERR_ALIASING;
    }
    if (!ia_is_finite_slice(contexts, ctx_len)
        || !ia_is_finite_slice(prices, uk)
        || !ia_is_finite_slice(rewards, rew_len)
        || (cost_floors != NULL && !ia_is_finite_slice(cost_floors, ut))) {
        return IA_C11_ERR_NAN_INF;
    }

    IaPricePair *pairs = (IaPricePair *)malloc(uk * sizeof(IaPricePair));
    double *ainvs = (double *)calloc(ainv_len, sizeof(double));
    double *thetas = (double *)calloc(th_len, sizeof(double));
    double *log_dets = (double *)calloc(uk, sizeof(double));
    double *raw_d = (double *)malloc(uk * sizeof(double));
    double *g_d = (double *)malloc(uk * sizeof(double));
    double *sigs = (double *)malloc(uk * sizeof(double));
    double *scores = (double *)malloc(uk * sizeof(double));
    double *v_vec = (double *)malloc(ud * sizeof(double));
    IaPavaBlock *pava_blk = (IaPavaBlock *)malloc(uk * sizeof(IaPavaBlock));
    if (!pairs || !ainvs || !thetas || !log_dets || !raw_d || !g_d
        || !sigs || !scores || !v_vec || !pava_blk) {
        free(pairs); free(ainvs); free(thetas); free(log_dets);
        free(raw_d); free(g_d); free(sigs); free(scores);
        free(v_vec); free(pava_blk);
        return IA_C11_ERR_OOM;
    }

    int32_t rc = IA_C11_OK;
    for (size_t k = 0u; k < uk; ++k) {
        pairs[k].price = prices[k];
        pairs[k].orig = k;
    }
    /* Stable insertion sort ascending by price (k <= 256) */
    for (size_t i = 1u; i < uk; ++i) {
        IaPricePair key = pairs[i];
        size_t j = i;
        while (j > 0u && pairs[j - 1u].price > key.price) {
            pairs[j] = pairs[j - 1u];
            --j;
        }
        pairs[j] = key;
    }

    double inv_reg = 1.0 / l2_reg;
    if (!isfinite(inv_reg)) {
        rc = IA_C11_ERR_NAN_INF;
        goto cleanup;
    }
    for (size_t k = 0u; k < uk; ++k) {
        double *ai = ainvs + k * dd;
        for (size_t i = 0u; i < ud; ++i) {
            ai[i * ud + i] = inv_reg;
        }
    }

    double min_floor = (cost_floors != NULL) ? cost_floors[0] : 0.0;
    if (cost_floors != NULL) {
        for (size_t t = 1u; t < ut; ++t) {
            if (cost_floors[t] < min_floor) min_floor = cost_floors[t];
        }
    }
    double max_margin = pairs[uk - 1u].price - min_floor;
    if (max_margin < 1e-9) max_margin = 1e-9;

    double cum_profit = 0.0;
    double opt_profit = 0.0;
    double emp_bound = 0.0;
    double max_u = 0.0;
    uint64_t mono_merges = 0u;
    uint64_t floor_blocks = 0u;
    uint64_t floor_fallbacks = 0u;

    for (size_t t = 0u; t < ut; ++t) {
        const double *x = contexts + t * ud;
        double fl = (cost_floors != NULL) ? cost_floors[t] : 0.0;

        for (size_t k = 0u; k < uk; ++k) {
            const double *th = thetas + k * ud;
            const double *ai = ainvs + k * dd;
            double mu = ia_dot_f64(th, x, ud);
            double var = 0.0;
            for (size_t i = 0u; i < ud; ++i) {
                var += x[i] * ia_dot_f64(ai + i * ud, x, ud);
            }
            double sig = sqrt(var > 0.0 ? var : 0.0);
            sigs[k] = sig;
            double est_d = mu + alpha_ucb * sig;
            if (use_demand_bounds != 0) {
                if (est_d < demand_lo) est_d = demand_lo;
                else if (est_d > demand_hi) est_d = demand_hi;
            }
            raw_d[k] = est_d;
        }

        if (monotone_guardrail != 0 && uk > 1u) {
            mono_merges += ia_pava_nonincreasing(raw_d, uk, g_d, pava_blk);
        } else {
            memcpy(g_d, raw_d, uk * sizeof(double));
        }

        size_t feas_cnt = 0u;
        size_t best_s = uk - 1u;
        double best_sc = -INFINITY;
        for (size_t k = 0u; k < uk; ++k) {
            double sc = (pairs[k].price - fl) * g_d[k];
            scores[k] = sc;
            if (pairs[k].price >= fl - 1e-12) {
                if (feas_cnt == 0u || sc > best_sc) {
                    best_sc = sc;
                    best_s = k;
                }
                ++feas_cnt;
            }
        }
        floor_blocks += (uint64_t)(uk - feas_cnt);
        if (feas_cnt == 0u) {
            best_s = uk - 1u;
            ++floor_fallbacks;
        }

        const double *row_r = rewards + t * uk;
        double y_obs = row_r[pairs[best_s].orig];
        if (feas_cnt > 0u) {
            double best_opt = -INFINITY;
            for (size_t k = 0u; k < uk; ++k) {
                if (pairs[k].price >= fl - 1e-12) {
                    double v = (pairs[k].price - fl) * row_r[pairs[k].orig];
                    if (v > best_opt) best_opt = v;
                }
            }
            opt_profit += best_opt;
        } else {
            opt_profit += (pairs[uk - 1u].price - fl) * row_r[pairs[uk - 1u].orig];
        }

        double margin_best = pairs[best_s].price - fl;
        cum_profit += margin_best * y_obs;
        emp_bound += 2.0 * (margin_best > 0.0 ? margin_best : 0.0) * alpha_ucb * sigs[best_s];

        double *ai = ainvs + best_s * dd;
        double *th = thetas + best_s * ud;
        for (size_t i = 0u; i < ud; ++i) {
            v_vec[i] = ia_dot_f64(ai + i * ud, x, ud);
        }
        double u_q = ia_dot_f64(x, v_vec, ud);
        if (!isfinite(u_q)) {
            rc = IA_C11_ERR_NAN_INF;
            goto cleanup;
        }
        if (u_q < 0.0) u_q = 0.0;
        if (u_q > max_u) max_u = u_q;
        double denom = 1.0 + u_q;
        log_dets[best_s] += log(denom);
        double inv_d = 1.0 / denom;
        double ed = (y_obs - ia_dot_f64(th, x, ud)) * inv_d;
        if (!isfinite(ed)) {
            rc = IA_C11_ERR_NAN_INF;
            goto cleanup;
        }
        for (size_t i = 0u; i < ud; ++i) {
            double vi = v_vec[i];
            th[i] += ed * vi;
            ia_rank1_sub_f64(ai + i * ud, v_vec, vi * inv_d, ud);
        }
    }

    double gamma_tot = 0.0;
    double max_th_norm = 1.0;
    for (size_t k = 0u; k < uk; ++k) {
        gamma_tot += log_dets[k];
        const double *th = thetas + k * ud;
        double tn = sqrt(ia_dot_f64(th, th, ud));
        if (tn > max_th_norm) max_th_norm = tn;
        memcpy(out_final_thetas + pairs[k].orig * ud, th, ud * sizeof(double));
    }

    double log1p_u = log1p(max_u);
    if (log1p_u < 1e-12) log1p_u = 1e-12;
    double kappa_ell = max_u / log1p_u;
    if (kappa_ell < 1.0) kappa_ell = 1.0;
    double beta_t = sqrt(l2_reg) * max_th_norm + sqrt(2.0 * log(1.0 / delta) + gamma_tot);
    double max_ab = (alpha_ucb > beta_t) ? alpha_ucb : beta_t;
    double g_cl = (gamma_tot > 1e-9) ? gamma_tot : 1e-9;
    double oful_bound = 2.0 * max_margin * max_ab * sqrt(kappa_ell * (double)ut * g_cl);
    double cum_regret = opt_profit - cum_profit;
    if (cum_regret < 0.0) cum_regret = 0.0;

    if (!isfinite(cum_profit) || !isfinite(opt_profit) || !isfinite(oful_bound)
        || !isfinite(gamma_tot)) {
        rc = IA_C11_ERR_NAN_INF;
        goto cleanup;
    }

    out_summary[0] = cum_profit;
    out_summary[1] = opt_profit;
    out_summary[2] = cum_regret;
    out_summary[3] = emp_bound;
    out_summary[4] = oful_bound;
    out_summary[5] = (cum_regret <= oful_bound + 1e-9) ? 1.0 : 0.0;
    out_summary[6] = gamma_tot;
    out_summary[7] = (double)mono_merges;
    out_summary[8] = (double)floor_blocks;
    out_summary[9] = (double)floor_fallbacks;

cleanup:
    free(pairs);
    free(ainvs);
    free(thetas);
    free(log_dets);
    free(raw_d);
    free(g_d);
    free(sigs);
    free(scores);
    free(v_vec);
    free(pava_blk);
    return rc;
}

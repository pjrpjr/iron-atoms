/*
 * Iron Atoms Core — ISO C11 Native Atomic Kernels Public ABI Header.
 *
 * Zero external dependencies (ISO C11 standard library + libm only).
 * Implements memory-safe, zero-trust, SIMD-accelerated C11 kernels matching
 * the pure-Python mathematical micro-kernels in `iron_atoms_core`:
 *   - Atom 1: ia_c11_dispatch_neg_price, ia_c11_bisect_cliffs
 *   - Atom 3: ia_c11_score_batch_i64
 *   - Atom 4: ia_c11_eprocess_regime_break, ia_c11_evt_contagion_shield
 *   - Atom 7: ia_c11_bandit_linucb
 */
#ifndef IRON_ATOMS_C11_H
#define IRON_ATOMS_C11_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define IA_C11_ABI_VERSION 0x00010000u

/* Zero-trust status codes (aligned with @iron-atoms/wasm-core ABI) */
#define IA_C11_OK             0
#define IA_C11_ERR_INVALID_PTR (-1)
#define IA_C11_ERR_OOM         (-2)
#define IA_C11_ERR_INVALID_ARG (-3)
#define IA_C11_ERR_NAN_INF     (-4)
#define IA_C11_ERR_OVERFLOW    (-5)
#define IA_C11_ERR_DIM_LIMIT   (-6)
#define IA_C11_ERR_ALIASING    (-7)

/* Atom 1 dispatch schedule mode codes */
#define IA_MODE_IDLE         0u
#define IA_MODE_CHARGE       1u
#define IA_MODE_DISCHARGE    2u
#define IA_MODE_GRID_COMPUTE 3u
#define IA_MODE_BATT_COMPUTE 4u

/* Atom 1 bisect_cliffs function specification kinds */
#define IA_FN_TENDER_SCORING 1
#define IA_FN_PIECEWISE_POLY 2

/* Dimension safety caps */
#define IA_C11_MAX_PROBES    4096
#define IA_C11_MAX_CLIFFS    64
#define IA_C11_MAX_MIN_RUN   256
#define IA_C11_MAX_SOC_STEPS 128
#define IA_C11_MAX_ASSETS    256
#define IA_C11_MAX_BANDIT_D  128
#define IA_C11_MAX_BANDIT_K  256

uint32_t ia_c11_abi_version(void);
const char *ia_c11_simd_mode(void);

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
);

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
);

int32_t ia_c11_score_batch_i64(
    const int64_t *values,
    int32_t n,
    int64_t *out_score
);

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
);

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
);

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
);

#ifdef __cplusplus
}
#endif

#endif /* IRON_ATOMS_C11_H */

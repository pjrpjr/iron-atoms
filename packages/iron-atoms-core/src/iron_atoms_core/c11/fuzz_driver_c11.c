/*
 * Iron Atoms Core — Deterministic ISO C11 ASan/UBSan Differential Fuzz Driver.
 *
 * Reads a deterministic binary corpus of test vectors across all 6 C11 atomic
 * kernels (plus adversarial NULL/NaN/Inf/overflow/aliasing cases), executes
 * every vector with exact-sized per-vector heap allocations (so AddressSanitizer
 * redzones surround every input/output buffer and LeakSanitizer validates zero
 * leaks), and writes binary output records for differential verification against
 * the pure-Python `iron_atoms_core` reference implementations.
 *
 * Usage:
 *   fuzz_driver_c11 <input_corpus.bin> <output_results.bin>
 */
#include "iron_atoms_c11.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CORPUS_MAGIC 0x4941465Au /* IAFZ */
#define RESULT_MAGIC 0x49414652u /* IAFR */
#define CORPUS_VER   1u

#define OP_DISPATCH  1u
#define OP_BISECT    2u
#define OP_SCORE_I64 3u
#define OP_EPROCESS  4u
#define OP_EVT       5u
#define OP_BANDIT    6u

static int read_exact(FILE *fp, void *dst, size_t bytes) {
    if (bytes == 0u) {
        return 1;
    }
    return fread(dst, 1u, bytes, fp) == bytes;
}

static int write_exact(FILE *fp, const void *src, size_t bytes) {
    if (bytes == 0u) {
        return 1;
    }
    return fwrite(src, 1u, bytes, fp) == bytes;
}

static int read_u32(FILE *fp, uint32_t *v) { return read_exact(fp, v, sizeof(*v)); }
static int read_i32(FILE *fp, int32_t *v)  { return read_exact(fp, v, sizeof(*v)); }
static int write_u32(FILE *fp, uint32_t v) { return write_exact(fp, &v, sizeof(v)); }
static int write_i32(FILE *fp, int32_t v)  { return write_exact(fp, &v, sizeof(v)); }
static int write_i64(FILE *fp, int64_t v)  { return write_exact(fp, &v, sizeof(v)); }

static void *exact_malloc(size_t bytes) {
    if (bytes == 0u) {
        return NULL;
    }
    return malloc(bytes);
}

static int run_dispatch(FILE *fin, FILE *fout) {
    int32_t n = 0, min_run = 0, max_soc = 0, flags = 0;
    double params[8];
    if (!read_i32(fin, &n) || !read_i32(fin, &min_run)
        || !read_i32(fin, &max_soc) || !read_i32(fin, &flags)
        || !read_exact(fin, params, sizeof(params))) {
        return 0;
    }
    size_t n_buf = (n > 0) ? (size_t)n : 0u;
    size_t pr_alloc = n_buf;
    if ((flags & 8) != 0 && pr_alloc < 16u) {
        pr_alloc = 16u;
    }
    double *prices = (double *)exact_malloc(pr_alloc * sizeof(double));
    if (pr_alloc > 0u && prices == NULL) return 0;
    if (n_buf > 0u && !read_exact(fin, prices, n_buf * sizeof(double))) {
        free(prices);
        return 0;
    }

    double *out_sum = (double *)calloc(16u, sizeof(double));
    uint8_t *out_sched = (uint8_t *)exact_malloc(n_buf);
    if (out_sum == NULL || (n_buf > 0u && out_sched == NULL)) {
        free(prices); free(out_sum); free(out_sched);
        return 0;
    }
    if (n_buf > 0u) {
        memset(out_sched, 0, n_buf);
    }

    const double *p_arg = ((flags & 1) != 0) ? NULL : prices;
    double *sum_arg = ((flags & 2) != 0) ? NULL : (((flags & 8) != 0) ? prices : out_sum);
    uint8_t *sched_arg = ((flags & 4) != 0) ? NULL : out_sched;

    int32_t rc = ia_c11_dispatch_neg_price(
        p_arg, n,
        params[0], params[1], min_run, params[2], params[3],
        params[4], params[5], params[6], params[7], max_soc,
        sum_arg, sched_arg
    );

    int32_t sched_out_len = (rc == IA_C11_OK && n > 0) ? n : 0;
    int ok = write_i32(fout, rc)
        && write_exact(fout, out_sum, 16u * sizeof(double))
        && write_i32(fout, sched_out_len)
        && (sched_out_len == 0 || write_exact(fout, out_sched, (size_t)sched_out_len));

    free(prices);
    free(out_sum);
    free(out_sched);
    return ok;
}

static int run_bisect(FILE *fin, FILE *fout) {
    int32_t fn_kind = 0, fn_params_len = 0, coarse_probes = 0, max_cliffs = 0;
    int32_t optimize = 0, out_cliffs_cap = 0, flags = 0;
    double dparams[5];
    if (!read_i32(fin, &fn_kind) || !read_i32(fin, &fn_params_len)
        || !read_i32(fin, &coarse_probes) || !read_i32(fin, &max_cliffs)
        || !read_i32(fin, &optimize) || !read_i32(fin, &out_cliffs_cap)
        || !read_i32(fin, &flags) || !read_exact(fin, dparams, sizeof(dparams))) {
        return 0;
    }
    size_t np_buf = (fn_params_len > 0) ? (size_t)fn_params_len : 0u;
    size_t np_alloc = np_buf;
    if ((flags & 8) != 0 && np_alloc < 5u) {
        np_alloc = 5u;
    }
    double *fn_params = (double *)exact_malloc(np_alloc * sizeof(double));
    if (np_alloc > 0u && fn_params == NULL) return 0;
    if (np_buf > 0u && !read_exact(fin, fn_params, np_buf * sizeof(double))) {
        free(fn_params);
        return 0;
    }

    size_t cap_u = (out_cliffs_cap > 0) ? (size_t)out_cliffs_cap : 0u;
    double *out_sum = (double *)calloc(5u, sizeof(double));
    double *out_cliffs = (double *)exact_malloc(cap_u * 8u * sizeof(double));
    if (out_sum == NULL || (cap_u > 0u && out_cliffs == NULL)) {
        free(fn_params); free(out_sum); free(out_cliffs);
        return 0;
    }
    if (cap_u > 0u) {
        memset(out_cliffs, 0, cap_u * 8u * sizeof(double));
    }

    const double *p_arg = ((flags & 1) != 0) ? NULL : fn_params;
    double *sum_arg = ((flags & 2) != 0) ? NULL : (((flags & 8) != 0) ? fn_params : out_sum);
    double *cliffs_arg = ((flags & 4) != 0) ? NULL : out_cliffs;

    int32_t rc = ia_c11_bisect_cliffs(
        fn_kind, p_arg, fn_params_len,
        dparams[0], dparams[1], dparams[2],
        coarse_probes, max_cliffs,
        dparams[3], dparams[4], optimize,
        sum_arg, cliffs_arg, out_cliffs_cap
    );

    int32_t n_written = 0;
    if (rc == IA_C11_OK) {
        int32_t found = (int32_t)out_sum[0];
        if (found < 0) found = 0;
        n_written = (found < out_cliffs_cap) ? found : out_cliffs_cap;
        if (n_written < 0) n_written = 0;
    }
    int ok = write_i32(fout, rc)
        && write_exact(fout, out_sum, 5u * sizeof(double))
        && write_i32(fout, n_written)
        && (n_written == 0 || write_exact(fout, out_cliffs, (size_t)n_written * 8u * sizeof(double)));

    free(fn_params);
    free(out_sum);
    free(out_cliffs);
    return ok;
}

static int run_score_i64(FILE *fin, FILE *fout) {
    int32_t n = 0, flags = 0;
    if (!read_i32(fin, &n) || !read_i32(fin, &flags)) {
        return 0;
    }
    size_t n_buf = (n > 0) ? (size_t)n : 0u;
    size_t alloc_n = n_buf;
    if ((flags & 4) != 0 && alloc_n < 1u) {
        alloc_n = 1u;
    }
    int64_t *vals = (int64_t *)exact_malloc(alloc_n * sizeof(int64_t));
    if (alloc_n > 0u && vals == NULL) return 0;
    if (n_buf > 0u && !read_exact(fin, vals, n_buf * sizeof(int64_t))) {
        free(vals);
        return 0;
    }
    int64_t *out_sc = (int64_t *)calloc(1u, sizeof(int64_t));
    if (out_sc == NULL) {
        free(vals);
        return 0;
    }

    const int64_t *v_arg = ((flags & 1) != 0) ? NULL : vals;
    int64_t *o_arg = ((flags & 2) != 0) ? NULL : (((flags & 4) != 0) ? vals : out_sc);

    int32_t rc = ia_c11_score_batch_i64(v_arg, n, o_arg);
    int ok = write_i32(fout, rc) && write_i64(fout, *out_sc);

    free(vals);
    free(out_sc);
    return ok;
}

static int run_eprocess(FILE *fin, FILE *fout) {
    int32_t n = 0, bw = 0, min_gap = 0, use_known = 0;
    int32_t brk_cap = 0, seg_cap = 0, flags = 0;
    double dparams[4];
    if (!read_i32(fin, &n) || !read_i32(fin, &bw) || !read_i32(fin, &min_gap)
        || !read_i32(fin, &use_known) || !read_i32(fin, &brk_cap)
        || !read_i32(fin, &seg_cap) || !read_i32(fin, &flags)
        || !read_exact(fin, dparams, sizeof(dparams))) {
        return 0;
    }
    size_t n_buf = (n > 0) ? (size_t)n : 0u;
    size_t ser_alloc = n_buf;
    if ((flags & 16) != 0 && ser_alloc < 9u) {
        ser_alloc = 9u;
    }
    double *series = (double *)exact_malloc(ser_alloc * sizeof(double));
    if (ser_alloc > 0u && series == NULL) return 0;
    if (n_buf > 0u && !read_exact(fin, series, n_buf * sizeof(double))) {
        free(series);
        return 0;
    }

    size_t b_u = (brk_cap > 0) ? (size_t)brk_cap : 0u;
    size_t s_u = (seg_cap > 0) ? (size_t)seg_cap : 0u;
    double *out_sum = (double *)calloc(9u, sizeof(double));
    int32_t *out_brk = (int32_t *)exact_malloc(b_u * sizeof(int32_t));
    double *out_seg = (double *)exact_malloc(s_u * 5u * sizeof(double));
    if (out_sum == NULL || (b_u > 0u && out_brk == NULL) || (s_u > 0u && out_seg == NULL)) {
        free(series); free(out_sum); free(out_brk); free(out_seg);
        return 0;
    }
    if (b_u > 0u) memset(out_brk, 0, b_u * sizeof(int32_t));
    if (s_u > 0u) memset(out_seg, 0, s_u * 5u * sizeof(double));

    const double *ser_arg = ((flags & 1) != 0) ? NULL : series;
    double *sum_arg = ((flags & 2) != 0) ? NULL : (((flags & 16) != 0) ? series : out_sum);
    int32_t *brk_arg = ((flags & 4) != 0) ? NULL : out_brk;
    double *seg_arg = ((flags & 8) != 0) ? NULL : out_seg;

    int32_t rc = ia_c11_eprocess_regime_break(
        ser_arg, n, dparams[0], bw, dparams[1], min_gap,
        use_known, dparams[2], dparams[3],
        sum_arg, brk_arg, brk_cap, seg_arg, seg_cap
    );

    int32_t n_brk_out = 0;
    if (rc == IA_C11_OK) {
        int32_t nb = (int32_t)out_sum[8];
        if (nb < 0) nb = 0;
        n_brk_out = (nb < brk_cap) ? nb : brk_cap;
        if (n_brk_out < 0) n_brk_out = 0;
    }
    int ok = write_i32(fout, rc)
        && write_exact(fout, out_sum, 9u * sizeof(double))
        && write_i32(fout, n_brk_out)
        && (n_brk_out == 0 || write_exact(fout, out_brk, (size_t)n_brk_out * sizeof(int32_t)));

    free(series);
    free(out_sum);
    free(out_brk);
    free(out_seg);
    return ok;
}

static int run_evt(FILE *fin, FILE *fout) {
    int32_t m_assets = 0, n_obs = 0, flags = 0;
    double dparams[4];
    if (!read_i32(fin, &m_assets) || !read_i32(fin, &n_obs)
        || !read_i32(fin, &flags) || !read_exact(fin, dparams, sizeof(dparams))) {
        return 0;
    }
    size_t m_u = (m_assets > 0 && m_assets <= IA_C11_MAX_ASSETS) ? (size_t)m_assets : 0u;
    size_t n_u = (n_obs > 0) ? (size_t)n_obs : 0u;
    size_t loss_len = (m_assets > 0 && n_obs > 0 && m_assets <= IA_C11_MAX_ASSETS) ? (m_u * n_u) : 0u;
    size_t loss_alloc = loss_len;
    if ((flags & 16) != 0 && loss_alloc < (m_u * m_u)) {
        loss_alloc = m_u * m_u;
    }
    double *losses = (double *)exact_malloc(loss_alloc * sizeof(double));
    if (loss_alloc > 0u && losses == NULL) return 0;
    if (loss_len > 0u && !read_exact(fin, losses, loss_len * sizeof(double))) {
        free(losses);
        return 0;
    }

    size_t assets_len = m_u * 9u;
    size_t dep_len = m_u * m_u;
    double *out_sum = (double *)calloc(5u, sizeof(double));
    double *out_assets = (double *)exact_malloc(assets_len * sizeof(double));
    double *out_dep = (double *)exact_malloc(dep_len * sizeof(double));
    if (out_sum == NULL
        || (assets_len > 0u && out_assets == NULL)
        || (dep_len > 0u && out_dep == NULL)) {
        free(losses); free(out_sum); free(out_assets); free(out_dep);
        return 0;
    }
    if (assets_len > 0u) memset(out_assets, 0, assets_len * sizeof(double));
    if (dep_len > 0u) memset(out_dep, 0, dep_len * sizeof(double));

    const double *l_arg = ((flags & 1) != 0) ? NULL : losses;
    double *sum_arg = ((flags & 2) != 0) ? NULL : out_sum;
    double *ast_arg = ((flags & 4) != 0) ? NULL : out_assets;
    double *dep_arg = ((flags & 8) != 0) ? NULL : (((flags & 16) != 0) ? losses : out_dep);

    int32_t rc = ia_c11_evt_contagion_shield(
        l_arg, m_assets, n_obs,
        dparams[0], dparams[1], dparams[2], dparams[3],
        sum_arg, ast_arg, dep_arg
    );

    int32_t a_out = (rc == IA_C11_OK) ? (int32_t)assets_len : 0;
    int32_t d_out = (rc == IA_C11_OK) ? (int32_t)dep_len : 0;
    int ok = write_i32(fout, rc)
        && write_exact(fout, out_sum, 5u * sizeof(double))
        && write_i32(fout, a_out)
        && (a_out == 0 || write_exact(fout, out_assets, (size_t)a_out * sizeof(double)))
        && write_i32(fout, d_out)
        && (d_out == 0 || write_exact(fout, out_dep, (size_t)d_out * sizeof(double)));

    free(losses);
    free(out_sum);
    free(out_assets);
    free(out_dep);
    return ok;
}

static int run_bandit(FILE *fin, FILE *fout) {
    int32_t t_rounds = 0, d = 0, k_arms = 0, has_floors = 0;
    int32_t mono = 0, use_db = 0, flags = 0;
    double dparams[5];
    if (!read_i32(fin, &t_rounds) || !read_i32(fin, &d) || !read_i32(fin, &k_arms)
        || !read_i32(fin, &has_floors) || !read_i32(fin, &mono)
        || !read_i32(fin, &use_db) || !read_i32(fin, &flags)
        || !read_exact(fin, dparams, sizeof(dparams))) {
        return 0;
    }

    size_t ut = (t_rounds > 0) ? (size_t)t_rounds : 0u;
    size_t ud = (d > 0 && d <= IA_C11_MAX_BANDIT_D) ? (size_t)d : 0u;
    size_t uk = (k_arms > 0 && k_arms <= IA_C11_MAX_BANDIT_K) ? (size_t)k_arms : 0u;
    size_t ctx_len = (t_rounds > 0 && d > 0 && d <= IA_C11_MAX_BANDIT_D) ? (ut * ud) : 0u;
    size_t pr_len = uk;
    size_t rew_len = (t_rounds > 0 && k_arms > 0 && k_arms <= IA_C11_MAX_BANDIT_K) ? (ut * uk) : 0u;
    size_t fl_len = (has_floors != 0 && t_rounds > 0) ? ut : 0u;
    size_t th_len = (ud > 0u && uk > 0u) ? (uk * ud) : 0u;

    size_t ctx_alloc = ctx_len;
    if ((flags & 32) != 0 && ctx_alloc < 10u) {
        ctx_alloc = 10u;
    }
    double *contexts = (double *)exact_malloc(ctx_alloc * sizeof(double));
    double *prices = (double *)exact_malloc(pr_len * sizeof(double));
    double *rewards = (double *)exact_malloc(rew_len * sizeof(double));
    double *floors = (double *)exact_malloc(fl_len * sizeof(double));
    double *out_sum = (double *)calloc(10u, sizeof(double));
    double *out_th = (double *)exact_malloc(th_len * sizeof(double));
    if ((ctx_alloc > 0u && contexts == NULL)
        || (pr_len > 0u && prices == NULL)
        || (rew_len > 0u && rewards == NULL)
        || (fl_len > 0u && floors == NULL)
        || out_sum == NULL
        || (th_len > 0u && out_th == NULL)) {
        free(contexts); free(prices); free(rewards); free(floors);
        free(out_sum); free(out_th);
        return 0;
    }
    if ((ctx_len > 0u && !read_exact(fin, contexts, ctx_len * sizeof(double)))
        || (pr_len > 0u && !read_exact(fin, prices, pr_len * sizeof(double)))
        || (rew_len > 0u && !read_exact(fin, rewards, rew_len * sizeof(double)))
        || (fl_len > 0u && !read_exact(fin, floors, fl_len * sizeof(double)))) {
        free(contexts); free(prices); free(rewards); free(floors);
        free(out_sum); free(out_th);
        return 0;
    }
    if (th_len > 0u) memset(out_th, 0, th_len * sizeof(double));

    const double *c_arg = ((flags & 1) != 0) ? NULL : contexts;
    const double *p_arg = ((flags & 2) != 0) ? NULL : prices;
    const double *r_arg = ((flags & 4) != 0) ? NULL : rewards;
    const double *f_arg = (has_floors != 0) ? floors : NULL;
    double *sum_arg = ((flags & 8) != 0) ? NULL : (((flags & 32) != 0) ? contexts : out_sum);
    double *th_arg = ((flags & 16) != 0) ? NULL : out_th;

    int32_t rc = ia_c11_bandit_linucb(
        c_arg, t_rounds, d, p_arg, k_arms, r_arg, f_arg,
        dparams[0], dparams[1], dparams[2], mono, use_db, dparams[3], dparams[4],
        sum_arg, th_arg
    );

    int32_t th_out = (rc == IA_C11_OK) ? (int32_t)th_len : 0;
    int ok = write_i32(fout, rc)
        && write_exact(fout, out_sum, 10u * sizeof(double))
        && write_i32(fout, th_out)
        && (th_out == 0 || write_exact(fout, out_th, (size_t)th_out * sizeof(double)));

    free(contexts);
    free(prices);
    free(rewards);
    free(floors);
    free(out_sum);
    free(out_th);
    return ok;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "Usage: %s <input_corpus.bin> <output_results.bin>\n", argv[0]);
        return 2;
    }
    FILE *fin = fopen(argv[1], "rb");
    if (fin == NULL) {
        fprintf(stderr, "Failed to open corpus file: %s\n", argv[1]);
        return 3;
    }
    FILE *fout = fopen(argv[2], "wb");
    if (fout == NULL) {
        fclose(fin);
        fprintf(stderr, "Failed to open output file: %s\n", argv[2]);
        return 4;
    }

    uint32_t magic = 0u, ver = 0u, count = 0u;
    if (!read_u32(fin, &magic) || !read_u32(fin, &ver) || !read_u32(fin, &count)
        || magic != CORPUS_MAGIC || ver != CORPUS_VER) {
        fprintf(stderr, "Invalid corpus header\n");
        fclose(fin);
        fclose(fout);
        return 5;
    }

    const char *simd = ia_c11_simd_mode();
    uint32_t simd_len = (uint32_t)strlen(simd);
    if (!write_u32(fout, RESULT_MAGIC)
        || !write_u32(fout, ia_c11_abi_version())
        || !write_u32(fout, count)
        || !write_u32(fout, simd_len)
        || !write_exact(fout, simd, simd_len)) {
        fclose(fin);
        fclose(fout);
        return 6;
    }

    int ok = 1;
    for (uint32_t i = 0u; i < count && ok; ++i) {
        uint32_t op = 0u;
        if (!read_u32(fin, &op)) {
            ok = 0;
            break;
        }
        switch (op) {
            case OP_DISPATCH:  ok = run_dispatch(fin, fout); break;
            case OP_BISECT:    ok = run_bisect(fin, fout); break;
            case OP_SCORE_I64: ok = run_score_i64(fin, fout); break;
            case OP_EPROCESS:  ok = run_eprocess(fin, fout); break;
            case OP_EVT:       ok = run_evt(fin, fout); break;
            case OP_BANDIT:    ok = run_bandit(fin, fout); break;
            default:
                fprintf(stderr, "Unknown opcode %u at vector %u\n", op, i);
                ok = 0;
                break;
        }
    }

    fclose(fin);
    if (fclose(fout) != 0) {
        ok = 0;
    }
    return ok ? 0 : 7;
}

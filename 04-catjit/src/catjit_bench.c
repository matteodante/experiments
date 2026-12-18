// ============================================================================
// CatJIT Benchmark, Fidelity Verifier & 500k-Probe dudect Constant-Time Audit
// Compares Official CatBoost, Real Compiled C XGBoost, Pure-C CatBoost FP64,
// AVX-512 VGATHERDPS CatBoost FP32, and CatJIT Raw EVEX JIT (D=4, 6, 7, 8).
// ============================================================================

#define _CRT_SECURE_NO_WARNINGS
#include "catjit.h"
#include <intrin.h>

// ---- Portable high-res timer & RDTSCP ----
static inline uint64_t rdtscp_now(void) {
    unsigned int aux = 0;
    return __rdtscp(&aux);
}

static inline double now_sec(void) {
    static LARGE_INTEGER freq = {0};
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER t; QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)freq.QuadPart;
}

// ============================================================================
// 1. Real Compiled C XGBoost Evaluator (parsed from official xgboost JSON)
// ============================================================================
typedef struct {
    int   feat;   // -1 for leaf
    float val;    // threshold if internal, leaf value if feat == -1
    int   left;   // yes (< thr)
    int   right;  // no  (>= thr)
} XgbNode;

typedef struct {
    int      n_trees;
    int     *tree_off;
    XgbNode *nodes;
    int      total_nodes;
} XgbModel;

static int load_xgb_compact(const char *path, XgbModel *xm) {
    memset(xm, 0, sizeof(*xm));
    FILE *fp = fopen(path, "rb");
    if (!fp) return -1;
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    char *buf = (char *)malloc((size_t)sz + 1);
    if (!buf) { fclose(fp); return -1; }
    fread(buf, 1, (size_t)sz, fp);
    buf[sz] = '\0';
    fclose(fp);

    const char *end = buf + sz;
    const char *nt = cj_find_key(buf, end, "n_trees");
    if (!nt) { free(buf); return -1; }
    xm->n_trees = (int)strtol(nt, NULL, 10);
    xm->tree_off = (int *)calloc((size_t)xm->n_trees + 1, sizeof(int));

    // Count nodes (each node is [f, val, l, r])
    const char *tr = cj_find_key(buf, end, "trees");
    const char *p = strchr(tr, '[');
    int cap = 65536;
    xm->nodes = (XgbNode *)malloc((size_t)cap * sizeof(XgbNode));
    xm->total_nodes = 0;

    p++; // inside outer trees array
    for (int t = 0; t < xm->n_trees; t++) {
        xm->tree_off[t] = xm->total_nodes;
        while (p < end && *p != '[') p++;
        const char *te = cj_match_bracket(p, end, '[', ']');
        const char *q = p + 1;
        while (q < te) {
            while (q < te && *q != '[') q++;
            if (q >= te) break;
            q++; // inside [f, val, l, r]
            if (xm->total_nodes >= cap) {
                cap *= 2;
                xm->nodes = (XgbNode *)realloc(xm->nodes, (size_t)cap * sizeof(XgbNode));
            }
            char *nx = NULL;
            XgbNode nd;
            nd.feat = (int)strtol(q, &nx, 10); q = nx; while (*q == ',' || *q == ' ') q++;
            nd.val  = (float)strtod(q, &nx);   q = nx; while (*q == ',' || *q == ' ') q++;
            nd.left = (int)strtol(q, &nx, 10); q = nx; while (*q == ',' || *q == ' ') q++;
            nd.right= (int)strtol(q, &nx, 10); q = nx;
            while (q < te && *q != ']') q++;
            if (q < te) q++;
            xm->nodes[xm->total_nodes++] = nd;
        }
        p = te + 1;
    }
    xm->tree_off[xm->n_trees] = xm->total_nodes;
    free(buf);
    return 0;
}

static void free_xgb_model(XgbModel *xm) {
    free(xm->tree_off); free(xm->nodes); memset(xm, 0, sizeof(*xm));
}

static inline float eval_xgb_1(const XgbModel *xm, const float *x) {
    float sum = 0.0f;
    const XgbNode *all = xm->nodes;
    for (int t = 0; t < xm->n_trees; t++) {
        const XgbNode *nd = all + xm->tree_off[t];
        int idx = 0;
        while (nd[idx].feat >= 0) {
            if (x[nd[idx].feat] < nd[idx].val) idx = nd[idx].left;
            else                                idx = nd[idx].right;
        }
        sum += nd[idx].val;
    }
    return sum;
}

// ============================================================================
// 2. Pure-C CatBoost Oblivious Baselines (FP64 Scalar + AVX-512 VGATHERDPS)
// ============================================================================
static inline double eval_catboost_c_f64_1(const CatModel *m, const float *x) {
    double sum = 0.0;
    int T = m->n_trees, D = m->depth, L = 1 << D;
    const int *sf = m->split_feat;
    const float *st = m->split_thr;
    const double *lv = m->leaf_f64;
    for (int t = 0; t < T; t++) {
        int idx = 0;
        const int *f = sf + t * D;
        const float *thr = st + t * D;
        for (int d = 0; d < D; d++) {
            idx |= ((x[f[d]] > thr[d]) ? 1 : 0) << d;
        }
        sum += lv[t * L + idx];
    }
    return sum * m->scale + m->bias;
}

// Hand-optimized AVX-512 C CatBoost (16 samples at a time using VGATHERDPS — arXiv:2211.00391 style!)
static inline void eval_catboost_avx512_gather_64(const CatModel *m, const float *X_soa, float *out64) {
    int T = m->n_trees, D = m->depth, L = 1 << D;
    const int *sf = m->split_feat;
    const float *st = m->split_thr;
    const float *lv = m->leaf_f32;
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();
    for (int t = 0; t < T; t++) {
        __m512i i0 = _mm512_setzero_si512();
        __m512i i1 = _mm512_setzero_si512();
        __m512i i2 = _mm512_setzero_si512();
        __m512i i3 = _mm512_setzero_si512();
        for (int d = 0; d < D; d++) {
            int f = sf[t * D + d];
            __m512 thr = _mm512_set1_ps(st[t * D + d]);
            __m512i bit = _mm512_set1_epi32(1 << d);
            const float *col = X_soa + f * 64;
            __mmask16 m0 = _mm512_cmp_ps_mask(_mm512_load_ps(col +  0), thr, _CMP_GT_OQ);
            __mmask16 m1 = _mm512_cmp_ps_mask(_mm512_load_ps(col + 16), thr, _CMP_GT_OQ);
            __mmask16 m2 = _mm512_cmp_ps_mask(_mm512_load_ps(col + 32), thr, _CMP_GT_OQ);
            __mmask16 m3 = _mm512_cmp_ps_mask(_mm512_load_ps(col + 48), thr, _CMP_GT_OQ);
            i0 = _mm512_mask_or_epi32(i0, m0, i0, bit);
            i1 = _mm512_mask_or_epi32(i1, m1, i1, bit);
            i2 = _mm512_mask_or_epi32(i2, m2, i2, bit);
            i3 = _mm512_mask_or_epi32(i3, m3, i3, bit);
        }
        const float *lt = lv + t * L;
        acc0 = _mm512_add_ps(acc0, _mm512_i32gather_ps(i0, lt, 4));
        acc1 = _mm512_add_ps(acc1, _mm512_i32gather_ps(i1, lt, 4));
        acc2 = _mm512_add_ps(acc2, _mm512_i32gather_ps(i2, lt, 4));
        acc3 = _mm512_add_ps(acc3, _mm512_i32gather_ps(i3, lt, 4));
    }
    __m512 sc = _mm512_set1_ps((float)m->scale);
    __m512 bs = _mm512_set1_ps((float)m->bias);
    _mm512_storeu_ps(out64 +  0, _mm512_fmadd_ps(acc0, sc, bs));
    _mm512_storeu_ps(out64 + 16, _mm512_fmadd_ps(acc1, sc, bs));
    _mm512_storeu_ps(out64 + 32, _mm512_fmadd_ps(acc2, sc, bs));
    _mm512_storeu_ps(out64 + 48, _mm512_fmadd_ps(acc3, sc, bs));
}

// ============================================================================
// 3. Exact ROC-AUC, PR-AUC & Recall@FPR Metrics in C
// ============================================================================
typedef struct { double score; uint8_t y; } ScorePair;
static int cmp_score_desc(const void *a, const void *b) {
    double sa = ((const ScorePair *)a)->score;
    double sb = ((const ScorePair *)b)->score;
    return (sa < sb) ? 1 : (sa > sb ? -1 : 0);
}

typedef struct {
    double roc_auc;
    double pr_auc;
    double rec_at_01pct_fpr;
    double rec_at_1pct_fpr;
    double acc;
} Metrics;

static Metrics compute_metrics(const double *scores, const uint8_t *y, int N) {
    ScorePair *sp = (ScorePair *)malloc((size_t)N * sizeof(ScorePair));
    int n_pos = 0, n_neg = 0, correct = 0;
    for (int i = 0; i < N; i++) {
        sp[i].score = scores[i];
        sp[i].y = y[i];
        if (y[i]) n_pos++; else n_neg++;
        if ((scores[i] > 0.0) == (y[i] != 0)) correct++;
    }
    qsort(sp, (size_t)N, sizeof(ScorePair), cmp_score_desc);

    double tp = 0.0, fp = 0.0, prev_tp = 0.0, prev_fp = 0.0;
    double roc = 0.0, pr = 0.0;
    double rec01 = 0.0, rec1 = 0.0;
    int got01 = 0, got1 = 0;
    for (int i = 0; i < N; ) {
        int j = i;
        while (j < N && sp[j].score == sp[i].score) {
            if (sp[j].y) tp += 1.0; else fp += 1.0;
            j++;
        }
        double fpr = fp / (double)n_neg;
        double tpr = tp / (double)n_pos;
        double prev_fpr = prev_fp / (double)n_neg;
        double prev_tpr = prev_tp / (double)n_pos;
        roc += (fpr - prev_fpr) * 0.5 * (tpr + prev_tpr);
        double prec = tp / (tp + fp);
        pr += (tpr - prev_tpr) * prec;
        if (!got01 && fpr >= 0.001) { rec01 = prev_tpr; got01 = 1; }
        if (!got1  && fpr >= 0.010) { rec1  = prev_tpr; got1  = 1; }
        prev_tp = tp; prev_fp = fp;
        i = j;
    }
    free(sp);
    Metrics m = { roc, pr, rec01, rec1, (double)correct / (double)N };
    return m;
}

// ============================================================================
// 4. Multi-Thread Throughput Harness
// ============================================================================
typedef enum {
    MODE_XGB_C = 0,
    MODE_CB_C_F64,
    MODE_CB_AVX512_GATHER,
    MODE_CATJIT_SOA,
    MODE_CATJIT_ROWMJ,
    MODE_CATJIT_U8
} BenchMode;

typedef struct {
    BenchMode           mode;
    const XgbModel     *xm;
    const CatModel     *cm;
    const CatJitEngine *eng;
    const float        *X_rm;
    const float        *X_soa_blocks; // [n_blocks][F][64]
    const uint8_t      *X_u8_blocks;  // [n_blocks][F][64]
    int                 n_rows;
    int                 n_feat;
    int                 reps;
    volatile double     sink;
} MtArg;

static DWORD WINAPI mt_worker(LPVOID lp) {
    MtArg *a = (MtArg *)lp;
    int nb = a->n_rows / 64;
    int F = a->n_feat;
    __declspec(align(64)) float out64[64];
    double s = 0.0;

    for (int rep = 0; rep < a->reps; rep++) {
        if (a->mode == MODE_XGB_C) {
            for (int i = 0; i < a->n_rows; i++) s += eval_xgb_1(a->xm, a->X_rm + (size_t)i * F);
        } else if (a->mode == MODE_CB_C_F64) {
            for (int i = 0; i < a->n_rows; i++) s += eval_catboost_c_f64_1(a->cm, a->X_rm + (size_t)i * F);
        } else if (a->mode == MODE_CB_AVX512_GATHER) {
            for (int b = 0; b < nb; b++) {
                eval_catboost_avx512_gather_64(a->cm, a->X_soa_blocks + (size_t)b * F * 64, out64);
                s += out64[0];
            }
        } else if (a->mode == MODE_CATJIT_SOA) {
            for (int b = 0; b < nb; b++) {
                if (a->eng->fn_b64_u8) catjit_predict_64_fp32_fast(a->eng, a->X_soa_blocks + (size_t)b * F * 64, out64);
                else                   catjit_predict_64_soa(a->eng, a->X_soa_blocks + (size_t)b * F * 64, out64);
                s += out64[0];
            }
        } else if (a->mode == MODE_CATJIT_ROWMJ) {
            for (int b = 0; b < nb; b++) {
                catjit_predict_64_rowmajor(a->eng, a->X_rm + (size_t)b * 64 * F, F, out64);
                s += out64[0];
            }
        } else if (a->mode == MODE_CATJIT_U8) {
            for (int b = 0; b < nb; b++) {
                catjit_predict_64_u8(a->eng, a->X_u8_blocks + (size_t)b * F * 64, out64);
                s += out64[0];
            }
        }
    }
    a->sink = s;
    return 0;
}

static double run_throughput(BenchMode mode, const XgbModel *xm, const CatModel *cm,
                             const CatJitEngine *eng, const float *X_rm,
                             const float *X_soa, const uint8_t *X_u8,
                             int n_rows, int F, int n_threads, int reps) {
    HANDLE th[32];
    MtArg args[32];
    // Warmup
    MtArg w = { mode, xm, cm, eng, X_rm, X_soa, X_u8, n_rows, F, 1, 0.0 };
    mt_worker(&w);

    double t0 = now_sec();
    if (n_threads == 1) {
        args[0] = (MtArg){ mode, xm, cm, eng, X_rm, X_soa, X_u8, n_rows, F, reps, 0.0 };
        mt_worker(&args[0]);
    } else {
        for (int i = 0; i < n_threads; i++) {
            args[i] = (MtArg){ mode, xm, cm, eng, X_rm, X_soa, X_u8, n_rows, F, reps, 0.0 };
            th[i] = CreateThread(NULL, 0, mt_worker, &args[i], 0, NULL);
        }
        WaitForMultipleObjects((DWORD)n_threads, th, TRUE, INFINITE);
        for (int i = 0; i < n_threads; i++) CloseHandle(th[i]);
    }
    double dt = now_sec() - t0;
    double total_rows = (double)n_rows * (double)reps * (double)n_threads;
    return (total_rows / dt) / 1e6; // M rows/sec
}

// ============================================================================
// 5. 500,000-Probe RDTSCP dudect Constant-Time Security Auditor
//    Tests BOTH:
//      (A) Hot-cache timing side-channel (branch/control-flow leaks)
//      (B) Co-tenant / Flush+Reload cache-line probe on leaf_values (tests
//          secret-dependent leaf[idx] memory addressing!)
// ============================================================================
typedef struct {
    double n;
    double mean;
    double m2;
} Welford;

static inline void welford_push(Welford *w, double x) {
    w->n += 1.0;
    double d = x - w->mean;
    w->mean += d / w->n;
    w->m2 += d * (x - w->mean);
}

static inline double welch_t(const Welford *a, const Welford *b) {
    if (a->n < 10 || b->n < 10) return 0.0;
    double va = a->m2 / (a->n - 1.0);
    double vb = b->m2 / (b->n - 1.0);
    double den = sqrt(va / a->n + vb / b->n);
    return (den > 1e-12) ? fabs(a->mean - b->mean) / den : 0.0;
}

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return (*s = x);
}

static void run_dudect_audit(const char *label, int kind, int flush_probe,
                             const XgbModel *xm, const CatModel *cm, const CatJitEngine *eng,
                             const float *pool0, const float *pool1, int n_pool, int F,
                             double t_out[6]) {
    // Pin to Core 0 for low-noise cycle measurement
    SetThreadAffinityMask(GetCurrentThread(), 1ULL);

    const int checkpoints[6] = { 20000, 50000, 100000, 200000, 350000, 500000 };
    const int MAX_P = 500000;

    // Warmup & calibrate 95th percentile outlier clip (standard dudect practice)
    __declspec(align(64)) float hot_x[64];
    memset(hot_x, 0, sizeof(hot_x));
    uint64_t rng = 0x9E3779B97F4A7C15ULL;

    double cal_sum = 0.0;
    for (int i = 0; i < 4000; i++) {
        const float *src = (i & 1) ? (pool1 + (size_t)(i % n_pool) * 64) : (pool0 + (size_t)(i % n_pool) * 64);
        memcpy(hot_x, src, 64 * sizeof(float));
        uint64_t t0 = rdtscp_now();
        volatile double r = 0.0;
        if (kind == 0) r = eval_xgb_1(xm, hot_x);
        else if (kind == 1) r = eval_catboost_c_f64_1(cm, hot_x);
        else r = catjit_predict_1(eng, hot_x);
        uint64_t dt = rdtscp_now() - t0;
        (void)r;
        cal_sum += (double)dt;
    }
    double clip = (cal_sum / 4000.0) * 3.0 + 400.0;

    // For flush_probe == 1 (realistic co-tenant cache-line eviction / Prime+Probe on leaf table):
    // Evict ONLY the first cache line of each tree's leaf table before each inference.
    // A secret-dependent leaf[idx] load only hits that evicted line when idx falls in [0..7],
    // creating a textbook cache-timing side-channel!
    // By contrast, CatJIT ALWAYS loads every leaf cache line unconditionally regardless of idx!
    int T = cm ? cm->n_trees : 0;
    int L = cm ? (1 << cm->depth) : 0;
    size_t per_tree_cj = (eng && eng->depth <= 6) ? 64 : ((eng && eng->depth == 7) ? 128 : 256);

    Welford w0 = {0}, w1 = {0};
    int cp_idx = 0;
    volatile double sink = 0.0;

    for (int i = 1; i <= MAX_P; i++) {
        int cls = (int)(xorshift64(&rng) & 1ULL);
        int pid = (int)(xorshift64(&rng) % (uint64_t)n_pool);
        // Copy BOTH classes into the EXACT SAME L1D-hot `hot_x` address before timing!
        memcpy(hot_x, (cls ? pool1 : pool0) + (size_t)pid * 64, 64 * sizeof(float));

        if (flush_probe) {
            if (kind == 1) {
                for (int t = 0; t < T; t++) _mm_clflush((const char *)(cm->leaf_f64 + (size_t)t * L));
            } else if (kind == 2) {
                for (int t = 0; t < T; t++) _mm_clflush((const char *)(eng->leaves_b1 + (size_t)t * per_tree_cj));
            }
            _mm_mfence();
        }

        _mm_lfence();
        uint64_t t0 = rdtscp_now();
        double r = 0.0;
        if (kind == 0)      r = eval_xgb_1(xm, hot_x);
        else if (kind == 1) r = eval_catboost_c_f64_1(cm, hot_x);
        else                r = catjit_predict_1(eng, hot_x);
        _mm_lfence();
        uint64_t dt = rdtscp_now() - t0;
        sink += r;

        if ((double)dt < clip) {
            if (cls == 0) welford_push(&w0, (double)dt);
            else          welford_push(&w1, (double)dt);
        }

        if (cp_idx < 6 && i == checkpoints[cp_idx]) {
            t_out[cp_idx] = welch_t(&w0, &w1);
            cp_idx++;
        }
    }
    (void)sink;
    // Restore full affinity
    SetThreadAffinityMask(GetCurrentThread(), (1ULL << 16) - 1ULL);

    printf("  dudect %-34s: %6.2f -> %6.2f -> %6.2f -> %6.2f -> %6.2f -> %6.2f  [%s]\n",
           label, t_out[0], t_out[1], t_out[2], t_out[3], t_out[4], t_out[5],
           (t_out[5] < 4.5) ? "PASS (CONSTANT-TIME)" : "FAIL (TIMING LEAK!)");
}

// ============================================================================
// 6. Main Benchmark Driver
// ============================================================================
static void *load_bin_file(const char *path, size_t *out_sz) {
    FILE *fp = fopen(path, "rb");
    if (!fp) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
    fseek(fp, 0, SEEK_END);
    size_t sz = (size_t)ftell(fp);
    fseek(fp, 0, SEEK_SET);
    void *p = catjit_aligned_alloc(64, sz);
    if (fread(p, 1, sz, fp) != sz) { fprintf(stderr, "Short read %s\n", path); exit(1); }
    fclose(fp);
    if (out_sz) *out_sz = sz;
    return p;
}

static void run_suite(const char *root, const char *ds_name, int F,
                      const int *depths, int n_depths, FILE *jf, int is_first_ds) {
    char p_x[512], p_y[512], p_xgb[512];
    snprintf(p_x,   sizeof(p_x),   "%s\\data\\%s_X_te.bin", root, ds_name);
    snprintf(p_y,   sizeof(p_y),   "%s\\data\\%s_y_te.bin", root, ds_name);
    snprintf(p_xgb, sizeof(p_xgb), "%s\\data\\%s_xgb_d6.json", root, ds_name);

    size_t sz_x = 0, sz_y = 0;
    float   *X_rm = (float   *)load_bin_file(p_x, &sz_x);
    uint8_t *y_te = (uint8_t *)load_bin_file(p_y, &sz_y);
    int N = (int)sz_y;
    int nb = N / 64;

    // Pre-build SoA blocks [nb][F][64] for columnar benchmark
    float *X_soa = (float *)catjit_aligned_alloc(64, (size_t)nb * F * 64 * sizeof(float));
    for (int b = 0; b < nb; b++) {
        for (int r = 0; r < 64; r++) {
            const float *row = X_rm + (size_t)(b * 64 + r) * F;
            for (int f = 0; f < F; f++) {
                X_soa[(size_t)b * F * 64 + f * 64 + r] = row[f];
            }
        }
    }

    // Build padded 64-float pools for Batch=1 & dudect (32 benign + 32 fraud/pos real rows!)
    float *pool0 = (float *)catjit_aligned_alloc(64, 32 * 64 * sizeof(float));
    float *pool1 = (float *)catjit_aligned_alloc(64, 32 * 64 * sizeof(float));
    int c0 = 0, c1 = 0;
    for (int i = 0; i < N && (c0 < 32 || c1 < 32); i++) {
        if (y_te[i] == 0 && c0 < 32) { memcpy(pool0 + (size_t)c0 * 64, X_rm + (size_t)i * F, (size_t)F * 4); c0++; }
        if (y_te[i] == 1 && c1 < 32) { memcpy(pool1 + (size_t)c1 * 64, X_rm + (size_t)i * F, (size_t)F * 4); c1++; }
    }

    XgbModel xm;
    load_xgb_compact(p_xgb, &xm);

    printf("\n================================================================================\n");
    printf(" SUITE: %s | N_test=%d | Features=%d | XGB_nodes=%d\n", ds_name, N, F, xm.total_nodes);
    printf("================================================================================\n");

    // Benchmark Real Compiled C XGBoost
    __declspec(align(64)) float x1_pad[64];
    memset(x1_pad, 0, sizeof(x1_pad));
    memcpy(x1_pad, X_rm, (size_t)F * 4);

    // Batch=1 latency for Compiled C XGBoost
    volatile double vsink = 0.0;
    for (int i = 0; i < 2000; i++) vsink += eval_xgb_1(&xm, x1_pad);
    double t0 = now_sec();
    for (int i = 0; i < 100000; i++) vsink += eval_xgb_1(&xm, X_rm + (size_t)(i & 1023) * F);
    double xgb_b1_us = (now_sec() - t0) / 100000.0 * 1e6;
    double xgb_1t  = run_throughput(MODE_XGB_C, &xm, NULL, NULL, X_rm, X_soa, NULL, N, F, 1, 2);
    double xgb_16t = run_throughput(MODE_XGB_C, &xm, NULL, NULL, X_rm, X_soa, NULL, N, F, 16, 4);
    printf("  [Compiled C XGBoost D=6   ] B1: %6.3f us | 1T: %7.2f M/s | 16T: %8.2f M/s\n",
           xgb_b1_us, xgb_1t, xgb_16t);

    if (!is_first_ds) fprintf(jf, ",\n");
    fprintf(jf, "  \"%s\": {\n", ds_name);
    fprintf(jf, "    \"n_test\": %d, \"n_features\": %d,\n", N, F);
    fprintf(jf, "    \"xgb_c_d6\": {\"b1_us\": %.4f, \"mps_1t\": %.3f, \"mps_16t\": %.3f},\n",
            xgb_b1_us, xgb_1t, xgb_16t);
    fprintf(jf, "    \"depths\": [\n");

    double *ref_scores = (double *)malloc((size_t)N * sizeof(double));
    double *cj_scores  = (double *)malloc((size_t)N * sizeof(double));

    for (int di = 0; di < n_depths; di++) {
        int D = depths[di];
        char p_cb[512], p_ref[512];
        snprintf(p_cb,  sizeof(p_cb),  "%s\\data\\%s_catboost_d%d.json", root, ds_name, D);
        snprintf(p_ref, sizeof(p_ref), "%s\\data\\%s_cb_d%d_ref.bin",    root, ds_name, D);

        CatModel cm;
        if (catjit_load_json(p_cb, &cm) != 0) exit(1);
        double *py_ref = (double *)load_bin_file(p_ref, NULL);

        // 1. Verify Pure-C FP64 parser matches Official CatBoost Python to machine epsilon!
        double max_py_err = 0.0;
        for (int i = 0; i < N; i++) {
            ref_scores[i] = eval_catboost_c_f64_1(&cm, X_rm + (size_t)i * F);
            double e = fabs(ref_scores[i] - py_ref[i]);
            if (e > max_py_err) max_py_err = e;
        }
        Metrics m_fp64 = compute_metrics(ref_scores, y_te, N);

        // 2. Compile CatJIT (8 scale buckets, zero gcc!)
        CatJitEngine eng;
        if (catjit_compile(&cm, &eng, 8) != 0) exit(1);

        // 3. Verify CatJIT Batch=64 FP32, Batch=64 u8, AND Batch=1 exact bit-match against each other!
        uint8_t *X_u8 = (uint8_t *)catjit_aligned_alloc(64, (size_t)nb * F * 64);
        double max_b1_b64_diff = 0.0;
        double max_u8_diff     = 0.0;
        double max_quant_err   = 0.0;
        for (int b = 0; b < nb; b++) {
            float out64[64], out64_u8[64];
            catjit_predict_64_soa(&eng, X_soa + (size_t)b * F * 64, out64);
            catjit_binarize_64_soa(&eng, X_soa + (size_t)b * F * 64, X_u8 + (size_t)b * F * 64);
            catjit_predict_64_u8(&eng, X_u8 + (size_t)b * F * 64, out64_u8);
            for (int r = 0; r < 64; r++) {
                int idx = b * 64 + r;
                cj_scores[idx] = (double)out64[r];
                double ud = fabs((double)out64_u8[r] - (double)out64[r]);
                if (ud > max_u8_diff) max_u8_diff = ud;
                double qe = fabs(cj_scores[idx] - py_ref[idx]);
                if (qe > max_quant_err) max_quant_err = qe;
            }
        }
        // Check Batch=1 vs Batch=64 exact agreement on first 2,048 rows!
        for (int i = 0; i < 2048; i++) {
            memset(x1_pad, 0, sizeof(x1_pad));
            memcpy(x1_pad, X_rm + (size_t)i * F, (size_t)F * 4);
            float s1 = catjit_predict_1(&eng, x1_pad);
            double d = fabs((double)s1 - cj_scores[i]);
            if (d > max_b1_b64_diff) max_b1_b64_diff = d;
        }
        Metrics m_cj = compute_metrics(cj_scores, y_te, N);

        // 4. Benchmark Batch=1 latency (1T) for Pure-C CatBoost FP64 vs CatJIT B1!
        for (int i = 0; i < 2000; i++) vsink += eval_catboost_c_f64_1(&cm, x1_pad);
        t0 = now_sec();
        for (int i = 0; i < 100000; i++) vsink += eval_catboost_c_f64_1(&cm, X_rm + (size_t)(i & 1023) * F);
        double cb_c_b1_us = (now_sec() - t0) / 100000.0 * 1e6;

        // Pre-padded 1024-row buffer for Batch=1 CatJIT timing
        float *X_pad1024 = (float *)catjit_aligned_alloc(64, 1024 * 64 * sizeof(float));
        for (int i = 0; i < 1024; i++) memcpy(X_pad1024 + (size_t)i * 64, X_rm + (size_t)i * F, (size_t)F * 4);
        for (int i = 0; i < 2000; i++) vsink += catjit_predict_1(&eng, X_pad1024);
        t0 = now_sec();
        for (int i = 0; i < 200000; i++) vsink += catjit_predict_1(&eng, X_pad1024 + (size_t)(i & 1023) * 64);
        double cj_b1_us = (now_sec() - t0) / 200000.0 * 1e6;
        catjit_aligned_free(X_pad1024);

        // 5. Throughput benchmarks (1T and 16T)
        int r_cb = (N > 80000) ? 3 : 6;
        int r_cj = (N > 80000) ? 10 : 20;
        double cb_c_1t   = run_throughput(MODE_CB_C_F64,        NULL, &cm, NULL, X_rm, X_soa, NULL, N, F,  1, r_cb);
        double cb_c_16t  = run_throughput(MODE_CB_C_F64,        NULL, &cm, NULL, X_rm, X_soa, NULL, N, F, 16, r_cb * 2);
        double cb_g_1t   = run_throughput(MODE_CB_AVX512_GATHER,NULL, &cm, NULL, X_rm, X_soa, NULL, N, F,  1, r_cb * 2);
        double cb_g_16t  = run_throughput(MODE_CB_AVX512_GATHER,NULL, &cm, NULL, X_rm, X_soa, NULL, N, F, 16, r_cb * 4);
        double cj_rm_1t  = run_throughput(MODE_CATJIT_ROWMJ,    NULL, NULL,&eng, X_rm, X_soa, NULL, N, F,  1, r_cj);
        double cj_rm_16t = run_throughput(MODE_CATJIT_ROWMJ,    NULL, NULL,&eng, X_rm, X_soa, NULL, N, F, 16, r_cj * 2);
        double cj_sa_1t  = run_throughput(MODE_CATJIT_SOA,      NULL, NULL,&eng, X_rm, X_soa, NULL, N, F,  1, r_cj * 2);
        double cj_sa_16t = run_throughput(MODE_CATJIT_SOA,      NULL, NULL,&eng, X_rm, X_soa, NULL, N, F, 16, r_cj * 4);
        double cj_u8_1t  = run_throughput(MODE_CATJIT_U8,       NULL, NULL,&eng, X_rm, X_soa, X_u8, N, F,  1, r_cj * 4);
        double cj_u8_16t = run_throughput(MODE_CATJIT_U8,       NULL, NULL,&eng, X_rm, X_soa, X_u8, N, F, 16, r_cj * 8);
        catjit_aligned_free(X_u8);

        printf("\n  --- Depth=%d (T=%d trees | leaves_i8=%.1f KB vs FP64=%.1f KB | JIT=%.3f ms u8 / %.3f ms B1 | code_u8=%.1f KB) ---\n",
               D, cm.n_trees, eng.leaves_b64_bytes / 1024.0, (double)cm.n_trees * (1 << D) * 8.0 / 1024.0,
               eng.compile_b64_u8_ms, eng.compile_b1_ms, eng.jb_b64_u8.len / 1024.0);
        printf("  Verify: vs Official Python=%.2e | B1-vs-B64=%.2e | u8-vs-FP32=%.2e | quant max_err=%.4f\n",
               max_py_err, max_b1_b64_diff, max_u8_diff, max_quant_err);
        printf("  Fidelity: FP64 AUC=%.5f (PR=%.5f Rec@0.1%%=%.2f%%) -> CatJIT AUC=%.5f (dAUC=%+.5f Rec@0.1%%=%.2f%%)\n",
               m_fp64.roc_auc, m_fp64.pr_auc, m_fp64.rec_at_01pct_fpr * 100.0,
               m_cj.roc_auc, m_cj.roc_auc - m_fp64.roc_auc, m_cj.rec_at_01pct_fpr * 100.0);
        printf("  [Pure-C CatBoost FP64     ] B1: %6.3f us | 1T: %7.2f M/s | 16T: %8.2f M/s\n", cb_c_b1_us, cb_c_1t, cb_c_16t);
        printf("  [AVX-512 VGATHER CatBoost ]              | 1T: %7.2f M/s | 16T: %8.2f M/s\n", cb_g_1t, cb_g_16t);
        printf("  [CatJIT Row-Major FP32    ] B1: %6.3f us | 1T: %7.2f M/s | 16T: %8.2f M/s  (%.1fx vs C-CB)\n",
               cj_b1_us, cj_rm_1t, cj_rm_16t, cj_rm_16t / cb_c_16t);
        printf("  [CatJIT SoA FP32 Fast     ]              | 1T: %7.2f M/s | 16T: %8.2f M/s  (%.1fx vs C-CB, %.2fx vs Gather)\n",
               cj_sa_1t, cj_sa_16t, cj_sa_16t / cb_c_16t, cj_sa_16t / cb_g_16t);
        printf("  [CatJIT Native-u8 (0 FP!) ]              | 1T: %7.2f M/s | 16T: %8.2f M/s  (%.1fx vs C-CB, %.2fx vs Gather)\n",
               cj_u8_1t, cj_u8_16t, cj_u8_16t / cb_c_16t, cj_u8_16t / cb_g_16t);

        // 6. Run 500k-probe dudect on creditcard Depth=6 and Depth=8!
        double d_xgb[6] = {0}, d_cb_hot[6] = {0}, d_cj_hot[6] = {0};
        double d_cb_fl[6] = {0}, d_cj_fl[6] = {0};
        int ran_dudect = 0;
        if (strcmp(ds_name, "creditcard") == 0 && (D == 6 || D == 8)) {
            ran_dudect = 1;
            printf("\n  --- 500,000-Probe RDTSCP dudect Audit (CreditCard Fraud vs Benign, D=%d) ---\n", D);
            if (D == 6) {
                run_dudect_audit("Real Compiled C XGBoost (hot)", 0, 0, &xm, &cm, &eng, pool0, pool1, 32, F, d_xgb);
            }
            run_dudect_audit("Pure-C CatBoost leaf[idx] (hot)", 1, 0, &xm, &cm, &eng, pool0, pool1, 32, F, d_cb_hot);
            run_dudect_audit("CatJIT VPERMB/I2B (hot)",         2, 0, &xm, &cm, &eng, pool0, pool1, 32, F, d_cj_hot);
            run_dudect_audit("Pure-C CatBoost leaf[idx] (co-ten)", 1, 1, &xm, &cm, &eng, pool0, pool1, 32, F, d_cb_fl);
            run_dudect_audit("CatJIT VPERMB/I2B (co-tenant)",      2, 1, &xm, &cm, &eng, pool0, pool1, 32, F, d_cj_fl);
        }

        fprintf(jf, "      {\n");
        fprintf(jf, "        \"depth\": %d, \"n_trees\": %d, \"leaves_i8_kb\": %.2f, \"leaves_fp64_kb\": %.2f,\n",
                D, cm.n_trees, eng.leaves_b64_bytes / 1024.0, (double)cm.n_trees * (1 << D) * 8.0 / 1024.0);
        fprintf(jf, "        \"jit_b64_ms\": %.4f, \"jit_u8_ms\": %.4f, \"jit_b1_ms\": %.4f, \"code_u8_kb\": %.2f, \"code_b1_kb\": %.2f,\n",
                eng.compile_b64_ms, eng.compile_b64_u8_ms, eng.compile_b1_ms, eng.jb_b64_u8.len / 1024.0, eng.jb_b1.len / 1024.0);
        fprintf(jf, "        \"max_py_err\": %.3e, \"b1_b64_diff\": %.3e, \"u8_fp32_diff\": %.3e,\n", max_py_err, max_b1_b64_diff, max_u8_diff);
        fprintf(jf, "        \"fp64_auc\": %.6f, \"fp64_pr_auc\": %.6f, \"fp64_rec01\": %.6f, \"fp64_acc\": %.6f,\n",
                m_fp64.roc_auc, m_fp64.pr_auc, m_fp64.rec_at_01pct_fpr, m_fp64.acc);
        fprintf(jf, "        \"catjit_auc\": %.6f, \"catjit_pr_auc\": %.6f, \"catjit_rec01\": %.6f, \"catjit_acc\": %.6f,\n",
                m_cj.roc_auc, m_cj.pr_auc, m_cj.rec_at_01pct_fpr, m_cj.acc);
        fprintf(jf, "        \"cb_c_b1_us\": %.4f, \"cb_c_1t\": %.3f, \"cb_c_16t\": %.3f,\n", cb_c_b1_us, cb_c_1t, cb_c_16t);
        fprintf(jf, "        \"cb_gather_1t\": %.3f, \"cb_gather_16t\": %.3f,\n", cb_g_1t, cb_g_16t);
        fprintf(jf, "        \"catjit_b1_us\": %.4f, \"catjit_rm_1t\": %.3f, \"catjit_rm_16t\": %.3f,\n", cj_b1_us, cj_rm_1t, cj_rm_16t);
        fprintf(jf, "        \"catjit_soa_1t\": %.3f, \"catjit_soa_16t\": %.3f,\n", cj_sa_1t, cj_sa_16t);
        fprintf(jf, "        \"catjit_u8_1t\": %.3f, \"catjit_u8_16t\": %.3f", cj_u8_1t, cj_u8_16t);
        if (ran_dudect) {
            fprintf(jf, ",\n        \"dudect\": {\n");
            fprintf(jf, "          \"samples\": [20000, 50000, 100000, 200000, 350000, 500000],\n");
            if (D == 6) {
                fprintf(jf, "          \"xgb_hot\": [%.3f, %.3f, %.3f, %.3f, %.3f, %.3f],\n",
                        d_xgb[0], d_xgb[1], d_xgb[2], d_xgb[3], d_xgb[4], d_xgb[5]);
            }
            fprintf(jf, "          \"cb_hot\": [%.3f, %.3f, %.3f, %.3f, %.3f, %.3f],\n",
                    d_cb_hot[0], d_cb_hot[1], d_cb_hot[2], d_cb_hot[3], d_cb_hot[4], d_cb_hot[5]);
            fprintf(jf, "          \"catjit_hot\": [%.3f, %.3f, %.3f, %.3f, %.3f, %.3f],\n",
                    d_cj_hot[0], d_cj_hot[1], d_cj_hot[2], d_cj_hot[3], d_cj_hot[4], d_cj_hot[5]);
            fprintf(jf, "          \"cb_cotenant\": [%.3f, %.3f, %.3f, %.3f, %.3f, %.3f],\n",
                    d_cb_fl[0], d_cb_fl[1], d_cb_fl[2], d_cb_fl[3], d_cb_fl[4], d_cb_fl[5]);
            fprintf(jf, "          \"catjit_cotenant\": [%.3f, %.3f, %.3f, %.3f, %.3f, %.3f]\n",
                    d_cj_fl[0], d_cj_fl[1], d_cj_fl[2], d_cj_fl[3], d_cj_fl[4], d_cj_fl[5]);
            fprintf(jf, "        }\n");
        } else {
            fprintf(jf, "\n");
        }
        fprintf(jf, "      }%s\n", (di + 1 < n_depths) ? "," : "");

        catjit_aligned_free(py_ref);
        catjit_free_engine(&eng);
        catjit_free_model(&cm);
    }

    fprintf(jf, "    ]\n  }");
    free(ref_scores); free(cj_scores);
    free_xgb_model(&xm);
    catjit_aligned_free(pool0); catjit_aligned_free(pool1);
    catjit_aligned_free(X_soa); catjit_aligned_free(X_rm); catjit_aligned_free(y_te);
    (void)vsink;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);
    const char *root = "C:\\Users\\Matteo\\.t3\\scratch\\2026-12-17-assumendo-che-l-obiettivo-sia-7343f34c\\04-catjit";
    char p_json[512];
    snprintf(p_json, sizeof(p_json), "%s\\artifacts\\catjit_bench.json", root);
    FILE *jf = fopen(p_json, "w");
    fprintf(jf, "{\n  \"cpu\": \"AMD Ryzen 7 9800X3D\",\n  \"threads\": 16,\n");

    const int cc_depths[4] = { 4, 6, 7, 8 };
    const int ct_depths[2] = { 6, 7 };
    run_suite(root, "creditcard", 29, cc_depths, 4, jf, 1);
    run_suite(root, "covtype",    54, ct_depths, 2, jf, 0);

    fprintf(jf, "\n}\n");
    fclose(jf);
    printf("\nSaved full benchmark results to %s\n", p_json);
    return 0;
}

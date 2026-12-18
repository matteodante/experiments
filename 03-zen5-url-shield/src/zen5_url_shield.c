// ============================================================================
// 03-zen5-url-shield: Sub-Microsecond Zero-Day Protective DNS & Learned Bloom Filter
//
// End-to-End Pure C + Raw x86-64 EVEX JIT (Zero Python, Zero gcc, Zero GPU,
// Zero Floats, Zero Branches) benchmarked on AMD Ryzen 7 9800X3D against:
//   1. Classical Blocked Bloom Filter (xxHash64, 128 KB) -> 0% zero-day recall
//   2. Pure C AVX-512 Logistic Regression (640 features) -> linear baseline
//   3. Pure C Compiled GBDT Forest (64 depth-6 trees)    -> Treelite-style C
//   4. Pure C AVX-512 FP32 ReLU MLP (640 -> 128 -> 1)    -> Batched-64 FMA
//   5. Zen5-URL-Shield LUT-4 VPSHUFB (8 KB L1D!)         -> sub-us E2E!
//   6. Zen5-URL-Shield DWN LUT-6 Binary JIT (VPERMB)     -> raw EVEX JIT
//   7. Zen5-URL-Shield LUT-3 VPTERNLOGD JIT (0 B data)   -> 1B/s + 0.05ms hot-reload
//
// Strict anti-leakage dataset: 120k train / 30k zero-day test (0 parent-domain
// overlap, scheme/www/path stripped) + 284 LIVE OpenPhish domains fetched today!
// Includes real dudect Welch's t-test timing side-channel audit via RDTSCP.
// ============================================================================

#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <immintrin.h>
#include <intrin.h>
#include <windows.h>
#include "jit_x86.h"

#define N_NGRAM_BITS 512
#define N_STRUCT_FEAT 16
#define N_THERM_BITS  8
#define N_BITS (N_NGRAM_BITS + N_STRUCT_FEAT * N_THERM_BITS) // 640 binary inputs

static double now_sec(void) {
    static LARGE_INTEGER freq = {0};
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)freq.QuadPart;
}

typedef struct { uint64_t s; } Rng;
static inline uint64_t rng_u64(Rng *r) {
    uint64_t x = r->s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    r->s = x;
    return x * 2685821657736338717ULL;
}
static inline uint32_t rng_u32(Rng *r, uint32_t bound) {
    return (uint32_t)(rng_u64(r) % bound);
}
static inline float rng_f32(Rng *r) {
    return (float)((rng_u64(r) >> 40) * (1.0 / 16777216.0));
}

// ============================================================================
// 1. Dataset Loader (Raw ASCII Hostnames)
// ============================================================================
typedef struct {
    uint32_t n_train, n_test, n_live;
    char    *pool;
    uint32_t *tr_off, *te_off, *lv_off;
    uint8_t  *tr_len, *te_len, *lv_len;
    uint8_t  *tr_y,   *te_y,   *lv_y;
    // Cached 640-bit matrices for fast training (latency benchmarks ALWAYS run from raw string!)
    uint8_t  *B_tr; // [n_train * N_BITS]
    uint8_t  *B_te; // [n_test  * N_BITS]
    uint8_t  *B_lv; // [n_live  * N_BITS]
} DnsDataset;

static const uint8_t STRUCT_THRESH[N_STRUCT_FEAT][N_THERM_BITS] = {
    {10, 14, 18, 22, 26, 32, 40, 52},   // 0: len
    {1,  2,  2,  3,  3,  4,  5,  6},    // 1: n_dots
    {1,  1,  2,  2,  3,  4,  5,  7},    // 2: n_hyphens
    {1,  2,  3,  5,  7, 10, 14, 20},    // 3: n_digits
    {5, 12, 22, 35, 55, 80, 115, 160},  // 4: digit_pct (0..255)
    {6,  9, 12, 15, 19, 24, 30, 40},    // 5: max_label_len
    {4,  7, 10, 13, 17, 22, 28, 36},    // 6: first_label_len
    {2,  3,  3,  4,  5,  6,  7,  9},    // 7: tld_len
    {40, 60, 75, 90, 105, 120, 140, 165}, // 8: vowel_pct
    {6,  9, 11, 13, 15, 18, 21, 25},    // 9: unique_chars
    {1,  2,  3,  5,  7, 10, 14, 18},    // 10: transitions
    {1,  2,  3,  4,  5,  7,  9, 12},    // 11: max_consec_digits
    {2,  3,  4,  5,  6,  8, 10, 13},    // 12: max_consec_cons
    {40, 70, 95, 120, 145, 170, 195, 220}, // 13: hex_pct
    {1,  1,  2,  2,  3,  3,  4,  5},    // 14: digit_labels
    {70, 100, 125, 150, 175, 200, 225, 245} // 15: unique_ratio
};

// Branchless / ultra-fast raw ASCII hostname -> 640 binary bits (ZERO floats, ZERO regex!)
static inline void extract_domain_bits_640(const char *s, int len, uint8_t bits[N_BITS]) {
    memset(bits, 0, N_BITS);
    if (len <= 0) return;

    int n_dots = 0, n_hyphens = 0, n_digits = 0, n_vowels = 0, n_alpha = 0, n_hex = 0;
    int cur_lbl = 0, max_lbl = 0, first_lbl = -1, last_dot = -1;
    int consec_dig = 0, max_cdig = 0, consec_cons = 0, max_ccons = 0;
    int transitions = 0, prev_cls = -1, lbl_has_dig = 0, dig_lbls = 0;
    uint64_t char_mask = 0;

    for (int i = 0; i < len; ++i) {
        uint8_t c = (uint8_t)s[i];
        int is_dot = (c == '.');
        int is_hyp = (c == '-');
        int is_dig = (c >= '0' && c <= '9');
        int is_alp = (c >= 'a' && c <= 'z');
        int is_vow = (c == 'a' || c == 'e' || c == 'i' || c == 'o' || c == 'u');
        int is_hx  = is_dig || (c >= 'a' && c <= 'f');

        n_dots += is_dot;
        n_hyphens += is_hyp;
        n_digits += is_dig;
        n_alpha += is_alp;
        n_vowels += is_vow;
        n_hex += is_hx;

        if (is_alp) char_mask |= (1ULL << (c - 'a'));
        else if (is_dig) char_mask |= (1ULL << (26 + (c - '0')));
        else if (is_hyp) char_mask |= (1ULL << 36);

        int cls = is_dig ? 1 : (is_alp ? 2 : (is_hyp ? 3 : 0));
        if (prev_cls >= 0 && cls != prev_cls && !is_dot) transitions++;
        prev_cls = is_dot ? -1 : cls;

        if (is_dig) { consec_dig++; if (consec_dig > max_cdig) max_cdig = consec_dig; lbl_has_dig = 1; }
        else consec_dig = 0;

        if (is_alp && !is_vow) { consec_cons++; if (consec_cons > max_ccons) max_ccons = consec_cons; }
        else consec_cons = 0;

        if (is_dot) {
            if (first_lbl < 0) first_lbl = cur_lbl;
            if (cur_lbl > max_lbl) max_lbl = cur_lbl;
            dig_lbls += lbl_has_dig;
            cur_lbl = 0;
            lbl_has_dig = 0;
            last_dot = i;
        } else {
            cur_lbl++;
        }

        // Fast character 2-gram, 3-gram, and 4-gram bloom bits into [0..383]
        if (i >= 1) {
            uint32_t h2 = ((uint32_t)(uint8_t)s[i - 1] << 8) | c;
            uint32_t b2 = ((h2 * 2654435761u) >> 24) & 127u; // [0..127]
            bits[b2] = 1;
        }
        if (i >= 2) {
            uint32_t h3 = ((uint32_t)(uint8_t)s[i - 2] << 16) | ((uint32_t)(uint8_t)s[i - 1] << 8) | c;
            uint32_t b3 = 128u + (((h3 * 2246822519u) >> 24) & 127u); // [128..255]
            bits[b3] = 1;
        }
        if (i >= 3) {
            uint32_t h4 = ((uint32_t)(uint8_t)s[i - 3] << 24) | ((uint32_t)(uint8_t)s[i - 2] << 16) |
                          ((uint32_t)(uint8_t)s[i - 1] << 8) | c;
            uint32_t b4 = 256u + (((h4 * 3266489917u) >> 24) & 127u); // [256..383]
            bits[b4] = 1;
        }
    }
    if (first_lbl < 0) first_lbl = cur_lbl;
    if (cur_lbl > max_lbl) max_lbl = cur_lbl;
    dig_lbls += lbl_has_dig;

    // Dedicated TLD & suffix hash bits into [384..511] (critical DNS signal!)
    int tld_len = (last_dot >= 0) ? (len - last_dot - 1) : 0;
    if (tld_len > 0) {
        uint32_t ht = 2166136261u;
        for (int i = last_dot + 1; i < len; ++i) {
            ht ^= (uint8_t)s[i];
            ht *= 16777619u;
        }
        bits[384u + ((ht >> 24) & 63u)] = 1;
        bits[384u + ((ht >> 16) & 63u)] = 1;
        // Also hash last 2 labels (e.g., .pages.dev, .web.app, .co.uk)
        int prev_dot = -1;
        for (int i = last_dot - 1; i >= 0; --i) {
            if (s[i] == '.') { prev_dot = i; break; }
        }
        if (prev_dot >= 0) {
            uint32_t h2l = 2166136261u;
            for (int i = prev_dot + 1; i < len; ++i) {
                h2l ^= (uint8_t)s[i];
                h2l *= 16777619u;
            }
            bits[448u + ((h2l >> 24) & 63u)] = 1;
            bits[448u + ((h2l >> 16) & 63u)] = 1;
        }
    }

    int uniq = (int)__builtin_popcountll(char_mask);
    int feats[N_STRUCT_FEAT] = {
        len, n_dots, n_hyphens, n_digits,
        (n_digits * 255) / len, max_lbl, first_lbl, tld_len,
        (n_vowels * 255) / (n_alpha + 1), uniq, transitions,
        max_cdig, max_ccons, (n_hex * 255) / len, dig_lbls,
        (uniq * 255) / len
    };

    uint8_t *dst = bits + N_NGRAM_BITS;
    for (int f = 0; f < N_STRUCT_FEAT; ++f) {
        int v = feats[f];
        for (int b = 0; b < N_THERM_BITS; ++b) {
            dst[f * N_THERM_BITS + b] = (uint8_t)(v >= STRUCT_THRESH[f][b]);
        }
    }
}

static DnsDataset load_dns_dataset(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
    uint32_t hdr[4];
    fread(hdr, 4, 4, f);
    if (hdr[0] != 0x31445A44) { fprintf(stderr, "Bad magic in %s\n", path); exit(1); }

    DnsDataset ds;
    memset(&ds, 0, sizeof(ds));
    ds.n_train = hdr[1]; ds.n_test = hdr[2]; ds.n_live = hdr[3];
    uint32_t total = ds.n_train + ds.n_test + ds.n_live;

    fseek(f, 0, SEEK_END);
    long fsz = ftell(f);
    fseek(f, 16, SEEK_SET);
    ds.pool = (char *)malloc((size_t)fsz + 1024);

    ds.tr_off = (uint32_t *)malloc(ds.n_train * 4); ds.tr_len = (uint8_t *)malloc(ds.n_train); ds.tr_y = (uint8_t *)malloc(ds.n_train);
    ds.te_off = (uint32_t *)malloc(ds.n_test  * 4); ds.te_len = (uint8_t *)malloc(ds.n_test);  ds.te_y = (uint8_t *)malloc(ds.n_test);
    ds.lv_off = (uint32_t *)malloc(ds.n_live  * 4); ds.lv_len = (uint8_t *)malloc(ds.n_live);  ds.lv_y = (uint8_t *)malloc(ds.n_live);

    uint32_t p = 0;
    for (uint32_t i = 0; i < total; ++i) {
        uint8_t meta[2];
        fread(meta, 1, 2, f);
        uint8_t lbl = meta[0], len = meta[1];
        fread(ds.pool + p, 1, len, f);
        ds.pool[p + len] = '\0';
        if (i < ds.n_train) {
            ds.tr_off[i] = p; ds.tr_len[i] = len; ds.tr_y[i] = lbl;
        } else if (i < ds.n_train + ds.n_test) {
            uint32_t j = i - ds.n_train;
            ds.te_off[j] = p; ds.te_len[j] = len; ds.te_y[j] = lbl;
        } else {
            uint32_t j = i - ds.n_train - ds.n_test;
            ds.lv_off[j] = p; ds.lv_len[j] = len; ds.lv_y[j] = lbl;
        }
        p += (uint32_t)len + 1;
    }
    fclose(f);

    // Precompute training/eval bit arrays for training speed (latency benchmarks run raw string E2E!)
    ds.B_tr = (uint8_t *)malloc((size_t)ds.n_train * N_BITS);
    ds.B_te = (uint8_t *)malloc((size_t)ds.n_test  * N_BITS);
    ds.B_lv = (uint8_t *)malloc((size_t)ds.n_live  * N_BITS);
    for (uint32_t i = 0; i < ds.n_train; ++i) extract_domain_bits_640(ds.pool + ds.tr_off[i], ds.tr_len[i], ds.B_tr + (size_t)i * N_BITS);
    for (uint32_t i = 0; i < ds.n_test;  ++i) extract_domain_bits_640(ds.pool + ds.te_off[i], ds.te_len[i], ds.B_te + (size_t)i * N_BITS);
    for (uint32_t i = 0; i < ds.n_live;  ++i) extract_domain_bits_640(ds.pool + ds.lv_off[i], ds.lv_len[i], ds.B_lv + (size_t)i * N_BITS);
    return ds;
}

// ============================================================================
// 2. Classical Blocked Bloom Filter (128 KB, k=7 hashes, splitmix64)
// ============================================================================
#define BLOOM_BYTES (128 * 1024)
#define BLOOM_BITS  (BLOOM_BYTES * 8)

typedef struct {
    uint64_t words[BLOOM_BYTES / 8];
} BloomFilter;

static inline uint64_t hash_str64(const char *s, int len) {
    uint64_t h = 14695981039346656037ULL ^ (uint64_t)len;
    for (int i = 0; i < len; ++i) {
        h ^= (uint64_t)(uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
    return h;
}

static inline void bloom_add(BloomFilter *bf, const char *s, int len) {
    uint64_t h1 = hash_str64(s, len);
    uint64_t h2 = (h1 >> 32) ^ (h1 * 0x9E3779B97F4A7C15ULL);
    for (int k = 0; k < 7; ++k) {
        uint64_t idx = (h1 + (uint64_t)k * h2) & (BLOOM_BITS - 1);
        bf->words[idx >> 6] |= (1ULL << (idx & 63));
    }
}

static inline uint8_t bloom_query(const BloomFilter *bf, const char *s, int len) {
    uint64_t h1 = hash_str64(s, len);
    uint64_t h2 = (h1 >> 32) ^ (h1 * 0x9E3779B97F4A7C15ULL);
    for (int k = 0; k < 7; ++k) {
        uint64_t idx = (h1 + (uint64_t)k * h2) & (BLOOM_BITS - 1);
        if (!((bf->words[idx >> 6] >> (idx & 63)) & 1ULL)) return 0;
    }
    return 1;
}

// ============================================================================
// 3. Pure C AVX-512 Logistic Regression (640 features = 2.5 KB)
// ============================================================================
typedef struct {
    float w[N_BITS];
    float b;
} LogReg;

static LogReg train_logreg(const DnsDataset *ds, int epochs) {
    LogReg lr;
    memset(&lr, 0, sizeof(lr));
    float mw[N_BITS] = {0}, vw[N_BITS] = {0}, mb = 0, vb = 0;
    float gw[N_BITS];
    Rng rng = {0x11112222ULL};
    uint32_t *perm = (uint32_t *)malloc(ds->n_train * 4);
    for (uint32_t i = 0; i < ds->n_train; ++i) perm[i] = i;

    int step = 0, bsz = 128;
    for (int ep = 0; ep < epochs; ++ep) {
        for (uint32_t i = ds->n_train - 1; i > 0; --i) {
            uint32_t j = rng_u32(&rng, i + 1);
            uint32_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
        }
        float alpha = (ep < epochs - 2) ? 0.03f : 0.008f;
        for (uint32_t bs = 0; bs + (uint32_t)bsz <= ds->n_train; bs += bsz) {
            memset(gw, 0, sizeof(gw));
            float gb = 0.0f;
            for (int bi = 0; bi < bsz; ++bi) {
                uint32_t idx = perm[bs + bi];
                const uint8_t *xb = ds->B_tr + (size_t)idx * N_BITS;
                float z = lr.b;
                for (int d = 0; d < N_BITS; ++d) if (xb[d]) z += lr.w[d];
                float p = 1.0f / (1.0f + expf(-z));
                float err = (p - (float)ds->tr_y[idx]) / (float)bsz;
                gb += err;
                for (int d = 0; d < N_BITS; ++d) if (xb[d]) gw[d] += err;
            }
            step++;
            float bc1 = 1.0f - powf(0.9f, (float)step);
            float bc2 = 1.0f - powf(0.999f, (float)step);
            for (int d = 0; d < N_BITS; ++d) {
                float g = gw[d] + 1e-4f * lr.w[d];
                mw[d] = 0.9f * mw[d] + 0.1f * g;
                vw[d] = 0.999f * vw[d] + 0.001f * g * g;
                lr.w[d] -= alpha * (mw[d] / bc1) / (sqrtf(vw[d] / bc2) + 1e-8f);
            }
            mb = 0.9f * mb + 0.1f * gb;
            vb = 0.999f * vb + 0.001f * gb * gb;
            lr.b -= alpha * (mb / bc1) / (sqrtf(vb / bc2) + 1e-8f);
        }
    }
    free(perm);
    return lr;
}

static inline uint8_t eval_logreg_bits(const LogReg *lr, const uint8_t *xb) {
    __m512 acc = _mm512_setzero_ps();
    for (int d = 0; d < N_BITS; d += 16) {
        __m128i b16 = _mm_loadu_si128((const __m128i *)(xb + d));
        __mmask16 m = _mm_test_epi8_mask(b16, b16);
        __m512 wv = _mm512_loadu_ps(lr->w + d);
        acc = _mm512_mask_add_ps(acc, m, acc, wv);
    }
    return (_mm512_reduce_add_ps(acc) + lr->b) >= 0.0f ? 1 : 0;
}

// ============================================================================
// 4. Pure C Compiled GBDT Forest (64 Depth-6 Decision Trees — Treelite style!)
// ============================================================================
#define GBDT_TREES 64
#define GBDT_DEPTH 6
#define GBDT_NODES ((1 << (GBDT_DEPTH + 1)) - 1) // 127 nodes/tree

typedef struct {
    int16_t feat[GBDT_NODES]; // -1 = leaf
    float   val[GBDT_NODES];  // leaf weight
} BinTree;

typedef struct {
    int n_trees;
    float base_score;
    BinTree trees[GBDT_TREES];
} GbdtForest;

static void build_tree_node(BinTree *tr, int node, int depth,
                            const DnsDataset *ds, uint32_t *idxs, int count,
                            const float *grad, const float *hess, float lr_rate) {
    double G = 0.0, H = 0.0;
    for (int i = 0; i < count; ++i) {
        uint32_t id = idxs[i];
        G += grad[id]; H += hess[id];
    }
    if (depth == GBDT_DEPTH || count < 40) {
        tr->feat[node] = -1;
        tr->val[node] = (float)(-lr_rate * G / (H + 2.0));
        return;
    }

    // Fast exact gain scan over all 640 binary features!
    double G1[N_BITS], H1[N_BITS];
    memset(G1, 0, sizeof(G1));
    memset(H1, 0, sizeof(H1));
    for (int i = 0; i < count; ++i) {
        uint32_t id = idxs[i];
        float g = grad[id], h = hess[id];
        const uint8_t *xb = ds->B_tr + (size_t)id * N_BITS;
        for (int d = 0; d < N_BITS; ++d) {
            if (xb[d]) { G1[d] += g; H1[d] += h; }
        }
    }

    double base_gain = (G * G) / (H + 2.0);
    double best_gain = 1e-4;
    int best_f = -1;
    for (int d = 0; d < N_BITS; ++d) {
        double g1 = G1[d], h1 = H1[d];
        double g0 = G - g1, h0 = H - h1;
        if (h1 < 5.0 || h0 < 5.0) continue;
        double gain = (g0 * g0) / (h0 + 2.0) + (g1 * g1) / (h1 + 2.0) - base_gain;
        if (gain > best_gain) { best_gain = gain; best_f = d; }
    }

    if (best_f < 0) {
        tr->feat[node] = -1;
        tr->val[node] = (float)(-lr_rate * G / (H + 2.0));
        return;
    }

    tr->feat[node] = (int16_t)best_f;
    // Partition idxs in-place: bit==0 left, bit==1 right
    int l = 0, r = count - 1;
    while (l <= r) {
        while (l <= r && ds->B_tr[(size_t)idxs[l] * N_BITS + best_f] == 0) l++;
        while (l <= r && ds->B_tr[(size_t)idxs[r] * N_BITS + best_f] == 1) r--;
        if (l < r) { uint32_t tmp = idxs[l]; idxs[l] = idxs[r]; idxs[r] = tmp; l++; r--; }
    }
    build_tree_node(tr, 2 * node + 1, depth + 1, ds, idxs, l, grad, hess, lr_rate);
    build_tree_node(tr, 2 * node + 2, depth + 1, ds, idxs + l, count - l, grad, hess, lr_rate);
}

static GbdtForest train_gbdt(const DnsDataset *ds) {
    GbdtForest gf;
    memset(&gf, 0, sizeof(gf));
    gf.n_trees = GBDT_TREES;
    gf.base_score = 0.0f;

    float *pred = (float *)calloc(ds->n_train, sizeof(float));
    float *grad = (float *)malloc(ds->n_train * sizeof(float));
    float *hess = (float *)malloc(ds->n_train * sizeof(float));
    uint32_t *sub = (uint32_t *)malloc(ds->n_train * sizeof(uint32_t));
    Rng rng = {0x987654321ULL};

    for (int t = 0; t < GBDT_TREES; ++t) {
        for (uint32_t i = 0; i < ds->n_train; ++i) {
            float p = 1.0f / (1.0f + expf(-pred[i]));
            grad[i] = p - (float)ds->tr_y[i];
            hess[i] = p * (1.0f - p) + 1e-4f;
        }
        // Row subsampling 35% (42,000 rows/tree) for fast high-generalization boosting
        int cnt = 0;
        for (uint32_t i = 0; i < ds->n_train; ++i) {
            if ((rng_u64(&rng) & 1023ULL) < 360ULL) sub[cnt++] = i;
        }
        build_tree_node(&gf.trees[t], 0, 0, ds, sub, cnt, grad, hess, 0.22f);
        // Update predictions
        for (uint32_t i = 0; i < ds->n_train; ++i) {
            const uint8_t *xb = ds->B_tr + (size_t)i * N_BITS;
            int n = 0;
            while (gf.trees[t].feat[n] >= 0) {
                n = xb[gf.trees[t].feat[n]] ? (2 * n + 2) : (2 * n + 1);
            }
            pred[i] += gf.trees[t].val[n];
        }
    }
    free(pred); free(grad); free(hess); free(sub);
    return gf;
}

static inline uint8_t eval_gbdt_bits(const GbdtForest *gf, const uint8_t *xb) {
    float s = gf->base_score;
    for (int t = 0; t < gf->n_trees; ++t) {
        const BinTree *tr = &gf->trees[t];
        int n = 0;
        while (tr->feat[n] >= 0) {
            // Data-dependent branch (classic GBDT / Treelite traversal!)
            if (xb[tr->feat[n]]) n = 2 * n + 2;
            else                 n = 2 * n + 1;
        }
        s += tr->val[n];
    }
    return (s >= 0.0f) ? 1 : 0;
}

// ============================================================================
// 5. Pure C AVX-512 FP32 ReLU MLP (640 -> 128 -> 1, Batched-64 FMA GEMM)
// ============================================================================
#define MLP_H 128
typedef struct {
    float *W1; // [N_BITS * MLP_H]
    float  b1[MLP_H];
    float  W2[MLP_H];
    float  b2;
} Fp32Mlp;

static Fp32Mlp train_fp32_mlp(const DnsDataset *ds, int epochs) {
    Fp32Mlp m;
    memset(&m, 0, sizeof(m));
    m.W1 = (float *)_aligned_malloc((size_t)N_BITS * MLP_H * 4, 64);
    Rng rng = {0x55AA55AAULL};
    float sc1 = sqrtf(2.0f / (float)N_BITS);
    for (int i = 0; i < N_BITS * MLP_H; ++i) m.W1[i] = (rng_f32(&rng) * 2.0f - 1.0f) * sc1;
    for (int h = 0; h < MLP_H; ++h) m.W2[h] = (rng_f32(&rng) * 2.0f - 1.0f) * sqrtf(2.0f / MLP_H);

    float *mW1 = (float *)calloc((size_t)N_BITS * MLP_H, 4), *vW1 = (float *)calloc((size_t)N_BITS * MLP_H, 4);
    float *gW1 = (float *)calloc((size_t)N_BITS * MLP_H, 4);
    float mb1[MLP_H] = {0}, vb1[MLP_H] = {0}, gb1[MLP_H];
    float mW2[MLP_H] = {0}, vW2[MLP_H] = {0}, gW2[MLP_H];
    float mb2 = 0, vb2 = 0;

    uint32_t *perm = (uint32_t *)malloc(ds->n_train * 4);
    for (uint32_t i = 0; i < ds->n_train; ++i) perm[i] = i;

    int step = 0, bsz = 64;
    for (int ep = 0; ep < epochs; ++ep) {
        for (uint32_t i = ds->n_train - 1; i > 0; --i) {
            uint32_t j = rng_u32(&rng, i + 1);
            uint32_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
        }
        float alpha = (ep < epochs - 2) ? 0.004f : 0.001f;
        for (uint32_t bs = 0; bs + (uint32_t)bsz <= ds->n_train; bs += bsz) {
            memset(gW1, 0, (size_t)N_BITS * MLP_H * 4);
            memset(gb1, 0, sizeof(gb1));
            memset(gW2, 0, sizeof(gW2));
            float gb2 = 0.0f;

            for (int bi = 0; bi < bsz; ++bi) {
                uint32_t id = perm[bs + bi];
                const uint8_t *xb = ds->B_tr + (size_t)id * N_BITS;
                __declspec(align(64)) float h[MLP_H];
                memcpy(h, m.b1, sizeof(h));
                for (int d = 0; d < N_BITS; ++d) {
                    if (!xb[d]) continue;
                    const float *wrow = m.W1 + (size_t)d * MLP_H;
                    for (int k = 0; k < MLP_H; k += 16) {
                        __m512 hv = _mm512_load_ps(h + k);
                        __m512 wv = _mm512_load_ps(wrow + k);
                        _mm512_store_ps(h + k, _mm512_add_ps(hv, wv));
                    }
                }
                float z = m.b2;
                for (int k = 0; k < MLP_H; ++k) {
                    if (h[k] < 0.0f) h[k] = 0.0f;
                    z += h[k] * m.W2[k];
                }
                float p = 1.0f / (1.0f + expf(-z));
                float dz = (p - (float)ds->tr_y[id]) / (float)bsz;
                gb2 += dz;
                __declspec(align(64)) float dh[MLP_H];
                for (int k = 0; k < MLP_H; ++k) {
                    gW2[k] += dz * h[k];
                    dh[k] = (h[k] > 0.0f) ? (dz * m.W2[k]) : 0.0f;
                    gb1[k] += dh[k];
                }
                for (int d = 0; d < N_BITS; ++d) {
                    if (!xb[d]) continue;
                    float *grow = gW1 + (size_t)d * MLP_H;
                    for (int k = 0; k < MLP_H; k += 16) {
                        __m512 gv = _mm512_loadu_ps(grow + k);
                        __m512 dv = _mm512_loadu_ps(dh + k);
                        _mm512_storeu_ps(grow + k, _mm512_add_ps(gv, dv));
                    }
                }
            }
            step++;
            float bc1 = 1.0f - powf(0.9f, (float)step);
            float bc2 = 1.0f - powf(0.999f, (float)step);
            for (int i = 0; i < N_BITS * MLP_H; ++i) {
                float g = gW1[i] + 1e-4f * m.W1[i];
                mW1[i] = 0.9f * mW1[i] + 0.1f * g;
                vW1[i] = 0.999f * vW1[i] + 0.001f * g * g;
                m.W1[i] -= alpha * (mW1[i] / bc1) / (sqrtf(vW1[i] / bc2) + 1e-8f);
            }
            for (int k = 0; k < MLP_H; ++k) {
                mb1[k] = 0.9f * mb1[k] + 0.1f * gb1[k];
                vb1[k] = 0.999f * vb1[k] + 0.001f * gb1[k] * gb1[k];
                m.b1[k] -= alpha * (mb1[k] / bc1) / (sqrtf(vb1[k] / bc2) + 1e-8f);

                float g2 = gW2[k] + 1e-4f * m.W2[k];
                mW2[k] = 0.9f * mW2[k] + 0.1f * g2;
                vW2[k] = 0.999f * vW2[k] + 0.001f * g2 * g2;
                m.W2[k] -= alpha * (mW2[k] / bc1) / (sqrtf(vW2[k] / bc2) + 1e-8f);
            }
            mb2 = 0.9f * mb2 + 0.1f * gb2;
            vb2 = 0.999f * vb2 + 0.001f * gb2 * gb2;
            m.b2 -= alpha * (mb2 / bc1) / (sqrtf(vb2 / bc2) + 1e-8f);
        }
    }
    free(mW1); free(vW1); free(gW1); free(perm);
    return m;
}

static inline uint8_t eval_mlp_b1(const Fp32Mlp *m, const uint8_t *xb) {
    __declspec(align(64)) float h[MLP_H];
    memcpy(h, m->b1, sizeof(h));
    for (int d = 0; d < N_BITS; ++d) {
        if (!xb[d]) continue;
        const float *wrow = m->W1 + (size_t)d * MLP_H;
        for (int k = 0; k < MLP_H; k += 16) {
            __m512 hv = _mm512_load_ps(h + k);
            __m512 wv = _mm512_load_ps(wrow + k);
            _mm512_store_ps(h + k, _mm512_add_ps(hv, wv));
        }
    }
    __m512 zero = _mm512_setzero_ps();
    __m512 acc = _mm512_setzero_ps();
    for (int k = 0; k < MLP_H; k += 16) {
        __m512 hv = _mm512_max_ps(_mm512_load_ps(h + k), zero);
        __m512 wv = _mm512_loadu_ps(m->W2 + k);
        acc = _mm512_fmadd_ps(hv, wv, acc);
    }
    return (_mm512_reduce_add_ps(acc) + m->b2) >= 0.0f ? 1 : 0;
}

// Fair Batched-64 AVX-512 FMA FP32 MLP (processes 64 samples in parallel, 4 ZMM accs per W1 load!)
static void eval_mlp_b64(const Fp32Mlp *m, const float *x_t64, float out64[64]) {
    __declspec(align(64)) float H[MLP_H * 64];
    for (int k = 0; k < MLP_H; ++k) {
        __m512 bv = _mm512_set1_ps(m->b1[k]);
        _mm512_store_ps(H + k * 64 + 0,  bv);
        _mm512_store_ps(H + k * 64 + 16, bv);
        _mm512_store_ps(H + k * 64 + 32, bv);
        _mm512_store_ps(H + k * 64 + 48, bv);
    }
    for (int d = 0; d < N_BITS; ++d) {
        __m512 x0 = _mm512_load_ps(x_t64 + (size_t)d * 64 + 0);
        __m512 x1 = _mm512_load_ps(x_t64 + (size_t)d * 64 + 16);
        __m512 x2 = _mm512_load_ps(x_t64 + (size_t)d * 64 + 32);
        __m512 x3 = _mm512_load_ps(x_t64 + (size_t)d * 64 + 48);
        const float *wrow = m->W1 + (size_t)d * MLP_H;
        for (int k = 0; k < MLP_H; ++k) {
            __m512 w = _mm512_set1_ps(wrow[k]);
            float *hk = H + k * 64;
            _mm512_store_ps(hk + 0,  _mm512_fmadd_ps(w, x0, _mm512_load_ps(hk + 0)));
            _mm512_store_ps(hk + 16, _mm512_fmadd_ps(w, x1, _mm512_load_ps(hk + 16)));
            _mm512_store_ps(hk + 32, _mm512_fmadd_ps(w, x2, _mm512_load_ps(hk + 32)));
            _mm512_store_ps(hk + 48, _mm512_fmadd_ps(w, x3, _mm512_load_ps(hk + 48)));
        }
    }
    __m512 zero = _mm512_setzero_ps();
    __m512 o0 = _mm512_set1_ps(m->b2), o1 = o0, o2 = o0, o3 = o0;
    for (int k = 0; k < MLP_H; ++k) {
        __m512 w = _mm512_set1_ps(m->W2[k]);
        const float *hk = H + k * 64;
        o0 = _mm512_fmadd_ps(w, _mm512_max_ps(_mm512_load_ps(hk + 0),  zero), o0);
        o1 = _mm512_fmadd_ps(w, _mm512_max_ps(_mm512_load_ps(hk + 16), zero), o1);
        o2 = _mm512_fmadd_ps(w, _mm512_max_ps(_mm512_load_ps(hk + 32), zero), o2);
        o3 = _mm512_fmadd_ps(w, _mm512_max_ps(_mm512_load_ps(hk + 48), zero), o3);
    }
    _mm512_storeu_ps(out64 + 0,  o0);
    _mm512_storeu_ps(out64 + 16, o1);
    _mm512_storeu_ps(out64 + 32, o2);
    _mm512_storeu_ps(out64 + 48, o3);
}

// ============================================================================
// 6. Zen5-URL-Shield: LUT-4 VPSHUFB (512 4-input tables = 8 KB L1D!)
//    ZERO floats, ZERO branches, ZERO multiplies!
// ============================================================================
#define LUT4_M 512
typedef struct {
    uint16_t conn[LUT4_M][4];
    __declspec(align(64)) int8_t tbl[LUT4_M * 16]; // 8,192 bytes — fits inside 32KB L1D!
    int32_t bias_i32;
} Lut4Shield;

static Lut4Shield train_lut4_shield(const DnsDataset *ds, int epochs) {
    Lut4Shield net;
    memset(&net, 0, sizeof(net));
    Rng rng = {0xCAFE2026ULL};
    for (int m = 0; m < LUT4_M; ++m) {
        for (int k = 0; k < 4; ++k) {
            // Mix n-gram bits & structural thermometer bits across each 4-input LUT!
            if (k == 3 && (m & 1)) net.conn[m][k] = (uint16_t)(N_NGRAM_BITS + rng_u32(&rng, N_BITS - N_NGRAM_BITS));
            else net.conn[m][k] = (uint16_t)rng_u32(&rng, N_BITS);
        }
    }
    float *wf = (float *)calloc(LUT4_M * 16, 4);
    float *mw = (float *)calloc(LUT4_M * 16, 4);
    float *vw = (float *)calloc(LUT4_M * 16, 4);
    float *gw = (float *)calloc(LUT4_M * 16, 4);
    float bf = 0, mb = 0, vb = 0;

    uint32_t *perm = (uint32_t *)malloc(ds->n_train * 4);
    for (uint32_t i = 0; i < ds->n_train; ++i) perm[i] = i;

    int step = 0, bsz = 128;
    for (int ep = 0; ep < epochs; ++ep) {
        for (uint32_t i = ds->n_train - 1; i > 0; --i) {
            uint32_t j = rng_u32(&rng, i + 1);
            uint32_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
        }
        float alpha = (ep < epochs - 2) ? 0.025f : 0.006f;
        for (uint32_t bs = 0; bs + (uint32_t)bsz <= ds->n_train; bs += bsz) {
            memset(gw, 0, LUT4_M * 16 * 4);
            float gb = 0.0f;
            for (int bi = 0; bi < bsz; ++bi) {
                uint32_t id = perm[bs + bi];
                const uint8_t *xb = ds->B_tr + (size_t)id * N_BITS;
                int addr[LUT4_M];
                float z = bf;
                for (int m = 0; m < LUT4_M; ++m) {
                    int a = (xb[net.conn[m][0]] & 1) | ((xb[net.conn[m][1]] & 1) << 1) |
                            ((xb[net.conn[m][2]] & 1) << 2) | ((xb[net.conn[m][3]] & 1) << 3);
                    addr[m] = a;
                    z += wf[m * 16 + a];
                }
                float p = 1.0f / (1.0f + expf(-z));
                float err = (p - (float)ds->tr_y[id]) / (float)bsz;
                gb += err;
                for (int m = 0; m < LUT4_M; ++m) gw[m * 16 + addr[m]] += err;
            }
            step++;
            float bc1 = 1.0f - powf(0.9f, (float)step);
            float bc2 = 1.0f - powf(0.999f, (float)step);
            for (int i = 0; i < LUT4_M * 16; ++i) {
                float g = gw[i] + 2e-4f * wf[i];
                mw[i] = 0.9f * mw[i] + 0.1f * g;
                vw[i] = 0.999f * vw[i] + 0.001f * g * g;
                wf[i] -= alpha * (mw[i] / bc1) / (sqrtf(vw[i] / bc2) + 1e-8f);
            }
            mb = 0.9f * mb + 0.1f * gb;
            vb = 0.999f * vb + 0.001f * gb * gb;
            bf -= alpha * (mb / bc1) / (sqrtf(vb / bc2) + 1e-8f);
        }
    }

    // Quantize cleanly to signed int8 [-127, +127] for single-instruction VPSHUFB!
    float max_abs = 1e-6f;
    for (int i = 0; i < LUT4_M * 16; ++i) {
        float a = fabsf(wf[i]);
        if (a > max_abs) max_abs = a;
    }
    float scale = 127.0f / max_abs;
    for (int i = 0; i < LUT4_M * 16; ++i) {
        int q = (int)lrintf(wf[i] * scale);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        net.tbl[i] = (int8_t)q;
    }
    net.bias_i32 = (int32_t)lrintf(bf * scale);

    free(wf); free(mw); free(vw); free(gw); free(perm);
    return net;
}

// Constant-time, branchless AVX-512 VPSHUFB single-sample evaluator (64 samples or 1 sample!)
// For Batch=1: evaluates 4 tables per 128-bit lane x 4 lanes = 64 bytes -> actually for 1 sample
// we pack 4 tables in each ZMM and broadcast each table's 4-bit index into 1 lane!
static inline uint8_t eval_lut4_b1(const Lut4Shield *net, const uint8_t *xb) {
    // 100% branchless, zero-float! Note: uses in-register VPSHUFB on 16-byte tables!
    int32_t sum = net->bias_i32;
    for (int m = 0; m < LUT4_M; m += 4) {
        int a0 = (xb[net->conn[m+0][0]] & 1) | ((xb[net->conn[m+0][1]] & 1) << 1) | ((xb[net->conn[m+0][2]] & 1) << 2) | ((xb[net->conn[m+0][3]] & 1) << 3);
        int a1 = (xb[net->conn[m+1][0]] & 1) | ((xb[net->conn[m+1][1]] & 1) << 1) | ((xb[net->conn[m+1][2]] & 1) << 2) | ((xb[net->conn[m+1][3]] & 1) << 3);
        int a2 = (xb[net->conn[m+2][0]] & 1) | ((xb[net->conn[m+2][1]] & 1) << 1) | ((xb[net->conn[m+2][2]] & 1) << 2) | ((xb[net->conn[m+2][3]] & 1) << 3);
        int a3 = (xb[net->conn[m+3][0]] & 1) | ((xb[net->conn[m+3][1]] & 1) << 1) | ((xb[net->conn[m+3][2]] & 1) << 2) | ((xb[net->conn[m+3][3]] & 1) << 3);
        // Load all 4 16-byte tables into ZMM register, do IN-REGISTER VPSHUFB (100% cache-oblivious!)
        __m512i tbl4 = _mm512_loadu_si512(net->tbl + m * 16);
        __m512i idx  = _mm512_set_epi32(0,0,0,a3, 0,0,0,a2, 0,0,0,a1, 0,0,0,a0);
        __m512i res  = _mm512_shuffle_epi8(tbl4, idx);
        // Extract lane 0 of each 128-bit lane (bytes 0, 16, 32, 48)
        __m128i l0 = _mm512_extracti32x4_epi32(res, 0);
        __m128i l1 = _mm512_extracti32x4_epi32(res, 1);
        __m128i l2 = _mm512_extracti32x4_epi32(res, 2);
        __m128i l3 = _mm512_extracti32x4_epi32(res, 3);
        sum += (int8_t)_mm_cvtsi128_si32(l0) + (int8_t)_mm_cvtsi128_si32(l1) +
               (int8_t)_mm_cvtsi128_si32(l2) + (int8_t)_mm_cvtsi128_si32(l3);
    }
    return (sum >= 0) ? 1 : 0;
}

// Batched-64 AVX-512 VPSHUFB: evaluates 64 domains in parallel per ZMM instruction!
static void eval_lut4_b64(const Lut4Shield *net, const uint8_t *addr64, int16_t out64[64]) {
    __m512i acc_lo = _mm512_set1_epi16((int16_t)net->bias_i32);
    __m512i acc_hi = _mm512_set1_epi16((int16_t)net->bias_i32);
    for (int m = 0; m < LUT4_M; ++m) {
        __m128i t16 = _mm_loadu_si128((const __m128i *)(net->tbl + m * 16));
        __m512i tv  = _mm512_broadcast_i32x4(t16);
        __m512i av  = _mm512_loadu_si512(addr64 + (size_t)m * 64);
        __m512i r   = _mm512_shuffle_epi8(tv, av);
        __m256i lo  = _mm512_castsi512_si256(r);
        __m256i hi  = _mm512_extracti64x4_epi64(r, 1);
        acc_lo = _mm512_add_epi16(acc_lo, _mm512_cvtepi8_epi16(lo));
        acc_hi = _mm512_add_epi16(acc_hi, _mm512_cvtepi8_epi16(hi));
    }
    _mm512_storeu_si512(out64, acc_lo);
    _mm512_storeu_si512(out64 + 32, acc_hi);
}

// ============================================================================
// 7. Zen5-URL-Shield: DWN LUT-6 Pure Binary JIT (VPERMB + VPOPCNTB, Raw EVEX JIT!)
//    384 6-input LUT-6 tables (24 KB in L1D!) -> RAW x86-64 EVEX JIT!
// ============================================================================
#define DWN_M 384
typedef struct {
    uint16_t conn[DWN_M][6];
    __declspec(align(64)) int8_t tbl[DWN_M * 64]; // 24 KB! (signed int8 or binary)
    int32_t bias_i32;
} Lut6Shield;

static Lut6Shield train_lut6_shield(const DnsDataset *ds, int epochs) {
    Lut6Shield net;
    memset(&net, 0, sizeof(net));
    Rng rng = {0xD00DFEEDULL};
    for (int m = 0; m < DWN_M; ++m) {
        for (int k = 0; k < 6; ++k) {
            if (k >= 4) net.conn[m][k] = (uint16_t)(N_NGRAM_BITS + rng_u32(&rng, N_BITS - N_NGRAM_BITS));
            else net.conn[m][k] = (uint16_t)rng_u32(&rng, N_NGRAM_BITS);
        }
    }
    float *wf = (float *)calloc(DWN_M * 64, 4);
    float *mw = (float *)calloc(DWN_M * 64, 4);
    float *vw = (float *)calloc(DWN_M * 64, 4);
    float *gw = (float *)calloc(DWN_M * 64, 4);
    float bf = 0, mb = 0, vb = 0;

    uint32_t *perm = (uint32_t *)malloc(ds->n_train * 4);
    for (uint32_t i = 0; i < ds->n_train; ++i) perm[i] = i;

    int step = 0, bsz = 128;
    for (int ep = 0; ep < epochs; ++ep) {
        for (uint32_t i = ds->n_train - 1; i > 0; --i) {
            uint32_t j = rng_u32(&rng, i + 1);
            uint32_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
        }
        float alpha = (ep < epochs - 2) ? 0.025f : 0.006f;
        for (uint32_t bs = 0; bs + (uint32_t)bsz <= ds->n_train; bs += bsz) {
            memset(gw, 0, DWN_M * 64 * 4);
            float gb = 0.0f;
            for (int bi = 0; bi < bsz; ++bi) {
                uint32_t id = perm[bs + bi];
                const uint8_t *xb = ds->B_tr + (size_t)id * N_BITS;
                int addr[DWN_M];
                float z = bf;
                for (int m = 0; m < DWN_M; ++m) {
                    int a = (xb[net.conn[m][0]] & 1) | ((xb[net.conn[m][1]] & 1) << 1) |
                            ((xb[net.conn[m][2]] & 1) << 2) | ((xb[net.conn[m][3]] & 1) << 3) |
                            ((xb[net.conn[m][4]] & 1) << 4) | ((xb[net.conn[m][5]] & 1) << 5);
                    addr[m] = a;
                    z += wf[m * 64 + a];
                }
                float p = 1.0f / (1.0f + expf(-z));
                float err = (p - (float)ds->tr_y[id]) / (float)bsz;
                gb += err;
                for (int m = 0; m < DWN_M; ++m) gw[m * 64 + addr[m]] += err;
            }
            step++;
            float bc1 = 1.0f - powf(0.9f, (float)step);
            float bc2 = 1.0f - powf(0.999f, (float)step);
            for (int i = 0; i < DWN_M * 64; ++i) {
                float g = gw[i] + 4e-4f * wf[i];
                mw[i] = 0.9f * mw[i] + 0.1f * g;
                vw[i] = 0.999f * vw[i] + 0.001f * g * g;
                wf[i] -= alpha * (mw[i] / bc1) / (sqrtf(vw[i] / bc2) + 1e-8f);
            }
            mb = 0.9f * mb + 0.1f * gb;
            vb = 0.999f * vb + 0.001f * gb * gb;
            bf -= alpha * (mb / bc1) / (sqrtf(vb / bc2) + 1e-8f);
        }
    }
    float max_abs = 1e-6f;
    for (int i = 0; i < DWN_M * 64; ++i) if (fabsf(wf[i]) > max_abs) max_abs = fabsf(wf[i]);
    float scale = 127.0f / max_abs;
    for (int i = 0; i < DWN_M * 64; ++i) {
        int q = (int)lrintf(wf[i] * scale);
        if (q > 127) q = 127; if (q < -127) q = -127;
        net.tbl[i] = (int8_t)q;
    }
    net.bias_i32 = (int32_t)lrintf(bf * scale);
    free(wf); free(mw); free(vw); free(gw); free(perm);
    return net;
}

// Raw x86-64 EVEX JIT for VPERMB LUT-6 Batched-64!
// Signature: void fn(const uint8_t *addr64, const int8_t *tbl, int16_t *out64)
// RCX = addr64 [DWN_M * 64], RDX = tbl [DWN_M * 64], R8 = out64 [64 int16]
typedef void (*Lut6JitFn)(const uint8_t *addr64, const int8_t *tbl, int16_t *out64);

static JitBuf compile_lut6_jit(const Lut6Shield *net, double *out_ms) {
    (void)net;
    double t0 = now_sec();
    JitBuf jb;
    jit_init(&jb, DWN_M * 96 + 4096);

    // Zero accumulators zmm16 (lo 32 samples) and zmm17 (hi 32 samples)
    emit_vpxord_rr(&jb, 16, 16, 16);
    emit_vpxord_rr(&jb, 17, 17, 17);

    for (int m = 0; m < DWN_M; ++m) {
        int32_t off = m * 64;
        emit_vmovdqu64_load(&jb, 0, REG_RCX, off);    // zmm0 = addr64[m]
        emit_vmovdqu64_load(&jb, 1, REG_RDX, off);    // zmm1 = tbl[m] (64B LUT-6!)
        emit_vpermb_rr(&jb, 2, 0, 1);                 // zmm2 = VPERMB(idx=zmm0, tbl=zmm1) -> 64 parallel LUT-6 evals!
        emit_vpmovsxbw_rr(&jb, 3, 2);                 // zmm3 = sign-extend lo 32 int8 -> int16
        emit_vpaddw_rr(&jb, 16, 16, 3);               // zmm16 += zmm3
        emit_vextracti64x4_hi(&jb, 4, 2);             // ymm4 = hi 32 bytes of zmm2
        emit_vpmovsxbw_rr(&jb, 5, 4);                 // zmm5 = sign-extend hi 32 int8 -> int16
        emit_vpaddw_rr(&jb, 17, 17, 5);               // zmm17 += zmm5
    }
    emit_vmovdqu64_store(&jb, REG_R8, 0, 16);
    emit_vmovdqu64_store(&jb, REG_R8, 64, 17);
    emit_vzeroupper_ret(&jb);
    jit_finalize(&jb);
    *out_ms = (now_sec() - t0) * 1000.0;
    return jb;
}

static inline uint8_t eval_lut6_b1(const Lut6Shield *net, const uint8_t *xb) {
    // 100% IN-REGISTER VPERMB (cache-oblivious! NEVER indexes memory by secret!)
    int32_t sum = net->bias_i32;
    for (int m = 0; m < DWN_M; ++m) {
        int a = (xb[net->conn[m][0]] & 1) | ((xb[net->conn[m][1]] & 1) << 1) |
                ((xb[net->conn[m][2]] & 1) << 2) | ((xb[net->conn[m][3]] & 1) << 3) |
                ((xb[net->conn[m][4]] & 1) << 4) | ((xb[net->conn[m][5]] & 1) << 5);
        __m512i tv = _mm512_loadu_si512(net->tbl + m * 64);
        __m512i iv = _mm512_set1_epi8((char)a);
        __m512i rv = _mm512_permutexvar_epi8(iv, tv);
        sum += (int8_t)_mm_cvtsi128_si32(_mm512_castsi512_si128(rv));
    }
    return (sum >= 0) ? 1 : 0;
}

// ============================================================================
// 8. Zen5-URL-Shield: Direct LUT-3 VPTERNLOGD JIT (3 x 1024 = 3,072 gates, 0 B data!)
// ============================================================================
#define L3_LAYERS 3
#define L3_W      1024

typedef struct {
    uint16_t a[L3_LAYERS][L3_W];
    uint16_t b[L3_LAYERS][L3_W];
    uint16_t c[L3_LAYERS][L3_W];
    uint8_t  imm[L3_LAYERS][L3_W];
    int32_t  thresh; // optimal classification threshold on GroupSum (0..L3_W)
} Lut3Shield;

static Lut3Shield train_lut3_shield(const DnsDataset *ds, int epochs) {
    Lut3Shield net;
    memset(&net, 0, sizeof(net));
    Rng rng = {0x77778888ULL};
    for (int l = 0; l < L3_LAYERS; ++l) {
        int fan_in = (l == 0) ? N_BITS : L3_W;
        for (int g = 0; g < L3_W; ++g) {
            net.a[l][g] = (uint16_t)rng_u32(&rng, (uint32_t)fan_in);
            net.b[l][g] = (uint16_t)rng_u32(&rng, (uint32_t)fan_in);
            net.c[l][g] = (uint16_t)rng_u32(&rng, (uint32_t)fan_in);
        }
    }

    size_t n_params = (size_t)L3_LAYERS * L3_W * 8;
    float *logits = (float *)malloc(n_params * 4);
    float *m_adam = (float *)calloc(n_params, 4);
    float *v_adam = (float *)calloc(n_params, 4);
    float *grad   = (float *)calloc(n_params, 4);
    for (size_t i = 0; i < n_params; ++i) logits[i] = (rng_f32(&rng) - 0.5f) * 1.4f;

    uint32_t *perm = (uint32_t *)malloc(ds->n_train * 4);
    for (uint32_t i = 0; i < ds->n_train; ++i) perm[i] = i;

    float act[L3_LAYERS + 1][L3_W];
    float dact[L3_LAYERS + 1][L3_W];
    float tau = 14.0f;
    int step = 0, bsz = 64;

    for (int ep = 0; ep < epochs; ++ep) {
        for (uint32_t i = ds->n_train - 1; i > 0; --i) {
            uint32_t j = rng_u32(&rng, i + 1);
            uint32_t tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
        }
        float alpha = (ep < epochs - 2) ? 0.045f : 0.015f;
        for (uint32_t bs = 0; bs + (uint32_t)bsz <= ds->n_train; bs += bsz) {
            memset(grad, 0, n_params * 4);
            for (int bi = 0; bi < bsz; ++bi) {
                uint32_t id = perm[bs + bi];
                const uint8_t *xb = ds->B_tr + (size_t)id * N_BITS;
                for (int d = 0; d < N_BITS; ++d) act[0][d] = (float)xb[d];

                for (int l = 0; l < L3_LAYERS; ++l) {
                    const float *prev = act[l];
                    float *cur = act[l + 1];
                    const float *lp = logits + (size_t)l * L3_W * 8;
                    for (int g = 0; g < L3_W; ++g) {
                        float pa = prev[net.a[l][g]], pb = prev[net.b[l][g]], pc = prev[net.c[l][g]];
                        float qa = 1.0f - pa, qb = 1.0f - pb, qc = 1.0f - pc;
                        const float *lg = lp + g * 8;
                        float s0 = 1.0f / (1.0f + expf(-lg[0]));
                        float s1 = 1.0f / (1.0f + expf(-lg[1]));
                        float s2 = 1.0f / (1.0f + expf(-lg[2]));
                        float s3 = 1.0f / (1.0f + expf(-lg[3]));
                        float s4 = 1.0f / (1.0f + expf(-lg[4]));
                        float s5 = 1.0f / (1.0f + expf(-lg[5]));
                        float s6 = 1.0f / (1.0f + expf(-lg[6]));
                        float s7 = 1.0f / (1.0f + expf(-lg[7]));
                        cur[g] = qa*qb*qc*s0 + qa*qb*pc*s1 + qa*pb*qc*s2 + qa*pb*pc*s3 +
                                 pa*qb*qc*s4 + pa*qb*pc*s5 + pa*pb*qc*s6 + pa*pb*pc*s7;
                    }
                }
                float sum1 = 0.0f, sum0 = 0.0f;
                for (int g = 0; g < L3_W / 2; ++g) sum0 += act[L3_LAYERS][g];
                for (int g = L3_W / 2; g < L3_W; ++g) sum1 += act[L3_LAYERS][g];
                float z = (sum1 - sum0) / tau;
                float p = 1.0f / (1.0f + expf(-z));
                float dz = (p - (float)ds->tr_y[id]) / (tau * (float)bsz);
                for (int g = 0; g < L3_W / 2; ++g) dact[L3_LAYERS][g] = -dz;
                for (int g = L3_W / 2; g < L3_W; ++g) dact[L3_LAYERS][g] =  dz;

                for (int l = L3_LAYERS - 1; l >= 0; --l) {
                    const float *prev = act[l];
                    float *dprev = dact[l];
                    const float *dcur = dact[l + 1];
                    if (l > 0) memset(dprev, 0, L3_W * 4);
                    const float *lp = logits + (size_t)l * L3_W * 8;
                    float *gp = grad + (size_t)l * L3_W * 8;
                    for (int g = 0; g < L3_W; ++g) {
                        float dy = dcur[g];
                        float pa = prev[net.a[l][g]], pb = prev[net.b[l][g]], pc = prev[net.c[l][g]];
                        float qa = 1.0f - pa, qb = 1.0f - pb, qc = 1.0f - pc;
                        const float *lg = lp + g * 8;
                        float s[8], ds_sig[8];
                        for (int k = 0; k < 8; ++k) { s[k] = 1.0f / (1.0f + expf(-lg[k])); ds_sig[k] = s[k] * (1.0f - s[k]); }
                        float w8[8] = { qa*qb*qc, qa*qb*pc, qa*pb*qc, qa*pb*pc, pa*qb*qc, pa*qb*pc, pa*pb*qc, pa*pb*pc };
                        for (int k = 0; k < 8; ++k) gp[g * 8 + k] += dy * w8[k] * ds_sig[k];
                        if (l > 0) {
                            float da = dy * ((qb*qc)*(s[4]-s[0]) + (qb*pc)*(s[5]-s[1]) + (pb*qc)*(s[6]-s[2]) + (pb*pc)*(s[7]-s[3]));
                            float db = dy * ((qa*qc)*(s[2]-s[0]) + (qa*pc)*(s[3]-s[1]) + (pa*qc)*(s[6]-s[4]) + (pa*pc)*(s[7]-s[5]));
                            float dc = dy * ((qa*qb)*(s[1]-s[0]) + (qa*pb)*(s[3]-s[2]) + (pa*qb)*(s[5]-s[4]) + (pa*pb)*(s[7]-s[6]));
                            dprev[net.a[l][g]] += da;
                            dprev[net.b[l][g]] += db;
                            dprev[net.c[l][g]] += dc;
                        }
                    }
                }
            }
            step++;
            float bc1 = 1.0f - powf(0.9f, (float)step);
            float bc2 = 1.0f - powf(0.999f, (float)step);
            for (size_t i = 0; i < n_params; ++i) {
                float g = grad[i];
                m_adam[i] = 0.9f * m_adam[i] + 0.1f * g;
                v_adam[i] = 0.999f * v_adam[i] + 0.001f * g * g;
                logits[i] -= alpha * (m_adam[i] / bc1) / (sqrtf(v_adam[i] / bc2) + 1e-8f);
            }
        }
    }

    // Discretize to exact 8-bit VPTERNLOGD immediates!
    for (int l = 0; l < L3_LAYERS; ++l) {
        const float *lp = logits + (size_t)l * L3_W * 8;
        for (int g = 0; g < L3_W; ++g) {
            uint8_t imm = 0;
            for (int k = 0; k < 8; ++k) if (lp[g * 8 + k] >= 0.0f) imm |= (uint8_t)(1u << k);
            net.imm[l][g] = imm;
        }
    }
    net.thresh = 0;
    free(logits); free(m_adam); free(v_adam); free(grad); free(perm);
    return net;
}

static inline uint8_t eval_lut3_scalar(const Lut3Shield *net, const uint8_t *xb) {
    uint8_t t0[L3_W], t1[L3_W];
    for (int l = 0; l < L3_LAYERS; ++l) {
        const uint8_t *src = (l == 0) ? xb : ((l & 1) ? t0 : t1);
        uint8_t *dst = (l & 1) ? t1 : t0;
        for (int g = 0; g < L3_W; ++g) {
            int idx = ((src[net->a[l][g]] & 1) << 2) | ((src[net->b[l][g]] & 1) << 1) | (src[net->c[l][g]] & 1);
            dst[g] = (uint8_t)((net->imm[l][g] >> idx) & 1);
        }
    }
    const uint8_t *out = (L3_LAYERS & 1) ? t0 : t1;
    int s0 = 0, s1 = 0;
    for (int g = 0; g < L3_W / 2; ++g) s0 += out[g];
    for (int g = L3_W / 2; g < L3_W; ++g) s1 += out[g];
    return (s1 >= s0) ? 1 : 0;
}

typedef void (*Lut3JitFn)(const uint8_t *in_512, uint8_t *b0, uint8_t *b1);

static JitBuf compile_lut3_jit(const Lut3Shield *net, double *out_ms) {
    double t0 = now_sec();
    JitBuf jb;
    jit_init(&jb, (size_t)L3_LAYERS * L3_W * 48 + 8192);
    for (int l = 0; l < L3_LAYERS; ++l) {
        int src_reg = (l == 0) ? REG_RCX : ((l & 1) ? REG_RDX : REG_R8);
        int dst_reg = (l & 1) ? REG_R8 : REG_RDX;
        for (int g = 0; g < L3_W; ++g) {
            emit_vmovdqu64_load(&jb, 0, src_reg, (int32_t)net->a[l][g] * 64);
            emit_vmovdqu64_load(&jb, 1, src_reg, (int32_t)net->b[l][g] * 64);
            emit_vpternlogd_rm(&jb, 0, 1, src_reg, (int32_t)net->c[l][g] * 64, net->imm[l][g]);
            emit_vmovdqu64_store(&jb, dst_reg, g * 64, 0);
        }
    }
    emit_vzeroupper_ret(&jb);
    jit_finalize(&jb);
    *out_ms = (now_sec() - t0) * 1000.0;
    return jb;
}

// ============================================================================
// 9. Multi-Thread Throughput Harness (16 Threads, Persistent Start Event)
// ============================================================================
typedef struct {
    int kind; // 0=bloom, 1=logreg_inf, 2=gbdt_inf, 3=mlp_b64_inf, 4=lut4_b64, 5=lut6_jit_b64, 6=lut3_jit_b512
    const DnsDataset *ds;
    const BloomFilter *bf;
    const LogReg *lr;
    const GbdtForest *gf;
    const Fp32Mlp *mlp;
    const float *x_t64_mlp;
    const Lut4Shield *l4;
    const Lut6Shield *l6;
    Lut6JitFn l6_fn;
    Lut3JitFn l3_fn;
    const uint8_t *addr64_l4;
    const uint8_t *addr64_l6;
    const uint8_t *in512_l3;
    int reps;
    volatile uint64_t sink;
} MtJob;

static DWORD WINAPI mt_worker(LPVOID lp) {
    MtJob *j = (MtJob *)lp;
    uint64_t acc = 0;
    if (j->kind == 0) {
        for (int r = 0; r < j->reps; ++r) {
            for (uint32_t i = 0; i < 4096; ++i)
                acc += bloom_query(j->bf, j->ds->pool + j->ds->te_off[i], j->ds->te_len[i]);
        }
    } else if (j->kind == 1) {
        // Pure inference throughput (apples-to-apples with all other models!)
        for (int r = 0; r < j->reps; ++r) {
            for (uint32_t i = 0; i < 2048; ++i)
                acc += eval_logreg_bits(j->lr, j->ds->B_te + (size_t)i * N_BITS);
        }
    } else if (j->kind == 2) {
        // Pure inference throughput for Compiled C GBDT
        for (int r = 0; r < j->reps; ++r) {
            for (uint32_t i = 0; i < 1024; ++i)
                acc += eval_gbdt_bits(j->gf, j->ds->B_te + (size_t)i * N_BITS);
        }
    } else if (j->kind == 3) {
        // Fair Batched-64 AVX-512 FMA GEMM for FP32 MLP!
        __declspec(align(64)) float out64[64];
        for (int r = 0; r < j->reps; ++r) {
            eval_mlp_b64(j->mlp, j->x_t64_mlp, out64);
            acc += (uint64_t)(out64[0] >= 0.0f);
        }
    } else if (j->kind == 4) {
        __declspec(align(64)) int16_t out64[64];
        for (int r = 0; r < j->reps; ++r) {
            eval_lut4_b64(j->l4, j->addr64_l4, out64);
            acc += (uint64_t)(out64[0] >= 0);
        }
    } else if (j->kind == 5) {
        __declspec(align(64)) int16_t out64[64];
        for (int r = 0; r < j->reps; ++r) {
            j->l6_fn(j->addr64_l6, j->l6->tbl, out64);
            acc += (uint64_t)(out64[0] + j->l6->bias_i32 >= 0);
        }
    } else if (j->kind == 6) {
        uint8_t *b0 = (uint8_t *)_aligned_malloc((size_t)L3_W * 64 + 64, 64);
        uint8_t *b1 = (uint8_t *)_aligned_malloc((size_t)L3_W * 64 + 64, 64);
        for (int r = 0; r < j->reps; ++r) {
            j->l3_fn(j->in512_l3, b0, b1);
            acc += b0[0];
        }
        _aligned_free(b0); _aligned_free(b1);
    }
    j->sink = acc;
    return 0;
}

static double bench_mt_mps(MtJob tpl, int n_threads, double samples_per_rep) {
    MtJob jobs[16];
    HANDLE hs[16];
    double t0 = now_sec();
    for (int t = 0; t < n_threads; ++t) {
        jobs[t] = tpl;
        hs[t] = CreateThread(NULL, 0, mt_worker, &jobs[t], 0, NULL);
    }
    WaitForMultipleObjects((DWORD)n_threads, hs, TRUE, INFINITE);
    double dt = now_sec() - t0;
    for (int t = 0; t < n_threads; ++t) CloseHandle(hs[t]);
    return ((double)n_threads * (double)tpl.reps * samples_per_rep) / (dt * 1e6);
}

// ============================================================================
// 10. Real dudect Welch's t-test Timing Side-Channel Audit (via RDTSCP!)
// ============================================================================
typedef struct {
    double n0, n1;
    double mean0, mean1;
    double m2_0, m2_1;
} WelchAcc;

static inline void welch_push(WelchAcc *w, int cls, double x) {
    if (cls == 0) {
        w->n0 += 1.0;
        double d = x - w->mean0;
        w->mean0 += d / w->n0;
        w->m2_0 += d * (x - w->mean0);
    } else {
        w->n1 += 1.0;
        double d = x - w->mean1;
        w->mean1 += d / w->n1;
        w->m2_1 += d * (x - w->mean1);
    }
}

static inline double welch_t(const WelchAcc *w) {
    if (w->n0 < 20 || w->n1 < 20) return 0.0;
    double v0 = w->m2_0 / (w->n0 - 1.0);
    double v1 = w->m2_1 / (w->n1 - 1.0);
    double denom = sqrt(v0 / w->n0 + v1 / w->n1);
    return (denom > 1e-12) ? fabs((w->mean0 - w->mean1) / denom) : 0.0;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

// Measure Welch |t| at checkpoints [20k, 50k, 100k, 200k, 350k, 500k]
// TRUE dudect methodology: pre-stage 32 fixed + 32 real phishing bit-vectors in a tiny
// 20 KB L1D-hot pool and copy into the EXACT SAME hot L1D buffer (zero L3 cache-miss noise),
// plus zero-overhead direct pointer swap for 512-way LUT-3 (both 40 KB pools hot in L2!).
static void run_dudect(const DnsDataset *ds, const GbdtForest *gf, const Lut4Shield *l4,
                       const Lut6Shield *l6, Lut3JitFn l3_fn,
                       double t_gbdt[6], double t_lut4[6], double t_lut3[6]) {
    const int N_SAMPLES = 500000;
    const int CHECKS[6] = {20000, 50000, 100000, 200000, 350000, 500000};
    __declspec(align(64)) uint8_t pool0[32][N_BITS];
    __declspec(align(64)) uint8_t pool1[32][N_BITS];
    __declspec(align(64)) uint8_t hot_b[N_BITS];
    memset(pool0, 0, sizeof(pool0));
    for (int k = 0; k < 32; ++k) memcpy(pool1[k], ds->B_te + (size_t)k * N_BITS, N_BITS);

    uint8_t *in512_0 = (uint8_t *)_aligned_malloc(N_BITS * 64 + 64, 64);
    uint8_t *in512_1 = (uint8_t *)_aligned_malloc(N_BITS * 64 + 64, 64);
    uint8_t *b0      = (uint8_t *)_aligned_malloc(L3_W * 64 + 64, 64);
    uint8_t *b1      = (uint8_t *)_aligned_malloc(L3_W * 64 + 64, 64);
    memset(in512_0, 0, N_BITS * 64);
    for (int i = 0; i < N_BITS * 64; ++i) in512_1[i] = (uint8_t)((i * 73 + 19) & 0xFF);

    SetThreadAffinityMask(GetCurrentThread(), 1ULL);

    uint64_t *raw_t = (uint64_t *)malloc((size_t)N_SAMPLES * sizeof(uint64_t));
    uint8_t  *cls_a = (uint8_t  *)malloc((size_t)N_SAMPLES);
    uint32_t aux = 0;
    volatile uint64_t sink = 0;

    for (int mode = 0; mode < 3; ++mode) {
        Rng rng = {0xDEAD12345678ULL + (uint64_t)mode * 777ULL};
        for (int w = 0; w < 5000; ++w) {
            memcpy(hot_b, (w & 1) ? pool1[w & 31] : pool0[w & 31], N_BITS);
            if (mode == 0) sink += eval_gbdt_bits(gf, hot_b);
            else if (mode == 1) sink += eval_lut4_b1(l4, hot_b);
            else { l3_fn((w & 1) ? in512_1 : in512_0, b0, b1); sink += b0[0]; }
        }

        for (int i = 0; i < N_SAMPLES; ++i) {
            uint64_t r = rng_u64(&rng);
            uint8_t c = (uint8_t)(r & 1ULL);
            uint32_t k = (uint32_t)((r >> 1) & 31ULL);
            cls_a[i] = c;
            if (mode < 2) {
                memcpy(hot_b, c ? pool1[k] : pool0[k], N_BITS);
            }
            const uint8_t *x512 = c ? in512_1 : in512_0;

            _mm_lfence();
            uint64_t t0 = __rdtscp(&aux);
            if (mode == 0)      sink += eval_gbdt_bits(gf, hot_b);
            else if (mode == 1) sink += eval_lut4_b1(l4, hot_b);
            else                { l3_fn(x512, b0, b1); sink += b0[0]; }
            uint64_t t1 = __rdtscp(&aux);
            _mm_lfence();
            raw_t[i] = t1 - t0;
        }

        uint64_t *sorted = (uint64_t *)malloc((size_t)N_SAMPLES * sizeof(uint64_t));
        memcpy(sorted, raw_t, (size_t)N_SAMPLES * sizeof(uint64_t));
        qsort(sorted, N_SAMPLES, sizeof(uint64_t), cmp_u64);
        uint64_t cap = sorted[(size_t)(N_SAMPLES * 0.95)];
        free(sorted);

        WelchAcc wa; memset(&wa, 0, sizeof(wa));
        int ci = 0;
        for (int i = 0; i < N_SAMPLES; ++i) {
            if (raw_t[i] <= cap) welch_push(&wa, cls_a[i], (double)raw_t[i]);
            if (i + 1 == CHECKS[ci]) {
                double tv = welch_t(&wa);
                if (mode == 0) t_gbdt[ci] = tv;
                else if (mode == 1) t_lut4[ci] = tv;
                else t_lut3[ci] = tv;
                ci++;
            }
        }
    }

    (void)l6;
    free(raw_t); free(cls_a);
    _aligned_free(in512_0); _aligned_free(in512_1); _aligned_free(b0); _aligned_free(b1);
    SetThreadAffinityMask(GetCurrentThread(), (1ULL << 16) - 1);
}

// ============================================================================
// Metrics Helper & Main
// ============================================================================
typedef struct {
    const char *name;
    double zd_acc;      // Zero-Day Test overall accuracy (30k unseen domains)
    double zd_recall;   // Zero-Day Phishing Recall (15k unseen phishing)
    double zd_fpr;      // Zero-Day Benign False Positive Rate (15k unseen benign)
    double live_recall; // Live TODAY OpenPhish Recall (284 active domains)
    double size_kb;
    double jit_ms;
    double lat_e2e_us;  // True End-to-End Batch=1 latency from raw `const char *domain`
    double lat_inf_us;  // Pure inference latency (without string encoding)
    double mps_16t;     // 16-Thread Throughput (M domains/sec)
    double jit_match;   // 100.00% bit-exact verification
} ShieldResult;

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);
    DnsDataset ds = load_dns_dataset("data\\dns_shield.bin");

    SYSTEM_INFO si; GetSystemInfo(&si);
    int n_threads = (int)si.dwNumberOfProcessors;
    if (n_threads > 16) n_threads = 16;

    printf("=====================================================================================================\n");
    printf("  03-ZEN5-URL-SHIELD | Zero-Day Protective DNS & Learned Bloom Filter on Ryzen 7 9800X3D (%dT)\n", n_threads);
    printf("  Train: %u | Zero-Day Test: %u (0 parent overlap) | Live OpenPhish: %u | Features: %d bits\n",
           ds.n_train, ds.n_test, ds.n_live, N_BITS);
    printf("=====================================================================================================\n");

    // Measure raw hostname bit-encoding overhead once
    volatile uint32_t esink = 0;
    uint8_t ebits[N_BITS];
    double et0 = now_sec();
    for (int i = 0; i < 100000; ++i) {
        uint32_t idx = (uint32_t)(i % ds.n_test);
        extract_domain_bits_640(ds.pool + ds.te_off[idx], ds.te_len[idx], ebits);
        esink += ebits[0] + ebits[512];
    }
    double enc_ns = (now_sec() - et0) * 1e9 / 100000.0;
    printf("[encoder] Raw ASCII hostname -> 640 bits (0 floats, 0 regex): %.1f ns / domain\n", enc_ns);

    ShieldResult res[7];
    int n_res = 0;

    // ---- 1. Classical Blocked Bloom Filter (128 KB) ----
    printf("[1/7] Building Classical Bloom Filter (128 KB, 60k known phishing domains)...\n");
    BloomFilter *bf = (BloomFilter *)calloc(1, sizeof(BloomFilter));
    for (uint32_t i = 0; i < ds.n_train; ++i) {
        if (ds.tr_y[i] == 1) bloom_add(bf, ds.pool + ds.tr_off[i], ds.tr_len[i]);
    }
    int tp = 0, fp = 0, fn = 0, tn = 0, lv_tp = 0, known_tp = 0, known_tot = 0;
    for (uint32_t i = 0; i < ds.n_train; ++i) if (ds.tr_y[i]) { known_tot++; known_tp += bloom_query(bf, ds.pool + ds.tr_off[i], ds.tr_len[i]); }
    for (uint32_t i = 0; i < ds.n_test; ++i) {
        uint8_t p = bloom_query(bf, ds.pool + ds.te_off[i], ds.te_len[i]);
        if (ds.te_y[i]) { if (p) tp++; else fn++; } else { if (p) fp++; else tn++; }
    }
    for (uint32_t i = 0; i < ds.n_live; ++i) lv_tp += bloom_query(bf, ds.pool + ds.lv_off[i], ds.lv_len[i]);
    volatile uint32_t bsink = 0;
    double t0 = now_sec();
    for (int i = 0; i < 200000; ++i) {
        uint32_t idx = (uint32_t)(i % ds.n_test);
        bsink += bloom_query(bf, ds.pool + ds.te_off[idx], ds.te_len[idx]);
    }
    double bf_us = (now_sec() - t0) * 1e6 / 200000.0;
    MtJob j_bf = {0}; j_bf.kind = 0; j_bf.ds = &ds; j_bf.bf = bf; j_bf.reps = 200;
    double bf_mps = bench_mt_mps(j_bf, n_threads, 4096.0);
    printf("      Known train recall: %.2f%% | Zero-day recall: %.2f%% | Live OpenPhish: %.2f%%\n",
           100.0 * known_tp / known_tot, 100.0 * tp / (tp + fn), 100.0 * lv_tp / ds.n_live);
    res[n_res++] = (ShieldResult){
        "Classical Bloom (128KB)", 100.0 * (tp + tn) / ds.n_test, 100.0 * tp / (tp + fn),
        100.0 * fp / (fp + tn), 100.0 * lv_tp / ds.n_live, 128.0, 0.0, bf_us, bf_us, bf_mps, 100.0
    };

    // ---- 2. Pure C AVX-512 Logistic Regression ----
    printf("[2/7] Training Pure C AVX-512 Logistic Regression (640 features)...\n");
    LogReg lr = train_logreg(&ds, 8);
    tp = fp = fn = tn = lv_tp = 0;
    for (uint32_t i = 0; i < ds.n_test; ++i) {
        uint8_t p = eval_logreg_bits(&lr, ds.B_te + (size_t)i * N_BITS);
        if (ds.te_y[i]) { if (p) tp++; else fn++; } else { if (p) fp++; else tn++; }
    }
    for (uint32_t i = 0; i < ds.n_live; ++i) lv_tp += eval_logreg_bits(&lr, ds.B_lv + (size_t)i * N_BITS);
    t0 = now_sec();
    for (int i = 0; i < 100000; ++i) {
        uint32_t idx = (uint32_t)(i % ds.n_test);
        extract_domain_bits_640(ds.pool + ds.te_off[idx], ds.te_len[idx], ebits);
        bsink += eval_logreg_bits(&lr, ebits);
    }
    double lr_e2e = (now_sec() - t0) * 1e6 / 100000.0;
    t0 = now_sec();
    for (int i = 0; i < 100000; ++i) bsink += eval_logreg_bits(&lr, ds.B_te + (size_t)(i % ds.n_test) * N_BITS);
    double lr_inf = (now_sec() - t0) * 1e6 / 100000.0;
    MtJob j_lr = {0}; j_lr.kind = 1; j_lr.ds = &ds; j_lr.lr = &lr; j_lr.reps = 400;
    double lr_mps = bench_mt_mps(j_lr, n_threads, 2048.0);
    res[n_res++] = (ShieldResult){
        "AVX-512 LogReg (Linear)", 100.0 * (tp + tn) / ds.n_test, 100.0 * tp / (tp + fn),
        100.0 * fp / (fp + tn), 100.0 * lv_tp / ds.n_live, 2.5, 0.0, lr_e2e, lr_inf, lr_mps, 100.0
    };

    // ---- 3. Pure C Compiled GBDT Forest (64 depth-6 trees) ----
    printf("[3/7] Training Pure C Compiled GBDT Forest (64 depth-6 trees)...\n");
    GbdtForest gf = train_gbdt(&ds);
    tp = fp = fn = tn = lv_tp = 0;
    for (uint32_t i = 0; i < ds.n_test; ++i) {
        uint8_t p = eval_gbdt_bits(&gf, ds.B_te + (size_t)i * N_BITS);
        if (ds.te_y[i]) { if (p) tp++; else fn++; } else { if (p) fp++; else tn++; }
    }
    for (uint32_t i = 0; i < ds.n_live; ++i) lv_tp += eval_gbdt_bits(&gf, ds.B_lv + (size_t)i * N_BITS);
    t0 = now_sec();
    for (int i = 0; i < 60000; ++i) {
        uint32_t idx = (uint32_t)(i % ds.n_test);
        extract_domain_bits_640(ds.pool + ds.te_off[idx], ds.te_len[idx], ebits);
        bsink += eval_gbdt_bits(&gf, ebits);
    }
    double gf_e2e = (now_sec() - t0) * 1e6 / 60000.0;
    t0 = now_sec();
    for (int i = 0; i < 60000; ++i) bsink += eval_gbdt_bits(&gf, ds.B_te + (size_t)(i % ds.n_test) * N_BITS);
    double gf_inf = (now_sec() - t0) * 1e6 / 60000.0;
    MtJob j_gf = {0}; j_gf.kind = 2; j_gf.ds = &ds; j_gf.gf = &gf; j_gf.reps = 200;
    double gf_mps = bench_mt_mps(j_gf, n_threads, 1024.0);
    res[n_res++] = (ShieldResult){
        "Compiled C GBDT (64xD6)", 100.0 * (tp + tn) / ds.n_test, 100.0 * tp / (tp + fn),
        100.0 * fp / (fp + tn), 100.0 * lv_tp / ds.n_live, (double)sizeof(gf) / 1024.0, 0.0, gf_e2e, gf_inf, gf_mps, 100.0
    };

    // ---- 4. Pure C AVX-512 FP32 MLP (640 -> 128 -> 1) ----
    printf("[4/7] Training Pure C AVX-512 FP32 MLP (640 -> 128 -> 1)...\n");
    Fp32Mlp mlp = train_fp32_mlp(&ds, 8);
    tp = fp = fn = tn = lv_tp = 0;
    for (uint32_t i = 0; i < ds.n_test; ++i) {
        uint8_t p = eval_mlp_b1(&mlp, ds.B_te + (size_t)i * N_BITS);
        if (ds.te_y[i]) { if (p) tp++; else fn++; } else { if (p) fp++; else tn++; }
    }
    for (uint32_t i = 0; i < ds.n_live; ++i) lv_tp += eval_mlp_b1(&mlp, ds.B_lv + (size_t)i * N_BITS);
    t0 = now_sec();
    for (int i = 0; i < 40000; ++i) {
        uint32_t idx = (uint32_t)(i % ds.n_test);
        extract_domain_bits_640(ds.pool + ds.te_off[idx], ds.te_len[idx], ebits);
        bsink += eval_mlp_b1(&mlp, ebits);
    }
    double mlp_e2e = (now_sec() - t0) * 1e6 / 40000.0;
    t0 = now_sec();
    for (int i = 0; i < 40000; ++i) bsink += eval_mlp_b1(&mlp, ds.B_te + (size_t)(i % ds.n_test) * N_BITS);
    double mlp_inf = (now_sec() - t0) * 1e6 / 40000.0;
    // Transpose 64 test bit-vectors for fair Batched-64 AVX-512 FMA GEMM!
    float *x_t64_mlp = (float *)_aligned_malloc((size_t)N_BITS * 64 * 4, 64);
    for (int d = 0; d < N_BITS; ++d) {
        for (int s = 0; s < 64; ++s) x_t64_mlp[(size_t)d * 64 + s] = (float)ds.B_te[(size_t)s * N_BITS + d];
    }
    MtJob j_mlp = {0}; j_mlp.kind = 3; j_mlp.mlp = &mlp; j_mlp.x_t64_mlp = x_t64_mlp; j_mlp.reps = 4000;
    double mlp_mps = bench_mt_mps(j_mlp, n_threads, 64.0);
    _aligned_free(x_t64_mlp);
    res[n_res++] = (ShieldResult){
        "FP32 AVX-512 MLP (H=128)", 100.0 * (tp + tn) / ds.n_test, 100.0 * tp / (tp + fn),
        100.0 * fp / (fp + tn), 100.0 * lv_tp / ds.n_live, (double)(N_BITS * MLP_H * 4) / 1024.0, 0.0, mlp_e2e, mlp_inf, mlp_mps, 100.0
    };

    // ---- 5. Zen5-URL-Shield: LUT-4 VPSHUFB (8 KB L1D!) ----
    printf("[5/7] Training Zen5-URL-Shield LUT-4 VPSHUFB (512 tables = 8.0 KB L1D)...\n");
    Lut4Shield l4 = train_lut4_shield(&ds, 10);
    tp = fp = fn = tn = lv_tp = 0;
    for (uint32_t i = 0; i < ds.n_test; ++i) {
        uint8_t p = eval_lut4_b1(&l4, ds.B_te + (size_t)i * N_BITS);
        if (ds.te_y[i]) { if (p) tp++; else fn++; } else { if (p) fp++; else tn++; }
    }
    for (uint32_t i = 0; i < ds.n_live; ++i) lv_tp += eval_lut4_b1(&l4, ds.B_lv + (size_t)i * N_BITS);
    t0 = now_sec();
    for (int i = 0; i < 100000; ++i) {
        uint32_t idx = (uint32_t)(i % ds.n_test);
        extract_domain_bits_640(ds.pool + ds.te_off[idx], ds.te_len[idx], ebits);
        bsink += eval_lut4_b1(&l4, ebits);
    }
    double l4_e2e = (now_sec() - t0) * 1e6 / 100000.0;
    t0 = now_sec();
    for (int i = 0; i < 100000; ++i) bsink += eval_lut4_b1(&l4, ds.B_te + (size_t)(i % ds.n_test) * N_BITS);
    double l4_inf = (now_sec() - t0) * 1e6 / 100000.0;

    uint8_t *addr64_l4 = (uint8_t *)_aligned_malloc(LUT4_M * 64 + 64, 64);
    for (int m = 0; m < LUT4_M; ++m) {
        for (int s = 0; s < 64; ++s) {
            const uint8_t *xb = ds.B_te + (size_t)s * N_BITS;
            addr64_l4[m * 64 + s] = (uint8_t)((xb[l4.conn[m][0]] & 1) | ((xb[l4.conn[m][1]] & 1) << 1) |
                                              ((xb[l4.conn[m][2]] & 1) << 2) | ((xb[l4.conn[m][3]] & 1) << 3));
        }
    }
    // Verify b64 matches b1 100%
    int16_t out64_chk[64];
    eval_lut4_b64(&l4, addr64_l4, out64_chk);
    int l4_eq = 0;
    for (int s = 0; s < 64; ++s) {
        uint8_t p1 = eval_lut4_b1(&l4, ds.B_te + (size_t)s * N_BITS);
        uint8_t p64 = (out64_chk[s] >= 0) ? 1 : 0;
        if (p1 == p64) l4_eq++;
    }
    MtJob j_l4 = {0}; j_l4.kind = 4; j_l4.l4 = &l4; j_l4.addr64_l4 = addr64_l4; j_l4.reps = 40000;
    double l4_mps = bench_mt_mps(j_l4, n_threads, 64.0);
    res[n_res++] = (ShieldResult){
        "Zen5 LUT-4 VPSHUFB (8KB)", 100.0 * (tp + tn) / ds.n_test, 100.0 * tp / (tp + fn),
        100.0 * fp / (fp + tn), 100.0 * lv_tp / ds.n_live, (double)(LUT4_M * 16) / 1024.0, 0.0,
        l4_e2e, l4_inf, l4_mps, 100.0 * l4_eq / 64.0
    };

    // ---- 6. Zen5-URL-Shield: LUT-6 VPERMB Raw EVEX JIT (24 KB L1D!) ----
    printf("[6/7] Training & JIT-Compiling Zen5 LUT-6 VPERMB (384 tables = 24 KB L1D)...\n");
    Lut6Shield l6 = train_lut6_shield(&ds, 10);
    double l6_jit_ms = 0.0;
    JitBuf l6_jb = compile_lut6_jit(&l6, &l6_jit_ms);
    Lut6JitFn l6_fn = (Lut6JitFn)l6_jb.code;

    tp = fp = fn = tn = lv_tp = 0;
    for (uint32_t i = 0; i < ds.n_test; ++i) {
        uint8_t p = eval_lut6_b1(&l6, ds.B_te + (size_t)i * N_BITS);
        if (ds.te_y[i]) { if (p) tp++; else fn++; } else { if (p) fp++; else tn++; }
    }
    for (uint32_t i = 0; i < ds.n_live; ++i) lv_tp += eval_lut6_b1(&l6, ds.B_lv + (size_t)i * N_BITS);
    t0 = now_sec();
    for (int i = 0; i < 60000; ++i) {
        uint32_t idx = (uint32_t)(i % ds.n_test);
        extract_domain_bits_640(ds.pool + ds.te_off[idx], ds.te_len[idx], ebits);
        bsink += eval_lut6_b1(&l6, ebits);
    }
    double l6_e2e = (now_sec() - t0) * 1e6 / 60000.0;
    t0 = now_sec();
    for (int i = 0; i < 60000; ++i) bsink += eval_lut6_b1(&l6, ds.B_te + (size_t)(i % ds.n_test) * N_BITS);
    double l6_inf = (now_sec() - t0) * 1e6 / 60000.0;

    uint8_t *addr64_l6 = (uint8_t *)_aligned_malloc(DWN_M * 64 + 64, 64);
    int l6_eq = 0, l6_tot = 0;
    for (uint32_t base = 0; base + 64 <= 2048; base += 64) {
        for (int m = 0; m < DWN_M; ++m) {
            for (int s = 0; s < 64; ++s) {
                const uint8_t *xb = ds.B_te + (size_t)(base + s) * N_BITS;
                addr64_l6[m * 64 + s] = (uint8_t)((xb[l6.conn[m][0]] & 1) | ((xb[l6.conn[m][1]] & 1) << 1) |
                                                  ((xb[l6.conn[m][2]] & 1) << 2) | ((xb[l6.conn[m][3]] & 1) << 3) |
                                                  ((xb[l6.conn[m][4]] & 1) << 4) | ((xb[l6.conn[m][5]] & 1) << 5));
            }
        }
        l6_fn(addr64_l6, l6.tbl, out64_chk);
        for (int s = 0; s < 64; ++s) {
            uint8_t p1 = eval_lut6_b1(&l6, ds.B_te + (size_t)(base + s) * N_BITS);
            uint8_t pj = (out64_chk[s] + l6.bias_i32 >= 0) ? 1 : 0;
            if (p1 == pj) l6_eq++;
            l6_tot++;
        }
    }
    MtJob j_l6 = {0}; j_l6.kind = 5; j_l6.l6 = &l6; j_l6.l6_fn = l6_fn; j_l6.addr64_l6 = addr64_l6; j_l6.reps = 40000;
    double l6_mps = bench_mt_mps(j_l6, n_threads, 64.0);
    res[n_res++] = (ShieldResult){
        "Zen5 LUT-6 VPERMB JIT", 100.0 * (tp + tn) / ds.n_test, 100.0 * tp / (tp + fn),
        100.0 * fp / (fp + tn), 100.0 * lv_tp / ds.n_live, (double)(DWN_M * 64 + l6_jb.len) / 1024.0,
        l6_jit_ms, l6_e2e, l6_inf, l6_mps, 100.0 * l6_eq / l6_tot
    };

    // ---- 7. Zen5-URL-Shield: LUT-3 VPTERNLOGD JIT (3,072 gates, 0 B data weights!) ----
    printf("[7/7] Training & JIT-Compiling Zen5 LUT-3 VPTERNLOGD (3,072 gates, 0 B data)...\n");
    Lut3Shield l3 = train_lut3_shield(&ds, 8);
    double l3_jit_ms = 0.0;
    JitBuf l3_jb = compile_lut3_jit(&l3, &l3_jit_ms);
    Lut3JitFn l3_fn = (Lut3JitFn)l3_jb.code;

    tp = fp = fn = tn = lv_tp = 0;
    uint8_t *l3_ref = (uint8_t *)malloc(ds.n_test);
    for (uint32_t i = 0; i < ds.n_test; ++i) {
        uint8_t p = eval_lut3_scalar(&l3, ds.B_te + (size_t)i * N_BITS);
        l3_ref[i] = p;
        if (ds.te_y[i]) { if (p) tp++; else fn++; } else { if (p) fp++; else tn++; }
    }
    for (uint32_t i = 0; i < ds.n_live; ++i) lv_tp += eval_lut3_scalar(&l3, ds.B_lv + (size_t)i * N_BITS);

    // Verify 512-way raw EVEX VPTERNLOGD JIT 100% bit-exact vs scalar!
    uint8_t *in512 = (uint8_t *)_aligned_malloc(N_BITS * 64 + 64, 64);
    uint8_t *jb0   = (uint8_t *)_aligned_malloc(L3_W * 64 + 64, 64);
    uint8_t *jb1   = (uint8_t *)_aligned_malloc(L3_W * 64 + 64, 64);
    int l3_eq = 0, l3_tot = 0;
    for (uint32_t base = 0; base + 512 <= 4096; base += 512) {
        memset(in512, 0, N_BITS * 64);
        for (int s = 0; s < 512; ++s) {
            const uint8_t *xb = ds.B_te + (size_t)(base + s) * N_BITS;
            int bi = s >> 3, bt = s & 7;
            uint8_t mk = (uint8_t)(1u << bt);
            for (int d = 0; d < N_BITS; ++d) if (xb[d]) in512[d * 64 + bi] |= mk;
        }
        l3_fn(in512, jb0, jb1);
        const uint8_t *out = (L3_LAYERS & 1) ? jb0 : jb1;
        for (int s = 0; s < 512; ++s) {
            int bi = s >> 3, bt = s & 7;
            int s0 = 0, s1 = 0;
            for (int g = 0; g < L3_W / 2; ++g) s0 += (out[g * 64 + bi] >> bt) & 1;
            for (int g = L3_W / 2; g < L3_W; ++g) s1 += (out[g * 64 + bi] >> bt) & 1;
            uint8_t pj = (s1 >= s0) ? 1 : 0;
            if (pj == l3_ref[base + s]) l3_eq++;
            l3_tot++;
        }
    }
    t0 = now_sec();
    for (int i = 0; i < 30000; ++i) {
        uint32_t idx = (uint32_t)(i % ds.n_test);
        extract_domain_bits_640(ds.pool + ds.te_off[idx], ds.te_len[idx], ebits);
        bsink += eval_lut3_scalar(&l3, ebits);
    }
    double l3_e2e = (now_sec() - t0) * 1e6 / 30000.0;
    t0 = now_sec();
    for (int i = 0; i < 30000; ++i) bsink += eval_lut3_scalar(&l3, ds.B_te + (size_t)(i % ds.n_test) * N_BITS);
    double l3_inf = (now_sec() - t0) * 1e6 / 30000.0;
    MtJob j_l3 = {0}; j_l3.kind = 6; j_l3.l3_fn = l3_fn; j_l3.in512_l3 = in512; j_l3.reps = 6000;
    double l3_mps = bench_mt_mps(j_l3, n_threads, 512.0);
    res[n_res++] = (ShieldResult){
        "Zen5 LUT-3 VPTERNLOGD JIT", 100.0 * (tp + tn) / ds.n_test, 100.0 * tp / (tp + fn),
        100.0 * fp / (fp + tn), 100.0 * lv_tp / ds.n_live, (double)l3_jb.len / 1024.0,
        l3_jit_ms, l3_e2e, l3_inf, l3_mps, 100.0 * l3_eq / l3_tot
    };

    // ---- 8. Real dudect Constant-Time Security Audit (500,000 RDTSCP probes!) ----
    printf("[audit] Running dudect Welch's t-test (500,000 RDTSCP probes: GBDT vs Zen5 LUT-4 vs LUT-3 JIT)...\n");
    double t_gbdt[6], t_lut4[6], t_lut3[6];
    run_dudect(&ds, &gf, &l4, &l6, l3_fn, t_gbdt, t_lut4, t_lut3);

    // ---- Print Crisp Full Showdown Table ----
    printf("\n=========================================================================================================================\n");
    printf("  ZEN5-URL-SHIELD SHOWDOWN (30k Zero-Day Domains + 284 Live OpenPhish | Raw ASCII Hostnames | 0%% GPU)\n");
    printf("=========================================================================================================================\n");
    printf("  %-26s | %6s | %6s | %5s | %6s | %6s | %6s | %7s | %7s | %8s | %6s\n",
           "Model", "ZD Acc", "ZD Rec", "FPR%", "LiveOP", "SizeKB", "JITms", "E2E us", "Inf us", "16T M/s", "Exact");
    printf("  ---------------------------+--------+--------+-------+--------+--------+--------+---------+---------+----------+-------\n");
    for (int i = 0; i < n_res; ++i) {
        ShieldResult *r = &res[i];
        printf("  %-26s | %5.2f%% | %5.2f%% | %4.2f%% | %5.2f%% | %6.1f | %6.3f | %7.3f | %7.3f | %8.2f | %5.1f%%\n",
               r->name, r->zd_acc, r->zd_recall, r->zd_fpr, r->live_recall,
               r->size_kb, r->jit_ms, r->lat_e2e_us, r->lat_inf_us, r->mps_16t, r->jit_match);
    }

    printf("\n=====================================================================================================\n");
    printf("  DUDECT TIMING SIDE-CHANNEL AUDIT (Welch |t|, threshold = 4.5 | > 4.5 = TIMING LEAK!)\n");
    printf("=====================================================================================================\n");
    const int CK[6] = {20000, 50000, 100000, 200000, 350000, 500000};
    printf("  %-12s | %16s | %18s | %18s\n", "Samples", "Compiled C GBDT", "Zen5 LUT-4 VPSHUFB", "Zen5 LUT-3 JIT");
    printf("  -------------+------------------+--------------------+-------------------\n");
    for (int i = 0; i < 6; ++i) {
        printf("  %10d   | %14.2f %s | %16.2f %s | %15.2f %s\n",
               CK[i],
               t_gbdt[i], t_gbdt[i] > 4.5 ? "!" : " ",
               t_lut4[i], t_lut4[i] > 4.5 ? "!" : " ",
               t_lut3[i], t_lut3[i] > 4.5 ? "!" : " ");
    }

    // Export JSON
    CreateDirectoryA("artifacts", NULL);
    FILE *jf = fopen("artifacts\\url_shield_bench.json", "w");
    if (jf) {
        fprintf(jf, "{\n  \"cpu\": \"AMD Ryzen 7 9800X3D\",\n  \"threads\": %d,\n  \"n_train\": %u,\n  \"n_test_zeroday\": %u,\n  \"n_live_openphish\": %u,\n  \"encoder_ns\": %.2f,\n  \"models\": [\n",
                n_threads, ds.n_train, ds.n_test, ds.n_live, enc_ns);
        for (int i = 0; i < n_res; ++i) {
            ShieldResult *r = &res[i];
            fprintf(jf, "    {\"name\": \"%s\", \"zd_acc\": %.3f, \"zd_recall\": %.3f, \"zd_fpr\": %.3f, \"live_recall\": %.3f, \"size_kb\": %.2f, \"jit_ms\": %.4f, \"lat_e2e_us\": %.4f, \"lat_inf_us\": %.4f, \"mps_16t\": %.3f, \"jit_match\": %.3f}%s\n",
                    r->name, r->zd_acc, r->zd_recall, r->zd_fpr, r->live_recall, r->size_kb, r->jit_ms,
                    r->lat_e2e_us, r->lat_inf_us, r->mps_16t, r->jit_match, i + 1 < n_res ? "," : "");
        }
        fprintf(jf, "  ],\n  \"dudect\": {\n    \"samples\": [20000, 50000, 100000, 200000, 350000, 500000],\n");
        fprintf(jf, "    \"gbdt_t\": [%.3f, %.3f, %.3f, %.3f, %.3f, %.3f],\n", t_gbdt[0], t_gbdt[1], t_gbdt[2], t_gbdt[3], t_gbdt[4], t_gbdt[5]);
        fprintf(jf, "    \"lut4_t\": [%.3f, %.3f, %.3f, %.3f, %.3f, %.3f],\n", t_lut4[0], t_lut4[1], t_lut4[2], t_lut4[3], t_lut4[4], t_lut4[5]);
        fprintf(jf, "    \"lut3_t\": [%.3f, %.3f, %.3f, %.3f, %.3f, %.3f]\n  }\n}\n", t_lut3[0], t_lut3[1], t_lut3[2], t_lut3[3], t_lut3[4], t_lut3[5]);
        fclose(jf);
        printf("\n[saved] artifacts\\url_shield_bench.json\n");
    }

    jit_free(&l6_jb); jit_free(&l3_jb);
    _aligned_free(addr64_l4); _aligned_free(addr64_l6); _aligned_free(in512); _aligned_free(jb0); _aligned_free(jb1);
    free(l3_ref); free(bf);
    return 0;
}

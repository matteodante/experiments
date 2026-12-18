// ============================================================================
// Zen5-FPGA Benchmark 1: Native Silicon Primitives & Real 3D V-Cache Cliff
//
// Directly measures on AMD Ryzen 7 9800X3D (Zen 5, 96 MB 3D V-Cache):
//   1. Bit-exact self-test of our raw x86-64 EVEX JIT emitter
//   2. Peak throughput of all 5 Zen 5 boolean/LUT instructions (1T & 16T):
//        - VPTERNLOGD     (512-bit LUT-3: 512 3-input gates/instr)
//        - VPSHUFB        (512-bit LUT-4x8: 512 4-input LUTs/instr)
//        - VPERMB         (512-bit LUT-6x8: 512 6-input FPGA LUTs/instr)
//        - VPERMI2B       (512-bit LUT-7x8: 512 7-input LUTs/instr)
//        - VGF2P8AFFINEQB (512-bit 8x8 GF(2) matmul: 4,096 binary synapses/instr)
//   3. Sweep A (Data/Table Streaming): VPERMB LUT-6 table footprint 16 KB -> 256 MB
//      Reveals L1D (32KB) -> L2 (1MB) -> 3D V-Cache (96MB) -> DDR5 RAM cliffs!
//   4. Sweep B (RAW JIT CODE Streaming): Dynamically JIT-compiled straight-line
//      VPTERNLOGD machine code from 4 KB -> 160 MB (1T & 8C), proving how Zen 5
//      3D V-Cache actually behaves on instruction-embedded networks!
// ============================================================================

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>
#include <windows.h>
#include "jit_x86.h"

static double now_sec(void) {
    static LARGE_INTEGER freq = {0};
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)freq.QuadPart;
}

// ============================================================================
// 1. Self-Test Raw EVEX JIT Emitter Against Clang Intrinsics (100% Bit-Exact)
// ============================================================================
typedef void (*JitTestFn)(const uint8_t *in_buf, uint8_t *out_buf);

static int selftest_jit(void) {
    JitBuf jb;
    jit_init(&jb, 4096);

    // Windows x64: RCX = in_buf (4 x 64B: a, b, c, mat), RDX = out_buf (4 x 64B)
    // Use only volatile ZMM regs: zmm0..zmm5, zmm16..zmm23
    emit_vmovdqu64_load(&jb, 0, REG_RCX, 0);    // zmm0 = a
    emit_vmovdqu64_load(&jb, 1, REG_RCX, 64);   // zmm1 = b
    emit_vmovdqu64_load(&jb, 2, REG_RCX, 128);  // zmm2 = c
    emit_vmovdqu64_load(&jb, 3, REG_RCX, 192);  // zmm3 = mat

    // Test 1: zmm16 = a; VPTERNLOGD zmm16, zmm1, zmm2, 0xCA (mux)
    emit_vmovdqu64_load(&jb, 16, REG_RCX, 0);
    emit_vpternlogd_rr(&jb, 16, 1, 2, 0xCA);
    emit_vmovdqu64_store(&jb, REG_RDX, 0, 16);

    // Test 2: VGF2P8AFFINEQB zmm17, zmm0, zmm3, 0x5A
    emit_vgf2p8affineqb_rr(&jb, 17, 0, 3, 0x5A);
    emit_vmovdqu64_store(&jb, REG_RDX, 64, 17);

    // Test 3: VPERMB zmm18, zmm2 (idx), zmm0 (tbl)
    emit_vpermb_rr(&jb, 18, 2, 0);
    emit_vmovdqu64_store(&jb, REG_RDX, 128, 18);

    // Test 4: zmm19 = c (idx); VPERMI2B zmm19, zmm0 (tbl1), zmm1 (tbl2)
    emit_vmovdqu64_load(&jb, 19, REG_RCX, 128);
    emit_vpermi2b_rr(&jb, 19, 0, 1);
    emit_vmovdqu64_store(&jb, REG_RDX, 192, 19);

    emit_vzeroupper_ret(&jb);
    jit_finalize(&jb);

    __declspec(align(64)) uint8_t in[256], out_jit[256], out_ref[256];
    for (int i = 0; i < 256; ++i) in[i] = (uint8_t)((i * 73 + 19) & 0xFF);
    // Keep indices valid for VPERMB/VPERMI2B
    for (int i = 128; i < 192; ++i) in[i] &= 0x7F;

    JitTestFn fn = (JitTestFn)jb.code;
    fn(in, out_jit);

    __m512i a   = _mm512_load_si512(in + 0);
    __m512i b   = _mm512_load_si512(in + 64);
    __m512i c   = _mm512_load_si512(in + 128);
    __m512i mat = _mm512_load_si512(in + 192);

    _mm512_store_si512(out_ref + 0,   _mm512_ternarylogic_epi32(a, b, c, 0xCA));
    _mm512_store_si512(out_ref + 64,  _mm512_gf2p8affine_epi64_epi8(a, mat, 0x5A));
    _mm512_store_si512(out_ref + 128, _mm512_permutexvar_epi8(c, a));
    _mm512_store_si512(out_ref + 192, _mm512_permutex2var_epi8(a, c, b));

    int ok = (memcmp(out_jit, out_ref, 256) == 0);
    printf("[JIT self-test] %s (emitted %zu raw EVEX bytes)\n", ok ? "PASS 100% BIT-EXACT" : "FAIL!", jb.len);
    if (!ok) {
        for (int k = 0; k < 4; ++k) {
            printf("  block %d: %s\n", k, memcmp(out_jit + k*64, out_ref + k*64, 64) == 0 ? "OK" : "MISMATCH");
        }
    }
    jit_free(&jb);
    return ok;
}

// ============================================================================
// 2. Peak Throughput of All 5 Silicon Primitives (1T and Multi-Thread)
// ============================================================================
typedef struct {
    int op_kind;
    uint64_t iters;
    uint64_t sink;
} PeakArg;

static DWORD WINAPI peak_worker(LPVOID lp) {
    PeakArg *arg = (PeakArg *)lp;
    __m512i r0 = _mm512_set1_epi8(0x11), r1 = _mm512_set1_epi8(0x22);
    __m512i r2 = _mm512_set1_epi8(0x33), r3 = _mm512_set1_epi8(0x44);
    __m512i r4 = _mm512_set1_epi8(0x55), r5 = _mm512_set1_epi8(0x66);
    __m512i r6 = _mm512_set1_epi8(0x77), r7 = _mm512_set1_epi8(0x0F);
    __m512i tA = _mm512_set1_epi64(0x0102040810204080ULL);
    __m512i tB = _mm512_set1_epi64(0x8040201008040201ULL);

    uint64_t n = arg->iters;
    if (arg->op_kind == 0) { // VPTERNLOGD (LUT-3)
        for (uint64_t i = 0; i < n; ++i) {
            r0 = _mm512_ternarylogic_epi32(r0, tA, tB, 0x96);
            r1 = _mm512_ternarylogic_epi32(r1, tA, tB, 0xCA);
            r2 = _mm512_ternarylogic_epi32(r2, tA, tB, 0xE8);
            r3 = _mm512_ternarylogic_epi32(r3, tA, tB, 0x69);
            r4 = _mm512_ternarylogic_epi32(r4, tA, tB, 0x96);
            r5 = _mm512_ternarylogic_epi32(r5, tA, tB, 0xCA);
            r6 = _mm512_ternarylogic_epi32(r6, tA, tB, 0xE8);
            r7 = _mm512_ternarylogic_epi32(r7, tA, tB, 0x69);
        }
    } else if (arg->op_kind == 1) { // VPSHUFB (LUT-4x8)
        for (uint64_t i = 0; i < n; ++i) {
            r0 = _mm512_shuffle_epi8(tA, r0);
            r1 = _mm512_shuffle_epi8(tA, r1);
            r2 = _mm512_shuffle_epi8(tA, r2);
            r3 = _mm512_shuffle_epi8(tA, r3);
            r4 = _mm512_shuffle_epi8(tB, r4);
            r5 = _mm512_shuffle_epi8(tB, r5);
            r6 = _mm512_shuffle_epi8(tB, r6);
            r7 = _mm512_shuffle_epi8(tB, r7);
        }
    } else if (arg->op_kind == 2) { // VPERMB (LUT-6x8 = 512 LUT-6/instr!)
        for (uint64_t i = 0; i < n; ++i) {
            r0 = _mm512_permutexvar_epi8(r0, tA);
            r1 = _mm512_permutexvar_epi8(r1, tA);
            r2 = _mm512_permutexvar_epi8(r2, tA);
            r3 = _mm512_permutexvar_epi8(r3, tA);
            r4 = _mm512_permutexvar_epi8(r4, tB);
            r5 = _mm512_permutexvar_epi8(r5, tB);
            r6 = _mm512_permutexvar_epi8(r6, tB);
            r7 = _mm512_permutexvar_epi8(r7, tB);
        }
    } else if (arg->op_kind == 3) { // VPERMI2B (LUT-7x8 = 512 LUT-7/instr!)
        for (uint64_t i = 0; i < n; ++i) {
            r0 = _mm512_permutex2var_epi8(tA, r0, tB);
            r1 = _mm512_permutex2var_epi8(tA, r1, tB);
            r2 = _mm512_permutex2var_epi8(tA, r2, tB);
            r3 = _mm512_permutex2var_epi8(tA, r3, tB);
            r4 = _mm512_permutex2var_epi8(tA, r4, tB);
            r5 = _mm512_permutex2var_epi8(tA, r5, tB);
            r6 = _mm512_permutex2var_epi8(tA, r6, tB);
            r7 = _mm512_permutex2var_epi8(tA, r7, tB);
        }
    } else { // VGF2P8AFFINEQB (64 x 8x8 GF(2) binary matmul = 4096 binary synapses/instr!)
        for (uint64_t i = 0; i < n; ++i) {
            r0 = _mm512_gf2p8affine_epi64_epi8(r0, tA, 0x55);
            r1 = _mm512_gf2p8affine_epi64_epi8(r1, tA, 0xAA);
            r2 = _mm512_gf2p8affine_epi64_epi8(r2, tA, 0x33);
            r3 = _mm512_gf2p8affine_epi64_epi8(r3, tA, 0xCC);
            r4 = _mm512_gf2p8affine_epi64_epi8(r4, tB, 0x55);
            r5 = _mm512_gf2p8affine_epi64_epi8(r5, tB, 0xAA);
            r6 = _mm512_gf2p8affine_epi64_epi8(r6, tB, 0x33);
            r7 = _mm512_gf2p8affine_epi64_epi8(r7, tB, 0xCC);
        }
    }
    __m512i acc = _mm512_xor_si512(
        _mm512_xor_si512(_mm512_xor_si512(r0, r1), _mm512_xor_si512(r2, r3)),
        _mm512_xor_si512(_mm512_xor_si512(r4, r5), _mm512_xor_si512(r6, r7))
    );
    __declspec(align(64)) uint64_t tmp[8];
    _mm512_store_si512(tmp, acc);
    arg->sink = tmp[0] ^ tmp[7];
    return 0;
}

static double bench_peak_op(int op_kind, int n_threads, uint64_t iters) {
    HANDLE th[32];
    PeakArg args[32];
    for (int t = 0; t < n_threads; ++t) {
        args[t].op_kind = op_kind;
        args[t].iters = iters;
        args[t].sink = 0;
    }
    double t0 = now_sec();
    for (int t = 0; t < n_threads; ++t) {
        th[t] = CreateThread(NULL, 0, peak_worker, &args[t], 0, NULL);
    }
    WaitForMultipleObjects(n_threads, th, TRUE, INFINITE);
    double dt = now_sec() - t0;
    for (int t = 0; t < n_threads; ++t) CloseHandle(th[t]);
    double total_instr = (double)n_threads * (double)iters * 8.0;
    return total_instr / dt / 1e9; // Billion 512-bit instructions / sec
}

// ============================================================================
// 3. Sweep A: VPERMB LUT-6 Table Streaming (16 KB -> 256 MB) -> Reveals 3D V-Cache Cliff!
// ============================================================================
typedef struct {
    const uint8_t *tables;
    size_t num_luts;
    size_t start_lut;
    uint64_t passes;
    uint64_t sink;
} TableSweepArg;

static DWORD WINAPI table_sweep_worker(LPVOID lp) {
    TableSweepArg *arg = (TableSweepArg *)lp;
    const uint8_t *tbl = arg->tables;
    size_t n = arg->num_luts & ~3ULL;
    size_t start = arg->start_lut & ~3ULL;
    __m512i i0 = _mm512_set1_epi8(0x13), i1 = _mm512_set1_epi8(0x27);
    __m512i i2 = _mm512_set1_epi8(0x31), i3 = _mm512_set1_epi8(0x0B);

    for (uint64_t p = 0; p < arg->passes; ++p) {
        for (size_t k = start; k < n; k += 4) {
            __m512i t0 = _mm512_load_si512(tbl + (k + 0) * 64);
            __m512i t1 = _mm512_load_si512(tbl + (k + 1) * 64);
            __m512i t2 = _mm512_load_si512(tbl + (k + 2) * 64);
            __m512i t3 = _mm512_load_si512(tbl + (k + 3) * 64);
            i0 = _mm512_permutexvar_epi8(i0, t0);
            i1 = _mm512_permutexvar_epi8(i1, t1);
            i2 = _mm512_permutexvar_epi8(i2, t2);
            i3 = _mm512_permutexvar_epi8(i3, t3);
        }
        for (size_t k = 0; k < start; k += 4) {
            __m512i t0 = _mm512_load_si512(tbl + (k + 0) * 64);
            __m512i t1 = _mm512_load_si512(tbl + (k + 1) * 64);
            __m512i t2 = _mm512_load_si512(tbl + (k + 2) * 64);
            __m512i t3 = _mm512_load_si512(tbl + (k + 3) * 64);
            i0 = _mm512_permutexvar_epi8(i0, t0);
            i1 = _mm512_permutexvar_epi8(i1, t1);
            i2 = _mm512_permutexvar_epi8(i2, t2);
            i3 = _mm512_permutexvar_epi8(i3, t3);
        }
    }
    __m512i acc = _mm512_xor_si512(_mm512_xor_si512(i0, i1), _mm512_xor_si512(i2, i3));
    __declspec(align(64)) uint64_t tmp[8];
    _mm512_store_si512(tmp, acc);
    arg->sink = tmp[0];
    return 0;
}

static void run_table_sweep(const uint8_t *buf, size_t size_kb, int n_threads,
                            double *out_gbps, double *out_tlut6_s) {
    size_t bytes = size_kb * 1024ULL;
    size_t num_luts = bytes / 64;
    uint64_t target_bytes = (size_kb < 4096) ? (512ULL * 1024 * 1024) : (1024ULL * 1024 * 1024);
    uint64_t passes = target_bytes / bytes;
    if (passes < 4) passes = 4;

    HANDLE th[32];
    TableSweepArg args[32];
    for (int t = 0; t < n_threads; ++t) {
        args[t].tables = buf;
        args[t].num_luts = num_luts;
        // Stagger start offsets evenly across the buffer so threads don't piggyback on each other's L3 fills!
        args[t].start_lut = ((size_t)t * (num_luts / (size_t)n_threads)) & ~3ULL;
        args[t].passes = passes;
        args[t].sink = 0;
    }
    // Warmup
    table_sweep_worker(&args[0]);

    double t0 = now_sec();
    for (int t = 0; t < n_threads; ++t) {
        th[t] = CreateThread(NULL, 0, table_sweep_worker, &args[t], 0, NULL);
    }
    WaitForMultipleObjects(n_threads, th, TRUE, INFINITE);
    double dt = now_sec() - t0;
    for (int t = 0; t < n_threads; ++t) CloseHandle(th[t]);

    double total_bytes = (double)n_threads * (double)passes * (double)(num_luts & ~3ULL) * 64.0;
    double total_vpermb = total_bytes / 64.0;
    *out_gbps = total_bytes / dt / 1e9;
    // Each VPERMB evaluates 64 samples x 8 LUT-6 = 512 LUT-6 evaluations!
    *out_tlut6_s = (total_vpermb * 512.0) / dt / 1e12;
}

// ============================================================================
// 4. Sweep B: RAW JIT CODE STREAMING (4 KB -> 144 MB of straight-line VPTERNLOGD!)
//    Directly tests the exact hypothesis from the original X pitch on 9800X3D!
// ============================================================================
typedef void (*JitCodeSweepFn)(uint8_t *state);

static void run_code_sweep_point(size_t code_kb, double *out_jit_ms,
                                 double *out_gips, double *out_code_gbps, double *out_tgates_s) {
    // Each VPTERNLOGD reg-reg is 7 bytes; emit N instructions totaling ~code_kb KB
    size_t target_bytes = code_kb * 1024ULL;
    size_t n_instr = target_bytes / 7;
    if (n_instr < 64) n_instr = 64;
    n_instr = (n_instr / 8) * 8;

    double t_jit0 = now_sec();
    JitBuf jb;
    jit_init(&jb, n_instr * 7 + 4096);

    // Load 8 independent ZMM chains (zmm0..zmm5, zmm16..zmm17) + 2 constant ZMMs (zmm18, zmm19)
    int regs[8] = {0, 1, 2, 3, 4, 5, 16, 17};
    for (int r = 0; r < 8; ++r) emit_vmovdqu64_load(&jb, regs[r], REG_RCX, r * 64);
    emit_vmovdqu64_load(&jb, 18, REG_RCX, 8 * 64);
    emit_vmovdqu64_load(&jb, 19, REG_RCX, 9 * 64);

    for (size_t i = 0; i < n_instr; ++i) {
        int dst = regs[i & 7];
        uint8_t imm = (uint8_t)((i * 37 + 0x96) & 0xFF);
        emit_vpternlogd_rr(&jb, dst, 18, 19, imm);
    }

    for (int r = 0; r < 8; ++r) emit_vmovdqu64_store(&jb, REG_RCX, r * 64, regs[r]);
    emit_vzeroupper_ret(&jb);
    jit_finalize(&jb);
    *out_jit_ms = (now_sec() - t_jit0) * 1000.0;

    __declspec(align(64)) uint8_t state[640];
    for (int i = 0; i < 640; ++i) state[i] = (uint8_t)(i * 13 + 7);
    JitCodeSweepFn fn = (JitCodeSweepFn)jb.code;

    // Warmup
    fn(state);

    uint64_t target_code_bytes = (code_kb < 2048) ? (128ULL * 1024 * 1024) : (512ULL * 1024 * 1024);
    uint64_t reps = target_code_bytes / jb.len;
    if (reps < 4) reps = 4;

    double t0 = now_sec();
    for (uint64_t r = 0; r < reps; ++r) fn(state);
    double dt = now_sec() - t0;

    double total_instr = (double)reps * (double)n_instr;
    double total_code_b = (double)reps * (double)jb.len;
    *out_gips = total_instr / dt / 1e9;
    *out_code_gbps = total_code_b / dt / 1e9;
    *out_tgates_s = (total_instr * 512.0) / dt / 1e12;

    jit_free(&jb);
}

int main(void) {
    printf("============================================================================\n");
    printf("  ZEN5-FPGA: AMD RYZEN 7 9800X3D SILICON MICROBENCHMARK & 3D V-CACHE SWEEP\n");
    printf("============================================================================\n");

    if (!selftest_jit()) return 1;

    SYSTEM_INFO si;
    GetSystemInfo(&si);
    int n_threads = (int)si.dwNumberOfProcessors;
    if (n_threads > 16) n_threads = 16;
    printf("[CPU] Logical threads: %d\n\n", n_threads);

    const char *op_names[5] = {
        "VPTERNLOGD (LUT-3, 512 gates/op)",
        "VPSHUFB    (LUT-4x8, 512 LUT-4/op)",
        "VPERMB     (LUT-6x8, 512 LUT-6/op)",
        "VPERMI2B   (LUT-7x8, 512 LUT-7/op)",
        "VGF2P8AFFINEQB (8x8 GF2, 4096 syn/op)"
    };
    double evals_per_op[5] = {512.0, 512.0, 512.0, 512.0, 4096.0};
    double peak_1t[5], peak_mt[5];

    printf("--- 1. PEAK REGISTER-RESIDENT INSTRUCTION THROUGHPUT ---\n");
    for (int op = 0; op < 5; ++op) {
        peak_1t[op] = bench_peak_op(op, 1, 25000000ULL);
        peak_mt[op] = bench_peak_op(op, n_threads, 25000000ULL);
        printf("  %-38s | 1T: %6.2f Gops/s (%6.2f T/s) | %dT: %6.2f Gops/s (%7.2f T/s)\n",
               op_names[op],
               peak_1t[op], peak_1t[op] * evals_per_op[op] / 1000.0,
               n_threads,
               peak_mt[op], peak_mt[op] * evals_per_op[op] / 1000.0);
    }

    // Sweep A: VPERMB LUT-6 Table Footprint (16 KB -> 256 MB)
    printf("\n--- 2. SWEEP A: VPERMB LUT-6 TABLE STREAMING (16 KB -> 256 MB, 3D V-CACHE CLIFF) ---\n");
    size_t table_sizes_kb[] = {16, 32, 64, 256, 1024, 4096, 16384, 32768, 65536, 90112, 131072, 262144};
    int n_ts = (int)(sizeof(table_sizes_kb) / sizeof(table_sizes_kb[0]));
    uint8_t *big_buf = (uint8_t *)VirtualAlloc(NULL, 262144ULL * 1024ULL, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    for (size_t i = 0; i < 262144ULL * 1024ULL; i += 4096) big_buf[i] = (uint8_t)((i >> 12) & 0x3F);

    double ts_gbps_1t[16], ts_tlut_1t[16], ts_gbps_mt[16], ts_tlut_mt[16];
    for (int i = 0; i < n_ts; ++i) {
        run_table_sweep(big_buf, table_sizes_kb[i], 1, &ts_gbps_1t[i], &ts_tlut_1t[i]);
        run_table_sweep(big_buf, table_sizes_kb[i], n_threads, &ts_gbps_mt[i], &ts_tlut_mt[i]);
        printf("  Table %7zu KB (%6.2f MB) | 1T: %6.1f GB/s (%5.2f T-LUT6/s) | %dT: %6.1f GB/s (%6.2f T-LUT6/s)\n",
               table_sizes_kb[i], table_sizes_kb[i] / 1024.0,
               ts_gbps_1t[i], ts_tlut_1t[i],
               n_threads, ts_gbps_mt[i], ts_tlut_mt[i]);
    }
    VirtualFree(big_buf, 0, MEM_RELEASE);

    // Sweep B: RAW JIT CODE STREAMING (4 KB -> 144 MB of straight-line VPTERNLOGD!)
    printf("\n--- 3. SWEEP B: RAW JIT CODE STREAMING (4 KB -> 144 MB VPTERNLOGD, 1 THREAD) ---\n");
    size_t code_sizes_kb[] = {4, 16, 32, 64, 256, 1024, 4096, 16384, 32768, 65536, 90112, 131072};
    int n_cs = (int)(sizeof(code_sizes_kb) / sizeof(code_sizes_kb[0]));
    double cs_jit_ms[16], cs_gips[16], cs_gbps[16], cs_tgates[16];
    for (int i = 0; i < n_cs; ++i) {
        run_code_sweep_point(code_sizes_kb[i], &cs_jit_ms[i], &cs_gips[i], &cs_gbps[i], &cs_tgates[i]);
        printf("  Code  %7zu KB (%6.2f MB) | JIT: %6.2f ms | %5.2f G-instr/s | %5.1f GB/s code | %5.2f T-gates/s\n",
               code_sizes_kb[i], code_sizes_kb[i] / 1024.0,
               cs_jit_ms[i], cs_gips[i], cs_gbps[i], cs_tgates[i]);
    }

    // Export clean JSON to artifacts/isa_vcache_bench.json
    CreateDirectoryA("artifacts", NULL);
    FILE *jf = fopen("artifacts\\isa_vcache_bench.json", "w");
    if (jf) {
        fprintf(jf, "{\n  \"cpu\": \"AMD Ryzen 7 9800X3D\",\n  \"threads\": %d,\n", n_threads);
        fprintf(jf, "  \"peak_ops\": [\n");
        const char *short_names[5] = {"VPTERNLOGD", "VPSHUFB", "VPERMB", "VPERMI2B", "VGF2P8AFFINEQB"};
        for (int op = 0; op < 5; ++op) {
            fprintf(jf, "    {\"op\": \"%s\", \"gops_1t\": %.3f, \"gops_mt\": %.3f, \"tevals_1t\": %.3f, \"tevals_mt\": %.3f}%s\n",
                    short_names[op], peak_1t[op], peak_mt[op],
                    peak_1t[op] * evals_per_op[op] / 1000.0,
                    peak_mt[op] * evals_per_op[op] / 1000.0,
                    op + 1 < 5 ? "," : "");
        }
        fprintf(jf, "  ],\n  \"table_sweep\": [\n");
        for (int i = 0; i < n_ts; ++i) {
            fprintf(jf, "    {\"kb\": %zu, \"gbps_1t\": %.2f, \"tlut6_1t\": %.3f, \"gbps_mt\": %.2f, \"tlut6_mt\": %.3f}%s\n",
                    table_sizes_kb[i], ts_gbps_1t[i], ts_tlut_1t[i], ts_gbps_mt[i], ts_tlut_mt[i],
                    i + 1 < n_ts ? "," : "");
        }
        fprintf(jf, "  ],\n  \"code_sweep\": [\n");
        for (int i = 0; i < n_cs; ++i) {
            fprintf(jf, "    {\"kb\": %zu, \"jit_ms\": %.2f, \"gips\": %.3f, \"code_gbps\": %.2f, \"tgates_s\": %.3f}%s\n",
                    code_sizes_kb[i], cs_jit_ms[i], cs_gips[i], cs_gbps[i], cs_tgates[i],
                    i + 1 < n_cs ? "," : "");
        }
        fprintf(jf, "  ]\n}\n");
        fclose(jf);
        printf("\n[saved] artifacts\\isa_vcache_bench.json\n");
    }
    return 0;
}

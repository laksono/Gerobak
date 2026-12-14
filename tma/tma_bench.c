/*
 * tma_bench.c -- microbenchmarks with a known dominant Top-down (TMA) bottleneck,
 *                for validating a TMA-based profiler.
 *
 * Build (x86-64, GCC/Clang):
 *     gcc -O2 -g -march=native -fno-omit-frame-pointer -pthread tma_bench.c -o tma_bench
 *   (-march=native is needed so FMA/AVX2/AVX-512 intrinsics are enabled.
 *    Add -mno-avx512f to force the 256-bit FMA path on AVX-512 machines.)
 *
 * Run one kernel at a time under the profiler, e.g.:
 *     ./tma_bench -d 10 div
 *     ./tma_bench -d 10 -t 8 membw
 *     ./tma_bench all
 *
 * Every kernel lives in its own NOINLINE function (bench_*), so profiles can be
 * attributed per function. Expected TMA outcome (level 2-4 node names vary by
 * TMA version / microarchitecture; these are hypotheses to validate):
 *
 *   bench_divider        Backend_Bound > Core_Bound > Divider
 *   bench_fma            Retiring > Light_Operations > FP_Arith  (high IPC / port use)
 *   bench_memops         Retiring > Light_Operations > Memory_Operations
 *   bench_l1_bandwidth   Retiring / Core_Bound(ports) or Memory_Bound > L1_Bound (load-port limited)
 *   bench_l2_bandwidth   Backend_Bound > Memory_Bound > L2_Bound
 *   bench_mem_bandwidth  Backend_Bound > Memory_Bound > DRAM_Bound > MEM_Bandwidth (use -t N)
 *   bench_mem_latency    Backend_Bound > Memory_Bound > DRAM_Bound > MEM_Latency
 */
#define _GNU_SOURCE
#include <errno.h>
#include <getopt.h>
#include <inttypes.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#define FPREG "x"
#elif defined(__aarch64__)
#include <arm_neon.h>
#define FPREG "w"
#else
#define FPREG "x"
#endif

#define NOINLINE  __attribute__((noinline))
#define ALWAYSINL static inline __attribute__((always_inline))
#define BARRIER() __asm__ volatile("" ::: "memory")

/* ------------------------------------------------------------------------- */
/* Utilities                                                                  */
/* ------------------------------------------------------------------------- */
static volatile double   g_sink_d;
static volatile uint64_t g_sink_u;
static volatile double   g_seed = 1.0;   /* runtime value: defeats constant folding */

static inline double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void pin_to_cpu(int cpu)
{
    if (cpu < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0)
        fprintf(stderr, "warning: cannot pin to cpu %d: %s\n", cpu, strerror(errno));
}

static size_t round_down(size_t v, size_t a)
{
    size_t r = v / a * a;
    return r ? r : a;
}

static const char *fmt_size(size_t b, char *out, size_t n)
{
    if (b >= (1u << 30))      snprintf(out, n, "%.1f GiB", b / (double)(1u << 30));
    else if (b >= (1u << 20)) snprintf(out, n, "%.1f MiB", b / (double)(1u << 20));
    else                      snprintf(out, n, "%.1f KiB", b / 1024.0);
    return out;
}

/* Page/hugepage friendly allocation. THP reduces TLB noise in the latency test. */
static void *alloc_buf(size_t bytes)
{
    size_t align = (bytes >= (2u << 20)) ? (2u << 20) : 4096;
    size_t sz = (bytes + align - 1) / align * align;
    void *p = aligned_alloc(align, sz);
    if (!p) { perror("aligned_alloc"); exit(1); }
#ifdef MADV_HUGEPAGE
    if (sz >= (2u << 20)) madvise(p, sz, MADV_HUGEPAGE);
#endif
    return p;
}

static uint64_t xorshift64(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

/* ------------------------------------------------------------------------- */
/* Cache topology discovery                                                   */
/*   1) sysconf(_SC_LEVEL*_CACHE_*)   (glibc; works on most x86, may be 0     */
/*                                      on ARM / some containers / musl)      */
/*   2) /sys/devices/system/cpu/cpuN/cache/indexM/{level,type,size}           */
/*   3) conservative defaults                                                 */
/*   (For fully portable discovery, hwloc is the robust choice.)              */
/* ------------------------------------------------------------------------- */
typedef struct {
    size_t l1d, l2, llc, line;
    int    llc_level;
    const char *src;
} cache_info_t;

static size_t parse_size(const char *s)
{
    char *end;
    unsigned long v = strtoul(s, &end, 10);
    switch (*end) {
    case 'K': case 'k': v <<= 10; break;
    case 'M': case 'm': v <<= 20; break;
    case 'G': case 'g': v <<= 30; break;
    default: break;
    }
    return (size_t)v;
}

static int read_line(const char *path, char *buf, size_t n)
{
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    if (!fgets(buf, (int)n, f)) { fclose(f); return -1; }
    fclose(f);
    buf[strcspn(buf, "\n")] = 0;
    return 0;
}

static void sysfs_caches(cache_info_t *ci, int cpu)
{
    for (int i = 0; i < 16; i++) {
        char p[160], lv[32], ty[32], sz[32];
        snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cache/index%d/level", cpu, i);
        if (read_line(p, lv, sizeof lv)) break;
        snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cache/index%d/type", cpu, i);
        if (read_line(p, ty, sizeof ty)) continue;
        snprintf(p, sizeof p, "/sys/devices/system/cpu/cpu%d/cache/index%d/size", cpu, i);
        if (read_line(p, sz, sizeof sz)) continue;
        if (!strcmp(ty, "Instruction")) continue;
        int level = atoi(lv);
        size_t size = parse_size(sz);
        if (level == 1 && !ci->l1d) { ci->l1d = size; ci->src = "sysfs"; }
        else if (level == 2 && !ci->l2) { ci->l2 = size; ci->src = "sysfs"; }
        else if (level >= 3 && level > ci->llc_level) { ci->llc = size; ci->llc_level = level; }
        if (level == 1) {
            snprintf(p, sizeof p,
                     "/sys/devices/system/cpu/cpu%d/cache/index%d/coherency_line_size", cpu, i);
            char ln[32];
            if (!ci->line && !read_line(p, ln, sizeof ln)) ci->line = (size_t)atol(ln);
        }
    }
}

static void detect_caches(cache_info_t *ci, int cpu)
{
    memset(ci, 0, sizeof *ci);
    ci->src = "defaults";
    long v;
#ifdef _SC_LEVEL1_DCACHE_SIZE
    if ((v = sysconf(_SC_LEVEL1_DCACHE_SIZE)) > 0) { ci->l1d = (size_t)v; ci->src = "sysconf"; }
    if ((v = sysconf(_SC_LEVEL2_CACHE_SIZE))  > 0) { ci->l2  = (size_t)v; ci->src = "sysconf"; }
    if ((v = sysconf(_SC_LEVEL3_CACHE_SIZE))  > 0) { ci->llc = (size_t)v; ci->llc_level = 3; }
    if ((v = sysconf(_SC_LEVEL4_CACHE_SIZE))  > 0) { ci->llc = (size_t)v; ci->llc_level = 4; }
    if ((v = sysconf(_SC_LEVEL1_DCACHE_LINESIZE)) > 0) ci->line = (size_t)v;
#endif
    if (!ci->l1d || !ci->l2 || !ci->llc || !ci->line)
        sysfs_caches(ci, cpu < 0 ? 0 : cpu);
    if (!ci->line) ci->line = 64;
    if (!ci->l1d) ci->l1d = 32u << 10;
    if (!ci->l2)  ci->l2  = 256u << 10;
    if (!ci->llc) { ci->llc = 8u << 20; ci->llc_level = 3; }
}

/* ------------------------------------------------------------------------- */
/* Configuration                                                              */
/* ------------------------------------------------------------------------- */
typedef struct {
    double seconds;       /* run time per kernel                    */
    int    threads;       /* threads for bench_mem_bandwidth        */
    int    cpu;           /* pin base cpu, -1 = don't pin           */
    size_t ws_override;   /* bytes, 0 = auto                        */
    cache_info_t ci;
} cfg_t;

static size_t ws_l1(const cfg_t *c)  /* half of L1D -> comfortably resident */
{
    return c->ws_override ? c->ws_override : round_down(c->ci.l1d / 2, 4096);
}
static size_t ws_l2(const cfg_t *c)  /* half of L2, must be well above L1D   */
{
    if (c->ws_override) return c->ws_override;
    size_t s = c->ci.l2 / 2;
    if (s < 4 * c->ci.l1d) s = 4 * c->ci.l1d;
    if (s > c->ci.l2 * 3 / 4) s = c->ci.l2 * 3 / 4;
    return round_down(s, 4096);
}
static size_t ws_mem(const cfg_t *c) /* >= 4x LLC, clamp [256 MiB, 1 GiB]     */
{
    if (c->ws_override) return c->ws_override;
    size_t s = 4 * c->ci.llc;
    if (s < (256u << 20)) s = 256u << 20;
    if (s > (1u << 30))   s = 1u << 30;
    return round_down(s, 2u << 20);
}

static void report(const char *name, size_t ws, double elapsed, const char *fmt, double v)
{
    char sz[32], m[64];
    snprintf(m, sizeof m, fmt, v);
    printf("%-20s ws=%-10s time=%6.2fs  %s\n", name,
           ws ? fmt_size(ws, sz, sizeof sz) : "-", elapsed, m);
    fflush(stdout);
}

/* ------------------------------------------------------------------------- */
/* 1) Divider: independent FP divide chains saturate the (unpipelined) divider */
/* ------------------------------------------------------------------------- */
#define OPAQUE(v) __asm__ volatile("" : "+" FPREG(v))

NOINLINE static void bench_divider(const cfg_t *c)
{
    double x0 = 1.1 * g_seed, x1 = 1.2 * g_seed, x2 = 1.3 * g_seed, x3 = 1.4 * g_seed;
    double x4 = 1.5 * g_seed, x5 = 1.6 * g_seed, x6 = 1.7 * g_seed, x7 = 1.8 * g_seed;
    uint64_t iters = 0;
    double t0 = now_sec(), t;
    do {
        for (int i = 0; i < (1 << 18); i++) {
            /* 1/(1/x) == x: values stay bounded, no denormals/inf */
            x0 = 1.0 / x0; x1 = 1.0 / x1; x2 = 1.0 / x2; x3 = 1.0 / x3;
            x4 = 1.0 / x4; x5 = 1.0 / x5; x6 = 1.0 / x6; x7 = 1.0 / x7;
            OPAQUE(x0); OPAQUE(x1); OPAQUE(x2); OPAQUE(x3);
            OPAQUE(x4); OPAQUE(x5); OPAQUE(x6); OPAQUE(x7);
        }
        iters += 1u << 18;
        t = now_sec();
    } while (t - t0 < c->seconds);
    g_sink_d = x0 + x1 + x2 + x3 + x4 + x5 + x6 + x7;
    report("bench_divider", 0, t - t0, "%.3f Gdiv/s", iters * 8.0 / (t - t0) * 1e-9);
}

/* ------------------------------------------------------------------------- */
/* 2) FMA: many independent accumulators -> throughput-bound, no memory use   */
/* ------------------------------------------------------------------------- */
#if defined(__AVX512F__)
typedef __m512d fvec;
#define FV_LANES 8
#define FV_SET1(x)      _mm512_set1_pd(x)
#define FV_FMA(a, b, c) _mm512_fmadd_pd(a, b, c)        /* a*b + c */
#define FV_STORE(p, v)  _mm512_storeu_pd(p, v)
#define FMA_ISA "AVX-512"
#elif defined(__AVX2__) && defined(__FMA__)
typedef __m256d fvec;
#define FV_LANES 4
#define FV_SET1(x)      _mm256_set1_pd(x)
#define FV_FMA(a, b, c) _mm256_fmadd_pd(a, b, c)
#define FV_STORE(p, v)  _mm256_storeu_pd(p, v)
#define FMA_ISA "AVX2+FMA"
#elif defined(__aarch64__)
typedef float64x2_t fvec;
#define FV_LANES 2
#define FV_SET1(x)      vdupq_n_f64(x)
#define FV_FMA(a, b, c) vfmaq_f64(c, a, b)              /* c + a*b */
#define FV_STORE(p, v)  vst1q_f64(p, v)
#define FMA_ISA "NEON"
#else
typedef double fvec;
#define FV_LANES 1
#define FV_SET1(x)      (x)
#define FV_FMA(a, b, c) __builtin_fma(a, b, c)
#define FV_STORE(p, v)  (*(p) = (v))
#define FMA_ISA "scalar (compile with -march=native for HW FMA)"
#endif

#define NACC 12   /* >= latency(4) x ports(2) = 8 to saturate; 12 for margin */

NOINLINE static void bench_fma(const cfg_t *c)
{
    fvec acc[NACC];
    for (int k = 0; k < NACC; k++) acc[k] = FV_SET1((0.5 + 0.03 * k) * g_seed);
    const fvec b = FV_SET1(0.9999999 * g_seed);   /* fixed point of acc = acc*b + c is 1.0 */
    const fvec cc = FV_SET1(1.0e-7 * g_seed);
    uint64_t iters = 0;
    double t0 = now_sec(), t;
    do {
        for (int i = 0; i < (1 << 18); i++) {
#pragma GCC unroll 12
            for (int k = 0; k < NACC; k++) acc[k] = FV_FMA(acc[k], b, cc);
        }
        iters += 1u << 18;
        t = now_sec();
    } while (t - t0 < c->seconds);
    double tmp[FV_LANES], s = 0;
    for (int k = 0; k < NACC; k++) { FV_STORE(tmp, acc[k]); for (int l = 0; l < FV_LANES; l++) s += tmp[l]; }
    g_sink_d = s;
    char name[64];
    snprintf(name, sizeof name, "bench_fma[%s]", FMA_ISA);
    report(name, 0, t - t0, "%.2f GFLOP/s", (double)iters * NACC * FV_LANES * 2.0 / (t - t0) * 1e-9);
}

/* ------------------------------------------------------------------------- */
/* 3) Memory operations: scalar load+store copy in an L1-resident buffer.     */
/*    volatile keeps them as plain MOVs (no vectorization / elision), so the  */
/*    uop mix is dominated by loads and stores that always hit L1.            */
/* ------------------------------------------------------------------------- */
NOINLINE static void bench_memops(const cfg_t *c)
{
    size_t bytes = ws_l1(c);
    uint64_t *buf = alloc_buf(bytes);
    for (size_t i = 0; i < bytes / 8; i++) buf[i] = i * 2654435761u;
    size_t m = round_down(bytes / 16, 8);                     /* elements per half */
    volatile uint64_t *s = buf, *d = buf + m;
    uint64_t reps = (16u << 20) / bytes; if (!reps) reps = 1;
    uint64_t passes = 0;
    double t0 = now_sec(), t;
    do {
        for (uint64_t r = 0; r < reps; r++) {
            for (size_t i = 0; i < m; i += 8) {
                d[i]   = s[i];   d[i+1] = s[i+1]; d[i+2] = s[i+2]; d[i+3] = s[i+3];
                d[i+4] = s[i+4]; d[i+5] = s[i+5]; d[i+6] = s[i+6]; d[i+7] = s[i+7];
            }
        }
        passes += reps;
        t = now_sec();
    } while (t - t0 < c->seconds);
    g_sink_u = buf[0] + buf[m];
    report("bench_memops", bytes, t - t0, "%.2f Gmemops/s (load+store)",
           (double)passes * m * 2.0 / (t - t0) * 1e-9);
    free(buf);
}

/* ------------------------------------------------------------------------- */
/* Read-bandwidth core (inlined into each of the three BW benchmarks so that  */
/* each one has its own hot function for profile attribution).                */
/* 8 independent 256-bit integer-add accumulators: loads dominate.            */
/* ------------------------------------------------------------------------- */
typedef uint64_t v4u __attribute__((vector_size(32)));

ALWAYSINL double read_bw_timed(const void *buf, size_t bytes, double seconds, double *elapsed)
{
    const v4u *p = (const v4u *)buf;
    const size_t nvec = bytes / sizeof(v4u);
    uint64_t reps = (16u << 20) / bytes; if (!reps) reps = 1;
    v4u a0 = {0}, a1 = {0}, a2 = {0}, a3 = {0}, a4 = {0}, a5 = {0}, a6 = {0}, a7 = {0};
    uint64_t passes = 0;
    double t0 = now_sec(), t;
    do {
        for (uint64_t r = 0; r < reps; r++) {
            for (size_t i = 0; i < nvec; i += 8) {
                a0 += p[i];   a1 += p[i+1]; a2 += p[i+2]; a3 += p[i+3];
                a4 += p[i+4]; a5 += p[i+5]; a6 += p[i+6]; a7 += p[i+7];
            }
            BARRIER();                          /* force re-load every pass */
        }
        passes += reps;
        t = now_sec();
    } while (t - t0 < seconds);
    v4u s = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    g_sink_u += s[0] + s[1] + s[2] + s[3];
    *elapsed = t - t0;
    return (double)passes * (double)bytes;
}

static void fill(void *buf, size_t bytes)
{
    uint64_t *p = buf;
    for (size_t i = 0; i < bytes / 8; i++) p[i] = i * 11400714819323198485ull;
}

/* 4a) L1 bandwidth */
NOINLINE static void bench_l1_bandwidth(const cfg_t *c)
{
    size_t bytes = round_down(ws_l1(c), 256);
    void *buf = alloc_buf(bytes);
    fill(buf, bytes);
    double e;
    read_bw_timed(buf, bytes, 0.05, &e);                       /* warm-up */
    double moved = read_bw_timed(buf, bytes, c->seconds, &e);
    report("bench_l1_bandwidth", bytes, e, "%.1f GB/s", moved / e * 1e-9);
    free(buf);
}

/* 4b) L2 bandwidth */
NOINLINE static void bench_l2_bandwidth(const cfg_t *c)
{
    size_t bytes = round_down(ws_l2(c), 256);
    void *buf = alloc_buf(bytes);
    fill(buf, bytes);
    double e;
    read_bw_timed(buf, bytes, 0.05, &e);
    double moved = read_bw_timed(buf, bytes, c->seconds, &e);
    report("bench_l2_bandwidth", bytes, e, "%.1f GB/s", moved / e * 1e-9);
    free(buf);
}

/* 4c) DRAM bandwidth (multi-threaded: one core usually cannot saturate DRAM) */
typedef struct {
    int id, cpu;
    size_t bytes;
    double seconds, moved, elapsed;
    pthread_barrier_t *bar;
} worker_t;

NOINLINE static void *mem_bw_thread(void *arg)
{
    worker_t *w = arg;
    pin_to_cpu(w->cpu);
    void *buf = alloc_buf(w->bytes);
    fill(buf, w->bytes);                    /* first-touch on the owning thread (NUMA-local) */
    double e;
    pthread_barrier_wait(w->bar);
    w->moved = read_bw_timed(buf, w->bytes, w->seconds, &e);
    w->elapsed = e;
    free(buf);
    return NULL;
}

NOINLINE static void bench_mem_bandwidth(const cfg_t *c)
{
    int nt = c->threads > 0 ? c->threads : 1;
    size_t per = round_down(ws_mem(c) / nt, 2u << 20);
    pthread_barrier_t bar;
    pthread_barrier_init(&bar, NULL, nt);
    pthread_t *th = calloc(nt, sizeof *th);
    worker_t  *w  = calloc(nt, sizeof *w);
    for (int i = 0; i < nt; i++) {
        w[i] = (worker_t){ .id = i, .cpu = c->cpu < 0 ? -1 : c->cpu + i, .bytes = per,
                           .seconds = c->seconds, .bar = &bar };
        pthread_create(&th[i], NULL, mem_bw_thread, &w[i]);
    }
    double moved = 0, emax = 0;
    for (int i = 0; i < nt; i++) {
        pthread_join(th[i], NULL);
        moved += w[i].moved;
        if (w[i].elapsed > emax) emax = w[i].elapsed;
    }
    char name[64];
    snprintf(name, sizeof name, "bench_mem_bandwidth[%dT]", nt);
    report(name, per * nt, emax, "%.1f GB/s", moved / emax * 1e-9);
    pthread_barrier_destroy(&bar);
    free(th); free(w);
}

/* ------------------------------------------------------------------------- */
/* 4d) Memory latency: pointer chase through a random single-cycle permutation */
/*     (Sattolo) of cache-line-sized nodes. Each load depends on the previous  */
/*     one and the pattern defeats HW prefetchers.                             */
/* ------------------------------------------------------------------------- */
#define CHASE1 p = *(void **)p;
#define CHASE8 CHASE1 CHASE1 CHASE1 CHASE1 CHASE1 CHASE1 CHASE1 CHASE1

NOINLINE static void bench_mem_latency(const cfg_t *c)
{
    const size_t node = 64;
    size_t bytes = ws_mem(c);
    size_t n = bytes / node;
    char *buf = alloc_buf(bytes);
    size_t *perm = malloc(n * sizeof *perm);
    if (!perm) { perror("malloc"); exit(1); }
    for (size_t i = 0; i < n; i++) perm[i] = i;
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    for (size_t i = n - 1; i > 0; i--) {                       /* Sattolo: one cycle */
        size_t j = xorshift64(&rng) % i;
        size_t t = perm[i]; perm[i] = perm[j]; perm[j] = t;
    }
    for (size_t i = 0; i < n; i++)
        *(void **)(buf + i * node) = buf + perm[i] * node;
    free(perm);

    void *p = buf;
    uint64_t hops = 0;
    for (int i = 0; i < 1 << 14; i++) { CHASE8 }               /* warm TLB / page tables */
    double t0 = now_sec(), t;
    do {
        for (int i = 0; i < (1 << 13); i++) { CHASE8 CHASE8 }  /* 16 hops per iteration */
        hops += (uint64_t)(1 << 13) * 16;
        t = now_sec();
    } while (t - t0 < c->seconds);
    __asm__ volatile("" :: "r"(p));
    g_sink_u = (uint64_t)(uintptr_t)p;
    report("bench_mem_latency", bytes, t - t0, "%.1f ns/load", (t - t0) / (double)hops * 1e9);
    free(buf);
}

/* ------------------------------------------------------------------------- */
/* Driver                                                                     */
/* ------------------------------------------------------------------------- */
typedef struct { const char *name; void (*fn)(const cfg_t *); const char *desc; } kernel_t;

static const kernel_t kernels[] = {
    { "div",    bench_divider,       "FP divider throughput" },
    { "fma",    bench_fma,           "FMA throughput" },
    { "memops", bench_memops,        "L1-resident scalar loads+stores" },
    { "l1bw",   bench_l1_bandwidth,  "L1 read bandwidth" },
    { "l2bw",   bench_l2_bandwidth,  "L2 read bandwidth" },
    { "membw",  bench_mem_bandwidth, "DRAM read bandwidth (-t N threads)" },
    { "memlat", bench_mem_latency,   "DRAM load-to-use latency (pointer chase)" },
};
#define NK (sizeof kernels / sizeof kernels[0])

static void usage(const char *a0)
{
    fprintf(stderr,
        "usage: %s [options] <kernel>...\n"
        "kernels:\n", a0);
    for (size_t i = 0; i < NK; i++)
        fprintf(stderr, "  %-8s %s\n", kernels[i].name, kernels[i].desc);
    fprintf(stderr,
        "  all      run everything sequentially\n"
        "options:\n"
        "  -d SEC     seconds per kernel (default 5)\n"
        "  -t N       threads for membw (default 1)\n"
        "  -c CPU     pin to CPU (membw: CPU..CPU+N-1); default: no pinning\n"
        "  -s KIB     override working-set size of the memory kernels\n"
        "  --l1 KIB --l2 KIB --llc KIB   override detected cache sizes\n");
}

int main(int argc, char **argv)
{
    cfg_t cfg = { .seconds = 5.0, .threads = 1, .cpu = -1 };
    size_t o_l1 = 0, o_l2 = 0, o_llc = 0;
    static const struct option lo[] = {
        { "l1", required_argument, 0, 1 }, { "l2", required_argument, 0, 2 },
        { "llc", required_argument, 0, 3 }, { 0, 0, 0, 0 } };
    int ch;
    while ((ch = getopt_long(argc, argv, "d:t:c:s:h", lo, NULL)) != -1) {
        switch (ch) {
        case 'd': cfg.seconds = atof(optarg); break;
        case 't': cfg.threads = atoi(optarg); break;
        case 'c': cfg.cpu = atoi(optarg); break;
        case 's': cfg.ws_override = (size_t)atol(optarg) << 10; break;
        case 1: o_l1  = (size_t)atol(optarg) << 10; break;
        case 2: o_l2  = (size_t)atol(optarg) << 10; break;
        case 3: o_llc = (size_t)atol(optarg) << 10; break;
        default: usage(argv[0]); return 1;
        }
    }
    if (optind >= argc) { usage(argv[0]); return 1; }

    pin_to_cpu(cfg.cpu);
    detect_caches(&cfg.ci, cfg.cpu);
    if (o_l1)  cfg.ci.l1d = o_l1;
    if (o_l2)  cfg.ci.l2  = o_l2;
    if (o_llc) cfg.ci.llc = o_llc;

    char a[32], b[32], d[32];
    printf("caches (%s): L1D=%s L2=%s L%d=%s line=%zu B\n", cfg.ci.src,
           fmt_size(cfg.ci.l1d, a, sizeof a), fmt_size(cfg.ci.l2, b, sizeof b),
           cfg.ci.llc_level, fmt_size(cfg.ci.llc, d, sizeof d), cfg.ci.line);

    for (int i = optind; i < argc; i++) {
        int ran = 0;
        for (size_t k = 0; k < NK; k++) {
            if (!strcmp(argv[i], "all") || !strcmp(argv[i], kernels[k].name)) {
                kernels[k].fn(&cfg);
                ran = 1;
            }
        }
        if (!ran) { fprintf(stderr, "unknown kernel '%s'\n", argv[i]); usage(argv[0]); return 1; }
    }
    return 0;
}

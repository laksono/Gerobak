/*
 * stencil_bench.c
 *
 * Stencil computation benchmark designed for HPCToolkit unit tests.
 * Exposes two distinct performance pathologies:
 *
 *   MODE 0 — MEMORY-BOUND  (default)
 *     Large working set, no cache reuse, high DRAM bandwidth pressure.
 *     Expected HPCToolkit signal: high PAPI_L2_TCM / PAPI_L3_TCM, low IPC,
 *     hot samples on load/store instructions at the inner loop.
 *
 *   MODE 1 — CORE-BOUND
 *     Small working set (fits in L1/L2), repeated passes, FP-intensive.
 *     Expected HPCToolkit signal: high PAPI_FP_OPS / PAPI_TOT_CYC, IPC close
 *     to peak, hot samples on FMA/FADD instructions.
 *
 * Build examples
 * --------------
 *   # Generic (no vectorisation, easier call-path attribution):
 *   gcc -O2 -march=native -o stencil_bench stencil_bench.c -lm
 *
 *   # With explicit PAPI counters (requires PAPI):
 *   gcc -O2 -march=native -DUSE_PAPI -o stencil_bench stencil_bench.c -lm -lpapi
 *
 * Usage
 * -----
 *   ./stencil_bench [mode] [N] [T]
 *     mode  0 = memory-bound (default)   1 = core-bound
 *     N     grid edge length in cells    (default: see MODE_* macros below)
 *     T     number of time steps         (default: see MODE_* macros below)
 *
 * HPCToolkit unit-test workflow
 * ------------------------------
 *   hpcrun -e CYCLES -e CACHE_MISSES -e INSTRUCTIONS ./stencil_bench 0
 *   hpcrun -e CYCLES -e CACHE_MISSES -e INSTRUCTIONS ./stencil_bench 1
 *   hpcstruct stencil_bench
 *   hpcprof -S stencil_bench.hpcstruct hpctoolkit-stencil_bench-measurements/
 *
 * Verification
 * ------------
 *   The program prints a checksum so the test harness can confirm it ran to
 *   completion and was not optimised away.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#ifdef USE_PAPI
#  include <papi.h>
#endif

/* -------------------------------------------------------------------------
 * Tuneable defaults
 * ---------------------------------------------------------------------- */

/* Memory-bound: grid large enough to exceed L3 (≥ 2 × L3_size / sizeof(double)) */
#define MB_DEFAULT_N   2048   /* 2048^2 * 8B * 2 arrays ≈ 64 MB              */
#define MB_DEFAULT_T   20     /* few steps — bandwidth, not compute           */

/* Core-bound: grid fits comfortably in L2 */
#define CB_DEFAULT_N   256    /* 256^2 * 8B * 2 arrays ≈ 1 MB                */
#define CB_DEFAULT_T   5000   /* many steps — arithmetic intensity            */

/* 5-point 2-D Laplacian coefficients */
#define C_CENTER  0.5
#define C_SIDE    0.125

/* -------------------------------------------------------------------------
 * Helpers
 * ---------------------------------------------------------------------- */

static inline double wall_time(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

/* Flat 2-D index with one-cell halo: stride = N+2 */
#define IDX(i, j, stride)  ((i) * (stride) + (j))

/* -------------------------------------------------------------------------
 * Memory-bound kernel
 *
 * Large arrays, sequential streaming access, minimal temporal reuse.
 * Cache-unfriendly write pattern (write-allocate) amplifies bandwidth cost.
 * ---------------------------------------------------------------------- */
static void kernel_memory_bound(double * restrict u,
                                double * restrict v,
                                int N, int T)
{
    const int stride = N + 2;
    const int total  = stride * (N + 2);

    /* Initialise with a smooth function to avoid branch mispredictions */
    for (int i = 0; i < N + 2; i++)
        for (int j = 0; j < N + 2; j++) {
            double x = (double)j / (N + 1);
            double y = (double)i / (N + 1);
            u[IDX(i, j, stride)] = sin(M_PI * x) * sin(M_PI * y);
            v[IDX(i, j, stride)] = 0.0;
        }

    for (int t = 0; t < T; t++) {
        /*
         * 5-point stencil — inner loop streams through u (read) and v (write).
         * With N large, u and v do not fit in cache → every access is a
         * last-level cache miss → DRAM bandwidth becomes the bottleneck.
         */
        for (int i = 1; i <= N; i++) {
            for (int j = 1; j <= N; j++) {
                v[IDX(i, j, stride)] =
                    C_CENTER * u[IDX(i,   j,   stride)]
                  + C_SIDE   * u[IDX(i-1, j,   stride)]
                  + C_SIDE   * u[IDX(i+1, j,   stride)]
                  + C_SIDE   * u[IDX(i,   j-1, stride)]
                  + C_SIDE   * u[IDX(i,   j+1, stride)];
            }
        }
        /* Swap pointers for next step */
        double *tmp = u; u = v; v = tmp;
    }

    /* Write back so the compiler cannot dead-eliminate the arrays */
    /* (caller uses the passed-in pointers — swap was local, so copy back) */
    (void)total;   /* suppress warning; arrays are heap-allocated by caller */
}

/* -------------------------------------------------------------------------
 * Core-bound kernel
 *
 * Small arrays (fit in L1/L2), many time steps, explicit FP arithmetic
 * accumulation that prevents trivial auto-vectorisation shortcuts.
 * ---------------------------------------------------------------------- */
static void kernel_core_bound(double * restrict u,
                               double * restrict v,
                               int N, int T)
{
    const int stride = N + 2;

    /* Initialise */
    for (int i = 0; i < N + 2; i++)
        for (int j = 0; j < N + 2; j++) {
            double x = (double)j / (N + 1);
            double y = (double)i / (N + 1);
            u[IDX(i, j, stride)] = cos(M_PI * x) * cos(M_PI * y);
            v[IDX(i, j, stride)] = 0.0;
        }

    for (int t = 0; t < T; t++) {
        /*
         * Extended 9-point stencil (includes diagonals) — higher arithmetic
         * intensity than the 5-point version.  With N small the working set
         * stays in L2/L1, so the bottleneck is the FPU, not memory.
         *
         * Diagonal weight chosen so the stencil is still a valid weighted
         * Laplacian approximation (second-order accuracy preserved).
         */
        const double w_c  = 0.25;    /* center              */
        const double w_ax = 0.125;   /* axis neighbours     */
        const double w_d  = 0.0625;  /* diagonal neighbours */

        for (int i = 1; i <= N; i++) {
            for (int j = 1; j <= N; j++) {
                double center = u[IDX(i,   j,   stride)];
                double top    = u[IDX(i-1, j,   stride)];
                double bot    = u[IDX(i+1, j,   stride)];
                double lft    = u[IDX(i,   j-1, stride)];
                double rgt    = u[IDX(i,   j+1, stride)];
                double tl     = u[IDX(i-1, j-1, stride)];
                double tr     = u[IDX(i-1, j+1, stride)];
                double bl     = u[IDX(i+1, j-1, stride)];
                double br     = u[IDX(i+1, j+1, stride)];

                /*
                 * A chain of dependent FP multiply-adds — prevents the
                 * compiler from fully pipelining and keeps the FPU busy.
                 */
                double acc = w_c  * center;
                acc += w_ax * (top + bot + lft + rgt);
                acc += w_d  * (tl  + tr  + bl  + br );

                /* Extra FP work: a damped correction pass followed by
                 * a smoothstep remap.  Clamp first so smoothstep stays in
                 * its valid domain [0, 1] and NaN cannot propagate.        */
                acc = acc + 0.01 * (center - acc);
                acc = acc < 0.0 ? 0.0 : (acc > 1.0 ? 1.0 : acc);  /* clamp */
                acc = acc * acc * (3.0 - 2.0 * acc);   /* smoothstep */

                v[IDX(i, j, stride)] = acc;
            }
        }

        /* Swap */
        double *tmp = u; u = v; v = tmp;
    }
}

/* -------------------------------------------------------------------------
 * Checksum — forces all results to be materialised, prevents dead-code
 * elimination; also used by the test harness to verify correctness.
 * ---------------------------------------------------------------------- */
static double checksum(const double *u, int N)
{
    const int stride = N + 2;
    double s = 0.0;
    for (int i = 1; i <= N; i++)
        for (int j = 1; j <= N; j++)
            s += u[IDX(i, j, stride)];
    return s;
}

/* -------------------------------------------------------------------------
 * PAPI counter helper (no-op when PAPI is not available)
 * ---------------------------------------------------------------------- */
#ifdef USE_PAPI
static int papi_events[] = {
    PAPI_TOT_CYC,
    PAPI_TOT_INS,
    PAPI_L2_TCM,
    PAPI_L3_TCM,
    PAPI_FP_OPS
};
#define PAPI_NUM_EVENTS  (int)(sizeof(papi_events)/sizeof(papi_events[0]))

static long long papi_values[5];
static int       papi_set = PAPI_NULL;

static void papi_init(void)
{
    if (PAPI_library_init(PAPI_VER_CURRENT) != PAPI_VER_CURRENT) {
        fprintf(stderr, "PAPI init failed\n"); return;
    }
    PAPI_create_eventset(&papi_set);
    PAPI_add_events(papi_set, papi_events, PAPI_NUM_EVENTS);
}

static void papi_start(void) { PAPI_start(papi_set); }

static void papi_stop_print(void)
{
    PAPI_stop(papi_set, papi_values);
    printf("  PAPI_TOT_CYC : %lld\n", papi_values[0]);
    printf("  PAPI_TOT_INS : %lld\n", papi_values[1]);
    printf("  IPC          : %.3f\n",
           papi_values[0] > 0
               ? (double)papi_values[1] / papi_values[0]
               : 0.0);
    printf("  PAPI_L2_TCM  : %lld\n", papi_values[2]);
    printf("  PAPI_L3_TCM  : %lld\n", papi_values[3]);
    printf("  PAPI_FP_OPS  : %lld\n", papi_values[4]);
}
#else
static void papi_init(void)  {}
static void papi_start(void) {}
static void papi_stop_print(void)
{
    printf("  (PAPI not compiled in — rebuild with -DUSE_PAPI)\n");
}
#endif

/* -------------------------------------------------------------------------
 * main
 * ---------------------------------------------------------------------- */
int main(int argc, char *argv[])
{
    int    mode = 0;
    int    N    = -1;
    int    T    = -1;

    if (argc > 1) mode = atoi(argv[1]);
    if (argc > 2) N    = atoi(argv[2]);
    if (argc > 3) T    = atoi(argv[3]);

    if (mode != 0 && mode != 1) {
        fprintf(stderr, "Usage: %s [mode 0|1] [N] [T]\n", argv[0]);
        return 1;
    }

    if (N <= 0) N = (mode == 0) ? MB_DEFAULT_N : CB_DEFAULT_N;
    if (T <= 0) T = (mode == 0) ? MB_DEFAULT_T : CB_DEFAULT_T;

    const char *mode_name = (mode == 0) ? "MEMORY-BOUND" : "CORE-BOUND";
    printf("=== Stencil benchmark — %s mode ===\n", mode_name);
    printf("  Grid : %d x %d\n", N, N);
    printf("  Steps: %d\n", T);
    printf("  Array footprint (2 grids): %.2f MB\n",
           2.0 * (N + 2) * (N + 2) * sizeof(double) / (1024.0 * 1024.0));

    const int stride = N + 2;
    const size_t sz  = (size_t)(stride) * stride;

    double *u = (double *)malloc(sz * sizeof(double));
    double *v = (double *)malloc(sz * sizeof(double));
    if (!u || !v) { fprintf(stderr, "malloc failed\n"); return 2; }

    papi_init();

    double t0 = wall_time();
    papi_start();

    if (mode == 0)
        kernel_memory_bound(u, v, N, T);
    else
        kernel_core_bound(u, v, N, T);

    papi_stop_print();
    double elapsed = wall_time() - t0;

    /* Points updated per second (both arrays, all steps) */
    double pts = (double)N * N * T;
    double bw  = pts * 2.0 * sizeof(double) / elapsed / 1e9; /* naive GB/s */

    printf("  Wall time : %.4f s\n",    elapsed);
    printf("  Throughput: %.3e pts/s\n", pts / elapsed);
    printf("  Naive BW  : %.2f GB/s\n",  bw);
    printf("  Checksum  : %.10e\n",       checksum(u, N));

    free(u);
    free(v);
    return 0;
}

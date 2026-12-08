/*
 * tma_benchmark.c
 *
 * gcc -O3 -march=native -ffast-math tma_benchmark.c -o tma_benchmark
 */

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>

#define DIV_ITER   200000000UL
#define FMA_ITER   400000000UL
#define MEM_SIZE   (512UL * 1024 * 1024)   /* 512 MB */
#define MEM_ITER   10

volatile double sink_double;
volatile uint64_t sink_u64;

/*--------------------------------------------------------------------
 * Division-heavy kernel
 *
 * Expected:
 * - Backend Bound
 * - Core Bound
 * - Divider utilization dominant
 *-------------------------------------------------------------------*/
__attribute__((noinline))
void division_kernel(void)
{
    double x = 1.23456789;
    double y = 3.14159265;

    for (uint64_t i = 0; i < DIV_ITER; i++) {
        x /= y + (double)(i & 7);
        x += 0.0000001;

        if (x < 1e-100)
            x = 1.23456789;
    }

    sink_double = x;
}

/*--------------------------------------------------------------------
 * Memory-heavy kernel
 *
 * Large working set exceeds LLC.
 *
 * Expected:
 * - Backend Bound
 * - Memory Bound
 * - DRAM latency / bandwidth stalls
 *-------------------------------------------------------------------*/
__attribute__((noinline))
void memory_kernel(uint64_t *data, size_t n)
{
    uint64_t sum = 0;

    for (int k = 0; k < MEM_ITER; k++) {
        for (size_t i = 0; i < n; i += 8) {
            sum += data[i];
        }
    }

    sink_u64 = sum;
}

/*--------------------------------------------------------------------
 * FMA-heavy kernel
 *
 * Compiler should generate VFMADD* instructions.
 *
 * Expected:
 * - Retiring dominant
 * - High FP utilization
 * - Low memory pressure
 *-------------------------------------------------------------------*/
__attribute__((noinline))
void fma_kernel(void)
{
    double a0 = 1.0;
    double a1 = 2.0;
    double a2 = 3.0;
    double a3 = 4.0;

    double b0 = 1.000001;
    double b1 = 1.000002;
    double b2 = 1.000003;
    double b3 = 1.000004;

    double c0 = 0.1;
    double c1 = 0.2;
    double c2 = 0.3;
    double c3 = 0.4;

    for (uint64_t i = 0; i < FMA_ITER; i++) {
        a0 = a0 * b0 + c0;
        a1 = a1 * b1 + c1;
        a2 = a2 * b2 + c2;
        a3 = a3 * b3 + c3;
    }

    sink_double = a0 + a1 + a2 + a3;
}

/*--------------------------------------------------------------------
 * Timing helper
 *-------------------------------------------------------------------*/
static double elapsed_sec(struct timespec a, struct timespec b)
{
    return (b.tv_sec - a.tv_sec)
         + (b.tv_nsec - a.tv_nsec) * 1e-9;
}

int main(void)
{
    struct timespec t0, t1;

    size_t n = MEM_SIZE / sizeof(uint64_t);

    uint64_t *data;
    posix_memalign((void**)&data, 64, MEM_SIZE);

    for (size_t i = 0; i < n; i++)
        data[i] = i;

    clock_gettime(CLOCK_MONOTONIC, &t0);
    division_kernel();
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("division_kernel : %.3f sec\n", elapsed_sec(t0, t1));

    clock_gettime(CLOCK_MONOTONIC, &t0);
    memory_kernel(data, n);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("memory_kernel   : %.3f sec\n", elapsed_sec(t0, t1));

    clock_gettime(CLOCK_MONOTONIC, &t0);
    fma_kernel();
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("fma_kernel      : %.3f sec\n", elapsed_sec(t0, t1));

    free(data);
    return 0;
}

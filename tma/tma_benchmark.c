/*
 * tma_benchmark.c
 *
 * gcc -O3 -march=native -ffast-math tma_benchmark.c -o tma_benchmark
 */

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>

#include "mem_util.h"

#define DIV_ITER   200000000UL
#define FMA_ITER   400000000UL
#define MEM_SIZE   (512UL * 1024 * 1024)   /* 512 MB */
#define MEM_ITER   10

volatile double sink_double;
volatile uint64_t sink_u64;

size_t bytes = 512 * 1024 * 1024;



void build_random_cycle(uint32_t *next,
                        uint32_t n)
{
    for (uint32_t i=0;i<n;i++)
        next[i] = i;

    for (uint32_t i=n-1;i>0;i--) {
        uint32_t j = rand() % (i+1);

        uint32_t tmp = next[i];
        next[i] = next[j];
        next[j] = tmp;
    }

    for (uint32_t i=0;i<n-1;i++)
        next[next[i]] = next[i+1];

    next[next[n-1]] = next[0];
}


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

__attribute__((noinline))
void l1_bandwidth_kernel(void)
{
    static uint64_t a[4096];
    static uint64_t b[4096];

    for (int r = 0; r < 100000; r++) {
        for (int i = 0; i < 4096; i++) {
            b[i] += a[i];
        }
    }

    sink_u64 = b[0];
}


__attribute__((noinline))
void l2_bandwidth_kernel(uint64_t *a,
                         uint64_t *b,
                         size_t n)
{
    for (int r = 0; r < 5000; r++) {
        for (size_t i = 0; i < n; i++) {
            b[i] += a[i];
        }
    }

    sink_u64 = b[0];
}


__attribute__((noinline))
void memory_bandwidth_kernel(
        uint64_t *a,
        uint64_t *b,
        size_t n)
{
    for (size_t i = 0; i < n; i++) {
        b[i] += a[i];
    }

    sink_u64 = b[n/2];
}

__attribute__((noinline))
void memory_latency_kernel(
        uint64_t *next,
        uint64_t iterations)
{
    uint64_t idx = 0;

    for (uint64_t i = 0; i < iterations; i++) {
        idx = next[idx];
    }

    sink_u64 = idx;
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

    clock_gettime(CLOCK_MONOTONIC, &t0);
    l1_bandwidth_kernel();
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("l1 bandwidth    : %.3f sec\n", elapsed_sec(t0, t1));

    size_t l2_size = get_l2_size();
    clock_gettime(CLOCK_MONOTONIC, &t0);
    l2_bandwidth_kernel(data, data, l2_size);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("l2 bandwidth    : %.3f sec\n", elapsed_sec(t0, t1));

    clock_gettime(CLOCK_MONOTONIC, &t0);
    memory_bandwidth_kernel(data, data, n);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("mem bandwidth   : %.3f sec\n", elapsed_sec(t0, t1));

    clock_gettime(CLOCK_MONOTONIC, &t0);
    memory_latency_kernel(data, n);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    printf("mem latency    : %.3f sec\n", elapsed_sec(t0, t1));

    free(data);
    return 0;
}

cmake_minimum_required(VERSION 3.16)
project(stencil_bench C)

set(CMAKE_C_STANDARD 11)

# Default: optimised build with native ISA extensions
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "" FORCE)
endif()

# --------------------------------------------------------------------------
# Core target
# --------------------------------------------------------------------------
add_executable(stencil_bench stencil/stencil_bench.c)
target_link_libraries(stencil_bench PRIVATE m)

add_executable(tma_benchmark tma/tma_benchmark.c tma/mem_util.c)
add_executable(tma_bench tma/tma_bench.c)

target_compile_options(stencil_bench PRIVATE
  -O2
  -march=native
  -fno-omit-frame-pointer   # required for HPCToolkit unwinding
  -g                         # debug info for hpcstruct source mapping
)

# --------------------------------------------------------------------------
# Optional: PAPI hardware counters
# --------------------------------------------------------------------------
option(USE_PAPI "Link against PAPI for hardware performance counters" OFF)

if(USE_PAPI)
  find_library(PAPI_LIB papi REQUIRED)
  find_path(PAPI_INCLUDE papi.h REQUIRED)
  target_compile_definitions(stencil_bench PRIVATE USE_PAPI)
  target_include_directories(stencil_bench PRIVATE ${PAPI_INCLUDE})
  target_link_libraries(stencil_bench PRIVATE ${PAPI_LIB})
  message(STATUS "PAPI enabled: ${PAPI_LIB}")
endif()

# --------------------------------------------------------------------------
# CTest integration for HPCToolkit unit-test harness
# --------------------------------------------------------------------------
enable_testing()

# --- memory-bound run (mode 0) ---
add_test(
  NAME stencil_memory_bound
  COMMAND stencil_bench 0
)
set_tests_properties(stencil_memory_bound PROPERTIES
  LABELS         "hpctoolkit;memory_bound"
  TIMEOUT        300
  PASS_REGULAR_EXPRESSION "Checksum"
)

# --- core-bound run (mode 1) ---
add_test(
  NAME stencil_core_bound
  COMMAND stencil_bench 1
)
set_tests_properties(stencil_core_bound PROPERTIES
  LABELS         "hpctoolkit;core_bound"
  TIMEOUT        300
  PASS_REGULAR_EXPRESSION "Checksum"
)

# --------------------------------------------------------------------------
# HPCToolkit helper targets (requires hpcrun / hpcstruct / hpcprof on PATH)
# --------------------------------------------------------------------------
set(HPCRUN   hpcrun   CACHE FILEPATH "Path to hpcrun binary")
set(HPCSTRUCT hpcstruct CACHE FILEPATH "Path to hpcstruct binary")
set(HPCPROF  hpcprof  CACHE FILEPATH "Path to hpcprof binary")

# Profile memory-bound mode
add_custom_target(profile_memory_bound
  COMMAND ${HPCRUN}
          -e CYCLES:8000000
          -e CACHE_MISSES:100000
          -e INSTRUCTIONS:8000000
          -o measurements_mb
          $<TARGET_FILE:stencil_bench> 0
  DEPENDS stencil_bench
  COMMENT "Profiling stencil_bench in MEMORY-BOUND mode"
)

# Profile core-bound mode
add_custom_target(profile_core_bound
  COMMAND ${HPCRUN}
          -e CYCLES:8000000
          -e CACHE_MISSES:100000
          -e INSTRUCTIONS:8000000
          -o measurements_cb
          $<TARGET_FILE:stencil_bench> 1
  DEPENDS stencil_bench
  COMMENT "Profiling stencil_bench in CORE-BOUND mode"
)

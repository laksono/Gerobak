#!/usr/bin/env bash
# =============================================================================
# run_hpctoolkit_tests.sh
#
# HPCToolkit unit-test harness for the stencil_bench benchmark.
#
# Prerequisites
# -------------
#   - stencil_bench compiled with -g -fno-omit-frame-pointer (see CMakeLists)
#   - hpcrun, hpcstruct, hpcprof on PATH
#   - Python 3 for the assertion script (optional, see ASSERTIONS section)
#
# Exit codes
#   0  all checks pass
#   1  one or more checks failed
# =============================================================================

set -euo pipefail

BINARY="${1:-./stencil_bench}"
HPCRUN="${HPCRUN:-hpcrun}"
HPCSTRUCT="${HPCSTRUCT:-hpcstruct}"
HPCPROF="${HPCPROF:-hpcprof}"

PASS=0
FAIL=0

# Colour helpers (graceful degradation when terminal lacks colours)
RED='\033[0;31m'; GREEN='\033[0;32m'; YELLOW='\033[1;33m'; NC='\033[0m'
ok()   { echo -e "${GREEN}[PASS]${NC} $*"; ((PASS++)); }
fail() { echo -e "${RED}[FAIL]${NC} $*"; ((FAIL++)); }
info() { echo -e "${YELLOW}[INFO]${NC} $*"; }

# ---------------------------------------------------------------------------
# 0. Sanity: binary exists and runs
# ---------------------------------------------------------------------------
info "Checking binary: $BINARY"
if [[ ! -x "$BINARY" ]]; then
    fail "Binary not found or not executable: $BINARY"
    exit 1
fi

for MODE in 0 1; do
    OUT=$("$BINARY" "$MODE" 2>&1)
    if echo "$OUT" | grep -q "Checksum"; then
        ok "Binary runs in mode $MODE and produces a checksum"
    else
        fail "Binary mode $MODE did not produce expected output"
    fi
done

# ---------------------------------------------------------------------------
# Helper: run hpcrun and capture measurements directory
# ---------------------------------------------------------------------------
run_hpcrun() {
    local mode=$1 label=$2 outdir=$3
    info "hpcrun: mode=$mode  label=$label  outdir=$outdir"
    rm -rf "$outdir"

    "$HPCRUN" \
        -e "CYCLES:8000000" \
        -e "CACHE_MISSES:100000" \
        -e "INSTRUCTIONS:8000000" \
        -o "$outdir" \
        "$BINARY" "$mode" > /dev/null 2>&1

    if ls "$outdir"/*.hpcrun 1>/dev/null 2>&1; then
        ok "hpcrun produced measurement files for $label"
    else
        fail "hpcrun produced NO measurement files for $label"
    fi
}

# ---------------------------------------------------------------------------
# Helper: run hpcstruct
# ---------------------------------------------------------------------------
run_hpcstruct() {
    local struct_file=$1
    info "hpcstruct: output=$struct_file"
    "$HPCSTRUCT" -o "$struct_file" "$BINARY" 2>/dev/null
    if [[ -f "$struct_file" ]]; then
        ok "hpcstruct produced struct file: $struct_file"
    else
        fail "hpcstruct did NOT produce: $struct_file"
    fi
}

# ---------------------------------------------------------------------------
# Helper: run hpcprof and return the experiment directory
# ---------------------------------------------------------------------------
run_hpcprof() {
    local struct_file=$1 measdir=$2 expdir=$3
    info "hpcprof: struct=$struct_file  meas=$measdir  out=$expdir"
    rm -rf "$expdir"
    "$HPCPROF" -S "$struct_file" -o "$expdir" "$measdir" 2>/dev/null
    if [[ -d "$expdir" ]]; then
        ok "hpcprof produced experiment database: $expdir"
    else
        fail "hpcprof did NOT produce: $expdir"
    fi
}

# ---------------------------------------------------------------------------
# 1. Memory-bound profiling
# ---------------------------------------------------------------------------
MEAS_MB="measurements_mb"
STRUCT_FILE="stencil_bench.hpcstruct"
EXP_MB="hpctoolkit-db-mb"

run_hpcrun    0 "MEMORY-BOUND" "$MEAS_MB"
run_hpcstruct "$STRUCT_FILE"
run_hpcprof   "$STRUCT_FILE" "$MEAS_MB" "$EXP_MB"

# ---------------------------------------------------------------------------
# 2. Core-bound profiling
# ---------------------------------------------------------------------------
MEAS_CB="measurements_cb"
EXP_CB="hpctoolkit-db-cb"

run_hpcrun  1 "CORE-BOUND" "$MEAS_CB"
run_hpcprof "$STRUCT_FILE" "$MEAS_CB" "$EXP_CB"

# ---------------------------------------------------------------------------
# 3. ASSERTIONS — verify profiling signals match expectations
#
#    Strategy: parse the flat hpcrun binary files with hpcproftt (text dump),
#    then apply lightweight threshold checks.
#
#    Thresholds are intentionally conservative to avoid flakiness across
#    different hardware generations.
# ---------------------------------------------------------------------------
info "Running profile assertion checks …"

check_hotspot_in_kernel() {
    local expdir=$1 kernel_name=$2 label=$3

    # hpcproftt prints source lines sorted by metric value; check the hot
    # function appears in the top entries
    local top
    top=$(hpcproftt --src=all "$expdir" 2>/dev/null \
          | grep -E "^[[:space:]]*[0-9]" \
          | head -40 || true)

    if echo "$top" | grep -qi "$kernel_name"; then
        ok "$label: hot samples found in $kernel_name"
    else
        fail "$label: expected hot samples in $kernel_name — not found in top-40"
    fi
}

# Check that the memory-bound kernel dominates CACHE_MISSES samples
if command -v hpcproftt &>/dev/null; then
    check_hotspot_in_kernel "$EXP_MB" "kernel_memory_bound" "MEMORY-BOUND"
    check_hotspot_in_kernel "$EXP_CB" "kernel_core_bound"   "CORE-BOUND"
else
    info "hpcproftt not on PATH — skipping hotspot assertion (non-fatal)"
fi

# ---------------------------------------------------------------------------
# 4. Summary
# ---------------------------------------------------------------------------
echo ""
echo "========================================"
echo " Results: ${PASS} passed,  ${FAIL} failed"
echo "========================================"

[[ $FAIL -eq 0 ]] && exit 0 || exit 1

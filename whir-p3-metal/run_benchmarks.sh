#!/usr/bin/env bash
# Run the NTT and WHIR-commit benchmark suites and record the machine state.
#
# Usage: ./run_benchmarks.sh [--gpu-freq] [--quick] SUITE...
#
# Suites:
#   crossover   CPU-only against Metal-only NTT, heights 2^14-2^20 x widths
#               8/16/32/128, in bursty and primed GPU modes (O2 crossover).
#   whir-split  CPU/Metal column splits at WHIR shapes: 2^16, 2^18, 2^20 x 32
#               (first commitment) and 2^18 x 128 (later rounds), both modes.
#   commit      WHIR first-commitment path: CPU transpose/NTT/Merkle stages
#               against Metal's fused path, num_vars 18-24, both modes.
#   merkle      CPU/Metal row splits of one Merkle tree (CPU share 1/2-1/32):
#               2^16, 2^18, 2^20 x 32 and 2^18 x 128, both modes, plus 2^18 x 32
#               with 12 CPU threads. Checks roots and openings.
#   all         crossover, whir-split, commit and merkle.
#   trace       Loop one concurrent split for an Instruments trace (run alone).
#
# Options:
#   --gpu-freq  Log GPU frequency with `sudo powermetrics` during the run
#               (asks for your password once at the start).
#   --quick     Few samples, to check everything runs (results not for use).
#
# Env: THREADS (8), COOLDOWN_SECS (10, idle pause between runs),
#      ALLOW_DIRTY=1 to run with uncommitted changes (results marked dirty).
#
# Results go to ../results/ntt/runs/<date>-<commit>[-dirty]/. Summarise them
# with: python3 analyse_results.py <that folder>
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"
export PATH="$HOME/.cargo/bin:$PATH"

GPU_FREQ=0
QUICK=0
SUITES=()
for arg in "$@"; do
    case "$arg" in
        --gpu-freq) GPU_FREQ=1 ;;
        --quick) QUICK=1 ;;
        crossover|whir-split|commit|merkle|trace) SUITES+=("$arg") ;;
        all) SUITES+=(crossover whir-split commit merkle) ;;
        -h|--help) sed -n '2,28p' "$0"; exit 0 ;;
        *) echo "unknown argument: $arg (try --help)" >&2; exit 1 ;;
    esac
done
if [[ ${#SUITES[@]} -eq 0 ]]; then
    sed -n '2,28p' "$0"
    exit 1
fi

THREADS="${THREADS:-8}"
COOLDOWN="${COOLDOWN_SECS:-10}"
WARMUP=2
[[ $QUICK -eq 1 ]] && { COOLDOWN=1; WARMUP=0.3; }

now() { perl -MTime::HiRes=time -e 'printf "%.3f\n", time'; }

# Samples for a shape: fewer for larger inputs. $1 = log2 height, $2 = width.
samples_for() {
    local elems=$(( (1 << $1) * $2 )) n
    if   (( elems <= 1 << 19 )); then n=300
    elif (( elems <= 1 << 21 )); then n=150
    elif (( elems <= 1 << 23 )); then n=40
    elif (( elems <= 1 << 25 )); then n=15
    else n=10; fi
    [[ $QUICK -eq 1 ]] && n=3
    echo "$n"
}

free_memory() {
    local page free inactive
    page=$(sysctl -n hw.pagesize)
    free=$(vm_stat | awk '/Pages free/ {gsub(/\./,"",$3); print $3}')
    inactive=$(vm_stat | awk '/Pages inactive/ {gsub(/\./,"",$3); print $3}')
    echo "free $(( free * page / 1048576 )) MiB, inactive $(( inactive * page / 1048576 )) MiB, swap $(sysctl -n vm.swapusage | awk '{print $6}')"
}

COMMIT=$(git rev-parse --short HEAD)
DIRTY=""
if [[ -n "$(git status --porcelain -- . ':!target')" ]]; then
    if [[ "${ALLOW_DIRTY:-0}" != 1 && $QUICK -eq 0 ]]; then
        echo "Uncommitted changes: commit first, or set ALLOW_DIRTY=1." >&2
        exit 1
    fi
    DIRTY="-dirty"
fi
TAG=""
[[ $QUICK -eq 1 ]] && TAG="-quick"
OUT_DIR="../results/ntt/runs/$(date +%Y%m%d-%H%M)-${COMMIT}${DIRTY}${TAG}"
mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

echo "Building benchmarks..."
cargo +nightly bench --features gpu-metal --bench split_sweep --bench whir_commit --bench merkle_split --no-run 2>&1 \
    | grep -E "^error|Executable" || true
SPLIT_BIN=$(cargo +nightly bench --features gpu-metal --bench split_sweep --no-run 2>&1 \
    | sed -n 's/.*Executable .*(\(.*\)).*/\1/p' | tail -1)
COMMIT_BIN=$(cargo +nightly bench --features gpu-metal --bench whir_commit --no-run 2>&1 \
    | sed -n 's/.*Executable .*(\(.*\)).*/\1/p' | tail -1)
MERKLE_BIN=$(cargo +nightly bench --features gpu-metal --bench merkle_split --no-run 2>&1 \
    | sed -n 's/.*Executable .*(\(.*\)).*/\1/p' | tail -1)
[[ -x "$SPLIT_BIN" && -x "$COMMIT_BIN" && -x "$MERKLE_BIN" ]] || { echo "build failed" >&2; exit 1; }

# `head` closes pipes early; that is not a failure here.
set +o pipefail
{
    echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "commit: ${COMMIT}${DIRTY}"
    echo "suites: ${SUITES[*]}$([[ $QUICK -eq 1 ]] && echo ' (quick)')"
    echo "rustc: $(rustc +nightly --version)"
    echo "machine: $(sysctl -n machdep.cpu.brand_string) ($(sysctl -n hw.model)), $(( $(sysctl -n hw.memsize) / 1073741824 )) GiB"
    echo "cores: $(sysctl -n hw.perflevel0.physicalcpu) P + $(sysctl -n hw.perflevel1.physicalcpu) E"
    echo "macOS: $(sw_vers -productVersion) ($(sw_vers -buildVersion))"
    echo "uptime: $(uptime | sed 's/^ *//')"
    echo "power: $(pmset -g batt | tr -s "\t\n" "  " | sed "s/Now drawing from //;s/'//g")"
    echo "low power mode: $(pmset -g | awk '/lowpowermode/ {print $2}')"
    echo "thermal: $(pmset -g therm | tr '\n' ' ')"
    echo "load average: $(sysctl -n vm.loadavg)"
    echo "memory at start: $(free_memory)"
    echo "threads: $THREADS, warm-up: $WARMUP s, cooldown: $COOLDOWN s, gpu frequency log: $GPU_FREQ"
    echo "top processes by CPU:"
    ps -Ao pcpu,comm -r | head -8 | sed 's/^/  /'
} > "$OUT_DIR/meta.txt"
set -o pipefail
cat "$OUT_DIR/meta.txt"
echo "name,start_epoch,end_epoch" > "$OUT_DIR/phases.csv"

# GPU frequency logging.
PM_PID=""
KEEPALIVE_PID=""
cleanup() {
    if [[ -n "$PM_PID" ]]; then sudo -n kill "$PM_PID" 2>/dev/null || true; fi
    if [[ -n "$KEEPALIVE_PID" ]]; then kill "$KEEPALIVE_PID" 2>/dev/null || true; fi
}
trap cleanup EXIT
if [[ $GPU_FREQ -eq 1 ]]; then
    echo
    echo "powermetrics needs administrator rights:"
    sudo -v
    ( while true; do sudo -n true; sleep 50; done ) 2>/dev/null &
    KEEPALIVE_PID=$!
    sudo powermetrics --samplers gpu_power -i 100 -o "$OUT_DIR/powermetrics.txt" >/dev/null 2>&1 &
    PM_PID=$!
    sleep 1
fi

RUNS=0
cooldown() {
    if [[ $RUNS -gt 0 && $COOLDOWN != 0 ]]; then
        echo "  (cooling down ${COOLDOWN} s)"
        sleep "$COOLDOWN"
    fi
    RUNS=$((RUNS + 1))
}

# $1 = run name; rest = command. Records the phase window and a log.
run_phase() {
    local name=$1; shift
    cooldown
    echo
    echo "== $name =="
    { echo; echo "[$name] start $(date -u +%H:%M:%SZ), load $(sysctl -n vm.loadavg), $(free_memory)"; } >> "$OUT_DIR/meta.txt"
    local t0; t0=$(now)
    "$@" 2>&1 | { grep -v "^\[Metal\]" || true; } | tee "$OUT_DIR/$name.log"
    echo "$name,$t0,$(now)" >> "$OUT_DIR/phases.csv"
}

# $1 = log height, $2 = width, $3 = splits, $4 = mode, $5 = name prefix
split_run() {
    local name="$5-$1x$2-$4"
    run_phase "$name" env SPLIT_LOG_HEIGHT="$1" SPLIT_WIDTH="$2" SPLIT_GPU_COLS="$3" \
        SPLIT_GPU_MODE="$4" SPLIT_THREADS="$THREADS" SPLIT_SAMPLES="$(samples_for "$1" "$2")" \
        SPLIT_WARMUP_SECS="$WARMUP" SPLIT_OUT="$OUT_DIR/$name.csv" "$SPLIT_BIN" --bench
}

# $1 = log height, $2 = width, $3 = mode, $4 = CPU threads
merkle_run() {
    local name="merkle-$1x$2-$3-t$4"
    run_phase "$name" env MERKLE_LOG_HEIGHT="$1" MERKLE_WIDTH="$2" MERKLE_CPU_SHARES=1,2,3,4,5 \
        MERKLE_GPU_MODE="$3" MERKLE_THREADS="$4" MERKLE_SAMPLES="$(samples_for "$1" "$2")" \
        MERKLE_WARMUP_SECS="$WARMUP" MERKLE_OUT="$OUT_DIR/$name.csv" "$MERKLE_BIN" --bench
}

for suite in "${SUITES[@]}"; do
    case "$suite" in
        crossover)
            for mode in bursty primed; do
                for h in 14 16 18 20; do
                    for w in 8 16 32 128; do
                        split_run "$h" "$w" none "$mode" crossover
                    done
                done
            done
            ;;
        whir-split)
            for mode in bursty primed; do
                for h in 16 18 20; do
                    split_run "$h" 32 8,16,24 "$mode" split
                done
                split_run 18 128 32,64,96 "$mode" split
            done
            ;;
        commit)
            for mode in bursty primed; do
                n=15
                [[ $QUICK -eq 1 ]] && n=3
                run_phase "commit-$mode" env COMMIT_NUM_VARS=18,20,22,24 COMMIT_THREADS="$THREADS" \
                    COMMIT_SAMPLES="$n" COMMIT_WARMUP_SECS="$WARMUP" COMMIT_GPU_MODE="$mode" \
                    COMMIT_OUT="$OUT_DIR/commit-$mode.csv" "$COMMIT_BIN" --bench
            done
            ;;
        merkle)
            for mode in bursty primed; do
                for h in 16 18 20; do
                    merkle_run "$h" 32 "$mode" "$THREADS"
                done
                merkle_run 18 128 "$mode" "$THREADS"
            done
            merkle_run 18 32 primed 12
            ;;
        trace)
            n=20000
            [[ $QUICK -eq 1 ]] && n=200
            cat <<EOF

== trace ==
This loops one concurrent 2^18 x 32 split (16 GPU columns) for about three minutes.
To capture it, open Instruments (from Xcode, or Spotlight), choose the
"Metal System Trace" template, set the target to "All Processes" or attach to
the process named $(basename "$SPLIT_BIN") once it starts, and record for about
5 seconds. Save the trace into:
  $OUT_DIR
Full Xcode is needed for Instruments; the Command Line Tools alone do not include it.

Starting in 10 s...
EOF
            sleep 10
            run_phase trace env SPLIT_LOG_HEIGHT=18 SPLIT_WIDTH=32 SPLIT_GPU_COLS=16 SPLIT_ONLY=concurrent \
                SPLIT_GPU_MODE=bursty SPLIT_THREADS="$THREADS" SPLIT_SAMPLES="$n" SPLIT_WARMUP_SECS=1 \
                SPLIT_OUT="$OUT_DIR/trace-18x32.csv" "$SPLIT_BIN" --bench
            ;;
    esac
done

cleanup
PM_PID=""
KEEPALIVE_PID=""
{
    echo
    echo "end: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "load average after: $(sysctl -n vm.loadavg)"
    echo "memory after: $(free_memory)"
    echo "thermal after: $(pmset -g therm | tr '\n' ' ')"
} >> "$OUT_DIR/meta.txt"

echo
echo "Results in $OUT_DIR"
echo "Summarise with: python3 $SCRIPT_DIR/analyse_results.py \"$OUT_DIR\""

#!/usr/bin/env bash
# Run the 2^14 x 16 CPU/Metal column-split sweep at several Rayon pool sizes
# and record the machine state next to the raw samples.
#
# Usage: ./split_sweep.sh [thread counts...]   (default: 8 11 12)
# Env:   SPLIT_SAMPLES (200), SPLIT_WARMUP_SECS (3), SPLIT_COOLDOWN_SECS (30,
#        idle pause between thread counts), ALLOW_DIRTY=1 to run with
#        uncommitted changes (results are then marked dirty).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"
export PATH="$HOME/.cargo/bin:$PATH"

THREADS=("$@")
[[ ${#THREADS[@]} -eq 0 ]] && THREADS=(8 11 12)
COOLDOWN="${SPLIT_COOLDOWN_SECS:-30}"

# Free + inactive (reclaimable) memory and swap in use, from vm_stat/sysctl.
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
    if [[ "${ALLOW_DIRTY:-0}" != 1 ]]; then
        echo "Uncommitted changes: commit first, or set ALLOW_DIRTY=1." >&2
        exit 1
    fi
    DIRTY="-dirty"
fi

OUT_DIR="../results/ntt/split-sweep-14x16/$(date +%Y%m%d-%H%M)-${COMMIT}${DIRTY}"
mkdir -p "$OUT_DIR"

cargo +nightly bench --features gpu-metal --bench split_sweep --no-run 2>/dev/null

# `head` closes pipes early; that is not a failure here.
set +o pipefail
{
    echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "commit: ${COMMIT}${DIRTY}"
    echo "rustc: $(rustc +nightly --version)"
    echo "machine: $(sysctl -n machdep.cpu.brand_string) ($(sysctl -n hw.model)), $(( $(sysctl -n hw.memsize) / 1073741824 )) GiB"
    echo "cores: $(sysctl -n hw.perflevel0.physicalcpu) P + $(sysctl -n hw.perflevel1.physicalcpu) E"
    echo "macOS: $(sw_vers -productVersion) ($(sw_vers -buildVersion))"
    echo "power: $(pmset -g batt | head -1 | sed "s/Now drawing from //;s/'//g")"
    echo "low power mode: $(pmset -g | awk '/lowpowermode/ {print $2}')"
    echo "thermal: $(pmset -g therm | tr '\n' ' ')"
    echo "load average: $(sysctl -n vm.loadavg)"
    echo "memory at start: $(free_memory)"
    echo "samples: ${SPLIT_SAMPLES:-200}, warm-up: ${SPLIT_WARMUP_SECS:-3} s, threads: ${THREADS[*]}, cooldown: ${COOLDOWN} s"
    echo "top processes by CPU:"
    ps -Ao pcpu,comm -r | head -8 | sed 's/^/  /'
} > "$OUT_DIR/meta.txt"
set -o pipefail
cat "$OUT_DIR/meta.txt"

first=1
for t in "${THREADS[@]}"; do
    if [[ $first -eq 0 && $COOLDOWN -gt 0 ]]; then
        echo
        echo "cooling down for ${COOLDOWN} s..."
        sleep "$COOLDOWN"
    fi
    first=0
    echo
    echo "== threads=$t =="
    {
        echo
        echo "[threads=$t] start: $(date -u +%H:%M:%SZ)"
        echo "  load average: $(sysctl -n vm.loadavg)"
        echo "  memory: $(free_memory)"
        echo "  thermal: $(pmset -g therm | tr '\n' ' ')"
    } >> "$OUT_DIR/meta.txt"
    SPLIT_THREADS="$t" SPLIT_OUT="$OUT_DIR/threads-$t.csv" \
        cargo +nightly bench --features gpu-metal --bench split_sweep 2>&1 \
        | sed -n '/^split sweep/,$p' | tee "$OUT_DIR/threads-$t.log"
done

{
    echo
    echo "end: $(date -u +%H:%M:%SZ)"
    echo "load average after: $(sysctl -n vm.loadavg)"
    echo "memory after: $(free_memory)"
    echo "thermal after: $(pmset -g therm | tr '\n' ' ')"
} >> "$OUT_DIR/meta.txt"
echo
echo "Results in $OUT_DIR"

# Merkle commitment latency on Apple Silicon

The [benchmark](../whir-p3-metal/benches/merkle_commit.rs) times CPU and Metal commitments.
Both return the root and tree for later WHIR openings.

## Workloads

Five matrices model [24-variable WHIR](../whir-p3-metal/benches/dft_gpu.rs).

| Workload | Rows | Columns |
| --- | ---: | ---: |
| Initial commitment | 2,097,152 | 16 |
| Later commitments | 262,144, 131,072, 65,536 or 32,768 | 64 |
| Controls | 16,384 or 1,024 | 16 |

## Method

- Both paths use identical BabyBear inputs (seed 0) and Poseidon2 parameters (seed 1).
- Calling `gpu_commit_matrix` directly bypasses the CPU fallback below 128 KiB.
- Criterion times each call until it returns, including the wait for Metal.
- Timing excludes device setup, input cloning, tree destruction and proof generation.

- **Process latency** is the median time per commitment across 30 samples.
- **Speedup** divides the median of CPU process latencies by the corresponding Metal median.
- **Drift** is flagged when the median latency changes by more than 5% between the first and last ten samples.

## Run the benchmark

Use Rust 1.93.0 and 14 Rayon workers on AC power.
Monitor thermal pressure and background activity.
The script alternates which backend runs first within each block and repeats the largest matrix at the end.

<details>
<summary>Run all 32 processes from the repository root (Bash)</summary>

```bash
(
set -e
cd whir-p3-metal
lock=../results/merkle-cpu-m4-pro-2026-12-26/Cargo.lock
test -f Cargo.lock || cp "$lock" .
cmp "$lock" Cargo.lock
export RAYON_NUM_THREADS=14 RUSTFLAGS=-Ctarget-cpu=native
bench=(cargo +1.93.0 bench --locked --bench merkle_commit --features gpu-metal,cli)
"${bench[@]}" --no-run

out=$(mktemp -d)
echo "Criterion results in $out"
run=0
run_block() {
    local shape=$1 first=$2 second=$3 backend
    for backend in "$first" "$second" "$second" "$first"; do
        run=$((run + 1))
        sleep 3
        CRITERION_HOME="$out/$run" "${bench[@]}" -- \
            --exact "merkle_commit/$backend/$shape" --sample-size 30 \
            --warm-up-time 3 --measurement-time 5 --noplot
    done
}

gpu=metal_zero_copy_digests
run_block 2097152x16 cpu "$gpu"
run_block 131072x64  cpu "$gpu"
run_block 16384x16   cpu "$gpu"
run_block 262144x64  "$gpu" cpu
run_block 65536x64   "$gpu" cpu
run_block 1024x16    "$gpu" cpu
run_block 32768x64   cpu "$gpu"
run_block 2097152x16 "$gpu" cpu
)
```

</details>

## Limitations

- The M4 Pro runs included a [Metal completion check](https://github.com/srcmars/Zero-Knowledge-Proof-Acceleration/commit/592905a8736caf55eacf79437d8b062318cceaff) absent from `00898e4`.
- Timings remain exploratory because the [digest reader](../whir-p3-metal/src/gpu_dft.rs) wraps Metal memory in Rust vectors, violating [Rust’s allocation requirements](https://doc.rust-lang.org/std/vec/struct.Vec.html#method.from_raw_parts).

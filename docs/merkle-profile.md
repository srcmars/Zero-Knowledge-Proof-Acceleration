# Merkle commitments on Apple M4 Pro

- Rayon’s `no_work_found` appeared in most small-tree worker samples, while the leaf stage dominated large-tree samples.
- The kernel combining leaves and the first two parent levels accounted for a median 89% of active GPU time in fully sampled large-tree calls.

## Workload and baseline

- The [harness](../whir-p3-metal/benches/merkle_commit.rs#L24-L75) commits a seed-0 BabyBear matrix using seed-1 Poseidon2 and returns the root and tree for later openings.
- [Criterion 0.8.2](https://docs.rs/criterion/0.8.2/src/criterion/bencher.rs.html#245-276) excludes input cloning and output destruction with `PerIteration`.
- The table separates the [checked-in baseline](../results/merkle-m4-pro/README.md) from fresh controls and profiled runs (ms per commitment).

| Matrix | Backend | Baseline S1 · S2 | Unprofiled U · V | Profiled A · B |
| --- | --- | ---: | ---: | ---: |
| 1,024 × 16 | CPU | 0.361 · 0.356 | 0.363 · 0.366 | 0.427 · 0.429 |
| 2,097,152 × 16 | CPU | 82.754 · 85.053 | 76.693 · 81.719 | 78.476 · 80.510 |
| 2,097,152 × 16 | Metal | 32.765 · 33.329 | 30.428 · 30.350 | 30.586 · 30.532 |

- U/V and A/B are process medians, with A/B recorded under 1 kHz Samply or standard Metal System Trace.

## CPU

- Samply runs A and B recorded the sizes in opposite orders, with A first in each pair below.
- Table percentages use all stacks with a [positive CPU delta](https://github.com/mstange/samply/blob/bfe474f657eff5a752f9d0267053397f1add94ac/samply/src/mac/thread_profiler.rs#L133-L195) from the 14 Rayon workers in each run.
- We excluded warm-up, trimmed 50 ms per edge between Criterion’s `Collecting` and `Analyzing` messages and counted each matching stack once per filter.
- Percentages include callees and measure stack frequency, with no conversion to elapsed time.

| Rows × 16 | Worker samples | `no_work_found` | `execute` | Both Rayon frames | Leaves | Parents |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 68,600 · 68,796 | 77.5% · 77.7% | 27.1% · 27.1% | 12.5% · 12.4% | 5.0% · 5.0% | 4.2% · 4.1% |
| 2,097,152 | 62,417 · 63,749 | 9.7% · 9.4% | 92.6% · 92.9% | 2.8% · 2.8% | 62.2% · 64.8% | 26.8% · 24.5% |

- [`first_digest_layer`](../whir-p3-metal/p3-merkle-tree-patched/src/merkle_tree.rs#L374-L434) and [`merkle_tree::compress`](../whir-p3-metal/p3-merkle-tree-patched/src/merkle_tree.rs#L575-L612) never overlapped each other or `no_work_found` in these worker stacks.
- The leaf stage includes packing rows and unpacking the resulting digests.
- The two tree stages together accounted for 9.2% and 9.1% of small-case worker samples and 88.9% and 89.3% of large-case samples.
- [Rayon’s `no_work_found`](https://github.com/rayon-rs/rayon/blob/7af20d7692d5decbcb4adcaa079cd607e3e50814/rayon-core/src/sleep/mod.rs#L88-L106) can appear under `WorkerThread::execute`, so the two scheduling columns overlap.
- At 250 Hz, the two tree stages occupied 8.8–8.9% of small-tree and 85.7–87.6% of large-tree worker stacks in X/Y.
- The untimed input clone appeared in 214/897 and 210/902 large-tree main-thread stacks, with no resolved output drops.
- The innermost frame after `atos -i` was `swtch_pri` in 71.2% and 71.6% of small-tree worker samples.
- On the large tree, the leading worker self frames were the SIMD operations `vminq_u32`, `vqdmulhq_s32` and `vaddq_u32`.

### Arithmetic and memory

- [CPU Counters](https://developer.apple.com/documentation/xcode/addressing-cpu-bottlenecks) measured the large case in separate A/B runs for each mode.
- We weighted each worker’s per-interval fractions by user-mode cycles in the same interval, keeping complete intervals within the trimmed collection window.
- Performance cores accounted for 79–80% of worker cycles in both bottleneck modes, and all 14 workers ran on both core types.

| Worker metric | A | B |
| --- | ---: | ---: |
| Instruction Processing Bottleneck, share of sustainable instruction bandwidth lost | 56.4% | 58.0% |
| Executing, share of cycles | 97.9% | 94.6% |
| Execution Latency, share of cycles | 1.0% | 1.1% |
| Critical L1D Cache Miss, no micro-operations executed | 0.9% | 3.2% |
| Critical L1D Cache Miss While Executing | 0.2% | 1.0% |
| Non-Critical L1D Cache Miss | 0.1% | 0.1% |
| Speculative L1D load misses per 1,000 load micro-operations | 9.19 | 8.43 |
| Speculative L1D store misses per 1,000 store micro-operations | 25.70 | 27.26 |

- Instruction Processing Bottleneck averaged 60.0% and 61.3% on performance cores versus 42.5% and 45.0% on efficiency cores.
- `Executing` requires only one micro-operation to make progress with no L1 data cache miss on the oldest tracked access.
- The SIMD hotspots and limited stalling on critical L1 misses support investigating arithmetic throughput first, but cannot establish saturation or exclude memory latency.
- These modes did not measure DRAM bandwidth or explain why critical misses differed between runs.

<details>
<summary>Counter checks and limitations</summary>

- We matched `MetricTableForThread` rows by thread, timestamp, duration and core class, using the recorded cycle count for each interval.
- In B, intervals below 10,000 cycles made up 56.6% of worker intervals and 0.11% of worker cycles in Instruction Processing Bottlenecks.
- For the whole process in B, `xctrace show` reported 17.24% `Executing` against 68.51% unweighted and 94.46% cycle-weighted in the export.
- The discrepancy remains unexplained, so the table uses exported worker intervals only (94.6% for B).
- In a shorter window of the same run (9.511–9.911 s), the tool and unweighted export agreed within 0.02 percentage points for `Executing` (30,816 present values in 30,819 intervals).
- Treating missing metric entries as zero gave a total of 100% across the five cycle categories within rounding.
- See `analysis/short-window-checks.csv`, `analysis/counter-buckets.csv` and `export/docs.json` in the two bottleneck modes.

</details>

## Metal

- The [direct GPU case](../whir-p3-metal/src/gpu_dft.rs#L1987-L2034) bypasses CPU fallback, waits for the command and checks its completion status.
- Each [Metal System Trace](https://developer.apple.com/metal/tools/) run had 127 warm-up commands followed by 180 measured calls (frames 128–307).
- Across four runs, all 720 measured commands matched one submission, one active Compute interval at maximum GPU state and one completion.
- The table gives standard A/B medians in ms with shader sampling off.

| Run | Submission including encoding | Submission end to completion | Before GPU start | Active compute | After GPU end |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 0.058 | 30.366 | 4.450 | 25.786 | 0.119 |
| B | 0.056 | 30.324 | 4.388 | 25.786 | 0.132 |

- Each column is a separate median, and the three rightmost columns partition the post-submission interval per call.
- Thread Activity showed that the main thread was blocked throughout GPU work in all 360 detailed calls.
- Between submission end and completion, median blocked time outside active compute was 4.56 ms in A and 4.60 ms in B.
- The traces do not explain that delay.

### Shader intervals and copies

- We matched [sampled shader intervals](https://developer.apple.com/videos/play/wwdc2020/10605/?time=445) to commands by GPU submission ID and shader address.
- Shader medians use 177 calls in A (frames 128–304) and 175 in B (128–302), each with 20 disjoint intervals in `gpu-shader-profiler-interval`.
- The final three calls in A and five in B lacked shader records.
- [`poseidon2_hash4_compress3`](../whir-p3-metal/shaders/babybear_ntt.metal#L2494-L2513) combined leaves and two parent levels in 22.92 ms in both runs (median share of active compute, 88.9% in each).
- The [remaining 19 levels](../whir-p3-metal/src/gpu_dft.rs#L1133-L1154) used `poseidon2_merkle_compress` for a combined median of 2.26 ms per call in both runs.
- A median of 0.61 ms of active compute per call remained unattributed in each run.

![Run A, frame 187, showing CPU blocking overlapping GPU compute and an expanded view of the 19 parent intervals.](figures/merkle-metal-timing.png)

- The target process had no separate GPU copy (blit) interval.
- Each detailed call had a shared 128 MiB input-sized allocation.
- [The input wrapper](../whir-p3-metal/src/gpu_dft.rs#L2038-L2057) appeared with `new_buffer_with_bytes_no_copy` in two calls in detailed A and five in detailed B.
- We cannot rule out a second host copy inside `make_source_buffer` on unsampled calls.

### Correctness and limits

- Two separate checks on the same large input matched the CPU root, retained matrix and all 22 digest layers after a second GPU build.
- Both checks verified openings at rows 0, 1, 1,048,576 and 2,097,151 and rejected altered rows and paths (`env/parity-{1,2}.log`).
- The [digest reader](../whir-p3-metal/src/gpu_dft.rs#L1196-L1225) creates vectors from interior Metal buffer pointers that violate [Rust’s allocation requirements](https://doc.rust-lang.org/std/vec/struct.Vec.html#method.from_raw_parts).
- The GPU findings therefore remain exploratory.

## Questions for the literature review

- How does the amount of work per Rayon task change the cost of building a small tree?
- How do published Poseidon2 implementations measure instruction dependencies and SIMD throughput?
- How do GPU tree builders distinguish buffer preparation from the delay before the first kernel?


## Capture conditions

- We profiled [`649f55b`](https://github.com/srcmars/Zero-Knowledge-Proof-Acceleration/commit/649f55b857b476e01b9e3e59cff7152bc25b85a1) on 1 January 2027 on an M4 Pro with 10 performance cores, four efficiency cores, 20 GPU cores and 24 GiB of memory.
- We used macOS 27.3.1 (26C91), Xcode and `xctrace` 27.3 (27C47), Samply 0.13.1 and Rust/Cargo 1.93.0.
- The measured Merkle path matches [baseline `863ba5c`](https://github.com/srcmars/Zero-Knowledge-Proof-Acceleration/commit/863ba5c8db31a2942bb0986286c7ed1c490971ac) with the [harness from `00898e4`](https://github.com/srcmars/Zero-Knowledge-Proof-Acceleration/commit/00898e40105d1bf54474f4a6e0b6c0985f6c58a8).
- We added [debug symbols](https://github.com/mstange/samply#turn-on-debug-info-for-full-stacks) and kept the [baseline lockfile](../results/merkle-m4-pro/Cargo.lock), native CPU target, thin LTO and one codegen unit.
- `dsymutil` lacked debug information for `alloca.o`, and we retained unresolved self samples (at most 2.1% of A/B worker samples).
- `pmset -g batt` reported AC power, 70% battery and no charging before and after every capture.
- Thermal pressure stayed nominal, the highest PMU sensor reading was 74.91 °C and `GPU_CLTM` recorded no limiting.
- Direct CPU throttle status was unavailable, and IORegistry readings could not attribute GPU activity to individual processes.
- With the displays asleep, Metal System Trace showed no other active GPU intervals between the first measured submission and final completion in any run.
- In large CPU runs V and Y, the ten busiest background processes averaged 39.4% and 25.7% of one core during collection.
- Across the four GPU captures this ranged from 29.1% to 82.5%, including Instruments services.

## Profile data

- [CPU counts](../results/merkle-m4-pro/profiling/cpu.csv) use separate main and worker sample totals for each capture.
- [Metal timings](../results/merkle-m4-pro/profiling/metal.csv) give per-call medians in µs, with blank blocking fields where Thread Activity was off.
- [Shader timings](../results/merkle-m4-pro/profiling/shaders.csv) use calls with all 20 intervals present and disjoint.
- [CPU counters](../results/merkle-m4-pro/profiling/counters.csv) report the cycle-weighted worker percentages and miss rates from separate runs.

## Local evidence

- Raw files are under `~/merkle-results/instruments-649f55b-zpmCAse3/captures/<run>-<tool>-<backend>-<shape>/`.
- Every run has `command.json` and logs, and profiled runs also have a recording.
- Full Samply runs include `main.svg` and `rayon.svg`.
- For A/B at 1 kHz, `rayon-compact.svg` hides frames narrower than 0.05%.
- The figure uses the complete call with the smallest summed relative deviation from the submission, post-submission and compute medians.
- The `tools/` directory beside `captures/` contains the stack filters, trace parsers and plotting code.

| Check | Files under `~/merkle-results/instruments-649f55b-zpmCAse3/analysis/` |
| --- | --- |
| Commands, conditions and run medians | `provenance.csv`, `boundaries.csv`, `conditions.csv`, `diagnostic-only.csv` |
| CPU windows, stacks and self samples | `windows.csv`, `threads.csv`, `cpu-counts.csv`, `self.csv` |
| Counter windows, cycles and core classes | `counter-window.csv`, `counter-overview.csv`, `metrics.csv` |
| GPU intervals, states and blocking | `metal.csv`, `states.csv`, `blocked-summary.csv`, `buffer-evidence.csv` |
| Shader coverage, medians and figure | `raw-coverage.csv`, `raw-shader-stats.csv`, `timeline.json` |

<details>
<summary>Reproduce the captures</summary>

- Start from the repository root with the local Rust cache and Instruments settings in `$lab/env`.
- We checked power and thermal pressure before and after each run.
- We sampled `ps` and `ioreg` every two seconds starting at least four seconds before launch.
- Use `args=(--profile-time 1)` for smoke tests and a fresh output directory for each repeat.
- Enable Record Waiting Threads in Metal System Trace and save a second template with Shader Timeline enabled.
- Use the default GPU performance state and no counter set, with Thread Activity added by the detailed command.
- Repeat with `shape=1024x16` for the small CPU case and `--rate 250` for both CPU checks.
- CPU Counters used CPU Bottlenecks, Instruction Processing Bottlenecks and L1D Cache Metrics in separate guided runs (EL0, high-frequency sampling off).
- For an unprofiled control, run `"$bin" --bench --exact "$cpu" "${args[@]}"` or substitute `"$gpu"`.

```bash
lab=~/merkle-results/instruments-649f55b-zpmCAse3
out=$(mktemp -d)
pmset -g batt
pmset -g therm
xcrun xctrace list templates | grep -E '^CPU Counters$|^Metal System Trace$'
rust_dir="$HOME/Documents/zero_knowledge_proof/Zero-Knowledge-Proof-Acceleration/profiling/rust"
export CARGO_HOME="$rust_dir/cargo" RUSTUP_HOME="$rust_dir/rustup" PATH="$rust_dir/cargo/bin:$HOME/.cargo/bin:$PATH"
samply --version
rev=649f55b857b476e01b9e3e59cff7152bc25b85a1
git archive "$rev" whir-p3-metal results/merkle-m4-pro/Cargo.lock | tar -xf - -C "$out"
cd "$out/whir-p3-metal"
cp ../results/merkle-m4-pro/Cargo.lock .
export CARGO_TARGET_DIR="$out/target" CARGO_PROFILE_BENCH_DEBUG=2 RUSTFLAGS=-Ctarget-cpu=native
export RAYON_NUM_THREADS=14 MallocNanoZone=0 CRITERION_HOME="$out/criterion"
unset WHIR_GPU_MAX_LOG_N WHIR_GPU_MAX_TOTAL_BYTES CARGO_ENCODED_RUSTFLAGS CRITERION_DEBUG RAYON_RS_NUM_CPUS
cargo +1.93.0 bench --locked --offline --features gpu-metal,cli --bench ntt --bench merkle_commit --no-run
bin=$(find "$CARGO_TARGET_DIR/release/deps" -type f -name "merkle_commit-*" -perm +111)
dsymutil "$bin"
shape=2097152x16
args=(--sample-size 30 --warm-up-time 3 --measurement-time 5 --noplot)
cpu="merkle_commit/cpu/$shape"
gpu="merkle_commit/metal_zero_copy_digests/$shape"
samply record --save-only --unstable-presymbolicate --rate 1000 -o "$out/cpu.json.gz" -- \
  "$bin" --bench --exact "$cpu" "${args[@]}"
trace() {
  local label=$1 template=$2 case_id=$3
  shift 3
  xcrun xctrace record --template "$template" "$@" --time-limit 60s --target-stdout - \
    --env RAYON_NUM_THREADS=14 --env MallocNanoZone=0 --env CRITERION_HOME="$out/$label" \
    --output "$out/$label.trace" --launch -- "$bin" --bench --exact "$case_id" "${args[@]}"
}
trace gpu "Metal System Trace" "$gpu" --recording-options "$lab/env/metal.json"
trace detail "$lab/env/Metal-Shader-Samples.tracetemplate" "$gpu" --instrument "Thread Activity"
trace core "CPU Counters" "$cpu"
for mode in processing l1data; do
  trace "$mode" "CPU Counters" "$cpu" --recording-options "$lab/env/$mode.json"
done
```

</details>

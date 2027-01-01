# Forward BabyBear NTT on Apple M4 Pro

- The main thread waited for bit reversal in about half its samples at four columns and just over a third at 16.
- At four columns the GPU was active for about 55% less time, while the median time from submission end to completion fell by 17–23%.

## Workload and baseline

- The [PR #17 harness](../whir-p3-metal/benches/ntt.rs#L12-L52) runs one forward number-theoretic transform per column of a seed-0 BabyBear matrix with 16,384 rows.
- [Criterion 0.8.2](https://docs.rs/criterion/0.8.2/src/criterion/bencher.rs.html#245-276) times each `LargeInput` batch after input cloning and before output destruction.
- [Baseline S1 and S3](../results/ntt-m4-pro/README.md) measured 281.8 and 270.4 µs on CPU and 193.0 and 195.0 µs on Metal at 16 columns.
- At 16 columns, fresh unprofiled runs U/V gave medians of 272–292 µs on CPU and 194–197 µs on Metal.
- Profiled medians were 325–327 µs under Samply D/R and 238–245 µs in Metal traces C/D.
- `ApplicationsStorageExtension` ran during CPU control V and `mediaanalysisd` during repeat W (278 µs), so these comparisons cannot isolate profiler overhead.

## CPU

- Samply runs D and R recorded the widths in opposite orders at 1 kHz after `loginwindow` activity in C.
- Each pair below gives D then R, counting [stacks with a positive CPU delta](https://github.com/mstange/samply/blob/bfe474f657eff5a752f9d0267053397f1add94ac/samply/src/mac/thread_profiler.rs#L133-L195) separately for the main thread and 14 pooled Rayon workers.
- To exclude initial setup and warm-up, we used the interval from Criterion’s `Collecting` to `Analyzing` messages, trimmed by 50 ms per edge.
- Inclusive counts include callees, while self counts use the innermost frame after `atos -i` expands inlined calls.
- Each stack counts once per filter, so these shares describe sampled activity and cannot predict elapsed-time savings.

| Columns | Main samples | Bit reversal | Worker samples | `no_work_found` | Butterfly, inclusive | Butterfly, self |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 4,950 · 4,968 | 36.4% · 35.2% | 69,300 · 69,552 | 71.6% · 71.3% | 9.2% · 9.3% | 5.4% · 5.3% |
| 4 | 4,962 · 4,946 | 50.6% · 51.7% | 69,467 · 69,244 | 76.2% · 76.4% | 4.0% · 4.1% | 2.0% · 2.1% |

- Over 99% of main-thread [bit-reversal stacks at `radix_2_small_batch.rs:188`](https://github.com/Plonky3/Plonky3/blob/090b134a7e4f73191dad8849c410fcc38967a814/dft/src/radix_2_small_batch.rs#L185-L189) ended in `__psynch_cvwait` while waiting for parallel row swaps.
- [`no_work_found`](https://github.com/rayon-rs/rayon/blob/7af20d7692d5decbcb4adcaa079cd607e3e50814/rayon-core/src/sleep/mod.rs#L88-L106) and `WorkerThread::execute` appeared together in 17.8–18.0% of D/R worker samples.
- At 16 columns, the yield function `swtch_pri` accounted for 67.4% and 67.1% of worker self samples.
- Butterfly counts refer to [`DitButterfly::apply_to_rows`](https://github.com/Plonky3/Plonky3/blob/090b134a7e4f73191dad8849c410fcc38967a814/dft/src/butterflies.rs#L190-L203).
- At 16 columns, [input cloning](../whir-p3-metal/benches/ntt.rs#L22-L28) appeared in 212/4,950 main stacks in D and 225/4,968 in R.
- Seven stacks in D and six in R showed output destruction, also outside the Criterion timer.
- At 250 Hz, X/Y reproduced the shift in bit-reversal share from 35.8–38.1% to 49.3–52.0% with `textunderstandingd` and `mediaanalysisd` active during X.

## Metal

- The [strict path](../whir-p3-metal/benches/ntt.rs#L32-L52) checks one full result against the CPU and stops on failure.
- We expected one command per measured iteration and matched process, submission order, frame, encoder and completion records.
- Taking the final `sum(iters)` commands excluded the initial correctness check and warm-up.
- Each pair gives [Metal System Trace](https://developer.apple.com/metal/tools/) medians in µs for C then D, with shader sampling off.
- Submission includes encoding, and active compute counts the union of each command’s active Compute intervals.

| Columns | Matched / measured | Submission | Active compute | Submission end to completion | Time outside compute |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 17,668/17,670 · 17,670/17,670 | 9.0 · 9.2 | 72.4 · 71.9 | 219.5 · 204.1 | 146.5 · 131.2 |
| 4 | 25,110/25,110 · 23,250/23,250 | 9.6 · 9.6 | 32.5 · 32.5 | 169.0 · 168.6 | 131.1 · 132.7 |

- We removed overlapping compute from each submission-end-to-completion interval before taking the median.
- Run C at 16 columns lacked submission data for frame 33,475 and a GPU interval for frame 33,743.
- In D at 16 columns, the median time per call fell 5.4% from the first ten Criterion samples to the last ten while `corespotlightd` was active.
- Repeat R matched all 18,600 calls, with medians of 72.5 µs active and 220.0 µs from submission end to completion.
- At 16 columns, 213 active compute intervals in C, 1,001 in D and 1,026 in R fell entirely within the minimum GPU performance state.
- Their medians were 308, 133 and 309 µs respectively, versus about 72 µs at maximum state in each run.
- The traces cannot explain why the state changed or why the minimum-state medians differed.

### Where the main thread waited

- In detailed traces E/F, all 87,885 matched GPU intervals fell inside main-thread blocking.
- Of the blocked time between submission end and completion, 64.1–64.3% fell outside compute at 16 columns and 78.8–79.2% at four (per-run medians).
- In E at 16 columns, 835 of 839 [wait stacks](../whir-p3-metal/src/gpu_dft.rs#L2139-L2142) appeared within 10 µs after a completion marker, so we used Thread Activity to measure blocking.

### Shader intervals and copies

- The largest [sampled interval](https://developer.apple.com/videos/play/wwdc2020/10605/?time=445) usually belonged to `bb_dif_shared_bitrev_xl`, which combines butterfly stages and bit reversal.
- Its E/F medians across calls with a contained interval were 52.0–52.1 µs at 16 columns and 19.5 µs at four.
- The summary track missed some intervals, so we matched raw shader addresses and GPU submission IDs.
- In E at 16 columns we linked [`bb_buf_copy` and `bb_dif_r2`](../whir-p3-metal/src/gpu_dft.rs#L2580-L2590) to 18,596 of 18,600 calls.
- `bb_buf_copy` moves the wrapped input into GPU scratch space before the radix‑2 stage.
- Excluding 5,995 copy estimates that began before active compute left 12,601 contained intervals with a median of 2.75 µs.
- In F at the same width, the median was 2.83 µs across 11,624 contained copy intervals.
- Shader samples can overlap or miss short dispatches, and this example shows a near-median call with all three visible.

![Submission, main-thread blocking, active GPU execution and sampled shader intervals for frame 28,814 in run E.](figures/ntt-metal-timing.png)

## Questions for the literature review

- How do parallel NTTs distribute row swaps and synchronisation as the batch narrows?
- Which measurements separate driver work, queue delays and thread wake-up in short GPU transforms?

## Capture conditions

- We profiled [`649f55b`](https://github.com/srcmars/Zero-Knowledge-Proof-Acceleration/commit/649f55b857b476e01b9e3e59cff7152bc25b85a1) on 1 January 2027 on an M4 Pro with 10 performance cores, four efficiency cores, 20 GPU cores and 24 GiB of memory.
- We used macOS 27.3.1 (26C91), Xcode and `xctrace` 27.3 (27C47), Samply 0.13.1 and Rust/Cargo 1.93.0.
- The harness and transform match [baseline revision `6c2e028`](https://github.com/srcmars/Zero-Knowledge-Proof-Acceleration/commit/6c2e0287e8a6e254d2c2b68a31a711525c6028bf).
- We added [debug symbols](https://github.com/mstange/samply#turn-on-debug-info-for-full-stacks) and kept the [baseline lockfile](../results/ntt-m4-pro/Cargo.lock), native CPU target, thin LTO and one codegen unit.
- `dsymutil` lacked debug information for `alloca.o`, and we retained unresolved self samples (under 1.4% of D/R worker samples).
- `pmset -g batt` reported AC power, 70% battery and no charging before and after every capture.
- Thermal pressure stayed nominal, the highest PMU sensor reading was 72.03 °C and `GPU_CLTM` recorded no limiting.
- Direct CPU throttle status was unavailable, and IORegistry sometimes read zero during confirmed GPU activity.
- Metal System Trace showed other processes active on the GPU for 5.7–6.8% of the measured windows in A/B, so we repeated with the displays asleep.
- Other processes used less than 0.022% of the measured Metal windows in C–F and R.

## Profile data

- [CPU counts](../results/ntt-m4-pro/profiling/cpu.csv) use separate main and worker sample totals for each capture.
- [Metal timings](../results/ntt-m4-pro/profiling/metal.csv) give per-call medians in µs, with blank blocking fields where Thread Activity was off.
- [Shader timings](../results/ntt-m4-pro/profiling/shaders.csv) use calls with a contained interval for each shader, so coverage varies by shader.
- [GPU states](../results/ntt-m4-pro/profiling/states.csv) group matched calls by the state covering the full compute interval.

## Local evidence

- Raw files are under `~/ntt-results/instruments-649f55b-cei1Re9o/captures/<run>-<tool>-<backend>-<shape>/`.
- Every run has `command.json` and logs, and profiled runs also have a recording.
- Full Samply runs include `main.svg` and `rayon.svg`.
- For D/R at 1 kHz, `rayon-compact.svg` hides frames narrower than 0.05%.
- The figure uses the complete call with the smallest summed relative deviation from the submission, post-submission and compute medians.
- The `tools/` directory beside `captures/` contains the stack filters, trace parsers and plotting code.

| Check | Files under `~/ntt-results/instruments-649f55b-cei1Re9o/analysis/` |
| --- | --- |
| Commands, conditions and run medians | `provenance.csv`, `boundaries.csv`, `conditions.csv`, `diagnostic-only.csv` |
| CPU windows, stacks and self samples | `windows.csv`, `threads.csv`, `cpu-counts.csv`, `self.csv` |
| GPU intervals, states and blocking | `metal.csv`, `states.csv`, `blocked-summary.csv`, `wait.csv` |
| Shader coverage, medians and figure | `raw-coverage.csv`, `raw-shader-stats.csv`, `timeline.json` |

<details>
<summary>Reproduce the captures</summary>

- Start from the repository root with the local Rust cache and Instruments settings in `$lab/env`.
- We checked power and thermal pressure before and after each run.
- We sampled `ps` and `ioreg` every two seconds starting at least four seconds before launch.
- Use `args=(--profile-time 1)` for smoke tests and a fresh output directory for each repeat.
- Enable Record Waiting Threads in Metal System Trace and save a second template with Shader Timeline enabled.
- Use the default GPU performance state and no counter set, with Thread Activity added by the detailed command.
- Repeat in fresh directories for `shape=16384x4` and at `--rate 250` for the CPU check.
- For an unprofiled control, run `"$bin" --bench --exact "$cpu" "${args[@]}"` or substitute `"$gpu"`.

```bash
lab=~/ntt-results/instruments-649f55b-cei1Re9o
out=$(mktemp -d)
pmset -g batt
pmset -g therm
xcrun xctrace list templates | grep -E '^CPU Counters$|^Metal System Trace$'
rust_dir="$HOME/Documents/zero_knowledge_proof/Zero-Knowledge-Proof-Acceleration/profiling/rust"
export CARGO_HOME="$rust_dir/cargo" RUSTUP_HOME="$rust_dir/rustup" PATH="$rust_dir/cargo/bin:$HOME/.cargo/bin:$PATH"
samply --version
rev=649f55b857b476e01b9e3e59cff7152bc25b85a1
git archive "$rev" whir-p3-metal results/ntt-m4-pro/Cargo.lock | tar -xf - -C "$out"
cd "$out/whir-p3-metal"
cp ../results/ntt-m4-pro/Cargo.lock .
export CARGO_TARGET_DIR="$out/target" CARGO_PROFILE_BENCH_DEBUG=2 RUSTFLAGS=-Ctarget-cpu=native
export RAYON_NUM_THREADS=14 MallocNanoZone=0 CRITERION_HOME="$out/criterion"
unset WHIR_GPU_MAX_LOG_N WHIR_GPU_MAX_TOTAL_BYTES CARGO_ENCODED_RUSTFLAGS CRITERION_DEBUG RAYON_RS_NUM_CPUS
cargo +1.93.0 bench --locked --offline --features gpu-metal,cli --bench ntt --bench merkle_commit --no-run
bin=$(find "$CARGO_TARGET_DIR/release/deps" -type f -name "ntt-*" -perm +111)
dsymutil "$bin"
shape=16384x16
args=(--sample-size 30 --warm-up-time 3 --measurement-time 5 --noplot)
cpu="ntt/cpu/$shape"
gpu="ntt/metal/$shape"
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
```

</details>

# Forward BabyBear NTT profile on Apple M4 Pro

- **CPU bit reversal** took about 100 µs at both widths.
  Its median share of transform time rose from 37–38% at 16 columns to 53–54% at four.
- **Metal execution** on the GPU occupied 41–42% of the host wait at 16 columns and 25–26% at four (median per call).

## Unprofiled baseline

The [benchmark from PR #17](https://github.com/srcmars/Zero-Knowledge-Proof-Acceleration/pull/17) applies one forward number-theoretic transform (NTT) per column of a 16,384-row matrix.

- Both backends use owned clones of the same seed-0 matrix.
  [Criterion 0.8.2](https://docs.rs/criterion/0.8.2/src/criterion/bencher.rs.html#245-276) excludes cloning and output destruction with `LargeInput`.
- The [Metal benchmark](../whir-p3-metal/benches/ntt.rs#L31-L52) checks the full result against the CPU once before timing.
  Errors stop the run without retry or CPU fallback.

The [baseline](../results/ntt-m4-pro/README.md) reports medians of process medians in µs per matrix.
A power-log query overlapped S2, so we compare S1 and S3.

| Columns | S1 CPU | S1 Metal | S3 CPU | S3 Metal |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 281.8 | 193.0 | 270.4 | 195.0 |
| 4 | 190.5 | 139.7 | 188.0 | 144.5 |

## CPU

The [Plonky3 transform](https://github.com/Plonky3/Plonky3/blob/090b134a7e4f73191dad8849c410fcc38967a814/dft/src/radix_2_small_batch.rs#L140-L189) ends with [8,128 row swaps](https://github.com/Plonky3/Plonky3/blob/090b134a7e4f73191dad8849c410fcc38967a814/matrix/src/util.rs#L36-L56) for both 64-byte and 16-byte rows.
Timing these swaps includes scheduling and synchronisation.

CPU (E–H) and Metal (P–S) ranges span four process medians per width.
We computed ratios per call.
Medians need not add up.

| Columns | NTT setup and outer layers (µs) | Within blocks (µs) | Bit reversal (µs) | Bit reversal / call |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 100.8–104.3 | 65.2–69.6 | 100.3–107.1 | 37.1–37.7% |
| 4 | 36.6–37.6 | 46.5–47.6 | 97.1–103.0 | 53.2–53.8% |

### Samply results for 16 columns (A–D)

*Self* counts stacks ending at a frame.
*Inclusive* counts stacks containing it.

- Samply found `reverse_matrix_index_bits` (`radix_2_small_batch.rs:188`) in 34.5–38.2% of main-thread stacks.
  In A, 1,824 of those 1,836 stacks ended in `__psynch_cvwait`.
- Across 14 Rayon workers, [`no_work_found`](https://github.com/rayon-rs/rayon/blob/7af20d7692d5decbcb4adcaa079cd607e3e50814/rayon-core/src/sleep/mod.rs#L88-L106) appeared in 72.0–75.8% of stacks.
  The yield call `swtch_pri` accounted for 67.6–71.2% (self).
- [`DitButterfly::apply_to_rows`](https://github.com/Plonky3/Plonky3/blob/090b134a7e4f73191dad8849c410fcc38967a814/dft/src/butterflies.rs#L190-L203) accounted for 4.7–5.9% of worker samples (self) and 7.9–9.4% (inclusive).

These shares overlap and cannot measure idle capacity.
A worker may finish work between samples and be waiting when sampled.

## Metal

At 16 columns, 85.6–86.0% of main-thread stacks included [`wait_until_completed`](../whir-p3-metal/src/gpu_dft.rs#L2139-L2142) (A/B).
Without [Metal System Trace](https://developer.apple.com/documentation/xcode/metal-developer-workflows), we timed host calls and recorded [GPU timestamps](https://developer.apple.com/documentation/metal/mtlcommandbuffer/gpustarttime) in a separate build.

| Columns | Host `commit` (µs) | Host wait (µs) | GPU interval (µs) | Wait outside GPU interval (µs) |
| ---: | ---: | ---: | ---: | ---: |
| 16 | 1.38–1.71 | 176.0–181.4 | 72.0–72.6 | 103.3–107.6 |
| 4 | 1.46–1.50 | 123.1–131.5 | 31.4–31.6 | 91.5–98.5 |

- All 209,715 commands succeeded.
  Each GPU interval fell inside its host wait.
  We subtracted GPU time per call but could not isolate queueing or wake-up costs.
- [Driver scheduling](https://developer.apple.com/documentation/metal/mtlcommandbuffer/kernelstarttime) overlapped GPU execution in 505 calls.
- Every input used shared memory without host staging.
  The [encoder](../whir-p3-metal/src/gpu_dft.rs#L2579-L2589) still issued [`bb_buf_copy`](../whir-p3-metal/shaders/babybear_ntt.metal#L60) (1 MiB at width 16, 256 KiB at width 4), then `bb_dif_r2` and `bb_dif_shared_bitrev_xl`.
- Counters supported [stage boundaries](https://developer.apple.com/documentation/metal/sampling-gpu-data-into-counter-sample-buffers) only (`env/capabilities.txt`).
  Individual kernel costs, bandwidth and cache behaviour remain unknown.

![GPU execution falls inside the host wait. Runs P, Q and S contain sample medians near 310 µs.](figures/ntt-metal-timing.png)

**Figure 1. Metal at 16 columns.** Panel A shows call 4,802 in P (`intervals.bin`, record 21,186).
In panel B, median GPU time per Criterion sample reached about 310 µs in P, Q and S (`probe-samples.csv`).
In Q, a GPU power state change coincided with the slowdown.
The readings cannot establish its cause.

## Questions for the literature review

- How does row width affect synchronisation in parallel bit reversal?
- How do short GPU transforms amortise submission and completion costs?
- Which studies separate host latency from GPU execution and control for power state?

<details>
<summary>Build and capture commands</summary>

- 29 December 2026, Mac16,8, M4 Pro, 10 performance and 4 efficiency cores, 20 GPU cores, 24 GiB.
- macOS 27.3.1 (26C91), AC power, power mode 0, 4K at 120 Hz.
- Rust and Cargo 1.93.0, Rayon Core 1.13.0, Samply 0.13.1, Apple Command Line Tools 27.3.
- Same NTT benchmark as baseline `6c2e028`, thin LTO, one codegen unit, [full debug information](https://github.com/mstange/samply#turn-on-debug-info-for-full-stacks).
- One process per case, 3 s recovery, 3 s minimum warm-up, 5 s measurement target, 30 samples.

Run from the repository root with Rust and Samply on `PATH`.
Set `width=4` for the second shape.

```sh
rev=649f55b857b476e01b9e3e59cff7152bc25b85a1
out=$(mktemp -d)
git archive "$rev" whir-p3-metal results/ntt-m4-pro/Cargo.lock | tar -xf - -C "$out"
cd "$out/whir-p3-metal"
cp ../results/ntt-m4-pro/Cargo.lock .
export CARGO_HOME="$out/cargo" CARGO_TARGET_DIR="$out/target"
export CARGO_PROFILE_BENCH_DEBUG=2 RUSTFLAGS=-Ctarget-cpu=native
export RAYON_NUM_THREADS=14 MallocNanoZone=0
cargo bench --locked --features gpu-metal,cli --bench ntt --no-run
bench=$(find "$CARGO_TARGET_DIR/release/deps" -type f -name 'ntt-*' -perm +111)
dsymutil "$bench"
width=16
for backend in cpu metal
do
  export CRITERION_HOME="$out/$backend-$width"
  sleep 3
  samply record --save-only --unstable-presymbolicate --rate 1000 \
    -o "$out/$backend-$width.json.gz" -- "$bench" --bench --exact \
    "ntt/$backend/16384x$width" --sample-size 30 --noplot
done
```

[`xctrace` requires full Xcode](https://developer.apple.com/documentation/xcode/installing-the-command-line-tools).
This command failed before launch (`validation/xctrace.log`).

```sh
xcrun xctrace record --template 'Metal System Trace' --output "$out/ntt.trace" \
  --launch -- "$bench" --bench --exact ntt/metal/16384x16 --sample-size 30 --noplot
```

</details>

<details>
<summary>Local evidence and validation</summary>

The timing breakdowns and figure require the local archive.
Rerun all 36 processes from the repository root on this Mac (Python 3.14.2, NumPy 2.4.4, Matplotlib 3.10.8).

```sh
data="$HOME/ntt-results/profile-649f55b-YUWBQfCG"
bash "$data/tools/repeat.sh" "$PWD"
```

- `captures/<run>-<width>-<backend>-<mode>/` contains `command.json`, profiles and logs.
- `env/versions.txt` lists tool versions and executable hashes.
- See `analysis/` for A–D (`cpu-shares.csv`), E–H (`phase-stats.csv`) and P–S (`probe-stats.csv`).
- Redraw the figure with `python3 "$data/tools/figure.py"`.

### Sample selection

- `tools/frames.py` resolved inline frames with `atos -i` and a matching dSYM.
  `dsymutil` reported a missing temporary `alloca.o` (`env/dsym.log`).
  `tools/flames.py` rendered `main.svg` and `rayon.svg` with [FlameGraph](https://github.com/brendangregg/FlameGraph).
- We counted each stack with a positive [thread CPU delta](https://github.com/mstange/samply/blob/samply-v0.13.1/samply/src/mac/thread_profiler.rs#L125-L185) once, trimming 50 ms from each end of Criterion collection.
  In `A-16-cpu-1000` (6.341–11.154 s), 4,617 of 4,812 main stacks included the transform, 186 the clone and 5 the output drop (`cpu-counts.csv`).
- In `tools/`, `phase_probe.py` and `metal_probe.py` added `CLOCK_UPTIME_RAW` timestamps to private source copies.
  `intervals.py` kept the last `sum(iters)` calls from `phases.bin` and `intervals.bin`, excluding warm-up and the Metal precheck.
  Each window matched `events.jsonl` within 5 ms.

### Checks and limitations

- CPU medians at 16 columns (`environment.csv`) varied with sampling rate and run order.
  - A/B, 1,000 Hz on both backends, 336–363 µs.
  - C/D, 250 Hz on CPU, 298–301 µs.
  - U/V, no sampling, 275–288 µs.
- In Q, GPU medians and the distribution of active time across power states changed together (`device-seconds.csv`).
  - 0.74–1.77 s into collection, 72.1 µs, 100% in P15.
  - 3.85–4.89 s, 310.6 µs, 97.8% in P1.
- All 345 thermal readings were nominal (peak PMU 72.83 °C).
  Background processes remained active and CPU throttle data were unavailable.
- We retained F (4 columns) and P (16 columns) despite median latency drops of 38.3% and 58.5% between the first and last ten Criterion samples.
- A four-case rebuild (`~/ntt-results/repeat-649f55b-qP5iFQvy/`) reproduced the 16-column bit-reversal share (37.35%) and GPU median (72.5 µs).
  The median host wait was 186.4 µs, above all four primary medians.

</details>

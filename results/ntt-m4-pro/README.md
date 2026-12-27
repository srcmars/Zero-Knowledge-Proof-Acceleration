# Forward NTT latency on Apple M4 Pro

Metal was faster in 29 of 30 CPU–Metal pairs across three sessions.
This baseline measures warm calls on one Mac, with one forward BabyBear transform per column of a 16,384-row matrix.

After a power-log query overlapped one run in S2, we repeated the full session as S3.
The table compares S1 and S3, where Metal was faster in all 20 pairs.

| Columns | S1 CPU (ms) | S1 Metal (ms) | S1 ratio | S3 CPU (ms) | S3 Metal (ms) | S3 ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 0.1905 | 0.1397 | 1.36× | 0.1880 | 0.1445 | 1.30× |
| 8 | 0.2350 | 0.1498 | 1.57× | 0.2319 | 0.1522 | 1.52× |
| 12 | 0.2541 | 0.1823 | 1.39× | 0.2544 | 0.1882 | 1.35× |
| 16 | 0.2818 | 0.1930 | 1.46× | 0.2704 | 0.1950 | 1.39× |

Ratios divide the unrounded CPU median by the Metal median.
For each backend and session, we took the median of four process medians at width 16 and two at each other width.
Pooling all process medians by backend and width, including S2, gives CPU/Metal ratios of 1.32×, 1.54×, 1.37× and 1.40× at widths 4, 8, 12 and 16 respectively.

## Variation and limits

- Absolute drift exceeded 5% in 3 of 20 runs in S1, 1 in S2 and 0 in S3, comparing the first and last ten samples.
- S2 run 15 overlapped a monitoring query (`pmset -g log`) that used nearly one CPU core.
  At width 12, Metal latency rose from 0.1830 to 0.4589 ms as mean active GPU frequency fell from 1,570 to 503 MHz.
  The S2 width-12 ratio was 0.78×.
  The logs do not establish the cause of the frequency drop.
- Median latency fell by 23% and 28% within the first two width-16 CPU runs in S1.
  The last two changed by less than 1%.
- WindowServer and WebKit remained active.
  Background activity averaged 203% of one CPU core during S3 run 7.
- All 816 thermal readings were nominal, with a peak PMU sensor reading of 74.35 °C.
- `GPU_CLTM` showed no limiting.
  Direct CPU throttle status was unavailable.

## Run conditions

- 27 December 2026 on AC power, Mac16,8, 14 CPU cores, 20 GPU cores, 24 GiB, macOS 27.3.1.
- One [benchmark build](https://github.com/srcmars/Zero-Knowledge-Proof-Acceleration/commit/6c2e0287e8a6e254d2c2b68a31a711525c6028bf) used Rust 1.93.0, Criterion 0.8.2, [Cargo.lock](Cargo.lock), `gpu-metal,cli` and `RUSTFLAGS=-Ctarget-cpu=native`.
- All sessions used `RAYON_NUM_THREADS=14`, `MallocNanoZone=0` and Criterion’s `LargeInput`.
- Each [Metal case](../../docs/ntt-benchmark.md) checked its full output against the CPU before timing.
  Times include Metal submission, completion and any copies within the transform.
  Both paths exclude input cloning and output destruction.
- Each case ran in a fresh process after 3 s of recovery, with 3 s of warm-up, a 5 s measurement target and 30 samples.
- S1 tested widths 16, 8, 4, 12 and 16 in order.
  Blocks 1 and 3 ran CPU, Metal, Metal, CPU. Blocks 2, 4 and 5 ran Metal, CPU, CPU, Metal.
  S2 and S3 reversed the backend order within each block.

## Data

All 60 processes and 1,800 samples are retained, including S2.
Join [runs.csv](runs.csv) and [samples.csv](samples.csv) on `session` and `run`.
Each sample reports average time per matrix (`elapsed_ns / iterations`).
Criterion timed one to three calls per batch.
The 95% bootstrap intervals describe each process median over 30 samples.
They do not quantify uncertainty in the CPU/Metal ratios.
Thermal summaries include one-second intervals wholly within each process, including warm-up.
Clock estimates use time spent in each active frequency state.
Background CPU usage averages the CPU shares summed across the ten busiest processes every 3 s, omitting the benchmark from the sum.
100% represents one core.
The `power_log_overlap` flag identifies S2 run 15.

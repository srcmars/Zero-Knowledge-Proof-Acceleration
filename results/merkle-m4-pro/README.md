# Merkle commitment latency on Apple M4 Pro

Direct Metal calls had lower median latency for all five synthetic WHIR shapes in both sessions (S1 and S2).
The CPU was faster for the 1,024 × 16 control, which normally uses the CPU fallback.

| Rows × columns | S1 CPU (ms) | S1 Metal (ms) | S1 ratio | S2 CPU (ms) | S2 Metal (ms) | S2 ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,097,152 × 16 | 82.754 | 32.765 | 2.53× | 85.053 | 33.329 | 2.55× |
| 262,144 × 64 | 33.002 | 12.125 | 2.72× | 32.235 | 12.110 | 2.66× |
| 131,072 × 64 | 15.642 | 6.816 | 2.29× | 16.486 | 6.876 | 2.40× |
| 65,536 × 64 | 8.307 | 4.219 | 1.97× | 8.346 | 4.242 | 1.97× |
| 32,768 × 64 | 4.532 | 2.622 | 1.73× | 4.488 | 2.649 | 1.69× |
| 16,384 × 16 | 1.286 | 1.207 | 1.06× | 1.298 | 1.209 | 1.07× |
| 1,024 × 16 | 0.361 | 1.063 | 0.34× | 0.356 | 1.051 | 0.34× |

The [benchmark](../../docs/merkle-benchmark.md) measures the time to produce a root and retained tree from a prepared matrix, including the wait for Metal.
Each session reports the median of four process medians per backend for the largest matrix and two for each other size.
CPU/Metal ratios use unrounded times.

## Variation and limits

- For the 128 MiB matrix, paired ratios ranged from 2.50× to 2.56× in S1 and 2.45× to 2.74× in S2.
- Absolute drift exceeded 5% in 1 of 32 runs in S1 and 5 of 32 in S2.
- All 906 macOS thermal readings were nominal (0), though CPU throttling could not be ruled out.
- The [Metal digest ownership issue](../../docs/merkle-benchmark.md#limitations) limits these results to exploratory use.

## Run conditions

- The same Mac16,8 ran both sessions on AC power on 27 December 2026 (14 CPU cores, 20 GPU cores, 24 GiB, macOS 27.3.1).
- Both sessions used one executable built with Rust 1.93.0, Criterion 0.8.2, [Cargo.lock](Cargo.lock), `gpu-metal,cli` and `RUSTFLAGS=-Ctarget-cpu=native`.
- The runtime settings were `RAYON_NUM_THREADS=14` and `MallocNanoZone=0`.
- The measured source was [`863ba5c`](https://github.com/srcmars/Zero-Knowledge-Proof-Acceleration/commit/863ba5c8db31a2942bb0986286c7ed1c490971ac), including the Metal completion check, with `Cargo.toml` and `benches/merkle_commit.rs` as later published in [`00898e4`](https://github.com/srcmars/Zero-Knowledge-Proof-Acceleration/commit/00898e40105d1bf54474f4a6e0b6c0985f6c58a8).

Join [runs.csv](runs.csv) and [samples.csv](samples.csv) on `session` and `run`.
All 1,920 samples contribute to the results, with 30 values of `elapsed_ns / iterations` per process.
The 95% bootstrap intervals describe individual process medians.
`peak_pmu_c` and `max_thermal_state` use readings at the end of sampling intervals wholly within each process.

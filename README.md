# Zero-Knowledge-Proof-Acceleration

The shared NTT and Merkle baseline is in [whir-p3-metal](whir-p3-metal/).
It was imported from [WHIR-P3-Metal](https://github.com/privacy-ethereum/whir-p3-metal/tree/25b33abef525fb5a2cad3c70f9da8156928aa5f2) at commit `25b33abef525fb5a2cad3c70f9da8156928aa5f2`.
The upstream MIT and Apache licences are included in that directory, and the Plonky3 revision is pinned in its Cargo manifest.

From the repository root, run the CPU tests with Rust nightly. On an Apple Silicon Mac with Xcode Command Line Tools, also run the Metal tests.

```sh
cd whir-p3-metal
cargo +nightly test
cargo +nightly test --features gpu-metal
```

The shared Criterion benchmark is [benches/dft_gpu.rs](whir-p3-metal/benches/dft_gpu.rs).

## Metal NTT pilot

On Apple Silicon, run the CPU, full Metal call, and GPU command-buffer measurements for the same BabyBear input.

```sh
cd whir-p3-metal
cargo +nightly bench --features gpu-metal --bench dft_gpu -- 'raw_dft/(cpu|metal_gpu|metal_gpu_execution)_14x16$'
```

To sweep 4, 8, 12, and 16 columns at the same height, use the filter
`'raw_dft/(cpu|metal_gpu|metal_gpu_execution)_14x(4|8|12|16)$'`.

The GPU execution benchmark checks the result against the CPU before timing.
It sums Metal's GPU start-to-end command-buffer durations.
The full-call benchmark also includes host-side work and waiting for completion.

## CPU/Metal column-split sweep

[benches/split_sweep.rs](whir-p3-metal/benches/split_sweep.rs) splits the same 16,384 × 16 input between the processors: Metal transforms the last `g` columns and the CPU the rest, for `g` = 4 to 15. Metal rejects inputs under 256 KiB, so it needs at least four columns at this height. Each round times, in shuffled order, all-CPU, all-Metal, and for every split each half alone, both halves in sequence, both prepacked halves at once, packing alone, merging alone, and pack + transform + merge.

CPU work runs in a Rayon pool of fixed size. The calling thread drives Metal, and the Metal buffers start on a 16 KiB boundary so the zero-copy path is always taken. Every split output is compared with the CPU reference.

```sh
cd whir-p3-metal
SPLIT_SAMPLES=500 caffeinate -i ./split_sweep.sh   # pool sizes 8, 11 and 12
```

The [original M2 Max run records](https://github.com/srcmars/Zero-Knowledge-Proof-Acceleration/tree/b8eba92e3a365d5167a628d23cda1f3686fe62cc/results/ntt) include pilot samples collected with temporary instrumentation.

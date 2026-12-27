# CPU and Metal NTT latency

The [Criterion benchmark](../whir-p3-metal/benches/ntt.rs) applies one forward BabyBear NTT to each column of a 16,384-row matrix.
Widths of 4, 8, 12 and 16 vary the batch size at a fixed transform length.

- Both backends receive clones of the same seed-0 matrix for each width.
- Before timing each selected Metal case, the benchmark compares the full output with the CPU result.
- Each timed call returns an owned matrix. Criterion excludes input cloning and output destruction.
- Metal latency includes submission, waiting for completion and any buffer copies.
- A rejected shape or failed command stops the run. There is no CPU fallback.

## Build and list cases

Run from `whir-p3-metal` on Apple Silicon.
Use the Merkle lockfile and Rust 1.93.0 to list the eight cases without timing them.

```sh
(
  set -e
  lock=../results/merkle-m4-pro/Cargo.lock
  test -f Cargo.lock || cp "$lock" .
  cmp "$lock" Cargo.lock
  cargo +1.93.0 bench --locked --features gpu-metal,cli --bench ntt -- --list
)
```

## Measure one case

```sh
(
  set -e
  out=$(mktemp -d "$HOME/ntt.XXXXXXXX")
  echo "Criterion results in $out"
  RAYON_NUM_THREADS=14 CRITERION_HOME="$out" \
    cargo +1.93.0 bench --locked --features gpu-metal,cli --bench ntt -- \
    --exact ntt/metal/16384x16 --sample-size 30 --noplot
)
```

Replace `metal` with `cpu` for the matching CPU run.
Use a fresh process and results directory per case.
Record the commit, build flags, worker count, power source and thermal state.
Alternate which backend runs first across repeated sessions on AC power.

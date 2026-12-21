# Merkle row split: CPU and Metal hashing one tree

Branch: `merkle/row-split`. This is a fresh start; it doesn't build on the
earlier `benchmark/merkle-baseline` work.

## Idea

A Merkle commitment hashes every row of the matrix into a leaf digest, then
hashes pairs of digests up to one root. Rows are independent, so the two
processors can share them:

- The CPU builds the subtree over the **first** n/2^j rows, using Plonky3's
  `MerkleTreeMmcs`, the same code the prover uses.
- Metal hashes the **remaining** rows with `gpu_build_merkle_digests_raw`,
  reading them straight from the same buffer. The buffer is 16 KiB-aligned
  and the split point falls on a 16 KiB boundary, so nothing is copied.
- When the CPU subtree has reduced to a single node, its level holds 2^j
  nodes in total. The CPU hashes those up to the root.

The root must equal the normal single-processor root. Openings must verify on
both sides of the boundary.

Unlike the NTT column split, each side owns a contiguous block of rows and of
every digest layer. Nothing interleaves within a row, so the join is a few
large copies, and later no copy at all.

## What exists

| File | What it does |
|---|---|
| `benches/merkle_split.rs` | The sweep. Each round times the cases below in shuffled order and checks every root. |
| `p3-merkle-tree-patched/src/merkle_tree.rs` | Adds `MerkleTree::digest_layers()`, a read-only accessor needed to take the CPU subtree's layers. |
| `run_benchmarks.sh merkle` | 2^16, 2^18 and 2^20 x 32, and 2^18 x 128, in bursty and primed GPU modes, plus 2^18 x 32 with 12 CPU threads. CPU shares 1/2 to 1/32. |
| `analyse_results.py` | A "row splits of one Merkle tree" table. |

Cases: `full_cpu` and `full_metal` (baselines); `cpu_alone` and `metal_alone`
(each side's rows on its own); `sequential`; `concurrent` (both at once);
`merge` (the join: concatenating layers, hashing the top and building a
`MerkleTree`); and `end_to_end` (concurrent plus merge).

Correctness: every timed split result's root is compared with the CPU
reference. Before timing, each split opens rows 0, k-1, k, the midpoint of
the Metal side and n-1, and verifies them against the reference root.

Run it alone with, for example:

```sh
MERKLE_LOG_HEIGHT=18 MERKLE_WIDTH=128 MERKLE_GPU_MODE=primed MERKLE_SAMPLES=40 \
  cargo +nightly bench --features gpu-metal --bench merkle_split
```

Other settings: `MERKLE_CPU_SHARES` (j values, default `1,2,3,4,5`),
`MERKLE_THREADS` (8), `MERKLE_WARMUP_SECS`, `MERKLE_OUT`.

## First look (smoke tests, 3-5 samples, not for the report)

- **All roots and openings matched** at every shape and share.
- **Splitting has headroom at 1/8-1/16 CPU shares** at the larger shapes.
  At 2^20 x 32 primed, both at once took 22.0 ms against Metal's 26.2 ms
  alone. At 2^18 x 128, it was 21.0 ms against 23.6 ms.
- **The join eats most of it.** The join cost 1.3 ms at 2^18 x 128 and about
  6 ms at 2^20 x 32. Net results ranged from about +8% to -10%.
- **The CPU and GPU barely slow each other down**: mostly 1.00-1.05x, against
  1.2-1.35x for the NTT split. That fits Poseidon2 hashing being limited by
  compute rather than memory bandwidth, as FusionML predicts. Confirm this
  with the full run.
- **1/2 and 1/4 shares always lose**, because the CPU is about 4x slower than
  Metal at hashing. The best share is around 1/5-1/8.

## Next steps (in order)

1. **Full run** on a freshly restarted, idle machine:
   `caffeinate -i ./run_benchmarks.sh --gpu-freq merkle`.
2. **Finer CPU shares.** Shares are currently powers of two because the CPU
   side must be one complete subtree. To test, for example, 3/16, give the
   CPU two subtrees (1/8 + 1/16 of the rows) and join three parts. The best
   share is likely between 1/4 and 1/8.
3. **Remove the join copy.** Allocate each digest layer once and have both
   sides write their part into it: the CPU into the front, Metal at an offset
   into the back (Metal can write at a buffer offset, so no shader change is
   needed). Then only the top j levels are left to hash. This should recover
   most of the join cost and is the main candidate for a framework result.
4. **Split inside the fused commit** (`transpose_pad_dft_and_commit`). After
   the GPU NTT, the CPU hashes its rows straight from the GPU's output
   buffer. This needs an explicit wait for the NTT to finish, such as a Metal
   shared event, which is the O6 dependency case.
5. **Check whether the CPU hashes GPU-written memory more slowly** than an
   ordinary buffer, before relying on step 4.

## Pitfalls

- **`GpuMerkleResult` has no `Drop`.** Its `digest_layers` are `Vec`s over
  Metal memory; dropping them frees memory Rust didn't allocate. Use
  `into_tree`, or `mem::forget` each layer and then drop the result. The
  benchmark's `release()` does the latter.
- **Metal's layers above the shared level are wrong for a partial input.**
  With 2^j - 1 nodes at that level the count is odd, and the GPU's
  pair-halving drops a node. Use only levels 0 to log2(k).
- **The Metal side must start on a 16 KiB boundary** for the no-copy read:
  k x width x 4 bytes must be a multiple of 16,384. The benchmark asserts
  this.
- **Widths that aren't multiples of 8** need the earlier partial-block shader
  fix. Widths 32 and 128 don't trigger it.
- **The Poseidon2 seed must be 1** (`SmallRng::seed_from_u64(1)`) to match the
  constants built into the Metal kernels. Otherwise roots differ.

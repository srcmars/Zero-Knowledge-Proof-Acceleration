//! Measure the CPU cost of committing a prepared matrix. WHIR needs both
//! the root and the tree it will use to open individual rows in later rounds.

use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use p3_baby_bear::{BabyBear, Poseidon2BabyBear};
use p3_commit::Mmcs;
use p3_field::Field;
use p3_matrix::dense::RowMajorMatrix;
use p3_merkle_tree::MerkleTreeMmcs;
use p3_symmetric::{PaddingFreeSponge, TruncatedPermutation};
use rand::{RngExt, SeedableRng, rngs::SmallRng};

// Each row hashes to a leaf digest of eight field elements. Two child
// digests fill the 16 inputs to Poseidon2 when computing their parent.
type Packed = <BabyBear as Field>::Packing;
type Permutation = Poseidon2BabyBear<16>;
type LeafHash = PaddingFreeSponge<Permutation, 16, 8, 8>;
type NodeCompress = TruncatedPermutation<Permutation, 2, 8, 16>;
type CpuMmcs = MerkleTreeMmcs<Packed, Packed, LeafHash, NodeCompress, 2, 8>;

fn merkle_commit(c: &mut Criterion) {
    // Seed 1 reproduces the Poseidon2 constants used by the Metal implementation.
    let permutation = Permutation::new_from_rng_128(&mut SmallRng::seed_from_u64(1));
    let cpu = CpuMmcs::new(
        LeafHash::new(permutation.clone()),
        NodeCompress::new(permutation),
        0, // Cap height zero means the commitment contains only the root.
    );

    let mut group = c.benchmark_group("merkle_commit");

    // The two smaller matrices are controls. The 2^21 × 16 matrix matches
    // the initial WHIR commitment for 24 variables in `dft_gpu.rs`.
    for (height, width) in [(1 << 10, 16), (1 << 14, 16), (1 << 21, 16)] {
        let id = BenchmarkId::new("cpu", format!("{height}x{width}"));
        let mut fixture = None;
        group.bench_function(id, |b| {
            // Create the fixture on first use and reuse it across samples.
            // Running only the small cases then skips the 128 MiB allocation.
            let matrix = fixture.get_or_insert_with(|| {
                let mut rng = SmallRng::seed_from_u64(0);
                let values = (0..height * width).map(|_| rng.random()).collect();
                RowMajorMatrix::<BabyBear>::new(values, width)
            });

            b.iter_batched(
                || matrix.clone(),                // Untimed setup for an owned input.
                |input| cpu.commit_matrix(input), // Timed. Drop the result afterward.
                BatchSize::PerIteration,
            );
        });
    }
    group.finish();
}

criterion_group!(benches, merkle_commit);
criterion_main!(benches);

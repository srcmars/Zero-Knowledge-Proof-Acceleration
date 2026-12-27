//! Time one commitment from an owned matrix to a root and a tree for later openings.
//! On Apple Silicon, run `cargo bench --bench merkle_commit --features gpu-metal,cli`.
//! Metal uses the existing zero-copy digest reader. Its unresolved ownership
//! issue limits these timings to exploratory use.

use std::cell::LazyCell;

use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use p3_baby_bear::{BabyBear, Poseidon2BabyBear};
use p3_commit::Mmcs;
use p3_field::Field;
use p3_matrix::dense::RowMajorMatrix;
use p3_merkle_tree::MerkleTreeMmcs;
use p3_symmetric::{PaddingFreeSponge, TruncatedPermutation};
use rand::{SeedableRng, rngs::SmallRng};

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

    #[cfg(all(feature = "gpu-metal", target_os = "macos", target_arch = "aarch64"))]
    let metal = LazyCell::new(whir_p3::gpu_dft::MetalBabyBearDft::default);

    let mut group = c.benchmark_group("merkle_commit");
    // Two controls, then five synthetic matrices matching the base-field
    // dimensions of the 24-variable WHIR run in dft_gpu.rs.
    for (height, width) in [
        (1 << 10, 16),
        (1 << 14, 16),
        (1 << 21, 16),
        (1 << 18, 64),
        (1 << 17, 64),
        (1 << 16, 64),
        (1 << 15, 64),
    ] {
        let shape = format!("{height}x{width}");
        let fixture = LazyCell::new(|| {
            RowMajorMatrix::<BabyBear>::rand(&mut SmallRng::seed_from_u64(0), height, width)
        });

        // PerIteration keeps the input clone and the returned tree's drop outside the timer.
        group.bench_function(BenchmarkId::new("cpu", &shape), |b| {
            let matrix = LazyCell::force(&fixture);
            b.iter_batched(
                || matrix.clone(),
                |input| cpu.commit_matrix(input),
                BatchSize::PerIteration,
            );
        });

        #[cfg(all(feature = "gpu-metal", target_os = "macos", target_arch = "aarch64"))]
        group.bench_function(BenchmarkId::new("metal_zero_copy_digests", &shape), |b| {
            let gpu = LazyCell::force(&metal);
            let matrix = LazyCell::force(&fixture);
            // The MMCS adapter would route the smallest control to the CPU.
            b.iter_batched(
                || matrix.clone(),
                |input| gpu.gpu_commit_matrix(input),
                BatchSize::PerIteration,
            );
        });
    }
    group.finish();
}

criterion_group!(benches, merkle_commit);
criterion_main!(benches);

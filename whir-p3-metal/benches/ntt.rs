//! Compare full CPU and Metal calls for a batch of forward BabyBear NTTs.

use std::cell::LazyCell;

use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use p3_baby_bear::BabyBear;
use p3_dft::{Radix2DFTSmallBatch, TwoAdicSubgroupDft};
use p3_matrix::dense::RowMajorMatrix;
use rand::{SeedableRng, rngs::SmallRng};

const HEIGHT: usize = 1 << 14;

fn ntt(c: &mut Criterion) {
    let cpu = Radix2DFTSmallBatch::<BabyBear>::new(HEIGHT);
    let mut group = c.benchmark_group("ntt");

    for width in [4, 8, 12, 16] {
        let shape = format!("{HEIGHT}x{width}");
        let fixture =
            LazyCell::new(|| RowMajorMatrix::rand(&mut SmallRng::seed_from_u64(0), HEIGHT, width));

        group.bench_function(BenchmarkId::new("cpu", &shape), |b| {
            let matrix = LazyCell::force(&fixture);
            b.iter_batched(
                || matrix.clone(),
                |input| cpu.dft_batch(input),
                BatchSize::PerIteration,
            );
        });

        #[cfg(all(feature = "gpu-metal", target_os = "macos", target_arch = "aarch64"))]
        {
            // Criterion calls the closure below repeatedly. Check each selected shape once.
            let metal = LazyCell::new(|| {
                let gpu = whir_p3::gpu_dft::MetalBabyBearDft::new(HEIGHT);
                let matrix = LazyCell::force(&fixture);
                let expected = cpu.dft_batch(matrix.clone());
                let actual = gpu
                    .try_gpu_dft_batch(matrix.clone())
                    .expect("Metal NTT failed");
                assert!(actual == expected, "Metal NTT differs from CPU at {shape}");
                gpu
            });

            group.bench_function(BenchmarkId::new("metal", &shape), |b| {
                let gpu = LazyCell::force(&metal);
                let matrix = LazyCell::force(&fixture);
                b.iter_batched(
                    || matrix.clone(),
                    |input| gpu.try_gpu_dft_batch(input).expect("Metal NTT failed"),
                    BatchSize::PerIteration,
                );
            });
        }
    }
    group.finish();
}

criterion_group!(benches, ntt);
criterion_main!(benches);

//! WHIR initial-commitment path: CPU stages against Metal's fused path.
//!
//! For each `num_vars`, a random polynomial of 2^num_vars BabyBear
//! coefficients is viewed as a row-major matrix with 2^(num_vars - fold)
//! columns, transposed, zero-padded to 2^(num_vars + rate - fold) rows, NTT'd
//! column by column and committed with the Poseidon2 Merkle tree, as in
//! `CommitmentWriter::commit` / `commit_fused`. Each round times, in shuffled
//! order:
//!
//! - `cpu_transpose_pad`, `cpu_dft`, `cpu_commit`: the three CPU stages alone.
//! - `cpu_total`: the three CPU stages in one timed region.
//! - `metal_fused`: `transpose_pad_dft_and_commit` on Metal (one submission).
//!
//! Every sample checks that the Merkle root matches the CPU reference.
//! Everything runs inside a Rayon pool of `COMMIT_THREADS` workers.
//! `COMMIT_GPU_MODE=primed` runs an untimed fused call immediately before each
//! timed one.
//!
//! Environment: `COMMIT_NUM_VARS` (comma list, default `18,20,22`),
//! `COMMIT_FOLD` (5), `COMMIT_RATE` (1), `COMMIT_THREADS` (8),
//! `COMMIT_SAMPLES` (30), `COMMIT_WARMUP_SECS` (3), `COMMIT_GPU_MODE`
//! (`bursty` or `primed`), `COMMIT_OUT` (CSV path; summary written alongside).

use std::{
    fmt::Write as _,
    fs,
    path::PathBuf,
    time::{Duration, Instant},
};

use p3_baby_bear::{BabyBear, Poseidon2BabyBear};
use p3_commit::Mmcs;
use p3_dft::{Radix2DFTSmallBatch, TwoAdicSubgroupDft};
use p3_field::{Field, PrimeCharacteristicRing};
use p3_matrix::{
    Matrix,
    dense::{RowMajorMatrix, RowMajorMatrixView},
};
use p3_merkle_tree::MerkleTreeMmcs;
use p3_symmetric::{PaddingFreeSponge, TruncatedPermutation};
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use whir_p3::gpu_dft::{DftCommitFusion, GpuMmcs, MetalBabyBearDft};

type F = BabyBear;
type Perm = Poseidon2BabyBear<16>;
type MyHash = PaddingFreeSponge<Perm, 16, 8, 8>;
type MyCompress = TruncatedPermutation<Perm, 2, 8, 16>;
type PackedF = <F as Field>::Packing;
type MyMmcs = MerkleTreeMmcs<PackedF, PackedF, MyHash, MyCompress, 2, 8>;
type MyGpuMmcs = GpuMmcs<PackedF, PackedF, MyHash, MyCompress, 2, 8>;

const CASES: [&str; 5] = ["cpu_transpose_pad", "cpu_dft", "cpu_commit", "cpu_total", "metal_fused"];

fn env_or<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn us(d: Duration) -> f64 {
    d.as_secs_f64() * 1e6
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n == 0 {
        f64::NAN
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

struct Shape {
    num_vars: usize,
    in_rows: usize,
    in_cols: usize,
    padded_height: usize,
    poly: Vec<F>,
    padded: RowMajorMatrix<F>,
    evals: RowMajorMatrix<F>,
}

fn transpose_pad(poly: &[F], in_cols: usize, padded_height: usize) -> RowMajorMatrix<F> {
    let mut mat = RowMajorMatrixView::new(poly, in_cols).transpose();
    mat.pad_to_height(padded_height, F::ZERO);
    mat
}

fn main() {
    let num_vars_list: Vec<usize> = env_or("COMMIT_NUM_VARS", "18,20,22".to_string())
        .split(',')
        .map(|s| s.trim().parse().expect("COMMIT_NUM_VARS must be a comma list"))
        .collect();
    let fold: usize = env_or("COMMIT_FOLD", 5);
    let rate: usize = env_or("COMMIT_RATE", 1);
    let threads: usize = env_or("COMMIT_THREADS", 8);
    let samples: usize = env_or("COMMIT_SAMPLES", 30);
    let warmup = Duration::from_secs_f64(env_or("COMMIT_WARMUP_SECS", 3.0));
    let mode: String = env_or("COMMIT_GPU_MODE", "bursty".to_string());
    assert!(mode == "bursty" || mode == "primed", "COMMIT_GPU_MODE must be bursty or primed");
    let out_path: PathBuf = env_or("COMMIT_OUT", PathBuf::from(format!("whir-commit-{mode}-t{threads}.csv")));

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("commit-cpu-{i}"))
        .build()
        .unwrap();

    // Same permutation seed as the Metal kernels' default Poseidon2 constants.
    let mut perm_rng = SmallRng::seed_from_u64(1);
    let perm = Perm::new_from_rng_128(&mut perm_rng);
    let mmcs = MyMmcs::new(MyHash::new(perm.clone()), MyCompress::new(perm), 0);

    let max_height = num_vars_list.iter().map(|&n| 1usize << (n + rate - fold)).max().unwrap();
    let gpu = MetalBabyBearDft::new(max_height);
    let gpu_mmcs = MyGpuMmcs::new(mmcs.clone(), gpu);
    let cpu_dft = Radix2DFTSmallBatch::<F>::new(max_height);

    let mut csv = String::from("num_vars,fold,rate,gpu_mode,threads,height,width,sample,case,total_us\n");
    let mut summary = String::from(
        "num_vars,fold,rate,gpu_mode,threads,height,width,cpu_transpose_pad,cpu_dft,cpu_commit,cpu_total,metal_fused,metal_speedup\n",
    );

    for &num_vars in &num_vars_list {
        assert!(num_vars > fold, "num_vars must exceed fold");
        let in_rows = 1 << fold;
        let in_cols = 1 << (num_vars - fold);
        let padded_height = 1 << (num_vars + rate - fold);
        let mut rng = SmallRng::seed_from_u64(0);
        let poly: Vec<F> = (0..1usize << num_vars).map(|_| rng.random()).collect();

        let (padded, evals, root) = pool.install(|| {
            let padded = transpose_pad(&poly, in_cols, padded_height);
            let evals = cpu_dft.dft_batch(padded.clone()).to_row_major_matrix();
            let (root, _) = mmcs.commit_matrix(evals.clone());
            (padded, evals, root)
        });
        let shape = Shape { num_vars, in_rows, in_cols, padded_height, poly, padded, evals };

        // Metal declines small inputs (log height < 14 or under 256 KiB).
        let accepted = pool.install(|| {
            gpu_mmcs
                .transpose_pad_dft_and_commit(&shape.poly, in_rows, in_cols, padded_height)
                .map(|(r, _)| r)
        });
        match accepted {
            None => {
                eprintln!(
                    "\nnum_vars={num_vars}: Metal declines a {padded_height} x {in_rows} commit; skipped"
                );
                continue;
            }
            Some(r) => assert!(r == root, "Metal fused root differs from the CPU root"),
        }

        let run = |case: &str| -> f64 {
            let s = &shape;
            pool.install(|| match case {
                "cpu_transpose_pad" => {
                    let t0 = Instant::now();
                    let m = transpose_pad(&s.poly, s.in_cols, s.padded_height);
                    let t = us(t0.elapsed());
                    assert!(m.values == s.padded.values, "transpose mismatch");
                    t
                }
                "cpu_dft" => {
                    let m = s.padded.clone();
                    let t0 = Instant::now();
                    let e = cpu_dft.dft_batch(m).to_row_major_matrix();
                    let t = us(t0.elapsed());
                    assert!(e.values == s.evals.values, "dft mismatch");
                    t
                }
                "cpu_commit" => {
                    let m = s.evals.clone();
                    let t0 = Instant::now();
                    let (r, tree) = mmcs.commit_matrix(m);
                    let t = us(t0.elapsed());
                    drop(tree);
                    assert!(r == root, "cpu root mismatch");
                    t
                }
                "cpu_total" => {
                    let t0 = Instant::now();
                    let m = transpose_pad(&s.poly, s.in_cols, s.padded_height);
                    let e = cpu_dft.dft_batch(m).to_row_major_matrix();
                    let (r, tree) = mmcs.commit_matrix(e);
                    let t = us(t0.elapsed());
                    drop(tree);
                    assert!(r == root, "cpu_total root mismatch");
                    t
                }
                "metal_fused" => {
                    if mode == "primed" {
                        let _ = gpu_mmcs.transpose_pad_dft_and_commit(&s.poly, s.in_rows, s.in_cols, s.padded_height);
                    }
                    let t0 = Instant::now();
                    let (r, tree) = gpu_mmcs
                        .transpose_pad_dft_and_commit(&s.poly, s.in_rows, s.in_cols, s.padded_height)
                        .expect("Metal must run the fused commit at this size");
                    let t = us(t0.elapsed());
                    drop(tree);
                    assert!(r == root, "Metal fused root differs from the CPU root");
                    t
                }
                _ => unreachable!(),
            })
        };

        eprintln!(
            "\nWHIR commit: num_vars={num_vars} fold={fold} rate={rate} -> {padded_height} x {in_rows}, mode={mode}, \
threads={threads}, samples={samples}"
        );
        let mut order: Vec<&str> = CASES.to_vec();
        let mut order_rng = SmallRng::seed_from_u64(42);
        let mut shuffle = |v: &mut Vec<&str>| {
            for i in (1..v.len()).rev() {
                let j = order_rng.random_range(0..=i);
                v.swap(i, j);
            }
        };
        let start = Instant::now();
        while start.elapsed() < warmup {
            shuffle(&mut order);
            for c in &order {
                run(c);
            }
        }
        let mut times: Vec<(&str, f64)> = Vec::new();
        for sample in 0..samples {
            shuffle(&mut order);
            for &c in &order {
                let t = run(c);
                writeln!(csv, "{num_vars},{fold},{rate},{mode},{threads},{padded_height},{in_rows},{sample},{c},{t:.3}").unwrap();
                times.push((c, t));
            }
        }
        let med = |case: &str| {
            let mut v: Vec<f64> = times.iter().filter(|(c, _)| *c == case).map(|(_, t)| *t).collect();
            median(&mut v)
        };
        let [tp, dft, commit, total, fused] = CASES.map(med);
        writeln!(
            summary,
            "{num_vars},{fold},{rate},{mode},{threads},{padded_height},{in_rows},{tp:.3},{dft:.3},{commit:.3},{total:.3},{fused:.3},{:.4}",
            total / fused
        )
        .unwrap();
        eprintln!(
            "medians (µs): transpose+pad {tp:.1}, dft {dft:.1}, commit {commit:.1} | cpu_total {total:.1} | \
metal_fused {fused:.1} ({:.2}x); all roots matched",
            total / fused
        );
        drop(shape);
    }

    if let Some(dir) = out_path.parent() {
        fs::create_dir_all(dir).ok();
    }
    fs::write(&out_path, csv).unwrap();
    let summary_path = out_path.with_extension("summary.csv");
    fs::write(&summary_path, summary).unwrap();
    eprintln!("\nraw: {}\nsummary: {}", out_path.display(), summary_path.display());
}

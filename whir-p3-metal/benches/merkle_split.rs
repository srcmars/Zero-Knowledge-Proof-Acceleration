//! Row-split sweep for one Poseidon2 Merkle commitment on the CPU and Metal.
//!
//! The input is a 2^`MERKLE_LOG_HEIGHT` x `MERKLE_WIDTH` BabyBear row-major
//! matrix (seed 0); each row is one leaf. For a CPU share of 1/2^j, the CPU
//! builds the subtree over the first n/2^j rows with Plonky3's `MerkleTreeMmcs`
//! (the prover's CPU path) and Metal hashes the remaining rows with
//! `gpu_build_merkle_digests_raw`, reading them from the same buffer without a
//! copy. Both sides' layers are valid up to the level where the CPU subtree has
//! one node; the 2^j nodes left at that level are hashed to the root on the CPU.
//!
//! Each round times, in shuffled order:
//!
//! - `full_cpu`, `full_metal`: the whole tree on one processor.
//! - `cpu_alone`, `metal_alone`: one side's rows on its own.
//! - `sequential`: the CPU side, then the Metal side.
//! - `concurrent`: both sides at once (layers left in separate lists).
//! - `merge`: joining the two sides' layers into one list per layer, hashing
//!   the top levels and building the tree that answers openings.
//! - `end_to_end`: `concurrent` followed by `merge`.
//!
//! Every split result's root is compared with the CPU reference. Before
//! timing, each split also opens leaves on both sides of the boundary and
//! verifies them against the reference root.
//!
//! CPU work runs in a dedicated Rayon pool of `MERKLE_THREADS` workers; the
//! calling thread drives Metal. `MERKLE_GPU_MODE=primed` builds an untimed
//! Metal tree over the whole matrix right before every timed Metal case.
//!
//! Environment:
//! - `MERKLE_LOG_HEIGHT` (18), `MERKLE_WIDTH` (32)
//! - `MERKLE_CPU_SHARES`: comma list of j for CPU shares 1/2^j (default
//!   `1,2,3,4,5`), or `none` for the baselines only
//! - `MERKLE_GPU_MODE`: `bursty` (default) or `primed`
//! - `MERKLE_THREADS` (8), `MERKLE_SAMPLES` (100), `MERKLE_WARMUP_SECS` (3)
//! - `MERKLE_OUT`: CSV path for raw samples; a summary is written next to it
//!   with a `.summary.csv` suffix.

use std::{
    alloc::{Layout, alloc_zeroed, dealloc},
    fmt::Write as _,
    fs,
    mem::size_of,
    path::PathBuf,
    time::{Duration, Instant},
};

use p3_baby_bear::{BabyBear, Poseidon2BabyBear};
use p3_commit::Mmcs;
use p3_field::Field;
use p3_matrix::{
    Dimensions,
    dense::{RowMajorMatrix, RowMajorMatrixView},
};
use p3_merkle_tree::{MerkleTree, MerkleTreeMmcs};
use p3_symmetric::{PaddingFreeSponge, PseudoCompressionFunction, TruncatedPermutation};
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use rayon::ThreadPool;
use whir_p3::gpu_dft::{GpuMerkleResult, MetalBabyBearDft};

type F = BabyBear;
type Digest = [F; 8];
type Perm = Poseidon2BabyBear<16>;
type MyHash = PaddingFreeSponge<Perm, 16, 8, 8>;
type MyCompress = TruncatedPermutation<Perm, 2, 8, 16>;
type PackedF = <F as Field>::Packing;
type MyMmcs = MerkleTreeMmcs<PackedF, PackedF, MyHash, MyCompress, 2, 8>;
type Tree = MerkleTree<F, F, RowMajorMatrix<F>, 2, 8>;

const METAL_PAGE: usize = 16 * 1024;

/// BabyBear storage that starts on a 16 KiB boundary, so Metal can read any
/// page-aligned run of rows in place.
struct AlignedBuf {
    ptr: *mut F,
    len: usize,
    layout: Layout,
}

impl AlignedBuf {
    fn new(values: &[F]) -> Self {
        let bytes = (values.len() * size_of::<F>()).next_multiple_of(METAL_PAGE);
        let layout = Layout::from_size_align(bytes, METAL_PAGE).unwrap();
        // SAFETY: non-zero layout; all-zero bytes are BabyBear zero.
        let ptr = unsafe { alloc_zeroed(layout) }.cast::<F>();
        assert!(!ptr.is_null(), "aligned allocation failed");
        let mut buf = Self { ptr, len: values.len(), layout };
        buf.as_mut_slice().copy_from_slice(values);
        buf
    }

    fn as_slice(&self) -> &[F] {
        // SAFETY: `len` initialised elements owned by `self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    fn as_mut_slice(&mut self) -> &mut [F] {
        // SAFETY: as above, uniquely borrowed.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        // SAFETY: allocated in `new` with `self.layout`.
        unsafe { dealloc(self.ptr.cast(), self.layout) };
    }
}

/// Release a Metal result without building a tree from it.
///
/// Its digest layers are `Vec`s over Metal memory; Rust must not free them.
/// Dropping the rest releases the Metal buffer.
fn release(mut r: GpuMerkleResult) {
    for layer in std::mem::take(&mut r.digest_layers) {
        std::mem::forget(layer);
    }
    drop(r);
}

fn us(d: Duration) -> f64 {
    d.as_secs_f64() * 1e6
}

#[derive(Default, Clone)]
struct Row {
    case: &'static str,
    share: usize,
    total: f64,
    cpu_start: Option<f64>,
    cpu_end: Option<f64>,
    gpu_start: Option<f64>,
    gpu_end: Option<f64>,
}

struct Bench {
    height: usize,
    width: usize,
    pool: ThreadPool,
    mmcs: MyMmcs,
    compress: MyCompress,
    gpu: MetalBabyBearDft,
    data: AlignedBuf,
    root: Digest,
    primed: bool,
}

type CpuSubtree<'a> = MerkleTree<F, F, RowMajorMatrixView<'a, F>, 2, 8>;

/// Both sides' output from a split run.
struct SplitParts<'a> {
    cpu_tree: CpuSubtree<'a>,
    gpu: GpuMerkleResult,
}

/// The CPU subtree over the first `k` rows, built by Plonky3.
fn cpu_subtree<'a>(mmcs: &MyMmcs, data: &'a [F], width: usize, k: usize) -> CpuSubtree<'a> {
    mmcs.commit_matrix(RowMajorMatrixView::new(&data[..k * width], width)).1
}

impl Bench {
    fn cpu_rows(&self, j: usize) -> usize {
        self.height >> j
    }

    /// Run the CPU subtree over the first `k` rows on the pool; returns the
    /// tree and its start and end relative to `t0`.
    fn cpu_on_pool(&self, k: usize, t0: Instant) -> (CpuSubtree<'_>, f64, f64) {
        let (mmcs, data, width) = (&self.mmcs, self.data.as_slice(), self.width);
        let mut out = None;
        self.pool.in_place_scope(|s| {
            s.spawn(|_| {
                let a = t0.elapsed();
                let tree = cpu_subtree(mmcs, data, width, k);
                out = Some((tree, us(a), us(t0.elapsed())));
            });
        });
        out.unwrap()
    }

    /// Metal layers over rows `k..height`, read in place.
    fn gpu_rows(&self, k: usize) -> GpuMerkleResult {
        let start = k * self.width;
        let rows = &self.data.as_slice()[start..];
        debug_assert_eq!((start * size_of::<F>()) % METAL_PAGE, 0);
        self.gpu.gpu_build_merkle_digests_raw(rows, self.height - k, self.width)
    }

    fn prime(&self) {
        if self.primed {
            release(self.gpu_rows(0));
        }
    }

    /// Run both sides; returns parts, total, (cpu start, end), (gpu start, end).
    fn concurrent(&self, k: usize) -> (SplitParts<'_>, f64, (f64, f64), (f64, f64)) {
        let (mmcs, data, width) = (&self.mmcs, self.data.as_slice(), self.width);
        let mut cpu = None;
        let mut gpu = None;
        let t0 = Instant::now();
        self.pool.in_place_scope(|s| {
            let slot = &mut cpu;
            s.spawn(move |_| {
                let a = t0.elapsed();
                let tree = cpu_subtree(mmcs, data, width, k);
                *slot = Some((tree, us(a), us(t0.elapsed())));
            });
            let g0 = t0.elapsed();
            let r = self.gpu_rows(k);
            gpu = Some((r, us(g0), us(t0.elapsed())));
        });
        let total = us(t0.elapsed());
        let (cpu_tree, a, b) = cpu.unwrap();
        let (gpu, g0, g1) = gpu.unwrap();
        (SplitParts { cpu_tree, gpu }, total, (a, b), (g0, g1))
    }

    /// Join both sides' layers, hash the top levels and build the tree.
    fn merge(&self, parts: SplitParts<'_>, k: usize) -> Tree {
        let cpu_layers = parts.cpu_tree.digest_layers();
        let gpu_layers = &parts.gpu.digest_layers;
        let shared_levels = cpu_layers.len(); // log2(k) + 1, ending at the CPU subtree root
        let mut layers: Vec<Vec<Digest>> = Vec::with_capacity(self.height.trailing_zeros() as usize + 1);
        for level in 0..shared_levels {
            let gpu_count = (self.height - k) >> level;
            let mut layer = Vec::with_capacity(cpu_layers[level].len() + gpu_count);
            layer.extend_from_slice(&cpu_layers[level]);
            layer.extend_from_slice(&gpu_layers[level][..gpu_count]);
            layers.push(layer);
        }
        while layers.last().unwrap().len() > 1 {
            let next = layers
                .last()
                .unwrap()
                .chunks_exact(2)
                .map(|pair| self.compress.compress([pair[0], pair[1]]))
                .collect();
            layers.push(next);
        }
        let arity = vec![2; layers.len() - 1];
        drop(parts.cpu_tree);
        release(parts.gpu);
        // The leaf matrix is only read when answering openings.
        let leaves = RowMajorMatrix::new(Vec::new(), self.width);
        Tree::from_parts(vec![leaves], layers, arity)
    }

    fn check_root(&self, tree: &Tree, what: &str) {
        let got: Digest = tree.digest_layers().last().unwrap()[0];
        assert!(got == self.root, "{what}: root differs from the CPU reference");
    }

    /// Openings on both sides of the boundary must verify against the reference root.
    fn check_openings(&self, j: usize) {
        let k = self.cpu_rows(j);
        let (parts, ..) = self.concurrent(k);
        let tree = self.merge(parts, k);
        self.check_root(&tree, "openings setup");
        let leaves = RowMajorMatrix::new(self.data.as_slice().to_vec(), self.width);
        let tree = Tree::from_parts(vec![leaves], tree.digest_layers().to_vec(), vec![2; self.height.trailing_zeros() as usize]);
        let cap = p3_symmetric::MerkleCap::new(vec![self.root]);
        let dims = [Dimensions { width: self.width, height: self.height }];
        for index in [0, k - 1, k, (k + self.height) / 2, self.height - 1] {
            let opening = self.mmcs.open_batch(index, &tree);
            self.mmcs
                .verify_batch(&cap, &dims, index, (&opening).into())
                .unwrap_or_else(|e| panic!("opening {index} failed for CPU share 1/{}: {e:?}", 1 << j));
        }
    }

    fn run_case(&self, case: &'static str, j: usize) -> Row {
        let k = self.cpu_rows(j);
        let mut row = Row { case, share: j, ..Row::default() };
        match case {
            "full_cpu" => {
                let t0 = Instant::now();
                let (tree, a, b) = self.cpu_on_pool(self.height, t0);
                row.total = us(t0.elapsed());
                (row.cpu_start, row.cpu_end) = (Some(a), Some(b));
                assert!(tree.digest_layers().last().unwrap()[0] == self.root, "full_cpu root mismatch");
            }
            "full_metal" => {
                self.prime();
                let t0 = Instant::now();
                let r = self.gpu_rows(0);
                row.total = us(t0.elapsed());
                (row.gpu_start, row.gpu_end) = (Some(0.0), Some(row.total));
                assert!(r.cap.roots()[0] == self.root, "full_metal root mismatch");
                release(r);
            }
            "cpu_alone" => {
                let t0 = Instant::now();
                let (tree, a, b) = self.cpu_on_pool(k, t0);
                row.total = us(t0.elapsed());
                (row.cpu_start, row.cpu_end) = (Some(a), Some(b));
                drop(tree);
            }
            "metal_alone" => {
                self.prime();
                let t0 = Instant::now();
                let r = self.gpu_rows(k);
                row.total = us(t0.elapsed());
                (row.gpu_start, row.gpu_end) = (Some(0.0), Some(row.total));
                release(r);
            }
            "sequential" => {
                self.prime();
                let t0 = Instant::now();
                let (cpu_tree, a, b) = self.cpu_on_pool(k, t0);
                let g0 = us(t0.elapsed());
                let gpu = self.gpu_rows(k);
                row.total = us(t0.elapsed());
                (row.cpu_start, row.cpu_end) = (Some(a), Some(b));
                (row.gpu_start, row.gpu_end) = (Some(g0), Some(row.total));
                let tree = self.merge(SplitParts { cpu_tree, gpu }, k);
                self.check_root(&tree, "sequential");
            }
            "concurrent" => {
                self.prime();
                let (parts, total, (a, b), (g0, g1)) = self.concurrent(k);
                row.total = total;
                (row.cpu_start, row.cpu_end) = (Some(a), Some(b));
                (row.gpu_start, row.gpu_end) = (Some(g0), Some(g1));
                let tree = self.merge(parts, k);
                self.check_root(&tree, "concurrent");
            }
            "merge" => {
                let (parts, ..) = self.concurrent(k);
                let t0 = Instant::now();
                let tree = self.merge(parts, k);
                row.total = us(t0.elapsed());
                self.check_root(&tree, "merge");
            }
            "end_to_end" => {
                self.prime();
                let t0 = Instant::now();
                let (parts, ..) = self.concurrent(k);
                let tree = self.merge(parts, k);
                row.total = us(t0.elapsed());
                self.check_root(&tree, "end_to_end");
            }
            _ => unreachable!(),
        }
        row
    }
}

fn env_or<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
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

const SPLIT_CASES: [&str; 6] = ["cpu_alone", "metal_alone", "sequential", "concurrent", "merge", "end_to_end"];

fn main() {
    // Cargo passes `--bench`; settings come from the environment.
    let log_height: usize = env_or("MERKLE_LOG_HEIGHT", 18);
    let width: usize = env_or("MERKLE_WIDTH", 32);
    let height = 1usize << log_height;
    let threads: usize = env_or("MERKLE_THREADS", 8);
    let samples: usize = env_or("MERKLE_SAMPLES", 100);
    let warmup = Duration::from_secs_f64(env_or("MERKLE_WARMUP_SECS", 3.0));
    let mode: String = env_or("MERKLE_GPU_MODE", "bursty".to_string());
    assert!(mode == "bursty" || mode == "primed", "MERKLE_GPU_MODE must be bursty or primed");
    let out_path: PathBuf = env_or(
        "MERKLE_OUT",
        PathBuf::from(format!("merkle-split-{log_height}x{width}-{mode}-t{threads}.csv")),
    );
    let shares_spec: String = env_or("MERKLE_CPU_SHARES", "1,2,3,4,5".to_string());
    let shares: Vec<usize> = if shares_spec == "none" {
        Vec::new()
    } else {
        shares_spec
            .split(',')
            .map(|s| s.trim().parse().expect("MERKLE_CPU_SHARES must be none or a comma list of j"))
            .collect()
    };
    for &j in &shares {
        let k = height >> j;
        assert!(j >= 1 && k >= 16, "CPU share 1/2^{j} leaves too few rows");
        assert_eq!(
            (k * width * size_of::<F>()) % METAL_PAGE,
            0,
            "CPU share 1/2^{j}: the Metal rows must start on a 16 KiB boundary"
        );
    }

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("merkle-cpu-{i}"))
        .build()
        .unwrap();

    // Same permutation seed as the Metal kernels' default Poseidon2 constants.
    let perm = Perm::new_from_rng_128(&mut SmallRng::seed_from_u64(1));
    let mmcs = MyMmcs::new(MyHash::new(perm.clone()), MyCompress::new(perm.clone()), 0);
    let compress = MyCompress::new(perm);

    let mut rng = SmallRng::seed_from_u64(0);
    let values: Vec<F> = (0..height * width).map(|_| rng.random()).collect();
    let data = AlignedBuf::new(&values);
    drop(values);
    let all_rows = data.as_slice();
    let root: Digest = pool.install(|| {
        let (cap, _) = mmcs.commit_matrix(RowMajorMatrixView::new(all_rows, width));
        cap.roots()[0]
    });

    let bench = Bench {
        height,
        width,
        pool,
        mmcs,
        compress,
        gpu: MetalBabyBearDft::default(),
        data,
        root,
        primed: mode == "primed",
    };
    for &j in &shares {
        bench.check_openings(j);
    }

    let mut cases: Vec<(&'static str, usize)> = vec![("full_cpu", 0), ("full_metal", 0)];
    for &j in &shares {
        for c in SPLIT_CASES {
            cases.push((c, j));
        }
    }
    eprintln!(
        "merkle split: {height}x{width} (2^{log_height}), mode={mode}, threads={threads}, samples={samples}, \
warmup={warmup:?}, CPU shares={:?}, {} cases/round; openings verified",
        shares.iter().map(|j| format!("1/{}", 1 << j)).collect::<Vec<_>>(),
        cases.len()
    );

    let mut order_rng = SmallRng::seed_from_u64(42);
    let mut shuffle = |v: &mut Vec<(&'static str, usize)>| {
        for i in (1..v.len()).rev() {
            let j = order_rng.random_range(0..=i);
            v.swap(i, j);
        }
    };

    let start = Instant::now();
    let mut warm_rounds = 0;
    while start.elapsed() < warmup || warm_rounds == 0 {
        shuffle(&mut cases);
        for &(c, j) in &cases {
            bench.run_case(c, j);
        }
        warm_rounds += 1;
    }
    eprintln!("warm-up: {warm_rounds} rounds in {:?}", start.elapsed());

    let mut rows: Vec<(usize, Row)> = Vec::with_capacity(samples * cases.len());
    let run_start = Instant::now();
    for s in 0..samples {
        shuffle(&mut cases);
        for &(c, j) in &cases {
            rows.push((s, bench.run_case(c, j)));
        }
    }
    eprintln!("measured {} rows in {:?}; all roots matched", rows.len(), run_start.elapsed());

    let opt = |v: Option<f64>| v.map_or(String::new(), |x| format!("{x:.3}"));
    let mut csv = String::from(
        "log_height,width,gpu_mode,threads,sample,case,cpu_share,cpu_rows,total_us,cpu_start_us,cpu_end_us,gpu_start_us,gpu_end_us\n",
    );
    for (s, r) in &rows {
        let (share, cpu_rows) = match r.case {
            "full_cpu" => ("1".to_string(), height),
            "full_metal" => ("0".to_string(), 0),
            _ => (format!("1/{}", 1 << r.share), height >> r.share),
        };
        writeln!(
            csv,
            "{log_height},{width},{mode},{threads},{s},{},{share},{cpu_rows},{:.3},{},{},{},{}",
            r.case,
            r.total,
            opt(r.cpu_start),
            opt(r.cpu_end),
            opt(r.gpu_start),
            opt(r.gpu_end)
        )
        .unwrap();
    }
    if let Some(dir) = out_path.parent() {
        fs::create_dir_all(dir).ok();
    }
    fs::write(&out_path, csv).unwrap();

    let med = |case: &str, j: usize, f: &dyn Fn(&Row) -> Option<f64>| {
        let mut v: Vec<f64> =
            rows.iter().filter(|(_, r)| r.case == case && r.share == j).filter_map(|(_, r)| f(r)).collect();
        median(&mut v)
    };
    let total = |r: &Row| Some(r.total);
    let cpu_dur = |r: &Row| Some(r.cpu_end? - r.cpu_start?);
    let gpu_dur = |r: &Row| Some(r.gpu_end? - r.gpu_start?);

    let full_cpu = med("full_cpu", 0, &total);
    let full_metal = med("full_metal", 0, &total);
    let best = full_cpu.min(full_metal);
    let prefix = format!("{log_height},{width},{mode},{threads}");
    let mut summary = String::from(
        "log_height,width,gpu_mode,threads,cpu_share,cpu_rows,full_cpu,full_metal,cpu_alone,cpu_alone_work,metal_alone,\
ideal_max,sequential,concurrent,conc_cpu_work,conc_gpu_call,merge,end_to_end,headroom_vs_best,net_vs_best,cpu_slowdown,gpu_slowdown\n",
    );
    eprintln!("\nmedians (µs); full_cpu={full_cpu:.1} full_metal={full_metal:.1}");
    if shares.is_empty() {
        writeln!(summary, "{prefix},,,{full_cpu:.3},{full_metal:.3}{}", ",".repeat(14)).unwrap();
    } else {
        eprintln!(
            "{:>6} {:>10} {:>10} {:>10} {:>10} {:>10} {:>9} {:>10} {:>10} {:>10} {:>6} {:>6}",
            "share", "cpu_alone", "mtl_alone", "ideal", "seq", "conc", "merge", "e2e", "headroom", "net", "cpu_x", "gpu_x"
        );
    }
    for &j in &shares {
        let cpu_alone = med("cpu_alone", j, &total);
        let cpu_alone_work = med("cpu_alone", j, &cpu_dur);
        let metal_alone = med("metal_alone", j, &total);
        let ideal = cpu_alone.max(metal_alone);
        let seq = med("sequential", j, &total);
        let conc = med("concurrent", j, &total);
        let conc_cpu = med("concurrent", j, &cpu_dur);
        let conc_gpu = med("concurrent", j, &gpu_dur);
        let mg = med("merge", j, &total);
        let e2e = med("end_to_end", j, &total);
        let headroom = best - conc;
        let net = best - e2e;
        let cpu_x = conc_cpu / cpu_alone_work;
        let gpu_x = conc_gpu / metal_alone;
        writeln!(
            summary,
            "{prefix},1/{},{},{full_cpu:.3},{full_metal:.3},{cpu_alone:.3},{cpu_alone_work:.3},{metal_alone:.3},{ideal:.3},\
{seq:.3},{conc:.3},{conc_cpu:.3},{conc_gpu:.3},{mg:.3},{e2e:.3},{headroom:.3},{net:.3},{cpu_x:.4},{gpu_x:.4}",
            1 << j,
            height >> j
        )
        .unwrap();
        eprintln!(
            "{:>6} {cpu_alone:>10.1} {metal_alone:>10.1} {ideal:>10.1} {seq:>10.1} {conc:>10.1} {mg:>9.1} {e2e:>10.1} {headroom:>10.1} {net:>10.1} {cpu_x:>6.2} {gpu_x:>6.2}",
            format!("1/{}", 1 << j)
        );
    }
    let summary_path = out_path.with_extension("summary.csv");
    fs::write(&summary_path, summary).unwrap();
    eprintln!("\nraw: {}\nsummary: {}", out_path.display(), summary_path.display());
}

//! Column-split sweep for one BabyBear NTT batch on the CPU and Metal.
//!
//! The input is a 2^14 x 16 row-major matrix (seed 0). For each split, Metal
//! transforms the last `g` columns and the CPU the first `16 - g`. Each round
//! times, in shuffled order:
//!
//! - `full_cpu`, `full_metal`: the whole matrix on one processor.
//! - `cpu_alone`, `metal_alone`: one prepacked half on its own.
//! - `sequential`: the CPU half, then the Metal half.
//! - `concurrent`: both prepacked halves at once (no packing or merging).
//! - `pack`, `merge`: the layout copies alone.
//! - `end_to_end`: pack, concurrent transform and merge.
//!
//! CPU work runs in a dedicated Rayon pool of `SPLIT_THREADS` workers. The
//! calling thread drives Metal, so waiting on the GPU never blocks a CPU worker.
//! Metal buffers start on a 16 KiB boundary, which is the zero-copy condition
//! in `MetalBabyBearDft::try_zero_copy_buffer`.
//!
//! Environment: `SPLIT_THREADS` (default 11), `SPLIT_SAMPLES` (200),
//! `SPLIT_WARMUP_SECS` (3), `SPLIT_OUT` (CSV path for raw samples; a summary is
//! written next to it with a `.summary.csv` suffix).

use std::{
    alloc::{Layout, alloc_zeroed, dealloc},
    fmt::Write as _,
    fs,
    mem::{ManuallyDrop, size_of},
    path::PathBuf,
    time::{Duration, Instant},
};

use p3_baby_bear::BabyBear;
use p3_dft::{Radix2DFTSmallBatch, TwoAdicSubgroupDft};
use p3_matrix::dense::RowMajorMatrix;
use rand::{RngExt, SeedableRng, rngs::SmallRng};
use rayon::ThreadPool;
use whir_p3::gpu_dft::MetalBabyBearDft;

type F = BabyBear;

const LOG_HEIGHT: usize = 14;
const HEIGHT: usize = 1 << LOG_HEIGHT;
const WIDTH: usize = 16;
/// Metal rejects inputs under 256 KiB, so the GPU needs at least 4 columns here.
const MIN_GPU_COLS: usize = 4;
const METAL_PAGE: usize = 16 * 1024;

/// A row-major matrix whose storage starts on a 16 KiB boundary.
///
/// The `Vec` inside is never grown or dropped by Rust: `Drop` frees the
/// allocation with the layout it was made with.
struct AlignedMatrix {
    mat: ManuallyDrop<RowMajorMatrix<F>>,
    layout: Layout,
}

impl AlignedMatrix {
    fn zeroed(width: usize) -> Self {
        let len = HEIGHT * width;
        let bytes = len * size_of::<F>();
        assert_eq!(bytes % METAL_PAGE, 0, "Metal zero-copy needs whole pages");
        let layout = Layout::from_size_align(bytes, METAL_PAGE).unwrap();
        // SAFETY: the layout is non-zero; all-zero bytes are BabyBear zero.
        let ptr = unsafe { alloc_zeroed(layout) }.cast::<F>();
        assert!(!ptr.is_null(), "aligned allocation failed");
        // SAFETY: `len` initialised elements; the Vec is never reallocated or
        // dropped by Rust (see `Drop`).
        let values = unsafe { Vec::from_raw_parts(ptr, len, len) };
        Self { mat: ManuallyDrop::new(RowMajorMatrix::new(values, width)), layout }
    }

    fn load(&mut self, src: &[F]) {
        self.mat.values.copy_from_slice(src);
    }

    fn values(&self) -> &[F] {
        &self.mat.values
    }

    fn values_mut(&mut self) -> &mut [F] {
        &mut self.mat.values
    }

    /// Run the Metal transform in place and return the command-buffer time.
    fn metal_dft(&mut self, gpu: &MetalBabyBearDft) -> Duration {
        let ptr = self.mat.values.as_ptr();
        assert_eq!(ptr as usize % METAL_PAGE, 0);
        let cb = gpu
            .gpu_dft_batch_timed(&mut self.mat)
            .expect("Metal must execute this transform and report timestamps");
        assert_eq!(self.mat.values.as_ptr(), ptr, "Metal must not reallocate");
        cb
    }
}

impl Drop for AlignedMatrix {
    fn drop(&mut self) {
        let values = std::mem::take(&mut self.mat.values);
        let mut values = ManuallyDrop::new(values);
        // SAFETY: allocated in `zeroed` with `self.layout`.
        unsafe { dealloc(values.as_mut_ptr().cast(), self.layout) };
    }
}

/// Split the first `cpu_cols` of each row into `cpu`, the rest into `gpu`.
fn pack(src: &[F], cpu_cols: usize, cpu: &mut [F], gpu: &mut [F]) {
    let gpu_cols = WIDTH - cpu_cols;
    for ((row, c), g) in src
        .chunks_exact(WIDTH)
        .zip(cpu.chunks_exact_mut(cpu_cols))
        .zip(gpu.chunks_exact_mut(gpu_cols))
    {
        c.copy_from_slice(&row[..cpu_cols]);
        g.copy_from_slice(&row[cpu_cols..]);
    }
}

fn merge(cpu: &[F], gpu: &[F], cpu_cols: usize, dst: &mut [F]) {
    let gpu_cols = WIDTH - cpu_cols;
    for ((row, c), g) in dst
        .chunks_exact_mut(WIDTH)
        .zip(cpu.chunks_exact(cpu_cols))
        .zip(gpu.chunks_exact(gpu_cols))
    {
        row[..cpu_cols].copy_from_slice(c);
        row[cpu_cols..].copy_from_slice(g);
    }
}

fn us(d: Duration) -> f64 {
    d.as_secs_f64() * 1e6
}

/// One timed measurement. Times are microseconds from the start of the case.
#[derive(Default, Clone)]
struct Row {
    case: &'static str,
    gpu_cols: usize,
    total: f64,
    cpu_start: Option<f64>,
    cpu_end: Option<f64>,
    gpu_start: Option<f64>,
    gpu_end: Option<f64>,
    gpu_cb: Option<f64>,
}

struct Bench {
    pool: ThreadPool,
    cpu: Radix2DFTSmallBatch<F>,
    gpu: MetalBabyBearDft,
    input: Vec<F>,
    expected: Vec<F>,
    /// Prepacked halves per CPU column count.
    cpu_halves: Vec<Vec<F>>,
    gpu_halves: Vec<Vec<F>>,
    full_gpu_buf: AlignedMatrix,
    gpu_bufs: Vec<AlignedMatrix>,
    pack_cpu: Vec<F>,
    out: Vec<F>,
}

impl Bench {
    /// Run the CPU transform on a pool worker; returns (output, start, end)
    /// relative to `t0`.
    fn cpu_on_pool(&self, mat: RowMajorMatrix<F>, t0: Instant) -> (Vec<F>, f64, f64) {
        let mut result = None;
        self.pool.in_place_scope(|s| {
            s.spawn(|_| {
                let a = t0.elapsed();
                let out = self.cpu.dft_batch(mat).values;
                result = Some((out, us(a), us(t0.elapsed())));
            });
        });
        result.unwrap()
    }

    fn run_case(&mut self, case: &'static str, gpu_cols: usize) -> Row {
        let cpu_cols = WIDTH - gpu_cols;
        let mut row = Row { case, gpu_cols, ..Row::default() };
        match case {
            "full_cpu" => {
                let mat = RowMajorMatrix::new(self.input.clone(), WIDTH);
                let t0 = Instant::now();
                let (out, a, b) = self.cpu_on_pool(mat, t0);
                row.total = us(t0.elapsed());
                (row.cpu_start, row.cpu_end) = (Some(a), Some(b));
                assert!(out == self.expected, "full_cpu output mismatch");
            }
            "full_metal" => {
                self.full_gpu_buf.load(&self.input);
                let t0 = Instant::now();
                let cb = self.full_gpu_buf.metal_dft(&self.gpu);
                row.total = us(t0.elapsed());
                (row.gpu_start, row.gpu_end, row.gpu_cb) = (Some(0.0), Some(row.total), Some(us(cb)));
                assert!(self.full_gpu_buf.values() == self.expected, "full_metal output mismatch");
            }
            "cpu_alone" => {
                let mat = RowMajorMatrix::new(self.cpu_halves[cpu_cols].clone(), cpu_cols);
                let t0 = Instant::now();
                let (_, a, b) = self.cpu_on_pool(mat, t0);
                row.total = us(t0.elapsed());
                (row.cpu_start, row.cpu_end) = (Some(a), Some(b));
            }
            "metal_alone" => {
                let buf = &mut self.gpu_bufs[gpu_cols];
                buf.load(&self.gpu_halves[gpu_cols]);
                let t0 = Instant::now();
                let cb = buf.metal_dft(&self.gpu);
                row.total = us(t0.elapsed());
                (row.gpu_start, row.gpu_end, row.gpu_cb) = (Some(0.0), Some(row.total), Some(us(cb)));
            }
            "sequential" => {
                let mat = RowMajorMatrix::new(self.cpu_halves[cpu_cols].clone(), cpu_cols);
                self.gpu_bufs[gpu_cols].load(&self.gpu_halves[gpu_cols]);
                let t0 = Instant::now();
                let (cpu_out, a, b) = self.cpu_on_pool(mat, t0);
                let g0 = us(t0.elapsed());
                let cb = self.gpu_bufs[gpu_cols].metal_dft(&self.gpu);
                row.total = us(t0.elapsed());
                (row.cpu_start, row.cpu_end) = (Some(a), Some(b));
                (row.gpu_start, row.gpu_end, row.gpu_cb) = (Some(g0), Some(row.total), Some(us(cb)));
                self.check(&cpu_out, gpu_cols, "sequential");
            }
            "concurrent" => {
                let mat = RowMajorMatrix::new(self.cpu_halves[cpu_cols].clone(), cpu_cols);
                self.gpu_bufs[gpu_cols].load(&self.gpu_halves[gpu_cols]);
                let (cpu_out, total, cpu_t, gpu_t) = self.concurrent(mat, gpu_cols);
                row.total = total;
                (row.cpu_start, row.cpu_end) = (Some(cpu_t.0), Some(cpu_t.1));
                (row.gpu_start, row.gpu_end, row.gpu_cb) = (Some(gpu_t.0), Some(gpu_t.1), Some(gpu_t.2));
                self.check(&cpu_out, gpu_cols, "concurrent");
            }
            "pack" => {
                self.pack_cpu.resize(HEIGHT * cpu_cols, F::default());
                let t0 = Instant::now();
                pack(&self.input, cpu_cols, &mut self.pack_cpu, self.gpu_bufs[gpu_cols].values_mut());
                row.total = us(t0.elapsed());
                assert!(self.pack_cpu == self.cpu_halves[cpu_cols], "pack mismatch");
            }
            "merge" => {
                // Merge the transformed halves taken from the reference output.
                let mut cpu_out = vec![F::default(); HEIGHT * cpu_cols];
                pack(&self.expected, cpu_cols, &mut cpu_out, self.gpu_bufs[gpu_cols].values_mut());
                let t0 = Instant::now();
                merge(&cpu_out, self.gpu_bufs[gpu_cols].values(), cpu_cols, &mut self.out);
                row.total = us(t0.elapsed());
                assert!(self.out == self.expected, "merge mismatch");
            }
            "end_to_end" => {
                let mut cpu_in = vec![F::default(); HEIGHT * cpu_cols];
                let t0 = Instant::now();
                pack(&self.input, cpu_cols, &mut cpu_in, self.gpu_bufs[gpu_cols].values_mut());
                let mat = RowMajorMatrix::new(cpu_in, cpu_cols);
                let (cpu_out, _, _, _) = self.concurrent(mat, gpu_cols);
                merge(&cpu_out, self.gpu_bufs[gpu_cols].values(), cpu_cols, &mut self.out);
                row.total = us(t0.elapsed());
                assert!(self.out == self.expected, "end_to_end mismatch");
            }
            _ => unreachable!(),
        }
        row
    }

    /// Both halves at once: CPU on the pool, Metal on this thread.
    /// Returns (cpu output, total, (cpu start, end), (gpu start, end, cb)).
    fn concurrent(
        &mut self,
        mat: RowMajorMatrix<F>,
        gpu_cols: usize,
    ) -> (Vec<F>, f64, (f64, f64), (f64, f64, f64)) {
        let mut cpu_result = None;
        let mut gpu_result = None;
        let (pool, cpu, gpu) = (&self.pool, &self.cpu, &self.gpu);
        let buf = &mut self.gpu_bufs[gpu_cols];
        let t0 = Instant::now();
        pool.in_place_scope(|s| {
            let cpu_slot = &mut cpu_result;
            s.spawn(move |_| {
                let a = t0.elapsed();
                let out = cpu.dft_batch(mat).values;
                *cpu_slot = Some((out, us(a), us(t0.elapsed())));
            });
            let g0 = t0.elapsed();
            let cb = buf.metal_dft(gpu);
            gpu_result = Some((us(g0), us(t0.elapsed()), us(cb)));
        });
        let total = us(t0.elapsed());
        let (out, a, b) = cpu_result.unwrap();
        (out, total, (a, b), gpu_result.unwrap())
    }

    /// Merge a split result outside the timer and compare with the reference.
    fn check(&mut self, cpu_out: &[F], gpu_cols: usize, case: &str) {
        let cpu_cols = WIDTH - gpu_cols;
        merge(cpu_out, self.gpu_bufs[gpu_cols].values(), cpu_cols, &mut self.out);
        assert!(self.out == self.expected, "{case} g={gpu_cols} output mismatch");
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

fn main() {
    // Criterion-style flags (e.g. `--bench`) are passed by cargo; ignore them.
    let threads: usize = env_or("SPLIT_THREADS", 11);
    let samples: usize = env_or("SPLIT_SAMPLES", 200);
    let warmup = Duration::from_secs_f64(env_or("SPLIT_WARMUP_SECS", 3.0));
    let out_path: PathBuf = env_or(
        "SPLIT_OUT",
        PathBuf::from(format!("split-sweep-14x16-t{threads}.csv")),
    );

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("split-cpu-{i}"))
        .build()
        .unwrap();

    let mut rng = SmallRng::seed_from_u64(0);
    let input: Vec<F> = (0..HEIGHT * WIDTH).map(|_| rng.random()).collect();
    let cpu = Radix2DFTSmallBatch::<F>::new(HEIGHT);
    let gpu = MetalBabyBearDft::new(HEIGHT);
    let expected = pool.install(|| cpu.dft_batch(RowMajorMatrix::new(input.clone(), WIDTH)).values);

    let mut cpu_halves = vec![Vec::new(); WIDTH + 1];
    let mut gpu_halves = vec![Vec::new(); WIDTH + 1];
    let mut gpu_bufs: Vec<AlignedMatrix> = Vec::new();
    for g in 0..=WIDTH {
        // Index by width; unused widths get a one-column placeholder.
        gpu_bufs.push(AlignedMatrix::zeroed(g.max(MIN_GPU_COLS)));
    }
    for g in MIN_GPU_COLS..WIDTH {
        let c = WIDTH - g;
        let mut ch = vec![F::default(); HEIGHT * c];
        let mut gh = vec![F::default(); HEIGHT * g];
        for ((row, cr), gr) in input
            .chunks_exact(WIDTH)
            .zip(ch.chunks_exact_mut(c))
            .zip(gh.chunks_exact_mut(g))
        {
            cr.copy_from_slice(&row[..c]);
            gr.copy_from_slice(&row[c..]);
        }
        cpu_halves[c] = ch;
        gpu_halves[g] = gh;
    }

    let mut bench = Bench {
        pool,
        cpu,
        gpu,
        expected,
        cpu_halves,
        gpu_halves,
        full_gpu_buf: AlignedMatrix::zeroed(WIDTH),
        gpu_bufs,
        pack_cpu: Vec::new(),
        out: vec![F::default(); HEIGHT * WIDTH],
        input,
    };

    const SPLIT_CASES: [&str; 7] =
        ["cpu_alone", "metal_alone", "sequential", "concurrent", "pack", "merge", "end_to_end"];
    let mut cases: Vec<(&'static str, usize)> = vec![("full_cpu", 0), ("full_metal", WIDTH)];
    for g in MIN_GPU_COLS..WIDTH {
        for c in SPLIT_CASES {
            cases.push((c, g));
        }
    }

    eprintln!(
        "split sweep: {HEIGHT}x{WIDTH}, threads={threads}, samples={samples}, warmup={warmup:?}, {} cases/round",
        cases.len()
    );

    let mut order_rng = SmallRng::seed_from_u64(42);
    let mut shuffle = |v: &mut Vec<(&'static str, usize)>| {
        for i in (1..v.len()).rev() {
            let j = order_rng.random_range(0..=i);
            v.swap(i, j);
        }
    };

    // Warm-up: full rounds, discarded.
    let start = Instant::now();
    let mut warm_rounds = 0;
    while start.elapsed() < warmup || warm_rounds == 0 {
        shuffle(&mut cases);
        for &(c, g) in &cases {
            bench.run_case(c, g);
        }
        warm_rounds += 1;
    }
    eprintln!("warm-up: {warm_rounds} rounds in {:?}", start.elapsed());

    let mut rows: Vec<(usize, Row)> = Vec::with_capacity(samples * cases.len());
    let run_start = Instant::now();
    for s in 0..samples {
        shuffle(&mut cases);
        for &(c, g) in &cases {
            rows.push((s, bench.run_case(c, g)));
        }
    }
    eprintln!("measured {} rows in {:?}; all outputs matched", rows.len(), run_start.elapsed());

    // Raw samples.
    let opt = |v: Option<f64>| v.map_or(String::new(), |x| format!("{x:.3}"));
    let mut csv = String::from(
        "threads,sample,case,gpu_cols,cpu_cols,total_us,cpu_start_us,cpu_end_us,gpu_start_us,gpu_end_us,gpu_cb_us\n",
    );
    for (s, r) in &rows {
        let cpu_cols = if r.case == "full_cpu" { WIDTH } else { WIDTH - r.gpu_cols };
        writeln!(
            csv,
            "{threads},{s},{},{},{cpu_cols},{:.3},{},{},{},{},{}",
            r.case,
            r.gpu_cols,
            r.total,
            opt(r.cpu_start),
            opt(r.cpu_end),
            opt(r.gpu_start),
            opt(r.gpu_end),
            opt(r.gpu_cb)
        )
        .unwrap();
    }
    if let Some(dir) = out_path.parent() {
        fs::create_dir_all(dir).ok();
    }
    fs::write(&out_path, csv).unwrap();

    // Summary: medians per split.
    let med = |case: &str, g: usize, f: &dyn Fn(&Row) -> Option<f64>| {
        let mut v: Vec<f64> = rows
            .iter()
            .filter(|(_, r)| r.case == case && r.gpu_cols == g)
            .filter_map(|(_, r)| f(r))
            .collect();
        median(&mut v)
    };
    let total = |r: &Row| Some(r.total);
    let cpu_dur = |r: &Row| Some(r.cpu_end? - r.cpu_start?);
    let gpu_call = |r: &Row| Some(r.gpu_end? - r.gpu_start?);
    let gpu_cb = |r: &Row| r.gpu_cb;

    let full_cpu = med("full_cpu", 0, &total);
    let full_metal = med("full_metal", WIDTH, &total);
    let full_metal_cb = med("full_metal", WIDTH, &gpu_cb);
    let best = full_cpu.min(full_metal);

    let mut summary = String::from(
        "threads,gpu_cols,cpu_cols,full_cpu,full_metal,full_metal_cb,cpu_alone,cpu_alone_work,metal_alone,metal_alone_cb,\
ideal_max,sequential,concurrent,conc_cpu_work,conc_gpu_call,conc_gpu_cb,pack,merge,end_to_end,\
headroom_vs_best,cpu_slowdown,gpu_call_slowdown,gpu_cb_slowdown\n",
    );
    eprintln!("\nmedians (µs); full_cpu={full_cpu:.1} full_metal={full_metal:.1} (cb {full_metal_cb:.1})");
    eprintln!(
        "{:>3} {:>9} {:>9} {:>9} {:>9} {:>9} {:>7} {:>7} {:>9} {:>9} {:>8} {:>8}",
        "g", "cpu_alone", "mtl_alone", "ideal", "seq", "conc", "pack", "merge", "e2e", "headroom", "cpu_x", "gpucb_x"
    );
    for g in MIN_GPU_COLS..WIDTH {
        let cpu_alone = med("cpu_alone", g, &total);
        let cpu_alone_work = med("cpu_alone", g, &cpu_dur);
        let metal_alone = med("metal_alone", g, &total);
        let metal_alone_cb = med("metal_alone", g, &gpu_cb);
        let ideal = cpu_alone.max(metal_alone);
        let seq = med("sequential", g, &total);
        let conc = med("concurrent", g, &total);
        let conc_cpu = med("concurrent", g, &cpu_dur);
        let conc_gpu_call = med("concurrent", g, &gpu_call);
        let conc_gpu_cb = med("concurrent", g, &gpu_cb);
        let pk = med("pack", g, &total);
        let mg = med("merge", g, &total);
        let e2e = med("end_to_end", g, &total);
        let headroom = best - conc;
        let cpu_x = conc_cpu / cpu_alone_work;
        let call_x = conc_gpu_call / metal_alone;
        let cb_x = conc_gpu_cb / metal_alone_cb;
        writeln!(
            summary,
            "{threads},{g},{},{full_cpu:.3},{full_metal:.3},{full_metal_cb:.3},{cpu_alone:.3},{cpu_alone_work:.3},\
{metal_alone:.3},{metal_alone_cb:.3},{ideal:.3},{seq:.3},{conc:.3},{conc_cpu:.3},{conc_gpu_call:.3},{conc_gpu_cb:.3},\
{pk:.3},{mg:.3},{e2e:.3},{headroom:.3},{cpu_x:.4},{call_x:.4},{cb_x:.4}",
            WIDTH - g
        )
        .unwrap();
        eprintln!(
            "{g:>3} {cpu_alone:>9.1} {metal_alone:>9.1} {ideal:>9.1} {seq:>9.1} {conc:>9.1} {pk:>7.1} {mg:>7.1} {e2e:>9.1} {headroom:>9.1} {cpu_x:>8.2} {cb_x:>8.2}"
        );
    }
    let summary_path = out_path.with_extension("summary.csv");
    fs::write(&summary_path, summary).unwrap();
    eprintln!("\nraw: {}\nsummary: {}", out_path.display(), summary_path.display());
}

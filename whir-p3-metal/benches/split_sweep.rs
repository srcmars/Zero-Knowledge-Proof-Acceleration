//! Column-split sweep for one BabyBear NTT batch on the CPU and Metal.
//!
//! The input is a 2^`SPLIT_LOG_HEIGHT` x `SPLIT_WIDTH` row-major matrix
//! (seed 0). For each split, Metal transforms the last `g` columns and the CPU
//! the first `width - g`. Each round times, in shuffled order:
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
//! `SPLIT_GPU_MODE=primed` runs an untimed Metal transform of the whole
//! matrix immediately before every timed case that uses Metal, so the GPU is
//! busy just before the measurement. `bursty` (default) does not.
//!
//! Environment:
//! - `SPLIT_LOG_HEIGHT` (14), `SPLIT_WIDTH` (16)
//! - `SPLIT_GPU_COLS`: `all` (default: every valid split), `none` (baselines
//!   only) or a comma list such as `8,16,24`
//! - `SPLIT_ONLY`: optional comma list of case names to run
//! - `SPLIT_GPU_MODE`: `bursty` (default) or `primed`
//! - `SPLIT_THREADS` (11), `SPLIT_SAMPLES` (200), `SPLIT_WARMUP_SECS` (3)
//! - `SPLIT_OUT`: CSV path for raw samples; a summary is written next to it
//!   with a `.summary.csv` suffix.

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

/// Metal rejects inputs under 256 KiB (`GPU_MIN_TOTAL_BYTES`).
const METAL_MIN_BYTES: usize = 256 * 1024;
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
    fn zeroed(height: usize, width: usize) -> Self {
        let len = height * width;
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
fn pack(src: &[F], width: usize, cpu_cols: usize, cpu: &mut [F], gpu: &mut [F]) {
    let gpu_cols = width - cpu_cols;
    for ((row, c), g) in src
        .chunks_exact(width)
        .zip(cpu.chunks_exact_mut(cpu_cols))
        .zip(gpu.chunks_exact_mut(gpu_cols))
    {
        c.copy_from_slice(&row[..cpu_cols]);
        g.copy_from_slice(&row[cpu_cols..]);
    }
}

fn merge(cpu: &[F], gpu: &[F], width: usize, cpu_cols: usize, dst: &mut [F]) {
    let gpu_cols = width - cpu_cols;
    for ((row, c), g) in dst
        .chunks_exact_mut(width)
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

/// One CPU/Metal split: prepacked inputs and the aligned Metal buffer.
struct Split {
    gpu_cols: usize,
    cpu_half: Vec<F>,
    gpu_half: Vec<F>,
    gpu_buf: AlignedMatrix,
}

struct Bench {
    height: usize,
    width: usize,
    primed: bool,
    pool: ThreadPool,
    cpu: Radix2DFTSmallBatch<F>,
    gpu: MetalBabyBearDft,
    input: Vec<F>,
    expected: Vec<F>,
    full_gpu_buf: AlignedMatrix,
    /// Untimed Metal work for `primed` mode.
    primer: Option<AlignedMatrix>,
    splits: Vec<Split>,
    out: Vec<F>,
}

/// Run the CPU transform on a pool worker; returns (output, start, end)
/// relative to `t0`.
fn cpu_on_pool(
    pool: &ThreadPool,
    cpu: &Radix2DFTSmallBatch<F>,
    mat: RowMajorMatrix<F>,
    t0: Instant,
) -> (Vec<F>, f64, f64) {
    let mut result = None;
    pool.in_place_scope(|s| {
        s.spawn(|_| {
            let a = t0.elapsed();
            let out = cpu.dft_batch(mat).values;
            result = Some((out, us(a), us(t0.elapsed())));
        });
    });
    result.unwrap()
}

/// Both halves at once: CPU on the pool, Metal on this thread.
/// Returns (cpu output, total, (cpu start, end), (gpu start, end, cb)).
fn concurrent(
    pool: &ThreadPool,
    cpu: &Radix2DFTSmallBatch<F>,
    gpu: &MetalBabyBearDft,
    buf: &mut AlignedMatrix,
    mat: RowMajorMatrix<F>,
) -> (Vec<F>, f64, (f64, f64), (f64, f64, f64)) {
    let mut cpu_result = None;
    let mut gpu_result = None;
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

impl Bench {
    /// In `primed` mode, keep the GPU busy right before a timed Metal case.
    fn prime(&mut self) {
        if let Some(p) = self.primer.as_mut() {
            p.metal_dft(&self.gpu);
        }
    }

    fn run_case(&mut self, case: &'static str, split: Option<usize>) -> Row {
        let (w, h) = (self.width, self.height);
        let gpu_cols = split.map_or(if case == "full_metal" { w } else { 0 }, |i| self.splits[i].gpu_cols);
        let cpu_cols = w - gpu_cols;
        let mut row = Row { case, gpu_cols, ..Row::default() };
        match case {
            "full_cpu" => {
                let mat = RowMajorMatrix::new(self.input.clone(), w);
                let t0 = Instant::now();
                let (out, a, b) = cpu_on_pool(&self.pool, &self.cpu, mat, t0);
                row.total = us(t0.elapsed());
                (row.cpu_start, row.cpu_end) = (Some(a), Some(b));
                assert!(out == self.expected, "full_cpu output mismatch");
            }
            "full_metal" => {
                self.full_gpu_buf.load(&self.input);
                self.prime();
                let t0 = Instant::now();
                let cb = self.full_gpu_buf.metal_dft(&self.gpu);
                row.total = us(t0.elapsed());
                (row.gpu_start, row.gpu_end, row.gpu_cb) = (Some(0.0), Some(row.total), Some(us(cb)));
                assert!(self.full_gpu_buf.values() == self.expected, "full_metal output mismatch");
            }
            "cpu_alone" => {
                let s = &self.splits[split.unwrap()];
                let mat = RowMajorMatrix::new(s.cpu_half.clone(), cpu_cols);
                let t0 = Instant::now();
                let (_, a, b) = cpu_on_pool(&self.pool, &self.cpu, mat, t0);
                row.total = us(t0.elapsed());
                (row.cpu_start, row.cpu_end) = (Some(a), Some(b));
            }
            "metal_alone" => {
                let i = split.unwrap();
                let s = &mut self.splits[i];
                s.gpu_buf.load(&s.gpu_half);
                self.prime();
                let t0 = Instant::now();
                let cb = self.splits[i].gpu_buf.metal_dft(&self.gpu);
                row.total = us(t0.elapsed());
                (row.gpu_start, row.gpu_end, row.gpu_cb) = (Some(0.0), Some(row.total), Some(us(cb)));
            }
            "sequential" => {
                let i = split.unwrap();
                let s = &mut self.splits[i];
                let mat = RowMajorMatrix::new(s.cpu_half.clone(), cpu_cols);
                s.gpu_buf.load(&s.gpu_half);
                self.prime();
                let t0 = Instant::now();
                let (cpu_out, a, b) = cpu_on_pool(&self.pool, &self.cpu, mat, t0);
                let g0 = us(t0.elapsed());
                let cb = self.splits[i].gpu_buf.metal_dft(&self.gpu);
                row.total = us(t0.elapsed());
                (row.cpu_start, row.cpu_end) = (Some(a), Some(b));
                (row.gpu_start, row.gpu_end, row.gpu_cb) = (Some(g0), Some(row.total), Some(us(cb)));
                self.check(&cpu_out, i, "sequential");
            }
            "concurrent" => {
                let i = split.unwrap();
                let s = &mut self.splits[i];
                let mat = RowMajorMatrix::new(s.cpu_half.clone(), cpu_cols);
                s.gpu_buf.load(&s.gpu_half);
                self.prime();
                let s = &mut self.splits[i];
                let (cpu_out, total, cpu_t, gpu_t) =
                    concurrent(&self.pool, &self.cpu, &self.gpu, &mut s.gpu_buf, mat);
                row.total = total;
                (row.cpu_start, row.cpu_end) = (Some(cpu_t.0), Some(cpu_t.1));
                (row.gpu_start, row.gpu_end, row.gpu_cb) = (Some(gpu_t.0), Some(gpu_t.1), Some(gpu_t.2));
                self.check(&cpu_out, i, "concurrent");
            }
            "pack" => {
                let s = &mut self.splits[split.unwrap()];
                let mut cpu_dst = vec![F::default(); h * cpu_cols];
                let t0 = Instant::now();
                pack(&self.input, w, cpu_cols, &mut cpu_dst, s.gpu_buf.values_mut());
                row.total = us(t0.elapsed());
                assert!(cpu_dst == s.cpu_half, "pack mismatch");
            }
            "merge" => {
                // Merge the transformed halves taken from the reference output.
                let s = &mut self.splits[split.unwrap()];
                let mut cpu_out = vec![F::default(); h * cpu_cols];
                pack(&self.expected, w, cpu_cols, &mut cpu_out, s.gpu_buf.values_mut());
                let t0 = Instant::now();
                merge(&cpu_out, s.gpu_buf.values(), w, cpu_cols, &mut self.out);
                row.total = us(t0.elapsed());
                assert!(self.out == self.expected, "merge mismatch");
            }
            "end_to_end" => {
                let i = split.unwrap();
                let mut cpu_in = vec![F::default(); h * cpu_cols];
                self.prime();
                let t0 = Instant::now();
                let s = &mut self.splits[i];
                pack(&self.input, w, cpu_cols, &mut cpu_in, s.gpu_buf.values_mut());
                let mat = RowMajorMatrix::new(cpu_in, cpu_cols);
                let (cpu_out, _, _, _) = concurrent(&self.pool, &self.cpu, &self.gpu, &mut s.gpu_buf, mat);
                merge(&cpu_out, s.gpu_buf.values(), w, cpu_cols, &mut self.out);
                row.total = us(t0.elapsed());
                assert!(self.out == self.expected, "end_to_end mismatch");
            }
            _ => unreachable!(),
        }
        row
    }

    /// Merge a split result outside the timer and compare with the reference.
    fn check(&mut self, cpu_out: &[F], split: usize, case: &str) {
        let s = &self.splits[split];
        let cpu_cols = self.width - s.gpu_cols;
        merge(cpu_out, s.gpu_buf.values(), self.width, cpu_cols, &mut self.out);
        assert!(self.out == self.expected, "{case} g={} output mismatch", s.gpu_cols);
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

const SPLIT_CASES: [&str; 7] =
    ["cpu_alone", "metal_alone", "sequential", "concurrent", "pack", "merge", "end_to_end"];

fn main() {
    // Cargo passes `--bench`; this harness takes its settings from the environment.
    let log_height: usize = env_or("SPLIT_LOG_HEIGHT", 14);
    let width: usize = env_or("SPLIT_WIDTH", 16);
    let height = 1usize << log_height;
    let threads: usize = env_or("SPLIT_THREADS", 11);
    let samples: usize = env_or("SPLIT_SAMPLES", 200);
    let warmup = Duration::from_secs_f64(env_or("SPLIT_WARMUP_SECS", 3.0));
    let mode: String = env_or("SPLIT_GPU_MODE", "bursty".to_string());
    assert!(mode == "bursty" || mode == "primed", "SPLIT_GPU_MODE must be bursty or primed");
    let out_path: PathBuf = env_or(
        "SPLIT_OUT",
        PathBuf::from(format!("split-sweep-{log_height}x{width}-{mode}-t{threads}.csv")),
    );

    // Metal needs at least 256 KiB, so a split needs this many GPU columns.
    let min_gpu_cols = METAL_MIN_BYTES.div_ceil(height * size_of::<F>()).max(1);
    assert!(
        height * width * size_of::<F>() >= METAL_MIN_BYTES,
        "the whole matrix is under Metal's 256 KiB minimum"
    );
    let gpu_cols_spec: String = env_or("SPLIT_GPU_COLS", "all".to_string());
    let gpu_cols: Vec<usize> = match gpu_cols_spec.as_str() {
        "all" => (min_gpu_cols..width).collect(),
        "none" => Vec::new(),
        list => list
            .split(',')
            .map(|s| s.trim().parse().expect("SPLIT_GPU_COLS must be all, none or a comma list"))
            .collect(),
    };
    for &g in &gpu_cols {
        assert!(
            g >= min_gpu_cols && g < width,
            "split g={g} invalid: Metal needs {min_gpu_cols}..{} columns at this height",
            width - 1
        );
    }
    let only: Option<Vec<String>> = std::env::var("SPLIT_ONLY")
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| s.split(',').map(|c| c.trim().to_string()).collect());
    let wanted = |case: &str| only.as_ref().is_none_or(|o| o.iter().any(|c| c == case));

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .thread_name(|i| format!("split-cpu-{i}"))
        .build()
        .unwrap();

    let mut rng = SmallRng::seed_from_u64(0);
    let input: Vec<F> = (0..height * width).map(|_| rng.random()).collect();
    let cpu = Radix2DFTSmallBatch::<F>::new(height);
    let gpu = MetalBabyBearDft::new(height);
    let expected = pool.install(|| cpu.dft_batch(RowMajorMatrix::new(input.clone(), width)).values);

    let splits = gpu_cols
        .iter()
        .map(|&g| {
            let c = width - g;
            let mut cpu_half = vec![F::default(); height * c];
            let mut gpu_half = vec![F::default(); height * g];
            pack(&input, width, c, &mut cpu_half, &mut gpu_half);
            Split { gpu_cols: g, cpu_half, gpu_half, gpu_buf: AlignedMatrix::zeroed(height, g) }
        })
        .collect();

    let mut bench = Bench {
        height,
        width,
        primed: mode == "primed",
        pool,
        cpu,
        gpu,
        expected,
        full_gpu_buf: AlignedMatrix::zeroed(height, width),
        primer: (mode == "primed").then(|| AlignedMatrix::zeroed(height, width)),
        splits,
        out: vec![F::default(); height * width],
        input,
    };
    debug_assert_eq!(bench.primed, bench.primer.is_some());

    let mut cases: Vec<(&'static str, Option<usize>)> = Vec::new();
    for c in ["full_cpu", "full_metal"] {
        if wanted(c) {
            cases.push((c, None));
        }
    }
    for i in 0..bench.splits.len() {
        for c in SPLIT_CASES {
            if wanted(c) {
                cases.push((c, Some(i)));
            }
        }
    }
    assert!(!cases.is_empty(), "no cases selected");

    eprintln!(
        "split sweep: {height}x{width} (2^{log_height}), mode={mode}, threads={threads}, samples={samples}, \
warmup={warmup:?}, splits={gpu_cols:?}, {} cases/round",
        cases.len()
    );

    let mut order_rng = SmallRng::seed_from_u64(42);
    let mut shuffle = |v: &mut Vec<(&'static str, Option<usize>)>| {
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
        for &(c, s) in &cases {
            bench.run_case(c, s);
        }
        warm_rounds += 1;
    }
    eprintln!("warm-up: {warm_rounds} rounds in {:?}", start.elapsed());

    let mut rows: Vec<(usize, Row)> = Vec::with_capacity(samples * cases.len());
    let run_start = Instant::now();
    for s in 0..samples {
        shuffle(&mut cases);
        for &(c, i) in &cases {
            rows.push((s, bench.run_case(c, i)));
        }
    }
    eprintln!("measured {} rows in {:?}; all outputs matched", rows.len(), run_start.elapsed());

    // Raw samples.
    let opt = |v: Option<f64>| v.map_or(String::new(), |x| format!("{x:.3}"));
    let mut csv = String::from(
        "log_height,width,gpu_mode,threads,sample,case,gpu_cols,cpu_cols,total_us,\
cpu_start_us,cpu_end_us,gpu_start_us,gpu_end_us,gpu_cb_us\n",
    );
    for (s, r) in &rows {
        writeln!(
            csv,
            "{log_height},{width},{mode},{threads},{s},{},{},{},{:.3},{},{},{},{},{}",
            r.case,
            r.gpu_cols,
            width - r.gpu_cols,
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
    let full_metal = med("full_metal", width, &total);
    let full_metal_cb = med("full_metal", width, &gpu_cb);
    let best = full_cpu.min(full_metal);

    let mut summary = String::from(
        "log_height,width,gpu_mode,threads,gpu_cols,cpu_cols,full_cpu,full_metal,full_metal_cb,\
cpu_alone,cpu_alone_work,metal_alone,metal_alone_cb,ideal_max,sequential,concurrent,conc_cpu_work,\
conc_gpu_call,conc_gpu_cb,pack,merge,end_to_end,headroom_vs_best,cpu_slowdown,gpu_call_slowdown,gpu_cb_slowdown\n",
    );
    let prefix = format!("{log_height},{width},{mode},{threads}");
    eprintln!("\nmedians (µs); full_cpu={full_cpu:.1} full_metal={full_metal:.1} (cb {full_metal_cb:.1})");
    if bench.splits.is_empty() {
        writeln!(summary, "{prefix},,,{full_cpu:.3},{full_metal:.3},{full_metal_cb:.3}{}", ",".repeat(19)).unwrap();
    } else {
        eprintln!(
            "{:>4} {:>10} {:>10} {:>10} {:>10} {:>10} {:>9} {:>9} {:>10} {:>10} {:>6} {:>7}",
            "g", "cpu_alone", "mtl_alone", "ideal", "seq", "conc", "pack", "merge", "e2e", "headroom", "cpu_x", "gpucb_x"
        );
    }
    for s in &bench.splits {
        let g = s.gpu_cols;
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
            "{prefix},{g},{},{full_cpu:.3},{full_metal:.3},{full_metal_cb:.3},{cpu_alone:.3},{cpu_alone_work:.3},\
{metal_alone:.3},{metal_alone_cb:.3},{ideal:.3},{seq:.3},{conc:.3},{conc_cpu:.3},{conc_gpu_call:.3},{conc_gpu_cb:.3},\
{pk:.3},{mg:.3},{e2e:.3},{headroom:.3},{cpu_x:.4},{call_x:.4},{cb_x:.4}",
            width - g
        )
        .unwrap();
        eprintln!(
            "{g:>4} {cpu_alone:>10.1} {metal_alone:>10.1} {ideal:>10.1} {seq:>10.1} {conc:>10.1} {pk:>9.1} {mg:>9.1} {e2e:>10.1} {headroom:>10.1} {cpu_x:>6.2} {cb_x:>7.2}"
        );
    }
    let summary_path = out_path.with_extension("summary.csv");
    fs::write(&summary_path, summary).unwrap();
    eprintln!("\nraw: {}\nsummary: {}", out_path.display(), summary_path.display());
}

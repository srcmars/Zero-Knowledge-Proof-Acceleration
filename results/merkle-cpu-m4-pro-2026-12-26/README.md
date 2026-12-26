# CPU Merkle pilot on Apple M4 Pro

The CPU took a median of 83.38 ms to commit a 128 MiB synthetic matrix. Its dimensions match the first commitment in the 24-variable WHIR configuration in `benches/dft_gpu.rs`. Each timed call to `commit_matrix` consumes a prepared BabyBear matrix and returns a root and a tree for later openings.

| Matrix | Median time (ms) | Range of process medians (ms) | Runs with absolute drift >5% |
| --- | ---: | ---: | ---: |
| 1,024 × 16 | 0.3883 | 0.3764–0.3984 | 0/6 |
| 16,384 × 16 | 1.3140 | 1.2867–1.4000 | 2/6 |
| 2,097,152 × 16 | 83.3803 | 82.4857–87.1271 | 2/6 |

The summary includes six fresh processes per size on the same Mac in one sitting. For each process, we divided each sample's timed nanoseconds by its commit count and took the median across 30 samples. The table reports the median and range of the six process medians.

Four of the 18 included runs drifted by more than 5% in either direction. The 16,384-row case took 5.8% longer when run first than when run last, with only two observations per position. Treat these as pilot estimates. Repeat the CPU measurements alongside Metal in fresh sessions before drawing speedup conclusions.

## Run conditions

- 2026-12-26 UTC, Apple M4 Pro (Mac16,8), 10 performance and 4 efficiency cores, 24 GiB unified memory. macOS 27.3.1 (26C91), arm64, AC power, power mode 0.
- Source `ef896273024d771f9fe01b42fcbc01994b33e4f1`. Rust 1.93.0, LLVM 21.1.8, Criterion 0.8.2, Rayon 1.12.0. The optimized build used native CPU instructions and the default parallel feature.
- Each timed process requested 14 Rayon workers. A separate release check observed 14 workers and four packed field elements per vector. macOS scheduled the threads.
- Poseidon2 width 16, rate 8, eight-element digests, binary tree, cap height 0. The harness uses seed 1 for the permutation and seed 0 for the input. Criterion clones the input before timing each commit and drops the returned root and tree afterward.
- A separate CPU check on each size built a second tree from zeros, dropped it, then opened the first two rows, the row at index `height / 2` and the last row on the first tree. All 12 openings matched their original rows and verified. The verifier rejected 12 altered rows and 12 altered sibling paths.

## Reading the data

[Process results](runs.csv) give UTC timestamps, sampling mode, measured iterations, median latency, Criterion's 95% bootstrap interval for that process median, drift and outlier count. The interval describes one run. [Raw samples](samples.csv) preserve the elapsed time and iteration count for every sample in collection order. Join the files on `run`.

Drift is the percentage change from the first ten samples' median time per commit to the last ten. We kept all samples in each included run, including outliers. Runs 7, 9, 22 and 23 crossed the drift threshold. Load is the macOS one-minute load average. At process boundaries, memory pressure read 1, swap usage read 263.31 MiB and macOS reported no thermal or performance warning. These checks cannot rule out clock changes or other background activity.

Each block runs the small (S), medium (M) and large (L) cases in sequence. The recorded order was `SML MLS LSM LMS MSL SLM SML MLS LMS`.

During collection, after a Rust build overlapped a run, we adopted a rule for all attempts. If we observed build activity in any run, we repeated the entire block in its original order and kept the first replacement without observed overlap. We checked for build processes roughly once per second and at process boundaries. Short bursts of interference can escape these checks.

We observed Cargo or rustc during runs 3, 4, 6 and 12 (`build_seen=1`). Blocks 1, 2 and 4 have `included=0`. Blocks 7, 8 and 9 replaced them. The six included blocks cover every possible order once.

## Sensitivity to order and exclusions

Each position shows the median of two included runs. The last column shows the median of all nine attempts per size. Including the three interrupted blocks changes the largest case by 0.13%. All times are in milliseconds.

| Rows | First | Second | Third | All attempts |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 0.3804 | 0.3854 | 0.3957 | 0.3921 |
| 16,384 | 1.3731 | 1.3083 | 1.2973 | 1.3299 |
| 2,097,152 | 85.0793 | 84.9803 | 82.8768 | 83.4927 |

## Repeat the pilot

From the repository root with Rust 1.93.0 installed, use a fresh export and the [recorded dependency lock](Cargo.lock). The original build used cached dependencies with `--offline`. The commands below let Cargo fetch any missing dependencies.

```sh
set -eu
work=$(mktemp -d)
git archive ef896273024d771f9fe01b42fcbc01994b33e4f1 whir-p3-metal | tar -x -C "$work"
cp results/merkle-cpu-m4-pro-2026-12-26/Cargo.lock "$work/whir-p3-metal/"
cd "$work/whir-p3-metal"
export RUSTFLAGS=-Ctarget-cpu=native RAYON_NUM_THREADS=14
cargo +1.93.0 bench --locked --bench merkle_commit --no-run
bench=$(find target/release/deps -type f -name 'merkle_commit-*' -perm -111)
for order in LSM MSL SLM SML MLS LMS; do
    for pos in 1 2 3; do
        case $(printf %s "$order" | cut -c "$pos") in
            S) rows=1024 ;;
            M) rows=16384 ;;
            L) rows=2097152 ;;
        esac
        sleep 5
        CRITERION_HOME="$work/$order-$pos" "$bench" --bench --exact \
            "merkle_commit/cpu/${rows}x16" --sample-size 30 \
            --warm-up-time 3 --measurement-time 5 --noplot
    done
done
```

Run on AC power with other builds idle. The loop replays the six included orders. We checked for active builds, AC power and normal memory pressure every five seconds before each launch, waiting at least five seconds between processes. Use the `median` field in each case's `new/estimates.json`. Criterion's console can report a different estimator.

The measured binary had SHA-256 `c6f0570f82211e8f1a8ad3937e8d9b62fa2f6561ef9d370bd07432fdb1842e22`.

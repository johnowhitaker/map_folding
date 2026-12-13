# Map folding

An exact square map counter for [OEIS A001418](https://oeis.org/A001418).
The [original experiments](old/README.md) are preserved in `old/`.
The new C++20 solver uses the same noncrossing matchings, spiral numbering
and square symmetries as the [archived solver](old/sym_fold.cpp), which
credits [gsitcia on Code Golf](https://codegolf.stackexchange.com/questions/276709/).

## Running locally

```sh
make
make check
build/fold 6
build/fold 7 12
```

The arguments are side length and optional worker count. The default is the
reported hardware concurrency. The integer on stdout counts linear orders
of labeled cells, including all cuts of the stack cycle. Diagnostics go to
stderr. A C++20 compiler with unsigned 128-bit integers is needed. Python 3
is only used by the tests and the optional checkpoint wrapper.

For a long run on macOS or Linux, use the same command to start or resume.

```sh
python3 sweep.py 8 --threads 12
```

This uses only the local CPU. Progress is saved after each block of 32,768
interiors. Ctrl+C discards at most the active block. The default checkpoint
is `build/8x8.json`. Use `--checkpoint PATH` for a separate run. A finished
checkpoint returns the saved answer immediately.

## The algorithm

Different partial folds can leave exactly the same problem for the remaining
border. The solver determines which stack gaps could still be used, removes
irrelevant information, and looks up a count by the resulting record.
It uses a smaller representation for the last row. See [the derivation and
proof](METHOD.md). Both caches check full keys, so a hash collision only
affects performance. Short trial extensions choose which way around a given
interior to work.

## Reproducing subsets

A job fixes the cyclic stack of the (n−2)×(n−2) interior, subject to symmetries.
`--start I` is zero-based, `--stride S` takes every S-th interior from I,
and `--limit K` stops after K selected interiors or the end of the stream.
A slice includes each job's orbit weight and the n² stack cuts. Sum disjoint
slices to recover the full answer. Skipping to a late index regenerates the
preceding interiors, without solving their outer rings.

```sh
build/fold 8 12 --limit 100000
build/fold 8 12 --start 103 --stride 2401
build/fold 9 1 --limit 1 --check
```

For 8×8 the indices match the archived depth-36 stream. For 7×7 the solver
reduces the entire 5×5 interior under the eight grid symmetries and reversal.
The experimental 9×9 path uses a 3×3 seed and depth 49. Only small slices
have been tested for 9×9. It uses 128-bit gap masks and counts. The counter
does not support arbitrary precision.

`--check` repeats every selected job with a simple insertion search in the
original orientation, without either cache. Use it on small subsets. The
optional `python3 check.py --long` also checks the complete 7×7 count and
the archived first 100,000 jobs of 8×8.

## Local results

Measured on a 12-core M3 Pro, using 12 threads on 2026-12-11. The earlier
times are from the [archived experiments](old/EXPERIMENTS.md). CPU load,
temperature and compiler version can affect the comparison.

| Computation | Count | Earlier time | New time | Speedup |
|---|---:|---:|---:|---:|
| All 6×6 | 123,912,532,224 | 2.53 s | 0.34 s | 7.5× |
| All 7×7 | 129,950,723,279,272 | 1,034.94 s | 213.86 s | 4.8× |
| First 100,000 jobs of 8×8 | 35,390,073,426,944 | 154.04 s | 7.97 s | 19.3× |

The 7×7 run used 465,883 interior representatives. It performed 1,152,465,548
cache probes with 441,482,620 hits and 49,925,635 empty reachability tests.
Those numbers can vary with worker assignment. The total is deterministic.

**The M3 Pro 8×8 timing covers a partial count.** Two systematic samples
across the 240,192,829-job stream project about 18 hours on the laptop.
The [full desktop sweep](#desktop-88-sweep) took just over 27 hours.

| Start | Stride | Selected | Subtotal | Solve time | Projected full solve |
|---:|---:|---:|---:|---:|---:|
| 103 | 2,401 | 100,039 | 65,559,375,250,944 | 26.50 s | 17.7 h |
| 1,247 | 3,659 | 65,645 | 44,883,481,411,584 | 17.89 s | 18.2 h |

Multiply `solve_s` by 240,192,829 and divide by the selected job count.
The samples took 38.10 and 29.46 seconds end to end. Each walked the
entire interior stream once, so the roughly 12 seconds of generation
should only be added once to a full run. The samples do not predict
sustained thermals, sleep or other workloads.

## Desktop run and CUDA benchmark

On 2026-12-11 an Intel Core i7-6900K and an RTX 3090 counted
**129,950,723,279,272** foldings of 7×7 in **21.15 seconds** end to end.
The final run spent 20.31 seconds in the counting pipeline. A repeat with
the same merge and handoff depths took 21.59 seconds. Earlier versions
took 24.04–24.57 seconds with three streams and 30.40 seconds with one.

The biggest win in the last pass was skipping a merge that cost more CPU
time than it saved on the GPU. On the earlier implementation, feeding
50,000 interiors through the CPU and transfers alone took 2.54 seconds
versus 2.61 seconds with GPU counting enabled. See [the algorithm and
measurements](METHOD.md#cpu-and-gpu-pipeline).

These desktop tests used 12 CPU workers on six physical cores, sharing them
with a lower priority 8×8 calculation. Both jobs left two physical cores
free. The laptop timings above use different hardware.

The optional CUDA executables were tested with CUDA 13.4 and GCC 15.2.
The default architecture is `sm_86`. Override `NVCC`, `CUDA_ARCH` or
`NVCCFLAGS` in make if needed.

```sh
make check-gpu
build/hybrid 12
build/hybrid 12 0 8 3
```

The arguments are CPU workers, interior limit (0 for all), stride, and
zero-based offset. The last example runs shard 3 of 8. For an eight-card
7×7 count assign one process per GPU using `CUDA_VISIBLE_DEVICES` and
offsets 0 through 7. Sum the eight integers on stdout. The CPU and GPU
use the same seed order. `make check-gpu` compares a small subset.

### Rough eight-GPU projections

These projections assume each A10G matches the measured RTX 3090 and
each card has enough host resources to sustain the measured throughput.
All measurements were on one card. No cloud machine was used.

| Grid | Work measured on the 3090 | Ideal eight-way time | Planning range |
|---|---|---:|---:|
| 7×7 | All eight shards, run separately, 3.29–3.43 s each | 3.43 s | 4–7 s |
| 8×8 | 100,000 random interiors, 6.75–7.08 s | 34–35 min | 45–70 min |
| 9×9 | 24,000 random interiors, 4.59–4.71 s | 46–47 days | 2–3 months |

For 7×7 the eight measured subtotals sum to the exact result. The ideal
time is the slowest shard including startup. For the larger grids,
multiply pipeline time by the [full job population](METHOD.md#sampling-the-gpu-workload),
divide by the sample size, then divide by eight. The populations are
240,192,829 and 166,305,076,874. On one 3090 this suggests about
4.5–4.7 hours for 8×8 and 8,800–9,100 GPU-hours for 9×9.

The planning ranges allow roughly 50–80% of ideal scaling for shared CPU,
memory bandwidth, transfers, load imbalance and coordination. These ranges
are engineering estimates. Sampling uncertainty is separate. Matching
the test allocation eight times would mean 96 CPU workers on 48 physical
cores. The 9×9 sample is
a tiny fraction of the search and rare expensive interiors can change the
estimate materially. A real 8×8 or 9×9 GPU sweep still needs a streaming
interior generator, partitioning, checkpointing and final reduction.
The larger CUDA executables currently count supplied sample files.

### Reproducing the GPU samples

```sh
make build/sample build/hybrid8 build/hybrid9
build/sample 8 50000 12 87651 - --check > build/8a.sample
build/sample 8 50000 12 7171 - --check > build/8b.sample
cat build/8a.sample build/8b.sample > build/8.sample
build/hybrid8 12 build/8.sample
```

For 9×9 use `build/sample 9 12000` with the same thread count and seeds,
then combine the samples and run `build/hybrid9`. Generating the rank table
from scratch (the `-` argument) includes a full inner count. A file with
one unweighted child count per seed can be used instead. The generator
checks that the orbit-weighted sum reproduces the known inner result.
`--check` counts the sampled jobs independently on the CPU. Compare the sum
of the two reference subtotals with the CUDA output. Different C++ standard
libraries can produce different samples for the same random seed.

The samples generated with libc++ on the Mac and checked on the PC gave
67,102,960,639,232 for the combined 8×8 sample and 42,169,567,903,992
for the combined 9×9 sample. Both matched the CPU references. These
subtotals are for draws with replacement and do not extend the sequence.

### Desktop 8×8 sweep

The Intel Core i7-6900K counted **162,403,827,553,180,928** foldings of
8×8 using only the CPU. The checkpoint recorded **27 h 6 min 15.58 s**
(97,575.58 seconds) from December 11 to December 12, 2026 (PST).

The final checkpoint (`build/8x8.json`) marked the sweep complete after
all 240,192,829 interiors. Its count and the solver's final stdout both
matched the [archived result](old/docs/8x8-method.md) exactly.

The `map-fold-8` user service ran commit `64dd5f4` built with GCC 15.2.
It used 12 workers on six physical cores at nice level 15, leaving two
physical cores free. It saved a checkpoint every 32,768 interiors.
To reproduce the run in the foreground, adjust the CPU list for the
machine's sibling mapping from `lscpu -e=CPU,CORE`.

```sh
taskset -c 2-7,10-15 nice -n 15 python3 sweep.py 8 --threads 12
```

## Probing 9×9 locally

```sh
make build/pilot
build/pilot 8 1225 12 42 > build/calibration.csv
build/pilot 9 40000 12 20261211 > build/pilot.csv
```

The arguments are side, number of centers, threads and random seed.
The [sampling method](METHOD.md#a-pilot-for-a-grid-that-is-too-large-to-finish)
uses exact subtree sizes to select an extension by rank. Each selected
interior is solved to completion. The aggregate is a statistical estimate.

The 40,000-center pilot took 31.5 seconds. The weighted estimate for the
known 7×7 inner count was 1.324 × 10¹⁴, within 2% of the actual 1.300 × 10¹⁴.
The estimated 9×9 outer work was about 256,000 CPU-hours at local speeds.
A smaller 4,000-center run (seed 42) gave about 170,000 CPU-hours. The
largest 1% of contributions in the larger run made up 62% of its work
estimate. Treat the scale as exploratory. It is a poor basis for a cloud
budget. The most useful next experiments would target the heavy interiors
and test whether the cache can share work one ring earlier.

As a calibration, 24 runs of the 8×8 pilot with all 1,225 centers
(seeds 101089 × k for k from 1 to 24) averaged 1.608 × 10¹⁷ folds,
about 1% below the known 1.624 × 10¹⁷. Individual estimates ranged
from 1.189 × 10¹⁷ to 2.084 × 10¹⁷. For planning a laptop run, prefer
the direct 8×8 timing samples above.

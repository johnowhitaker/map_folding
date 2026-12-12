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

**The 8×8 timing is a partial count.** Two systematic samples across the
240,192,829-job stream give a rough full-run projection of 18 hours.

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

On 2026-12-11 an Intel Core i7-6900K and an NVIDIA RTX 3090 counted
**129,950,723,279,272** foldings of 7×7 in **24.04 seconds** end to end.
Two full runs of the three-stream solver took 24.57 and 24.04 seconds.
The CPU and GPU pipeline took 23.03 and 22.48 seconds respectively. The remaining time includes
CUDA setup, seed generation and buffer allocation. A first version with
one stream and nine cells left on the GPU took 30.40 seconds and gave
the same total. The faster build used three streams and ten cells left.
See [how the hybrid solver works](METHOD.md#cpu-and-gpu-pipeline).

All desktop runs used 12 CPU workers pinned to six physical cores, sharing those
cores with the lower priority 8×8 calculation. The other two physical
cores were excluded from both jobs. This is a different machine from the
M3 Pro above. These timings do not measure a same-machine GPU speedup.

The optional 7×7 executable needs a CUDA toolkit with C++20 support.
It was tested with CUDA 13.4 and GCC 15.2. The default architecture is
`sm_86`. Set `NVCC`, `CUDA_ARCH` or `NVCCFLAGS` in make if needed.

```sh
make check-gpu
build/hybrid 12
```

The optional arguments are CPU workers, an interior limit (0 for all)
and a stride. The CPU and GPU use the same 7×7 seed order. For example,
`build/hybrid 4 32 107` selects the same interiors as
`build/fold 7 4 --limit 32 --stride 107`. The GPU version is specific to 7×7.

### Desktop 8×8 sweep

Started 2026-12-11 at 17:48:29 PST from commit `64dd5f4` with GCC 15.2,
12 CPU workers, nice level 15, and checkpoints every 32,768 interiors.
The equivalent foreground command on this machine is below. The affinity
mask depends on the machine's sibling mapping from `lscpu -e=CPU,CORE`.

```sh
taskset -c 2-7,10-15 nice -n 15 python3 sweep.py 8 --threads 12
```

The run uses a user systemd service called `map-fold-8`. Progress and the
eventual result are recorded in `build/8x8.json`. Verification requires
all 240,192,829 interiors, the completion flag, and agreement of the
checkpoint and stdout with the [archived result](old/docs/8x8-method.md).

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

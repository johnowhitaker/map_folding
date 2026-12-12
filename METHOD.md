# Counting the unfinished border

For a square of side n, take the cyclic stack order of its inner (n−2)² cells.
There are 4(n−1) cells left, forming a cycle around the border.
The central question is which information a partly placed border can forget.

## The geometry of gaps

Draw the cyclic order on a circle. Distribute the grid edges among four
pages by direction and the parity of the crease coordinate. Each page is
a matching. A legal order has no alternating endpoints of two chords on
the same page. These are the same constraints as in the
[archived counter](old/sym_fold.cpp).

A gap is the open interval after an already placed cell. On one page the
chords partition the disk into faces. Two gaps are in the same face exactly
when they can be joined without crossing a placed chord. A placed cell with
a future mate is a **stub** on this page. It is on the face of the gap after
it because no chord on this page is incident to it yet.

To follow a face from a gap, go to the next cell. If it is already matched
on this page, jump along that chord. The gap after the resulting cell is
the next one on the face. This permutation gives the bit masks in `face`.

Enumerating insertions in a fixed order counts a completion once, since
deleting the inserted cells in reverse gives its unique history. At the end
each directed cycle gives n² different linear stack orders.

## Projecting a prefix to a smaller counting problem

Start the border at the first noncorner of a side and follow it around.
After the first insertion the unplaced vertices form a path. Each noncorner
has a fixed spoke to the inner square. The path ends also have fixed
neighbors in the placed part of the border.

1. Temporarily ignore crossings *between* future edges. For each future
   vertex, a candidate gap must be on the face of each of its stubs.
   Along a future edge both gaps must lie in the same face on its page.
   This includes the possibility that both vertices use the same gap.
2. Run a forward reachability pass along the path and a backward pass from
   the closing stub. The intersection gives the gaps on some walk meeting
   all these requirements. Empty reachability proves zero completions.
3. Keep the union of these gaps in cyclic order, interspersed with the
   labeled stubs. At a surviving gap keep the face label on a page if a
   surviving candidate there needs that page. Also keep the face of each
   stub. Relabel faces by first occurrence on each page. Start the record
   at the most recently placed cell, which is always a stub.
4. Look up the record. On a miss, count by exact insertion in the original
   cycle, including the crossing checks omitted by the reachability pass.
   Save the resulting count. Collisions evict entries. A hit requires
   equal record lengths and a comparison of the full records.

### Why equal records imply equal counts

Take a completion and write the ordered list of new cells in each old gap.
Every nonempty list is in a retained gap by step 2. Transfer these lists
unchanged to the corresponding gaps in the second prefix.

* Every future edge still lies within one old face on its page. The record
  includes the necessary labels for both endpoints, even when one is a stub.
  Thus the edge crosses no old chord.
* For two future edges, the cyclic order of their four endpoints is
  unchanged. This holds even when multiple endpoints are in one gap,
  because we transfer the ordered lists. Thus no new crossing is introduced.

These operations are inverse under exchange of the prefixes. The argument
requires no claim that all walks in the relaxation are realizable. It also
explains why simply remembering the relative order of the perimeter cells
would lose information.

## The last row

With one full side left, including its corners, every new cell has a stub
on the same page P. Only the gaps on P faces containing stubs are reachable.
Walk those faces in order of their least numbered stub. Record each stub
and gap in face order, with separators between faces. This numbers all
reachable gaps. For each of the two transverse pages, record the successor
permutation on those gap numbers, skipping all other gaps.

This smaller record suffices without knowing the global order between
different P faces. On each page, two edges in different old faces cannot
cross. Inside one face the cyclic order of the retained gaps and stubs is
known, and the same ordered lists of new cells can again be transferred.
The fourth page has no new edges. This is the `last_row` specialization.

## What still grows

The cache is bounded per worker and search depth. It avoids many repeated
suffixes, but it still visits the inner squares and many partial borders.
There is no asymptotic complexity claim. A trial extension in each of eight
orientations estimates the cost of the early sides. It only selects the
traversal order, independently of the central orbit multiplier. A poor
estimate affects runtime, never the set of completions.

## A pilot for a grid that is too large to finish

Sampling the first few 9×9 jobs can give very misleading results. Instead,
consider a future exact search that reduces 5×5 interiors under all the
symmetries, enumerates their 7×7 extensions, and sends each extension to
the 9×9 border solver.

The pilot samples the 5×5 representatives uniformly without replacement.
For each selected representative s with orbit size w, it computes the
exact number C of 7×7 extensions with the cache. It draws a rank uniformly
in [0,C) and follows the path to that extension. Child counts let it skip
whole subtrees. It then counts **all** 9×9 completions of that one interior.
If C is zero the contribution is zero.

Let X be the resulting number of outer extensions, T the CPU seconds spent
on that final ring, and R the number of 5×5 representatives. Over the
sample, the corresponding estimates are

* 9×9 fold count ≈ R × mean(81 w C X)
* 7×7 fold count ≈ R × mean(49 w C), a calibration against a known value
* final ring CPU seconds ≈ R × mean(C T)

Conditional on s, multiplying X by C estimates the sum over every extension
of s, since each had probability 1/C. Orbit weights belong in the fold
counts. Computational work is done once per representative. Timings depend
on cache reuse, load and hardware. They exclude generation of interiors
and other overhead. This estimates a sweep using 5×5 representatives.
The direct 9×9 slice CLI uses a smaller seed so it can reproduce the old
experimental job indices.

The analogous experiment for 8×8 uses 4×4 representatives and 6×6
extensions. Even a sample touching every 4×4 representative has sampling
error in its outer estimate, because it draws only one extension per
representative. No pilot output is an exact new sequence term.

## CPU and GPU pipeline

The hybrid solver reuses the same center representatives, orbit weights
and orientation heuristic. The CPU merges equal records at one depth, then
expands further before handing the work to CUDA.

| Grid | Placed cells at merge | Placed cells at handoff | Remaining |
|---|---:|---:|---:|
| 7×7 | 36 | 39 | 10 |
| 8×8 sample | 46 | 53 | 11 |
| 9×9 sample | 64 | 70 | 11 |

The cache stores the index of a pending task. Each hit increases the task's
multiplicity before the next layer is expanded. Eviction leaves the previous
task in the work list. A generation tag scopes each index to its interior.
The correspondence proved above guarantees that replacing a group with
a weighted representative preserves its count.

On 7×7, dropping the earlier merge at 33 cells reduced projection attempts
from 76,540,117 to 63,615,321. The GPU had to process only 336,364 extra
tasks out of about 466 million. The CPU also reuses strip counts in reverse
on odd grids and enumerates 5×5 seeds in parallel, concatenating them in
the original traversal order. All worker counts give the same shard indices.

Each CUDA lane takes a task from a shared counter and explores the remaining
cells by exact insertion. A 32-bit word at each gap holds four mates of
the successor. At 7×7 and 8×8 it also holds the successor itself. At 9×9
the fields are seven bits wide, so the solver recovers the successor
from its mate via the same matching when needed. The two face walks can
advance together. The lowest bit in a saved gap mask gives the position
to undo. Clearing it gives the remaining choices. This avoids reserving
bits within the mask for an extra index. The 9×9 kernel uses 128-bit
gap masks and accumulates partial totals with carry.

Four streams have independent device buffers and work counters. Each
stream's copy and kernel finish before its pinned host buffer returns to
the pool. Summing weighted counts and multiplying by n² restores all
cuts of the directed cycles.

## Sampling the GPU workload

For a full 8×8 search the jobs are the 6×6 extensions of the 4×4 seed
representatives. For 9×9 they are the 7×7 extensions of the 5×5 seed
representatives. `sample.cpp` computes the exact number of extensions per
seed and checks their weighted sum against the known inner count.
The sums *without* orbit weights are 240,192,829 and 166,305,076,874
respectively. These are the counts of jobs a sweep would actually execute.

The program draws independent uniform integer ranks with replacement
across the entire unweighted population. It locates each corresponding
seed by binary search. For 8×8, many ranks land in one subtree, so a
single traversal collects its sorted ranks. For 9×9, the program
uses subtree counts to descend to individual ranks. Each resulting job
carries the orbit weight for computing a subtotal. Time extrapolation
uses the number of jobs, with no additional weighting.

This differs from the two-stage CPU pilot above. The GPU sample selects
large subtrees proportionally more often and times the pipeline directly.
The timed work includes merging, generating and transferring the tail
tasks and counting them. The timed work excludes generating the random
draws and validating sample files. A production sweep would stream
interiors in order, with no random unranking per job.

# Tier-2 timing, 22 December 2026 (JDyn b1c4df9)

Report: report.md. All 120 runs ok. Octave's times are pydyn's of 9 December, from another cloud machine, and so are pydyn's.

Two costs found while reading the results, neither fixed yet:

1. **Loading XLSX.jl on first use invalidates compiled code.** `data/mod1a`: first call 14.6 s, second 39.5 s, then 2.2 s. XLSX.jl loads
   Colors.jl and FixedPointNumbers.jl, whose methods for `reinterpret`, `reduce_first`, `length`, `clamp` invalidate thousands of JDyn's
   compiled methods, so the next call compiles again. Plots.jl loads the same packages. Since the cold-start branch XLSX.jl is
   loaded lazily (it saves 0.5 s of `using JDyn`); before that the second call took 3.6 s.
2. **A full garbage collection costs about 0.5 s with JDyn loaded** (0.08 s in plain Julia, 0.32 s with JDynCore, 0.42 s with JDynWarm):
   it walks the compiled packages. In `ep/zeroshocks/rstrue` 60 of 80 s are collection: 50.6 GB allocated, 114 full collections. The
   allocations are in `_ep_problem0` / `_ep_problem1` (extended_path.jl): the equations and derivatives are evaluated into new arrays
   at every node and period, and the sparse matrix is assembled from growing lists. The memory limit (1.5 or 4 GB) makes no difference.

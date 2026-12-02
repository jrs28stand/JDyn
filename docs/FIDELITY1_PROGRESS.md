# fidelity1 progress log (branch fidelity1 from main de7a168)

Standard (Jacob, 2 Dec): every difference from Dynare 7.2 / Octave 8.4 is traced call by call to its first divergence and then
fixed, or proven (Octave's intermediate values fed into JDyn reproduce Octave bit for bit from there, and the diverging operation is
named with the reason it cannot be reproduced). Scratch: /tmp/fid (Octave copies of Dynare's matlab tree in /tmp/fid/dyn with traced
routines). Octave harness validated on fs2000_ML: 8 iterations, 1396 calls, the reference store's mode (Using /root/ref/dynare-7.2
with its build-octave; no DYNARE_BUILD_DIR needed).

## New: src/octave_arith.jl (one place for Octave's elementary arithmetic)
The scattered helpers (cmaes' glibc exp/log/pow and reference dgemv/dgemm loops, fminunc's ddot/dgemv('T')/norm_accumulator_2) moved
into one file; optimisers' own bookkeeping uses them unconditionally (small vectors: no measurable cost).
Debugging hook `JDyn._OBJ_TRACE[]` (estimation.jl): called after every `_dsge_likelihood` evaluation; nothing by default.

## Item 1: csminwel Cliff test tolerance -- DONE
- Trace (Octave: csminit1.m/bfgsi1.m shadowed, every csminit's g, H0, dx, dxnorm, dfhat, gnorm and every BFGS update recorded;
  /tmp/fid/cliff): JDyn's inputs fed with Octave's values:
  - first divergence: csminit call 1, `gnorm = norm(g)`: Julia's `norm` (BLAS dnrm2-style) != Octave's norm_accumulator_2 (differs
    in 17 of 34 csminit calls); `dxnorm` likewise (14 of 34); `dx = -H0*g`: OpenBLAS dgemv != reference dgemv in 24 of 34 (from
    call 2); bfgsi1: H differs from update 4 of 15. With Octave's norm and reference-order dgemv/ddot all 34 csminit and 15 BFGS
    updates are bit-identical to Octave's.
  - also: `factor^0.6`, `factor^6` and `norm(x2-x1)^2` are pow() in Octave (glibc); Julia's `^` is its own (now _gpow).
  - the test objective tobj.m: Octave's scalar `x^2` is std::pow, which differs from x*x in about 1 in 1000 cases (1e5 random
    arguments: 92 differ). The Julia test objective now uses pow (with it, the objective equals Octave's at all 439 points; with
    x*x at 438).
- Fix: src/estimation.jl `_csminit`, `_bfgsi`, `csminwel` (also used by newrat/mr_gstep).
- Before: first 31 calls identical, final fh 3.35e-8 from Octave's (test tolerance 1e-7).
  After: all 439 calls, itct 22, fcount 439, retcode 6 identical, fh and xh bit-identical (0.0). Test restored to 1e-12 and
  asserts bit identity of every call and of the end point.

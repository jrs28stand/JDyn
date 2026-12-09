# PORTS5 progress (9-10 Dec)
Branch ports5 from 8a87d67 (includes ports4). Dev runner /tmp/jr-ports5, acceptance out /home/claude/accept_ports5 (`/tmp/acc.sh <id>...` wraps run+compare).

## Item 1 (ramsey_ex_aux)
- `_mldivide` (optimal_policy.jl) sends a rectangular A through `_os_dmsolve` (dmperm + SPQR) in Octave mode.
- First divergence: NOT the multiplier solve alone. Call-by-call trace against Octave (shadow dyn_ramsey_static.m logging x, xx, A, y, -A\y): at the very first call
  the steady-state vector (c from the user's find_c.m -> csolve) differed by 1e-14 because the interpreter's `csolve` builtin was a generic NLsolve root finder, not csolve.m.
  Fix: the builtin runs a faithful port of csolve.m (occbin_filter.jl `csolve`, now with gradfun=nothing = forward-difference gradient, and Octave-stream randn for the random search);
  dyn_ramsey_static's own csolve no longer evaluates f0 twice (6 calls as Octave, was 8). Then `mult = (-A)\y` through `_os_dmsolve` (Octave mode, rectangular).
- Evidence: all six Octave dyn_ramsey_static calls bit-equal in x, xx, y and mult; dr.ys of the file bit-equal to Octave's. Test: test/test_ports5.jl.

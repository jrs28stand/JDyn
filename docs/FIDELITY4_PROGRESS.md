# fidelity4 progress log (branch fidelity4 from main 175400c)

Standard (Jacob): no difference is accepted as noise without the first divergence found by a call-by-call trace from identical
inputs, then a fix or a replay proof naming the diverging operation; no tolerance relaxed.
Scratch: /tmp/fid4w. Single-id acceptance: /tmp/fid4acc.sh <ids> (accept_jdyn.py with ACCEPT_TAG=fid4, out /home/claude/accept_fid4,
then accept_compare.py; verdict rows: python3 /tmp/fid4v.py <ids>). Runner: /tmp/jr-fid4.

## Item 1: decision_rules/ar_qz_test (regression match -> port-error) -- DONE
Cause: not the QZ. mech3's afb581f made `[info, ...] = stoch_simul(...)` in a .mod file's MATLAB lines run for real; the file's second
call (qz_criterium = 1-1e-6, so the unit root is unstable) sits in a `try`, and the BlanchardKahnError escaped it because the session's
try/catch only catches MatlabError. In Dynare the call fails inside the try (stoch_simul(var_list_) with one argument fails at its first
use of options_; with four arguments print_info raises error() without noprint), error_indicator stays 0.
Fix (src/matlab_driver.jl, src/results.jl): the builtin turns SteadyStateError/BlanchardKahnError into a MATLAB error (print_info);
under noprint it returns Dynare's info code (3/4/5/7, 20) as info(1) (was always 0); the one-argument form from a .mod file is an
error as in Dynare 7.2 (`'options_' undefined`; the MATLAB driver keeps its one-argument convenience).
Test: test/test_fidelity4.jl (item 1). Acceptance: decision_rules/ar_qz_test port-error -> match.

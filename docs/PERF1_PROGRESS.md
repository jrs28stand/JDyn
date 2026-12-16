# perf1 (16 Dec 2026): easy wins of the profiling round, model cache

Branch `perf1` from `tier2` af16917. Profile: /home/claude/work/tools/docs/jdyn-profile-16dec.md. Details, bit-identity evidence and timings:
docs/RUNTIME_PERF.md, section "Round perf1".

| item | status | commit |
|---|---|---|
| 1 typed glibc pointers (exp/log/pow/log10/log2), glibc kept in both modes (Jacob 21:34), wrappers out of line | done | bf2bdeb, 4b4dad6 |
| 2 `@nospecialize` on `_pf_eval_periods!`, `_po_call` | done | f177e0c |
| 3 cycle/logarithmic reduction in place; `_rdgemm`/`_rdgemv`/`_rdgemm_acc` without input copies | done | 811e852 |
| 4 identification spectrum: slices hoisted | done | 7677f56 |
| 5 conditional forecasts: per-period quantities hoisted | done | b63548b |
| 6 MEX: cached dlsym, no argument copies | done | 9a0b0df |
| 7 `disclyap_fast` buffers (both modes) | done | ebc52d3 |
| 8 in-process model cache (`JDYN_MODEL_CACHE=<n>`, default 32, 0 off) | done | 399e289 |

Bit identity: old-vs-new function checks and the 10 flagged files end to end (oo_, M_.params, written .mat files), both modes: identical.
Tests: test_model_cache, test_mech3, test_r5, test_option_policy, test_review, test_fidelity1/2/4/5, test_analytic, test_forecast,
test_m2, test_o2, test_r2, test_identification, test_perfect_foresight, test_discretion, test_optimal_policy, test_dynare_bugs,
test_optimizers_exact, test_moments, test_moments_order2, test_korder, test_m3, test_o1, test_compile: all passed.
Acceptance (ACCEPT_TAG=perf1, 10 ids, Octave mode): verdicts and `identical` equal to accept_main_0bf9e24 for all 10 (5 identical, 5 match).

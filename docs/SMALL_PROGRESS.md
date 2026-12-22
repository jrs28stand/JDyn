# Branch `small`: log (22 Dec)

## 1. Default mode: files that stopped while tracing
Default mode = `JDYN_OCTAVE_EXACT=0 JDYN_ACCEPT_REPLICATE_BUGS=0 JDYN_ACCEPT_RNG=julia` (checked: `octave_exact=false`). Each file was run
after its meson.build predecessors, in one scratch folder. `isoctave` in a `.mod` is true only with `random=:octave`, so passing with
`:octave` alone does not show that the draws are the cause; the runs below with other draws do.

| file | class | evidence |
|---|---|---|
| loglinear/example4_loglinear_histval | (a) predecessor missing | passes with predecessors; alone: `load: unable to find file results_exp_histval` |
| pac/trend-component-14/substitution | (a) | passes with predecessors; alone the preprocessor cannot open an `.inc` a predecessor writes |
| var-expectations/6/substitution | (a) | same |
| model-inversion/bk-1/solow_ces | (b) draws | check `max abs error < 1e-5` on a quantity of size 2.5e5: JDyn Julia draws 1.30e-5, Octave draws 9.4e-6; **Dynare 7.2** gives 1.45e-5 with the default seed and 1.8e-5 with seed 2 |
| model-inversion/bk-2/solow_ces | (b) draws | check `max abs(e_x - inverted) <= 1e-5`: Julia draws 1.05e-5, Octave draws 8.08e-6; **Dynare 7.2** 8.08e-6 default seed, 1.07e-4 with seed 2 |
| occbin/model_irrcap_twoconstraints/dynrbc, dynrbc_0_std_shocks | (b) draws | option 2 draws its shocks after `randn('seed',1)` (dynrbc_common.inc). **Dynare 7.2 fed JDyn's 40 Julia-mode shocks does not converge either**; with its own it does (option 2 alone, plotting lines removed) |
| particle/dsge_base_gf | Dynare-bug correction | `gf-weight-floor`: with only that line forced back, all four (random, replicate) combinations pass. **Dynare 7.2 with the floor removed from gaussian_filter.m fails too** ("vertical dimensions mismatch"). Not changed: decision for Jacob |
| estimation/MH_recover/fs2000_recover (also _tarb, _3) | (d) JDyn fault, fixed | Julia-mode chains saved no generator state, so `mh_recover` / `load_mh_file` continued on another stream. Now saved and restored; test in test_samplers.jl. **Default-mode RWMH draws of `dynare()` differ from before** (all chains now come from `sample_mcmc`) |

Found on the way (not changed, needs a bug id if it is to be corrected): `mh_recover` of a chain that saved **two or more** of its files in the
crashed session overwrites file 1 and leaves the last file missing. Dynare 7.2 (posterior_sampler_initialization.m, `NewFile` only advanced when
the number saved equals it) does the same: reproduced with 3 files per chain, `mcmc_diagnostics: ... some MCMC files are missing`. JDyn
reproduces it in both modes.

`estimation/MH_recover/fs2000_slice_recover` is refused (`save_tmp_file` recovery is not supported) in either mode.

### Proposal: a full acceptance check in the default mode (not run)
- Environment: the three variables above **and `JDYN_ACCEPT_REPLAY_DIR=""`** (otherwise recorded Octave draws are still replayed for the
  override ids, whatever the RNG setting); its own `--out`.
- Gate 1, runs: every file that matches in the Octave-mode run finishes without error. Each exception goes into a committed list with its
  class and proof (draw-dependent own check; bug id, shown by the same run with `JDYN_ACCEPT_REPLICATE_BUGS=1` passing).
- Gate 2, numbers: many stored fields depend on the draws, so verdicts against the Dynare references cannot be read directly. Find those fields
  by running the default mode twice with different Julia seeds (the worker has no seed switch that I found; it would need one); compare the
  other fields with the usual tolerance classes.
- Each remaining difference: rerun with replication on; if it goes away it is a named correction, otherwise investigate.
- Cost: about two sweeps, plus reruns of the failures.

## 2. Reading oo_ in MATLAB code
Reads of `oo_.a.b.(c)(k)` no longer deep-copy `oo_`; only the value leaving the expression is copied. moments/fs2000_post_moments warm: 27-32 s
before, 13-15 s after (other jobs on the machine). Three other files with MATLAB code: no measurable change. `oo_` identical field by field
(fs2000_post_moments: except unseeded prior draws and a runtime, which also differ between two runs of the same code). Aliasing tests:
test_interp_oo_values.jl (pass before and after).

## 3. bench/tier2 random numbers
`--rng octave` (default) / `julia`. **Not yet run** on ep/hybrid/rs, ep/zeroshocks/rstrue and model_irrcap_twoconstraints/dynrbc (stopped to
leave the machine to another build): `python3 bench/tier2/tier2_jdyn.py run --out <dir> --only <the three ids> --ignore-load`.

## 4. Docs
METHODS_AUDIT counts and stale rows; new CAPABILITIES.md (acceptance figures of main 1573b35; tests not re-run for the page).

## Noticed, not changed
- test_ports2.jl testset `_posterior_draws<k>.mat and set_parameters_locally` errors in my dev runner, also with my interp.jl change reverted.
- METHODS_AUDIT rows marked FIXED still describe the old behaviour in their "JDyn runs" column.
- The header comment of nonlinear_estimation.jl says gmf and initialization 2 are not implemented; they are.

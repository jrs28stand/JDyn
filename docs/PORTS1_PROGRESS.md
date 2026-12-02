# ports1 progress log

Branch `ports1` (from main de7a168). Items in the order of the brief; update after each push. Machine restarts: resume from the
"State" line of the last item.

## Item 1: filter_initial_state with the diffuse filter  (DONE, see verdicts below)
- src/smoother.jl: in the multivariate diffuse step Dynare's `missing_DiffuseKalmanSmootherH1_Z.m` does `a(:,1) = T*a(:,1)`, and
  `DsgeSmoother.m` already hands it `T*a0`: T twice (first forecast T T a0, period-0 state T a0 for Init_State). Corrected by default
  (the step gets a0: forecast T a0, period-0 state a0); `replicate_dynare_bugs=true` reproduces Dynare (the old behaviour, and the warning is gone).
  The univariate diffuse smoother never applied T to the state, so only its period-0 centring changes (a0 instead of T a0).
- The likelihood (src/estimation.jl) still refuses `filter_initial_state` with lik_init=3: not part of this item (Dynare's diffuse likelihood path is a different code route).
- test/acceptance/accept_worker.jl: env `JDYN_ACCEPT_REPLICATE_BUGS=1` runs the file with replicate_dynare_bugs=true.
- README: new section "Dynare bugs JDyn corrects".
- test/test_ports1.jl: unit test on sd_ur.mod plus a filter_initial_state block (algo 3 and 4: corrected satisfies the transition identity and
  agrees between algorithms; replicate reproduces the broken identity).

## Item 2: WeakKeyDict audit
Probe (a model + Occbin built, caches populated, dropped, `GC.gc(true)` x3, WeakRef checked):
| cache | leaked? |
|---|---|
| _OBC_CACHE (and _OBC_CONS_CACHE) | no |
| _RULE_TRIES | no |
| _CONDITION_CACHE | no |
| _STREAMS | no |
| _REGIME_SETUP | no (named tuple of arrays) |
| _REGIME_CACHE | YES: `RegimeOBC.ob` is a strong field of the cached value |
| _OBC_HO_CACHE | YES: the cached `obc_ho` / `obc_ho_regime` objects hold `ob` |
Fix: those two caches live in a new field `Occbin.extra::Dict{Symbol,Any}` (collected with the object); results unchanged.
Test: test/test_ports1.jl "caches keyed weakly release their keys".

### Item 1 and 2 acceptance verdicts (accept_ports_files; run `--only kalman_initial_state/fs2000_smoother_only kalman_initial_state/fs2000_ns_smoother --force`)
| file | baseline de7a (follows Dynare) | default now | with replicate_dynare_bugs (`JDYN_ACCEPT_REPLICATE_BUGS=1`) |
|---|---|---|---|
| fs2000_smoother_only_initial_state | match | wrong: Init_State centred on a0, not T a0 (Dynare bug corrected; Init_State.W 6.5e-4 etc.) | match |
| fs2000_ns_smoother_only_initial_state | wrong (Init_State.e 9.4e-6, W 3.5e-5, ... Y_obs 8e-4) | wrong, different numbers (W 6.2e-4: the Dynare bug corrected) | wrong, identical to the baseline: a separate pre-existing cause in the ns file's diffuse univariate Init_State (cause not found; all other smoother fields match) |
`dynare(file; replicate_dynare_bugs=true)` is new (sets options_.replicate_dynare_bugs before the file runs).
Suite subset (test_smoother, test_obc, test_obc_regime_ho, test_ports1) passes.

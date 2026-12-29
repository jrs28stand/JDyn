# Licence and provenance

JDyn is free software, released under the GNU General Public License, version 3 (see `LICENSE`). It comes
with no warranty. It is an independent project and is not affiliated with or endorsed by the Dynare Team.

`JDynCore/matlab/` holds unchanged copies of some of Dynare 7.2's helper functions (`.m` files, each with its
Dynare Team copyright header; GPL v3 or later), which JDyn's MATLAB interpreter runs when a `.mod` file calls them.
Apart from those, the repository contains no copy of Dynare's or Octave's program code. It is a Julia port of parts of
pydyn (GPL v3 or later, same owner), and through it parts are derived from Dynare 7.2
(https://www.dynare.org), distributed under the GPL, version 3 or later (Copyright 1996-2026 Dynare Team,
see Dynare's `license.txt`):

| File here | Derived from (Dynare 7.2) | Upstream terms |
|---|---|---|
| `src/ms_sbvar*.jl` | `matlab/ms-sbvar/*.m` and `contrib/ms-sbvar/TZcode/MatlabFiles/*.m` (Tao Zha, Daniel Waggoner, Christopher A. Sims); the MATLAB lines of `MarkovSwitchingStatement`, `SvarStatement`, `SvarIdentificationStatement` of the preprocessor (via pydyn's `ms_sbvar/`) | GPL-3.0-or-later |
| `deps/msbvar/` | `build.sh` compiles Dynare 7.2's `contrib/ms-sbvar` C sources (Waggoner, Zha, Sims, Karibzhanov) from the user's Dynare tree, one vector made one element longer; no copy of them is in the repository. `host.cc` follows `write-mat.cc` | GPL-3.0-or-later |
| `src/heterogeneity*.jl` | `matlab/+heterogeneity/*.m` and `mex/sources/heterogeneity` (Normann Rion, Dynare Team), `mex/sources/block_trust_region/trust_region.f08`, `default_option_values.m` (via pydyn's `heterogeneity/` and `_ckernels/hank.c`) | GPL-3.0-or-later, Dynare Team |
| `src/perturbation.jl` | `matlab/stochastic_solver/dyn_first_order_solver.m`, `stochastic_solvers.m` (loglinear) | GPL-3.0-or-later, Dynare Team |
| `deps/korder/jdyn_korder_capi.cc` | `mex/sources/k_order_perturbation/k_order_perturbation.cc` (a C API replacing the MEX gateway; derived through pydyn's `korder_capi.cc`) | GPL-3.0-or-later, Dynare Team |
| `src/korder.jl` | `matlab/stochastic_solver/k_order_perturbation.m` (the call of the library; derivatives are passed in as computed by the preprocessor's Julia output) | GPL-3.0-or-later, Dynare Team |
| `src/simulate.jl` | `matlab/stochastic_solver/simult_.m`, `irf.m` | GPL-3.0-or-later, Dynare Team |
| `src/moments.jl` | `matlab/moments/*.m` (including `th_autocovariances.m` at order 2), `matlab/+pruned_SS/pruned_state_space_system.m` (order 2), `mex/sources/disclyap_fast/disclyap_fast.cc`, `matlab/moments/*.m` (theoretical and simulated moments, variance decompositions), `matlab/matrix_solver/lyapunov_symm.m`, `matlab/get_lower_cholesky_covariance.m`, `matlab/sample_hp_filter.m`, `matlab/one_sided_hp_filter.m`, the Baxter-King filter of dseries | GPL-3.0-or-later, Dynare Team |
| `src/occbin.jl` | `matlab/+occbin/solve_one_constraint.m`, `solve_two_constraints.m`, `mkdatap_anticipated_dyn.m`, `mkdatap_anticipated_2constraints_dyn.m`, `map_regime.m`, `mkdata.m` (via pydyn's `occbin.py`) | public domain (original authors Luca Guerrieri and Matteo Iacoviello, adapted by the Dynare Team) |
| `src/occbin.jl` (options, IRFs, constraint errors) | `matlab/+occbin/set_default_options.m`, `setup.m`, `solver.m`, `irf.m`, `plot_irfs.m`, `graph.m`; the constraint-error defaults of the preprocessor's `ComputingTasks.cc` (`occbin_difference`) | GPL-3.0-or-later, Dynare Team |
| `src/occbin_fast.jl` | the solver of `src/occbin.jl` rearranged for the filters (same Dynare sources; the arrangement after pydyn's `_ckernels/occbin.c`) | GPL-3.0-or-later |
| `src/stacked_lu.jl` | pydyn's `stacked_lu.py` and `_ckernels/stacked_lu.c` | GPL-3.0-or-later |
| `src/occbin_filter.jl` | `matlab/+occbin/IVF_core.m`, `match_function.m` (public domain: Cuba-Borda, Guerrieri, Iacoviello and Zhong, adapted by the Dynare Team); `matlab/+occbin/{IVF_posterior, kalman_update_engine, kalman_update_algo_1, kalman_update_algo_3, DSGE_smoother, check_regimes, backward_map_regime, shock_decomposition, squeeze_shock_decomposition, write_regimes_to_xls, set_default_options, setup}.m`, the OccBin branches of `matlab/kalman/likelihood/missing_observations_kalman_filter.m`, `missing_DiffuseKalmanSmootherH3_Z.m`, `DsgeSmoother.m`, and `matlab/optimization/csolve.m` (Christopher Sims, Dynare Team) (via pydyn's `occbin_filter.py`) | GPL-3.0-or-later, Dynare Team (public domain where stated) |
| `src/occbin_estimation.jl` | the OccBin branches of `matlab/estimation/{dsge_likelihood, dynare_estimation_init, initial_estimation_checks, dynare_estimation_1}.m`, `matlab/kalman/evaluate_smoother.m`, `matlab/+occbin/DSGE_smoother.m` (via pydyn's `occbin_estimation.py`) | GPL-3.0-or-later, Dynare Team |
| `test/ref_occbin/` | `occest_nkm.mod` / `occest_nkms.mod` / `occest_rbc.mod` adapted from Dynare's `tests/occbin/filter/NKM*.mod` and `tests/occbin/model_irrcap_twoconstraints`, with their data; `.mat` files are numerical output of Dynare 7.2 under Octave 8.4 (pydyn's references) | GPL-3.0-or-later, Dynare Team (models); not program code (.mat) |
| `src/palettes.jl` | pydyn's `pydyn/palettes.py` (same owner); `distinguishable_colors` follows `matlab/utilities/graphics/distinguishable_colors.m`; the OKLab constants are Björn Ottosson's (public domain) | GPL-3.0-or-later; distinguishable_colors: Copyright 2010-2011 Timothy E. Holy, GPL-3.0-or-later |
| `src/data/palettes.txt` | the colour values and names of matplotlib 3.11.2 (`tools/dev/make_palettes.py`), among them the ColorBrewer schemes and the xkcd colour names | matplotlib licence (BSD-compatible), Copyright 2012- Matplotlib Development Team; ColorBrewer: Copyright 2002 Cynthia Brewer, Mark Harrower and The Pennsylvania State University, Apache-2.0; xkcd names: CC0 |
| `test/ref_pac/` | Modified copies of Dynare 7.2's tests in `tests/pac/`, `tests/var-expectations/` and `tests/trend-component-and-var-models/` (cut before their first dseries/simulation line and renamed); `.mat` files are numerical output of Dynare 7.2 under Octave 8.4 | GPL-3.0-or-later, Dynare Team (models); not program code (.mat) |
| `src/pac.jl` | Ports of Dynare 7.2's `matlab/+pac/`, `matlab/+var_expectation/`, `get_companion_matrix.m` and related run-time functions | GPL-3.0-or-later, Dynare Team |
| `src/priors.jl` | `matlab/distributions/*.m` (`beta_specification`, `gamma_specification`, `inverse_gamma_specification`, `lpdf_*`, `priordens`), `matlab/estimation/set_prior.m`, `prior_bounds.m` | GPL-3.0-or-later, Dynare Team |
| `src/kalman.jl` | `matlab/kalman/likelihood/*.m` (`kalman_filter`, `kalman_filter_d`, `univariate_kalman_filter`, `*_d`, `missing_observations_kalman_filter`), `matlab/compute_Pinf_Pstar.m`, `matlab/lyapunov_symm.m` | GPL-3.0-or-later, Dynare Team |
| `src/estimation.jl` | `matlab/estimation/dsge_likelihood.m`, `dynare_estimation_init.m`, `get_estimated_parameters.m`, `posterior_sampler*.m`, `posterior_moments.m`, `marginal_density.m`, `matlab/optimization/csminwel1.m`, `csminit1.m`, `bfgsi1.m`, `numgrad2.m`, `hessian.m` | GPL-3.0-or-later, Dynare Team |
| `src/smoother.jl` | `matlab/kalman/DsgeSmoother.m`, `matlab/kalman/evaluate_smoother.m`, `store_smoother_results.m`, `matlab/kalman/smoother/missing_DiffuseKalmanSmootherH1_Z.m`, `missing_DiffuseKalmanSmootherH3_Z.m` and the other smoother files of `matlab/kalman`, `matlab/estimation/compute_prior_mode.m` (via pydyn's `smoother.py`) | GPL-3.0-or-later, Dynare Team |
| `src/shock_decomposition.jl` | `matlab/shock_decomposition/*.m` (`shock_decomposition`, `initial_condition_decomposition`, `realtime_shock_decomposition`, `squeeze_shock_decomposition`, `plot_shock_decomposition`, `make_the_groups`, `annualized_shock_decomposition` ...) (via pydyn) | GPL-3.0-or-later, Dynare Team |
| `src/perfect_foresight.jl` | `matlab/perfect-foresight-models/*.m` (perfect_foresight_setup, make_ex_, make_y_, perfect_foresight_solver and its core, sim1, sim1_linear, sim1_purely_*, solve_stacked_problem, compute_maxerror, the expectation-errors setup and solver) and the preprocessor's handling of `initval`, `endval`, `histval`, `shocks`, `mshocks` | GPL-3.0-or-later, Dynare Team |
| `src/perfect_foresight.jl` (complementarity solver `lmmcp`) | `matlab/lmmcp/lmmcp.m` | Copyright 2005 Christian Kanzow and Stefania Petra, 2013 Christophe Gouel, 2014-2022 Dynare Team; permissive terms ("Unlimited permission is granted to everyone to use, copy, modify or distribute this software") |
| `src/matlab/session.jl` (option defaults) | `matlab/default_option_values.m` | GPL-3.0-or-later, Dynare Team |
| `src/mom.jl`, `src/mom_run.jl` | `matlab/+mom/*.m` (via pydyn's `mom.py` and `results_mom.py`) | GPL-3.0-or-later, Dynare Team |
| `src/lsqnonlin_octave.jl` | GNU Octave's optim package 1.6.2, `lsqnonlin.m`, `private/__nonlin_residmin__.m`, `__lm_svd__.m`, `__dfdp__.m`, `cpiv_bard.m` (via pydyn's `lsqnonlin.py`) | GPL-3.0-or-later; Copyright 1992-1994 Richard Shrager, Arthur Jutan, Ray Muzic, 2010-2019 Olaf Till |
| `test/*.jl` | the models and checks of Dynare's examples and test suite, read from a Dynare source tree at test time (not copied) | GPL-3.0-or-later, Dynare Team |
| `test/matlab_extra.mat` | numerical output of GNU Octave 8.4 | not program code |
| `src/obc_solvers.jl` (`solve_minnorm`) | the formulation of occasionally binding constraints of MacroModelling.jl (https://github.com/thorek1/MacroModelling.jl, `src/occasionally_binding_constraints.jl`, read at commit e8d444a, 2026-11-21): smallest squared anticipated shocks subject to the constraint and its complementarity over a horizon. The formulation is reproduced; no code is copied (MacroModelling.jl solves it with NLopt's SLSQP, JDyn by complementary pivoting) | MIT, Copyright (c) 2022 Thore Kockerols |
| `src/obc_solvers.jl` (`solve_news`, `m_diagnostics`, `_is_p_exact`) | pydyn's `pydyn/obc.py` (`solve_news`, `m_diagnostics`, `_is_p_exact`; same owner), which follows T. D. Holden's papers "Existence and uniqueness of solutions to dynamic models with occasionally binding constraints" and "Computation of solutions to dynamic models with occasionally binding constraints" (the homogenised mixed-integer formulation, the diagnostics on M) and the constraint set of DynareOBC's `Core/InnerProblem/FormOptimizer.m` (GPL-3.0-or-later; written from the description, not translated); the P-matrix recursion is M. J. Tsatsomeros and L. Li, "A recursive test for P-matrices", BIT 40 (2000) | GPL-3.0-or-later |
| `src/obc_regime.jl` | pydyn's `pydyn/obc.py` (`RegimeOBC`: the regime formulation, `_find_tie`, `lcp`, `single_spell_solutions`, `_solve_lcp`, `_milp`; same owner); the response-matrix construction is checked against a stacked system; the homogenised integer programme of the tied LCP is Holden's (see above) | GPL-3.0-or-later |
| `src/highs.jl` | calls the C API of HiGHS (https://highs.dev, HiGHS_jll 1.16, a hard dependency) with `ccall`; the argument lists of `Highs_passLp`, `Highs_passMip`, `Highs_getSolution` were read from the C header as wrapped in HiGHS.jl (MIT); no HiGHS.jl, JuMP or MathOptInterface code is used | HiGHS: MIT, Copyright (c) 2024 HiGHS; HiGHS.jl: MIT, Copyright (c) 2018 Oscar Dowson and contributors |
| `test/obc/obc_sw_zlb.mod` | pydyn's `reference/obc_sw_zlb.mod`, Dynare's `tests/occbin/ppf/swpkfppf.mod` without data and estimation lines | GPL-3.0-or-later, Dynare Team |
| `test/obc/obc_zlb*.mod`, `obc_zlb.mat`, `r_obc_zlb.m` | pydyn's `reference/` (branch `obc`, same owner); `.mat`: numerical output of Dynare 7.2 under Octave | GPL-3.0-or-later; not program code (.mat) |

All of these were written or modified in 2026. Everything else was written for this project.

`deps/korder/build.sh` compiles Dynare 7.2's `mex/sources/libkorder` (the k-order perturbation, Sylvester and tensor
libraries, GPL-3.0-or-later, Dynare Team) together with `jdyn_korder_capi.cc` into `libjdyn_korder.so`. The library
sources are read from a Dynare source tree given at build time; they are not included in this repository, and the
built library (git-ignored) is a work derived from Dynare under the GPL. `deps/korder/stub/mex.h` is a stand-in for
the MEX header so that the library builds without MATLAB or Octave.

The Julia files the Dynare preprocessor writes for a model (under `<model>/model/julia/`) are generated
at run time and are not part of this repository.

The OccBin authors ask that use of the algorithm be acknowledged by citing: Luca Guerrieri and Matteo
Iacoviello (2015), "OccBin: A toolkit for solving dynamic models with occasionally binding constraints
easily", Journal of Monetary Economics 70, 22-38.

This file records provenance; it is not legal advice.

# Progress: settings outside estimation and OccBin (branch opt-rest)

Remove this file at the end.

- Item 1 (fields without effect): done, tested. `plot_shock_decomp.expand` and `.init_cond_decomp` stay refused: Dynare's plot_shock_decomposition.m reads them (pydyn lists them as without effect).
- Item 2 (solvers): written (steady.jl `solve_flags`, iter_solvers.jl `octave_ilu0`, model_diagnostics.jl). test/test_optrest.jl: 75 of 80 pass. Open: droptol=0.1 gives the same path as the default;
  the printed list of a singular Jacobian differs from Octave's; fsolve_options does not reach fsolve in the test model (steady state 2.3066, 28.348 instead of Octave's 1.5306, 12.755).
- Item 3 (simul_replic, partial_information with discretion, skewed_kalman in sensitivity): written, not tested.
- Item 4 (fields the preprocessor writes): written, not tested.
- Items 5, 6, 7: not started.

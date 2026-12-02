# Dynare's MCMC files in JDyn

`estimation(mh_replic=...)` writes the files Dynare 7.2 writes into `<fname>/metropolis/` (src/mh_session.jl, src/mh_files.jl,
src/matv5.jl): `<fname>_mh<k>_blck<b>.mat` (`x2`, `logpo2`, `LastSeeds`, the accepted-draw and function-evaluation counters),
`<fname>_mh_history_<n>.mat` (`record`, `version`) and `metropolis.log`, with Dynare's names, variables and order, and files of
`MAX_nruns = ceil(MaxNumberOfBytes/(npar+2)/8)` draws. MATLAB level-5 files are written by `mat5_write` (MAT.jl cannot keep the order).
With `mcmc_rng=:octave` the generator states in `LastSeeds` / `InitialSeeds` are Octave's. `load_mh_file`, `mh_recover` and
`mh_initialize_from_previous_mcmc` read them back; `CutSample` and `InefficiencyFactorsPerBlock` follow Dynare.

Validation: pydyn's Octave run (tests/data/mh_files/octave: a new run, `load_mh_file`, then `mh_recover` after deleting three chain files)
is reproduced file by file (all variables and the whole `record`) and `metropolis.log` line by line apart from dates, with
`replicate_dynare_bugs=true`. By default `record.FunctionEvalPerIteration` of a recovered chain differs (Dynare stores the acceptance
ratio there; corrected). `oo_.posterior.metropolis.mean` follows GetPosteriorMeanVariance.m and its one-draw-file scalar bug (also corrected).

Open: `<fname>_posterior_draws<k>.mat` (`pdraws` with the decision rules of each draw, `estim_params_`) is not written, so
`set_parameters_locally(M_, par.pdraws{i,1})` on it is refused, and Dynare's `pdraws(i,1)` indexing bug (`select_posterior_draws.m`) has no
counterpart yet.

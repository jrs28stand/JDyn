# Dynare's particle filter for OccBin models

Dynare 7.2 has a piecewise-linear particle filter for models with occasionally binding constraints ("ppf"). JDyn has it since 26 December 2026
(`JDynCore/src/occbin_ppf.jl`, ported from pydyn). It is there to reproduce Dynare and to compare. JDyn's own particle filter for these models is
`obc_filter = 'particle'` ([OBC_PARTICLE.md](OBC_PARTICLE.md)). The two do not estimate the same number.

## Which filter to use

- **To estimate a model with one constraint and measurement error on every observed series:** JDyn's own (`obc_filter = 'particle'`). It estimates the model's likelihood without bias.
- **To reproduce a Dynare run, or without measurement error:** ppf.
- **For speed:** the piecewise Kalman filter (the default), or the ensemble filter ([OBC_ENKF.md](OBC_ENKF.md)).

| | Dynare's ppf | JDyn's own |
|---|---|---|
| What it estimates | An approximation, also with infinitely many particles | The model's likelihood, without bias |
| Density of the data given a particle | The whole normal density of one regime | Both sides of the bound, each cut off at the bound |
| Bound far away | The Kalman filter exactly, without noise | The Kalman filter plus simulation noise |
| Constraints | One or two | One |
| Measurement error | Not needed | Needed on every observed series |
| Order | 1 | 1 or 2 |
| Smoother | The piecewise Kalman filter's | None |

pydyn compared them on a small New Keynesian model with a lower bound (90 periods, three observed series; the same filters, so the numbers carry over). Root mean square distance
to the likelihood, in log points:

| | Bound binds 3% of the time | 18% |
|---|---|---|
| Level: piecewise Kalman filter | 1.28 | 1.66 |
| Level: ppf | 1.10 | 1.54 |
| Difference between two parameter vectors: piecewise Kalman filter | 1.86 | 0.77 |
| Difference between two parameter vectors: ppf | 1.12 | 0.51 |

ppf is little closer to the likelihood than the piecewise Kalman filter in levels, and clearly closer in differences, which is what estimation uses. More particles do not remove the
distance: it comes from the density in the second row of the first table. ppf's own noise is small (standard deviation 0.04 with 127 particles, against 0.32 for the other filter with 200).
One model was studied; sizes will differ in others.

## How to use it

In a .mod file, before `estimation`:

```
options_.occbin.filter.particle.status = true;
options_.occbin.filter.particle.number_of_particles = 127;
```

From Julia: `Estimation(m; data=data, occbin=Dict("filter.particle.status" => true, "filter.particle.number_of_particles" => 127))`.
`occbin_filter(est, theta).particles` then lists for every period both likelihood terms (`pkf`, `ppf`, as minus the log density), the effective sample, the number of rounds and the
regimes of the particles; `use_pkf` says where the piecewise Kalman filter's distribution was kept.

`occbin_setup(particle_filtering, filter_particle_number_of_particles=127);` does the same. In Dynare it does nothing, because `occbin.setup` does not copy these options
(bug `ppf-setup-not-copied`). Files with this statement ran the piecewise Kalman filter before 29 December 2026.

`cli.evaluate.posterior_kernel(x)`, `evaluate_posterior_kernel(...)` and `evaluate_likelihood(...)` in MATLAB lines give the kernel or the likelihood with the options as they stand.

| Option (`options_.occbin.filter.particle.`) | Default | What it does |
|---|---|---|
| `status` | false | The filter for the whole sample. It switches itself off once the data determine the state. |
| `../init_periods_using_particles` | false | Particles only until the Kalman filter's distribution is accepted. |
| `number_of_particles` | 127 | |
| `state_importance_sampling.pkf_init` | true | Draw the state of the period before with the Kalman filter's smoothed distribution as proposal. false: move the particles forward as they are. |
| `state_importance_sampling.logpost_crit_threshold` | 5 | Try again in other ways if the period's -2 log likelihood is further than this from the Kalman filter's. |
| `state_importance_sampling.slice_override_iteration`, `slice_burnin` | 100, 10 | After so many rounds a slice sampler draws the state. |
| `draw_states_from_empirical_density` | true | false: draw the particles again from a normal distribution with their moments. |
| `use_pkf_updated_state_threshold` | 1 | Share of particles in the Kalman filter's regime needed to go back to its distribution. |
| `diagnostics.status`, `.nograph`, `.graph_periods` | false, true, [] | QQ plots in `<name>/occbin_ppf_graphs` (the two that Dynare draws under Octave; six more that it draws under MATLAB only are not there). |
| `empirical_data_density.status`, `tobit` | false | Dynare computes densities and throws them away. Only the extra random numbers matter. |

No effect, because Dynare reads them nowhere: `initial_state_ergodic_simul`, `number_of_shocks_per_particle`, `state_draws`, `empirical_data_density.kernel_density`.
Refused: `ensemble_kalman_filter = true`, where Dynare stops.

## Weighting an earlier chain again

```
options_.occbin.posterior_importance_sampling.filter = 'ppf';          // or 'pkf'
options_.occbin.posterior_importance_sampling.orig_dname = 'mymodel';  // the run with the chain (default: this model)
options_.occbin.posterior_importance_sampling.orig_fname = 'mymodel';
options_.occbin.posterior_importance_sampling.sub_draws = 600;
oo_ = occbin.posterior_importance_sampling(M_, estim_params_, oo_, options_, bayestopt_);
```

It takes draws of an earlier chain, evaluates the new posterior kernel at each, and draws again with these weights. An effective sample (`oo_.occbin.ESS`) of a few draws means that the two
posteriors are too different: run a new chain. Results: `oo_.occbin.posterior_*`, `<name>/metropolis/<name>_occbin_importance_sampling.mat`, `<name>/Output/<name>_mhocc_mode.mat`, and the figures
`<name>_Posteriors_OccBin_IS_<k>`. A chain with the linear likelihood comes from `options_.occbin.likelihood.status = false;`.

## How the filter works

The piecewise Kalman filter runs as always; the particles never enter it. In each period:

1. Draw the state of the period before.
2. For each particle find the regime that fits the data. Its likelihood is the normal density of the data in that regime.
3. Weight the particles, draw again, repeat until half of them count.
4. If all particles are in the Kalman filter's regime, go back to the Kalman filter's distribution. Otherwise keep the particles.

Dynare starts the random numbers at the same point in every evaluation, so the likelihood is a fixed function of the parameters. It is not smooth: use an optimiser without derivatives.
JDyn uses Octave's random numbers here in both modes.

## Agreement with Octave

| Case (`test/test_occbin_ppf.jl`, `test/test_occbin_is.jl`) | Largest difference in the log posterior |
|---|---|
| 8 small cases, 54 settings (redraws, slice sampler, missing data, two constraints); where Dynare stops, JDyn stops too | below 1e-10 |
| The same model with `heteroskedastic_filter`, 4 settings | below 1e-10 |
| Importance sampling with the piecewise Kalman filter, both modes; with ppf, Octave mode | 1e-9 relative (the draws, weights and statistics) |
| Importance sampling with ppf, default mode, 25 particles | up to 0.17: signs of singular vectors, see below |

One evaluation with 511 particles and 24 periods takes 0.08 s.

**One condition.** The draws depend on the signs of singular vectors. If a state variable has no variance, rounding decides the sign. The numbers above, with `replicate_dynare_bugs`, use the signs of the Octave run. With other signs the
result moves as with another seed. Expect the same between two computers that both run Dynare.

## Where JDyn differs from Dynare 7.2

Corrected by default, Dynare's numbers with `replicate_dynare_bugs` (one warning a run):

| Id | Dynare |
|---|---|
| `ppf-updated-state-is-a-mean` | After the update a particle holds the mean of the state given the data; what the data leave open about the period's shocks is dropped. JDyn draws the state. Effect on the log likelihood in pydyn's study: 0.14 to 0.27 (root mean square), none while the bound is not in play |
| `ppf-harmonic-mean-jacobian` | When the slice sampler is used, the period's log likelihood is wrong by half the log determinant of the state's covariance matrix (9 log points in the test) |
| `ppf-redraw-keeps-weights` | A particle drawn again after a failed update keeps the weight terms of the first draw |
| `ppf-setup-not-copied` | `occbin_setup(particle_filtering, ...)` has no effect |

Dynare stops, JDyn runs (and stops too with `replicate_dynare_bugs`):

| Id | Situation |
|---|---|
| `ppf-two-constraints-stop` | Two constraints, unless `pkf_init = false` |
| `ppf-diagnostics-never-stop` | `diagnostics.status` once the data determine the state: JDyn then switches the particles off, as without the diagnostics |
| `ppf-no-state-uncertainty-stops` | The state of the period before is known exactly |
| `ppf-first-period-update` | `likelihood.first_period_occbin_update` above 1: the filter starts from that period's mean and variance |

The test whether the particles agree with the Kalman filter's distribution still uses the means, as in Dynare: with draws it would fail by chance in four periods out of ten even
where the two are the same.

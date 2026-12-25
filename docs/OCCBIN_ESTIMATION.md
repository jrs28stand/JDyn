# Estimation with an occasionally binding constraint: settings that matter

For the piecewise Kalman filter and the simulation filters. JDyn's defaults are Dynare 7.2's.

## Setting the options

All of these have the same effect. A later one overrides an earlier one, and keywords come last:

```
occbin_setup(likelihood_check_ahead_periods=80);                        // the .mod file
options_.occbin.likelihood.brute_force_regime_guess = false;            // a MATLAB line in the .mod file
```
```julia
Estimation(m; occbin=Dict("likelihood_brute_force_regime_guess" => false))
```

`JDyn.load` followed by `Estimation(m)` reads the MATLAB lines too (from 25 December 2026; before, only `dynare()` did). Lines that `Estimation` does not use are
named in a warning.

## Piecewise Kalman filter

- **`likelihood_periodic_solution`** (off). Where the search for the regimes does not converge, the filter normally rejects the parameter vector. With this option it goes on
  with regimes that violate the constraint. The likelihood is then finite but can be thousands of log points too low. Dynare gives the same numbers: at six
  parameter vectors of a Smets-Wouters model with a lower bound that are rejected by default, both give -3,229 to -3,465. The option also uses the slower
  of JDyn's two solvers. JDyn warns once.
- **`likelihood_brute_force_regime_guess`** (on). The filter tries further regimes when its first guesses fail, and takes the best. That rescues parameter vectors, but
  it can leave isolated points whose likelihood is far above their neighbours', where a random-walk chain gets stuck. Without it such points are rejected.
- **`likelihood_check_ahead_periods`** (200). The longest spell at the bound that can be found. A smaller value is faster and changes the likelihood when the expected spells are longer.
- **`likelihood_max_kalman_iterations`** (10): regime updates per period.

## Simulation filters (`obc_filter = "enkf"` or `"particle"`)

- See [OBC_ENKF.md](OBC_ENKF.md) and [OBC_PARTICLE.md](OBC_PARTICLE.md). At order 1 neither needs the k-order library.
- **Many persistent states.** Both start from the model's unconditional distribution, which is very wide when roots are near one. Members far below the
  bound may have no solution, and the parameter vector is rejected above `max_failures` (5%). `obc_enkf_initial_scale` / `obc_pf_initial_scale` (0 to 1) start
  from a narrower distribution. This changes the assumption about the first period, so use one value throughout an estimation.
- **Particle filter.** At order 1 the starting particles are chosen with the first period's data in view (`obc_pf_guided_start`, on). With 19 series and roots near one,
  versions before 25 December 2026 gave likelihoods 20 to 30 log points too low whatever the number of particles.

## Versions

On `main` between the morning of 25 December 2026 (65fcd7b) and b701bc4, the piecewise Kalman filter gave wrong likelihoods when the regime search of a period cycled. Repeat
estimations with a bound that were run on those versions.

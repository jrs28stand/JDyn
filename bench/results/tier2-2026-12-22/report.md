# Tier-2 timing: JDyn vs Dynare 7.2 / Octave 8.4, with pydyn's ratios alongside

Seconds, single-threaded BLAS/OpenMP/Julia. Octave: pydyn's 9 Dec timings (`tier2-2026-12-09/octave`), not re-timed here. pydyn: `tier2-2026-12-16b`. `cold` = the first `dynare` call of a fresh process (Julia: includes JIT compilation; the process start and `using JDyn` time is the separate `load` column); `warm` = median of the repeats in the same process (5 if cold <= 60 s, else 2); `x` = Octave / port (above 1: the port is faster). `pre` = the warm call's share in the preprocessor. `pydyn x` = pydyn's own warm ratio on the same path. A **flag** marks a file where JDyn's warm ratio is below half of pydyn's: such a file likely has an avoidable cost (cross-check rule).

## JDyn's default path (default arithmetic, Dynare's bugs corrected): what users run

| file | Octave cold | Octave warm | load | jdyn cold | cold x | jdyn warm | warm x | pre (warm) | pydyn cold x | pydyn warm x | JDyn/pydyn warm x | flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `pac/trend-component-1/example1` | 15.81 | 16.37 | 4.8 | 2.06 | 7.66 | 0.30 | 53.94 | 0.02 | 12.28 | 11.67 | 4.62 |  |
| `pac/trend-component-2/example1` | 18.92 | 18.97 | 4.4 | 2.15 | 8.81 | 0.38 | 50.57 | 0.02 | 13.01 | 12.67 | 3.99 |  |
| `pac/trend-component-5/example1` | 18.05 | 19.32 | 4.7 | 2.29 | 7.89 | 0.39 | 49.72 | 0.02 | 13.39 | 13.65 | 3.64 |  |
| `block_bytecode/lola_solve_one_boundary` | 38.00 | 41.13 | 4.5 | 41.11 | 0.92 | 7.75 | 5.31 | 0.17 | 7.93 | 8.42 | 0.63 |  |
| `decision_rules/first_order/walsh` | 89.77 | 89.95 | 4.7 | 28.85 | 3.11 | 24.40 | 3.69 | 0.13 | 4.09 | 4.41 | 0.84 |  |
| `decision_rules/k_order/burnside_k_order` | 5.41 | 4.88 | 5.1 | 6.08 | 0.89 | 0.08 | 63.69 | 0.01 | 1.11 | 14.02 | 4.54 |  |
| `decision_rules/third_order/FV2011` | 17.21 | 11.21 | 4.3 | 4.56 | 3.77 | 1.46 | 7.66 | 0.01 | 13.43 | 9.70 | 0.79 |  |
| `estimation/fs2000_with_weibull_prior` | 103 | 108 | 4.5 | 11.12 | 9.30 | 5.42 | 20.00 | 0.01 | 13.23 | 15.44 | 1.29 |  |
| `estimation/hssmc/dsge_base_hssmc` | 161 | 168 | 4.1 | 9.88 | 16.30 | 7.35 | 22.83 | 0.01 | 7.67 | 7.61 | 3.00 |  |
| `optimizers/fs2000_2` | 268 | 278 | 4.6 | 17.17 | 15.63 | 11.20 | 24.82 | 0.02 | 18.32 | 19.64 | 1.26 |  |
| `ep/hybrid/rs` | 211 | 223 | 5.2 | 174 | 1.21 | 166 | 1.34 | 0.05 | 3.43 | 3.85 | 0.35 | FLAG |
| `ep/rbc2` | 6.35 | 5.99 | 5.1 | 2.66 | 2.39 | 0.90 | 6.64 | 0.02 | 9.27 | 10.07 | 0.66 |  |
| `ep/zeroshocks/rstrue` | 87.68 | 91.55 | 4.7 | 83.02 | 1.06 | 72.84 | 1.26 | 0.03 | 3.32 | 3.52 | 0.36 | FLAG |
| `conditional_forecasts/3/fs2000_conditional_forecast_initval` | 18.62 | 18.79 | 5.0 | 7.62 | 2.45 | 2.98 | 6.30 | 0.02 | 5.73 | 6.43 | 0.98 |  |
| `conditional_forecasts/4/fs2000_conditional_forecast_histval` | 19.32 | 19.21 | 5.0 | 6.83 | 2.83 | 2.88 | 6.66 | 0.01 | 5.73 | 6.28 | 1.06 |  |
| `conditional_forecasts/6/fs2000_cal` | 5.88 | 5.60 | 4.8 | 4.51 | 1.30 | 1.45 | 3.87 | 0.01 | 7.48 | 7.43 | 0.52 |  |
| `identification/as2007/as2007_QT_equal_autocorr` | 16.89 | 17.00 | 5.0 | 3.11 | 5.43 | 0.45 | 37.92 | 0.01 | 15.23 | 18.33 | 2.07 |  |
| `identification/correlated_errors/fs2000_corr` | 96.23 | 94.56 | 4.7 | 10.19 | 9.44 | 6.33 | 14.94 | 0.05 | 17.08 | 17.64 | 0.85 |  |
| `identification/forward_looking/forward_looking_varobs_x` | 23.55 | 23.62 | 4.4 | 3.61 | 6.52 | 0.53 | 44.65 | 0.01 | 34.32 | 75.56 | 0.59 |  |
| `filter_step_ahead/trend_cycle_decomposition` | 58.59 | 58.97 | 4.6 | 9.12 | 6.42 | 1.71 | 34.55 | 0.01 | 11.75 | 11.51 | 3.00 |  |
| `smoother2histval/fs2000_smooth_stoch_simul` | 34.83 | 34.84 | 4.7 | 10.56 | 3.30 | 3.74 | 9.32 | 0.02 | 10.18 | 12.19 | 0.76 |  |
| `model-inversion/nk-1/simulate` | 40.21 | 40.25 | 4.8 | 2.67 | 15.05 | 0.29 | 140.80 | 0.01 | 74.15 | 77.73 | 1.81 |  |
| `model-inversion/nk-2/simulate` | 40.83 | 50.10 | 4.6 | 2.63 | 15.54 | 0.28 | 178.45 | 0.01 | 79.57 | 104.57 | 1.71 |  |
| `conditional_variance_decomposition/example3` | 0.72 | 0.40 | 4.7 | 1.79 | 0.40 | 0.04 | 9.29 | 0.01 | 3.72 | 2.83 | 3.29 |  |
| `moments/fs2000_post_moments` | 214 | 208 | 4.4 | 19.01 | 11.27 | 6.62 | 31.39 | 0.02 | 30.17 | 33.09 | 0.95 |  |
| `particle/dsge_base_cpf` | 87.82 | 93.72 | 4.6 | 9.16 | 9.59 | 1.86 | 50.28 | 0.01 | 11.34 | 11.88 | 4.23 |  |
| `occbin/filter/NKM_0_std_shocks` | 17.12 | 16.77 | 4.8 | 3.68 | 4.66 | 1.59 | 10.56 | 0.02 | 7.57 | 9.27 | 1.14 |  |
| `occbin/model_irrcap_twoconstraints/dynrbc` | 55.76 | 62.09 | 4.6 | 6.51 | 8.57 | 1.76 | 35.26 | 0.02 | 20.31 | 24.46 | 1.44 |  |
| `discretionary_policy/dennis_1` | 0.52 | 0.22 | 4.7 | 1.70 | 0.31 | 0.02 | 9.77 | 0.00 | 5.99 | 3.47 | 2.81 |  |
| `optimal_policy/OSR/osr_example_obj_corr_non_stat_vars` | 22.61 | 23.58 | 4.4 | 3.98 | 5.68 | 1.80 | 13.13 | 0.03 | 9.80 | 10.16 | 1.29 |  |
| `data/mod1a` | 75.09 | 79.69 | 5.0 | 14.60 | 5.14 | 2.32 | 34.40 | 0.01 | 27.92 | 33.41 | 1.03 |  |
| `gradient/fs2000_numgrad_5` | 38.10 | 37.53 | 4.9 | 8.16 | 4.67 | 1.81 | 20.70 | 0.01 | 14.40 | 14.63 | 1.42 |  |
| `deterministic_simulations/linear_approximation/sw` | 87.28 | 93.59 | 4.4 | 2.24 | 38.99 | 0.11 | 857.48 | 0.02 | 16.39 | 18.93 | 45.29 |  |
| `deterministic_simulations/pfwee_homotopy_linearization` | 39.75 | 40.53 | 4.4 | 4.17 | 9.54 | 0.89 | 45.41 | 0.01 | 18.90 | 16.70 | 2.72 |  |
| `gsa/ls2003prior` | 62.93 | 66.66 | 4.5 | 8.06 | 7.81 | 4.63 | 14.39 | 0.01 | 3.16 | 3.20 | 4.49 |  |
| `shock_decomposition/shock_decomp_backward` | 111 | 113 | 5.1 | 3.92 | 28.21 | 2.22 | 51.00 | 0.03 | 13.29 | 13.34 | 3.82 |  |
| `steady_state/fs2000_ssfile` | 1.62 | 1.42 | 4.9 | 2.54 | 0.64 | 0.09 | 16.58 | 0.01 | 10.46 | 14.22 | 1.17 |  |
| `steady_state_operator/use_dll` | 1.66 | 1.20 | 4.6 | 1.57 | 1.06 | 0.02 | 50.00 | 0.01 | 18.35 | 16.60 | 3.01 |  |
| `stochastic_simulations/example2_simul_replic` | 4.82 | 4.48 | 4.4 | 2.93 | 1.65 | 0.16 | 27.94 | 0.01 | 30.24 | 33.01 | 0.85 |  |
| `stochastic_simulations/pruning/fs2000k3_p` | 1.54 | 1.25 | 4.5 | 3.44 | 0.45 | 0.10 | 12.83 | 0.02 | 4.42 | 4.68 | 2.74 |  |

Geometric means of x over the files with both numbers:

- cold: **4.0x** over 40 files (JDyn faster on 34; range 0.31x to 39x); pydyn on the same path: **11.0x** over 40 files
- warm: **20.4x** over 40 files (JDyn faster on 40; range 1.26x to 857x); pydyn on the same path: **12.4x** over 40 files
- warm, files where both JDyn and pydyn have a number (40): JDyn **20.4x**, pydyn **12.4x**

Flagged (JDyn warm ratio < half of pydyn's):

- `ep/hybrid/rs`: JDyn 1.34x vs pydyn 3.85x
- `ep/zeroshocks/rstrue`: JDyn 1.26x vs pydyn 3.52x

## JDyn in Octave mode (JDYN_OCTAVE_EXACT=1), Dynare's bugs reproduced: the acceptance standard

| file | Octave cold | Octave warm | load | jdyn-octave cold | cold x | jdyn-octave warm | warm x | pre (warm) | pydyn cold x | pydyn warm x | JDyn/pydyn warm x | flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `pac/trend-component-1/example1` | 15.81 | 16.37 | 4.2 | 2.27 | 6.97 | 0.32 | 51.56 | 0.03 | 14.21 | 14.06 | 3.67 |  |
| `pac/trend-component-2/example1` | 18.92 | 18.97 | 4.7 | 2.32 | 8.14 | 0.37 | 50.66 | 0.03 | 12.42 | 14.92 | 3.40 |  |
| `pac/trend-component-5/example1` | 18.05 | 19.32 | 4.8 | 2.37 | 7.60 | 0.37 | 52.49 | 0.04 | 12.13 | 13.14 | 4.00 |  |
| `block_bytecode/lola_solve_one_boundary` | 38.00 | 41.13 | 4.2 | 43.48 | 0.87 | 8.73 | 4.71 | 0.31 | 7.99 | 8.93 | 0.53 |  |
| `decision_rules/first_order/walsh` | 89.77 | 89.95 | 5.1 | 74.60 | 1.20 | 66.84 | 1.35 | 0.24 | 3.98 | 4.10 | 0.33 | FLAG |
| `decision_rules/k_order/burnside_k_order` | 5.41 | 4.88 | 4.6 | 5.90 | 0.92 | 0.09 | 55.62 | 0.02 | 1.10 | 13.42 | 4.15 |  |
| `decision_rules/third_order/FV2011` | 17.21 | 11.21 | 4.6 | 10.37 | 1.66 | 7.51 | 1.49 | 0.03 | 1.93 | 1.39 | 1.08 |  |
| `estimation/fs2000_with_weibull_prior` | 103 | 108 | 4.3 | 12.65 | 8.18 | 7.11 | 15.25 | 0.02 | 12.65 | 13.46 | 1.13 |  |
| `estimation/hssmc/dsge_base_hssmc` | 161 | 168 | 4.3 | 10.79 | 14.92 | 8.60 | 19.52 | 0.02 | 6.21 | 6.29 | 3.10 |  |
| `optimizers/fs2000_2` | 268 | 278 | 4.6 | 23.77 | 11.28 | 16.51 | 16.84 | 0.04 | 14.55 | 15.02 | 1.12 |  |
| `ep/hybrid/rs` | 211 | 223 | 4.8 | 174 | 1.21 | 163 | 1.37 | 0.09 | 3.51 | 3.83 | 0.36 | FLAG |
| `ep/rbc2` | 6.35 | 5.99 | 4.8 | 2.74 | 2.32 | 0.96 | 6.24 | 0.03 | 9.97 | 9.68 | 0.64 |  |
| `ep/zeroshocks/rstrue` | 87.68 | 91.55 | 4.8 | 80.74 | 1.09 | 76.37 | 1.20 | 0.05 | 3.38 | 3.63 | 0.33 | FLAG |
| `conditional_forecasts/3/fs2000_conditional_forecast_initval` | 18.62 | 18.79 | 5.6 | 7.18 | 2.60 | 3.13 | 6.01 | 0.03 | 6.16 | 6.21 | 0.97 |  |
| `conditional_forecasts/4/fs2000_conditional_forecast_histval` | 19.32 | 19.21 | 5.1 | 7.09 | 2.73 | 2.99 | 6.42 | 0.03 | 6.89 | 6.69 | 0.96 |  |
| `conditional_forecasts/6/fs2000_cal` | 5.88 | 5.60 | 4.9 | 4.70 | 1.25 | 1.45 | 3.87 | 0.03 | 7.41 | 8.05 | 0.48 | FLAG |
| `identification/as2007/as2007_QT_equal_autocorr` | 16.89 | 17.00 | 4.6 | 3.30 | 5.12 | 0.50 | 34.00 | 0.02 | 7.28 | 7.29 | 4.66 |  |
| `identification/correlated_errors/fs2000_corr` | 96.23 | 94.56 | 4.6 | 10.27 | 9.37 | 6.47 | 14.61 | 0.09 | 19.07 | 17.96 | 0.81 |  |
| `identification/forward_looking/forward_looking_varobs_x` | 23.55 | 23.62 | 4.6 | 3.65 | 6.45 | 0.56 | 42.27 | 0.02 | 64.28 | 75.26 | 0.56 |  |
| `filter_step_ahead/trend_cycle_decomposition` | 58.59 | 58.97 | 4.5 | 11.04 | 5.31 | 2.73 | 21.61 | 0.01 | 9.01 | 9.10 | 2.38 |  |
| `smoother2histval/fs2000_smooth_stoch_simul` | 34.83 | 34.84 | 5.0 | 12.15 | 2.87 | 5.22 | 6.67 | 0.03 | 9.48 | 10.27 | 0.65 |  |
| `model-inversion/nk-1/simulate` | 40.21 | 40.25 | 4.8 | 2.68 | 15.00 | 0.29 | 136.91 | 0.01 | 75.66 | 78.95 | 1.73 |  |
| `model-inversion/nk-2/simulate` | 40.83 | 50.10 | 4.9 | 2.92 | 13.97 | 0.30 | 168.21 | 0.02 | 81.39 | 95.83 | 1.76 |  |
| `conditional_variance_decomposition/example3` | 0.72 | 0.40 | 4.5 | 2.20 | 0.33 | 0.06 | 7.14 | 0.02 | 3.26 | 2.73 | 2.62 |  |
| `moments/fs2000_post_moments` | 214 | 208 | 4.6 | 19.73 | 10.86 | 8.75 | 23.78 | 0.04 | 29.04 | 28.06 | 0.85 |  |
| `particle/dsge_base_cpf` | 87.82 | 93.72 | 4.5 | 9.21 | 9.54 | 2.04 | 45.93 | 0.02 | 11.07 | 11.71 | 3.92 |  |
| `occbin/filter/NKM_0_std_shocks` | 17.12 | 16.77 | 4.4 | 4.89 | 3.50 | 1.67 | 10.06 | 0.04 | 9.13 | 9.04 | 1.11 |  |
| `occbin/model_irrcap_twoconstraints/dynrbc` | 55.76 | 62.09 | 4.8 | 7.12 | 7.83 | 1.83 | 33.93 | 0.03 | 17.81 | 23.33 | 1.45 |  |
| `discretionary_policy/dennis_1` | 0.52 | 0.22 | 4.8 | 1.93 | 0.27 | 0.03 | 7.22 | 0.01 | 5.75 | 3.03 | 2.38 |  |
| `optimal_policy/OSR/osr_example_obj_corr_non_stat_vars` | 22.61 | 23.58 | 4.9 | 10.07 | 2.25 | 7.21 | 3.27 | 0.05 | 2.44 | 2.69 | 1.22 |  |
| `data/mod1a` | 75.09 | 79.69 | 5.1 | 16.81 | 4.47 | 4.34 | 18.37 | 0.01 | 25.85 | 33.52 | 0.55 |  |
| `gradient/fs2000_numgrad_5` | 38.10 | 37.53 | 4.8 | 8.72 | 4.37 | 2.50 | 15.01 | 0.03 | 9.39 | 11.75 | 1.28 |  |
| `deterministic_simulations/linear_approximation/sw` | 87.28 | 93.59 | 4.5 | 2.68 | 32.56 | 0.14 | 688.49 | 0.04 | 14.20 | 16.66 | 41.33 |  |
| `deterministic_simulations/pfwee_homotopy_linearization` | 39.75 | 40.53 | 4.7 | 4.79 | 8.30 | 1.10 | 36.95 | 0.02 | 12.34 | 14.11 | 2.62 |  |
| `gsa/ls2003prior` | 62.93 | 66.66 | 4.7 | 9.05 | 6.96 | 5.31 | 12.55 | 0.02 | 2.39 | 2.39 | 5.25 |  |
| `shock_decomposition/shock_decomp_backward` | 111 | 113 | 4.9 | 4.07 | 27.22 | 2.21 | 51.33 | 0.05 | 16.66 | 16.08 | 3.19 |  |
| `steady_state/fs2000_ssfile` | 1.62 | 1.42 | 4.4 | 3.73 | 0.43 | 0.24 | 5.83 | 0.03 | 10.82 | 13.62 | 0.43 | FLAG |
| `steady_state_operator/use_dll` | 1.66 | 1.20 | 4.6 | 2.00 | 0.83 | 0.04 | 33.16 | 0.02 | 19.06 | 18.64 | 1.78 |  |
| `stochastic_simulations/example2_simul_replic` | 4.82 | 4.48 | 4.4 | 4.15 | 1.16 | 0.57 | 7.85 | 0.02 | 30.48 | 33.97 | 0.23 | FLAG |
| `stochastic_simulations/pruning/fs2000k3_p` | 1.54 | 1.25 | 4.6 | 3.75 | 0.41 | 0.14 | 9.12 | 0.04 | 4.04 | 4.04 | 2.26 |  |

Geometric means of x over the files with both numbers:

- cold: **3.4x** over 40 files (JDyn faster on 33; range 0.27x to 33x); pydyn on the same path: **9.7x** over 40 files
- warm: **15.1x** over 40 files (JDyn faster on 40; range 1.20x to 688x); pydyn on the same path: **10.7x** over 40 files
- warm, files where both JDyn and pydyn have a number (40): JDyn **15.1x**, pydyn **10.7x**

Flagged (JDyn warm ratio < half of pydyn's):

- `decision_rules/first_order/walsh`: JDyn 1.35x vs pydyn 4.10x
- `ep/hybrid/rs`: JDyn 1.37x vs pydyn 3.83x
- `ep/zeroshocks/rstrue`: JDyn 1.20x vs pydyn 3.63x
- `conditional_forecasts/6/fs2000_cal`: JDyn 3.87x vs pydyn 8.05x
- `steady_state/fs2000_ssfile`: JDyn 5.83x vs pydyn 13.62x
- `stochastic_simulations/example2_simul_replic`: JDyn 7.85x vs pydyn 33.97x

## JDyn's default path without its model cache (JDYN_MODEL_CACHE=0): repeat runs after an edit of the model. pydyn's warm runs do use its own cache, so compare those with the first table

| file | Octave cold | Octave warm | load | jdyn-nocache cold | cold x | jdyn-nocache warm | warm x | pre (warm) | pydyn cold x | pydyn warm x | JDyn/pydyn warm x | flag |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `pac/trend-component-1/example1` | 15.81 | 16.37 | 4.5 | 2.18 | 7.26 | 0.42 | 39.17 | 0.02 | 12.28 | 11.67 | 3.36 |  |
| `pac/trend-component-2/example1` | 18.92 | 18.97 | 4.8 | 2.26 | 8.39 | 0.54 | 34.97 | 0.02 | 13.01 | 12.67 | 2.76 |  |
| `pac/trend-component-5/example1` | 18.05 | 19.32 | 4.8 | 2.13 | 8.48 | 0.51 | 37.58 | 0.02 | 13.39 | 13.65 | 2.75 |  |
| `block_bytecode/lola_solve_one_boundary` | 38.00 | 41.13 | 5.3 | 42.36 | 0.90 | 9.56 | 4.30 | 0.18 | 7.93 | 8.42 | 0.51 |  |
| `decision_rules/first_order/walsh` | 89.77 | 89.95 | 4.9 | 31.96 | 2.81 | 27.22 | 3.30 | 0.12 | 4.09 | 4.41 | 0.75 |  |
| `decision_rules/k_order/burnside_k_order` | 5.41 | 4.88 | 4.6 | 6.25 | 0.87 | 0.29 | 16.62 | 0.01 | 1.11 | 14.02 | 1.19 |  |
| `decision_rules/third_order/FV2011` | 17.21 | 11.21 | 4.6 | 4.84 | 3.55 | 2.50 | 4.48 | 0.01 | 13.43 | 9.70 | 0.46 | FLAG |
| `estimation/fs2000_with_weibull_prior` | 103 | 108 | 4.5 | 11.59 | 8.93 | 5.31 | 20.40 | 0.01 | 13.23 | 15.44 | 1.32 |  |
| `estimation/hssmc/dsge_base_hssmc` | 161 | 168 | 4.5 | 9.20 | 17.52 | 7.84 | 21.41 | 0.01 | 7.67 | 7.61 | 2.81 |  |
| `optimizers/fs2000_2` | 268 | 278 | 5.1 | 17.98 | 14.92 | 11.52 | 24.14 | 0.02 | 18.32 | 19.64 | 1.23 |  |
| `ep/hybrid/rs` | 211 | 223 | 5.0 | 174 | 1.21 | 163 | 1.37 | 0.06 | 3.43 | 3.85 | 0.35 | FLAG |
| `ep/rbc2` | 6.35 | 5.99 | 4.6 | 2.67 | 2.37 | 1.14 | 5.26 | 0.02 | 9.27 | 10.07 | 0.52 |  |
| `ep/zeroshocks/rstrue` | 87.68 | 91.55 | 4.4 | 82.14 | 1.07 | 76.19 | 1.20 | 0.03 | 3.32 | 3.52 | 0.34 | FLAG |
| `conditional_forecasts/3/fs2000_conditional_forecast_initval` | 18.62 | 18.79 | 4.9 | 6.21 | 3.00 | 3.46 | 5.43 | 0.01 | 5.73 | 6.43 | 0.85 |  |
| `conditional_forecasts/4/fs2000_conditional_forecast_histval` | 19.32 | 19.21 | 4.7 | 6.36 | 3.04 | 3.37 | 5.69 | 0.01 | 5.73 | 6.28 | 0.91 |  |
| `conditional_forecasts/6/fs2000_cal` | 5.88 | 5.60 | 4.6 | 4.36 | 1.35 | 1.97 | 2.84 | 0.01 | 7.48 | 7.43 | 0.38 | FLAG |
| `identification/as2007/as2007_QT_equal_autocorr` | 16.89 | 17.00 | 4.8 | 3.26 | 5.17 | 0.71 | 23.81 | 0.01 | 15.23 | 18.33 | 1.30 |  |
| `identification/correlated_errors/fs2000_corr` | 96.23 | 94.56 | 4.8 | 10.19 | 9.45 | 7.55 | 12.53 | 0.05 | 17.08 | 17.64 | 0.71 |  |
| `identification/forward_looking/forward_looking_varobs_x` | 23.55 | 23.62 | 4.7 | 3.66 | 6.43 | 0.62 | 37.99 | 0.01 | 34.32 | 75.56 | 0.50 |  |
| `filter_step_ahead/trend_cycle_decomposition` | 58.59 | 58.97 | 4.4 | 9.24 | 6.34 | 1.79 | 32.89 | 0.01 | 11.75 | 11.51 | 2.86 |  |
| `smoother2histval/fs2000_smooth_stoch_simul` | 34.83 | 34.84 | 5.0 | 10.73 | 3.25 | 3.91 | 8.91 | 0.01 | 10.18 | 12.19 | 0.73 |  |
| `model-inversion/nk-1/simulate` | 40.21 | 40.25 | 4.4 | 2.52 | 15.94 | 0.38 | 104.94 | 0.01 | 74.15 | 77.73 | 1.35 |  |
| `model-inversion/nk-2/simulate` | 40.83 | 50.10 | 4.4 | 2.72 | 15.01 | 0.39 | 127.86 | 0.01 | 79.57 | 104.57 | 1.22 |  |
| `conditional_variance_decomposition/example3` | 0.72 | 0.40 | 4.5 | 1.84 | 0.39 | 0.25 | 1.61 | 0.01 | 3.72 | 2.83 | 0.57 |  |
| `moments/fs2000_post_moments` | 214 | 208 | 4.9 | 18.43 | 11.63 | 7.26 | 28.66 | 0.02 | 30.17 | 33.09 | 0.87 |  |
| `particle/dsge_base_cpf` | 87.82 | 93.72 | 4.6 | 9.09 | 9.66 | 2.27 | 41.28 | 0.01 | 11.34 | 11.88 | 3.48 |  |
| `occbin/filter/NKM_0_std_shocks` | 17.12 | 16.77 | 4.4 | 3.76 | 4.55 | 2.06 | 8.13 | 0.02 | 7.57 | 9.27 | 0.88 |  |
| `occbin/model_irrcap_twoconstraints/dynrbc` | 55.76 | 62.09 | 4.6 | 6.50 | 8.58 | 2.06 | 30.19 | 0.02 | 20.31 | 24.46 | 1.23 |  |
| `discretionary_policy/dennis_1` | 0.52 | 0.22 | 4.4 | 1.71 | 0.31 | 0.14 | 1.62 | 0.00 | 5.99 | 3.47 | 0.47 | FLAG |
| `optimal_policy/OSR/osr_example_obj_corr_non_stat_vars` | 22.61 | 23.58 | 4.7 | 4.72 | 4.79 | 2.18 | 10.81 | 0.02 | 9.80 | 10.16 | 1.06 |  |
| `data/mod1a` | 75.09 | 79.69 | 4.8 | 15.22 | 4.93 | 2.21 | 35.99 | 0.01 | 27.92 | 33.41 | 1.08 |  |
| `gradient/fs2000_numgrad_5` | 38.10 | 37.53 | 5.2 | 8.03 | 4.75 | 2.07 | 18.10 | 0.01 | 14.40 | 14.63 | 1.24 |  |
| `deterministic_simulations/linear_approximation/sw` | 87.28 | 93.59 | 4.7 | 2.39 | 36.51 | 0.51 | 182.00 | 0.02 | 16.39 | 18.93 | 9.61 |  |
| `deterministic_simulations/pfwee_homotopy_linearization` | 39.75 | 40.53 | 4.7 | 4.14 | 9.61 | 1.04 | 38.90 | 0.01 | 18.90 | 16.70 | 2.33 |  |
| `gsa/ls2003prior` | 62.93 | 66.66 | 4.9 | 8.42 | 7.48 | 5.05 | 13.20 | 0.01 | 3.16 | 3.20 | 4.12 |  |
| `shock_decomposition/shock_decomp_backward` | 111 | 113 | 4.3 | 3.72 | 29.79 | 2.33 | 48.49 | 0.03 | 13.29 | 13.34 | 3.63 |  |
| `steady_state/fs2000_ssfile` | 1.62 | 1.42 | 4.6 | 2.49 | 0.65 | 0.61 | 2.35 | 0.01 | 10.46 | 14.22 | 0.17 | FLAG |
| `steady_state_operator/use_dll` | 1.66 | 1.20 | 4.7 | 1.63 | 1.02 | 0.18 | 6.69 | 0.01 | 18.35 | 16.60 | 0.40 | FLAG |
| `stochastic_simulations/example2_simul_replic` | 4.82 | 4.48 | 4.4 | 2.95 | 1.63 | 0.41 | 10.94 | 0.01 | 30.24 | 33.01 | 0.33 | FLAG |
| `stochastic_simulations/pruning/fs2000k3_p` | 1.54 | 1.25 | 4.8 | 3.47 | 0.44 | 2.08 | 0.60 | 0.02 | 4.42 | 4.68 | 0.13 | FLAG |

Geometric means of x over the files with both numbers:

- cold: **4.0x** over 40 files (JDyn faster on 34; range 0.31x to 37x); pydyn on the same path: **11.0x** over 40 files
- warm: **12.4x** over 40 files (JDyn faster on 39; range 0.60x to 182x); pydyn on the same path: **12.4x** over 40 files
- warm, files where both JDyn and pydyn have a number (40): JDyn **12.4x**, pydyn **12.4x**

Flagged (JDyn warm ratio < half of pydyn's):

- `decision_rules/third_order/FV2011`: JDyn 4.48x vs pydyn 9.70x
- `ep/hybrid/rs`: JDyn 1.37x vs pydyn 3.85x
- `ep/zeroshocks/rstrue`: JDyn 1.20x vs pydyn 3.52x
- `conditional_forecasts/6/fs2000_cal`: JDyn 2.84x vs pydyn 7.43x
- `discretionary_policy/dennis_1`: JDyn 1.62x vs pydyn 3.47x
- `steady_state/fs2000_ssfile`: JDyn 2.35x vs pydyn 14.22x
- `steady_state_operator/use_dll`: JDyn 6.69x vs pydyn 16.60x
- `stochastic_simulations/example2_simul_replic`: JDyn 10.94x vs pydyn 33.01x
- `stochastic_simulations/pruning/fs2000k3_p`: JDyn 0.60x vs pydyn 4.68x


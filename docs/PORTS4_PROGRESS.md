# PORTS4 progress (9 Dec)
Branch ports4 from 175400c. Items per task list; status below.

## Item 1 (port errors)
- optimizers/fs2000_w: mode_compute = name of a user .m optimiser (estimation.jl: sentinel -1 + csminwel1 builtin with a JuliaObjective). Acceptance: match.
- trend-component tcm8: M_.params assigned a longer column is kept whole (matlab/session.jl params_extra); Octave keeps 62x1 while param_nbr=58. Acceptance: match.
- model-inversion nk-1/nk-2 invert: forward-looking model_inversion (backward.jl _model_inversion_forward, port of model_inversion.m / pydyn). Acceptance: match both.

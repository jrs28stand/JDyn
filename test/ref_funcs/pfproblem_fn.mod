// perfect_foresight_problem: the stacked residuals of a path that is not a solution
@#include "model.inc"
steady;
shocks; var e; periods 1:2; values 0.02; end;
perfect_foresight_setup(periods=6);
Y = oo_.endo_simul(:, 2:end-1) .* (1 + 0.01*reshape(sin(1:36), 6, 6));
res = perfect_foresight_problem(Y(:), oo_.endo_simul(:,1), oo_.endo_simul(:,end), oo_.exo_simul, M_.params, oo_.steady_state, options_.periods, M_, options_);
perfect_foresight_solver;
res0 = max(abs(perfect_foresight_problem(reshape(oo_.endo_simul(:, 2:end-1), [], 1), oo_.endo_simul(:,1), oo_.endo_simul(:,end), oo_.exo_simul, M_.params, oo_.steady_state, options_.periods, M_, options_)));

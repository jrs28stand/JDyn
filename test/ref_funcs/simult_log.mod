// simult_ with loglinear: the steady state is logged unless options_.logged_steady_state says that it is; live options_ in MATLAB lines
var y c;
varexo e;
parameters r;
r = 0.8;
model;
y = 2*(y(-1)/2)^r*exp(e);
c = y^0.5;
end;
initval; y = 2; c = sqrt(2); end;
steady;
shocks; var e; stderr 0.1; end;
o0 = [options_.order options_.irf options_.periods options_.solve_tolf options_.qz_criterium options_.hp_filter options_.ar options_.simul.maxit];
stoch_simul(order=1, irf=7, periods=150, loglinear, nograph, noprint, hp_filter=1600);
o1 = [options_.order options_.irf options_.periods options_.loglinear options_.logged_steady_state options_.hp_filter options_.nomoments options_.noprint];
ex = [0.1; -0.2; 0.05];
l1 = simult_(M_, options_, log([2; sqrt(2)]), oo_.dr, ex, 1);
opt = options_;
opt.logged_steady_state = 0;
l2 = simult_(M_, opt, log([2; sqrt(2)]), oo_.dr, ex, 1);
options_.simul.maxit = 77;
options_.nomoments = true;
o2 = [options_.simul.maxit options_.nomoments options_.irf options_.order];
if options_.simul.maxit > 50 && isfield(options_, 'hp_filter')
    kk = 1;
end
opt2 = options_;
opt2.irf = 3;
opt2.ar = 2;
options_ = opt2;
o3 = [options_.irf options_.ar options_.simul.maxit options_.dynatol.f];
stoch_simul(order=1, loglinear, nograph, noprint);
o4 = [options_.irf options_.ar options_.simul.maxit options_.order options_.nomoments];
irfn = length(oo_.irfs.y_e);
options_.simul.maxit = 60;
stoch_simul(order=1, loglinear, nograph, noprint, irf=4);
options_.simul.robust_lin_solve = true;
o5 = [options_.simul.maxit options_.simul.robust_lin_solve options_.irf];

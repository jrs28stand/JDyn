// simult_ called from the MATLAB lines of a .mod file: orders 1 to 3, with and without pruning, changed copies of options_ and dr
@#include "model.inc"
ex = 0.01*[sin(1:12)' cos(2*(1:12))'];
stoch_simul(order=1, irf=0, nomoments, noprint);
s1 = simult_(M_, options_, oo_.dr.ys, oo_.dr, ex, options_.order);
s1b = simult_(M_, options_, 1.01*oo_.dr.ys, oo_.dr, ex(1:3,:), 1);
stoch_simul(order=2, irf=0, nomoments, noprint);
s2 = simult_(M_, options_, oo_.dr.ys, oo_.dr, ex, options_.order);
opt = options_;
opt.pruning = true;
s2p = simult_(M_, opt, oo_.dr.ys, oo_.dr, ex, 2);
dr2 = oo_.dr;
dr2.ghx = 0.5*dr2.ghx;
s2d = simult_(M_, opt, oo_.dr.ys, dr2, ex, 2);
stoch_simul(order=3, periods=0, irf=0, nomoments, noprint, pruning);
s3p = simult_(M_, options_, oo_.dr.ys, oo_.dr, ex, options_.order);
options_.pruning = false;
stoch_simul(order=3, irf=0, nomoments, noprint);
s3 = simult_(M_, options_, oo_.dr.ys, oo_.dr, ex, options_.order);
s0 = simult_(M_, options_, oo_.dr.ys, oo_.dr, zeros(0,2), options_.order);
[hptrend, hpcycle] = sample_hp_filter(s3', 1600);
hptrend6 = sample_hp_filter(s3(1,:)', 6);

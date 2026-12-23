function r = helperfn(x, M_, oo_, options_)
M_.params(1) = x;
if isfield(options_,'irf'), options_.irf = 2; end
[info, oo_, options_, M_] = stoch_simul(M_, options_, oo_, {'k'});
r = oo_.mean(1) + oo_.irfs.k_e(1);
end

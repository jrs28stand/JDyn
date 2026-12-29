heterogeneity_dimension households;
var(heterogeneity=households) c a;
varexo(heterogeneity=households) e;
var Y r w K ;
varexo Z;
parameters L alpha beta delta eis Z_ss;
model(heterogeneity=households);
    c^(-1/eis)-beta*(1+r(+1))*c(+1)^(-1/eis)=0 ⟂ a>=0;
    (1+r)*a(-1)+w*e-c-a;
end;
model;
    [name='production']
    (Z_ss+Z) * K(-1)^alpha * L^(1 - alpha) - Y;
    alpha * (Z_ss+Z) * (K(-1) / L)^(alpha - 1) - delta - r;
    (1 - alpha) * (Z_ss+Z) * (K(-1) / L)^alpha - w;
    [name='capital_market_clearing']
    K - SUM(a);

end;
shocks;
var Z; stderr 0.01;
end;
load 'ks_small.mat';
verbatim;
ssv = steady_state;
ssv=rmfield(ssv,'free_parameters');
ssv.pol.values.c=0.3+0*ssv.pol.values.c;
end;
param_names = fieldnames(ssv.params);
for i=1:numel(param_names)
    set_param_value(param_names{i}, ssv.params.(param_names{i}));
end
heterogeneity_compute_steady_state(variable=ssv,time_iteration_solver_max_iter=3,calibration_tolf=10,time_iteration_solver_stop_on_error);
heterogeneity_solve(truncation_horizon=40);
heterogeneity_simulate(irf=20);

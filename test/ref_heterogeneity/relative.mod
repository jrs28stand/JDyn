heterogeneity_dimension households;
var(heterogeneity=households) c a Va;
varexo(heterogeneity=households) e;
var Y r w K ;
varexo Z D;
parameters L alpha beta delta eis Z_ss;
model(heterogeneity=households);
    c^(-1/eis)-beta*Va(+1)=0 ⟂ a>=0;
    (1+r)*a(-1)+w*e-c-a;
    Va = (1+r)*c^(-1/eis);
end;
model;
    [name='production']
    (Z_ss+Z) * K(-1)^alpha * L^(1 - alpha) - Y;
    alpha * (Z_ss+Z) * (K(-1) / L)^(alpha - 1) - delta - r + D;
    (1 - alpha) * (Z_ss+Z) * (K(-1) / L)^alpha - w;
    [name='capital_market_clearing']
    K - SUM(a);

end;
shocks;
var Z; stderr 0.01; var D; stderr 0.002; corr Z, D = 0.5;
end;
load 'ks_small.mat';
verbatim;
ssv = steady_state;

end;
param_names = fieldnames(ssv.params);
for i=1:numel(param_names)
    set_param_value(param_names{i}, ssv.params.(param_names{i}));
end
heterogeneity_load_steady_state(variable=ssv,tolf=10);
heterogeneity_solve(truncation_horizon=40);
heterogeneity_simulate(irf=8,relative_irf,irf_plot_threshold=1e-3,periods=5) Y K;

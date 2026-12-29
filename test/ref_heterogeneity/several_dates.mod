heterogeneity_dimension households;
var(heterogeneity=households) c a Va;
varexo(heterogeneity=households) e;
var Y r w K X;
varexo Z;
parameters L alpha beta delta eis Z_ss;
model(heterogeneity=households);
    c^(-1/eis)-beta*Va(+1)=0 ⟂ a>=0;
    (1+r)*a(-1)+w*e-c-a;
    Va = (1+r)*c^(-1/eis);
end;
model;
    [name='production']
    (Z_ss+Z) * K(-1)^alpha * L^(1 - alpha) - Y;
    alpha * (Z_ss+Z) * (K(-1) / L)^(alpha - 1) - delta - r;
    (1 - alpha) * (Z_ss+Z) * (K(-1) / L)^alpha - w;
    [name='capital_market_clearing']
    K - SUM(a);
    X = 0.3*Y(+1)+0.5*Y+0.2*Y(-1)+X(-2)*0;
end;
shocks;
var Z; stderr 0.01;
end;
load 'ks_small.mat';
verbatim;
ssv = steady_state;
ssv.agg.X=ssv.agg.Y;
end;
param_names = fieldnames(ssv.params);
for i=1:numel(param_names)
    set_param_value(param_names{i}, ssv.params.(param_names{i}));
end
heterogeneity_load_steady_state(variable=ssv,tolf=10);
heterogeneity_solve(truncation_horizon=40);
heterogeneity_simulate(irf=20);

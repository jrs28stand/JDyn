// --+ options: transform_unary_ops +--
var y z; varexo e; parameters a b; a=0.5; b=0.2;
model;
y = a*y(-1) + b*expectation(-1)(y(+1)*z) + 0.1*diff(log(z)) + e;
log(z) = 0.6*log(z(-1)) + 0.05*exp(y(-2)) - 0.05 + 0.1*e(-1);
end;
initval; y=0; z=1; e=0; end;
steady;
d=dseries([linspace(0.01,0.3,14)' 1+0.02*(1:14)'.^2/14 0.01*cos(1:14)'],1Y,{'y','z','e'});
initval_file(series=d);
perfect_foresight_setup(periods=8);
fprintf('%.17g\n', oo_.endo_simul);
perfect_foresight_solver;
fprintf('%.17g\n', oo_.endo_simul);

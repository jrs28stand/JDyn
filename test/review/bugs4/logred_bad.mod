// dr=logarithmic_reduction converges to matrices that do not solve the model; Dynare returns them
var x y; varexo e;
model(linear);
 1.2*x(+1) - 0.3*y(+1) + 1.4*x + 0.4*y - 1.2*x(-1) + 1.3*y(-1) = e;
 1.2*x(+1) - 1.6*y(+1) - 0.4*x + 1.1*y - 0.9*x(-1) - 0.5*y(-1) = 0;
end;
shocks; var e; stderr 1; end;
stoch_simul(order=1, irf=0, nomoments, noprint, dr=logarithmic_reduction);

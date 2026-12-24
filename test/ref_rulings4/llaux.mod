var y z; varexo x u; parameters r; r = 0.5;
model; y = r*y(-1) + 0.2*x(-1) + 0.1*x(+1) + u; z = 0.5*z(+1) + y; end;
initval; x = 1; y = 0.6; z = 1.2; end;
steady;
shocks; var u; stderr 0.01; end;
stoch_simul(order=1, loglinear, irf=0, nograph, noprint);
stoch_simul(order=1, loglinear, irf=0, nograph, noprint);

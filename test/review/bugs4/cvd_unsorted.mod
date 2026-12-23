var y z; varexo e u;
model(linear); y = 0.5*y(-1) + z + e; z = 0.8*z(-1) + u; end;
shocks; var e; stderr 0.5; var u; stderr 0.2; end;
stoch_simul(order=1, irf=0, noprint, conditional_variance_decomposition=[4 1 1 8]);

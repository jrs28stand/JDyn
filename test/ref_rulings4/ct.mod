var y; varexo e; parameters r t q; r = 0.5; q = 0.3; t = 0.4; change_type(var) t;
model; y = r*y(-1) + q*e; t = 0.2*t(-1) + e; end;
shocks; var e; stderr 1; end;
steady; stoch_simul(order=1, irf=5, nograph, noprint);
